"""Current-frame, single-class BEV vehicle detection."""

from typing import Dict, Tuple

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from navsim.agents.meanfuser.focal import focal_assignment_cost
from navsim.agents.meanfuser.laplace import LaplaceScaleHead, reset_legacy_scale_head
from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import positioned_bev_tokens


def box_keypoints(boxes: torch.Tensor) -> torch.Tensor:
    """Ego-frame center, front-left, front-right, rear-right, rear-left (x forward, y left)."""
    center = boxes[..., :2]
    yaw = boxes[..., 2]
    forward = torch.stack((yaw.cos(), yaw.sin()), dim=-1) * boxes[..., 3:4] / 2
    left = torch.stack((-yaw.sin(), yaw.cos()), dim=-1) * boxes[..., 4:5] / 2
    return torch.stack((center, center + forward + left, center + forward - left,
                        center - forward - left, center - forward + left), dim=-2)


class ODHead(nn.Module):
    """Predict vehicle boxes as [x, y, heading, length, width] in the ego frame."""

    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        if config.od_num_queries < max(1, config.num_bounding_boxes):
            raise ValueError("od_num_queries must cover every slot in agent_states")

        width = config.tf_d_model
        min_x, min_y, max_x, max_y = config.bev_bounds
        origin = torch.tensor([min_x, min_y], dtype=torch.float32)
        max_xy = torch.tensor([max_x, max_y], dtype=torch.float32)
        self.register_buffer("_origin", origin, persistent=False)
        self.register_buffer("_extent", max_xy - origin, persistent=False)

        self.input_proj = nn.Linear(config.bev_features_channels, width)
        self.position_proj = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width))
        self.queries = nn.Embedding(config.od_num_queries, width)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=width, nhead=config.tf_num_head, dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout, batch_first=True,
        )
        self.decoder = (decoder_layer if config.num_decoder_layers == 1
                        else nn.TransformerDecoder(decoder_layer, config.num_decoder_layers))
        self.exist = nn.Linear(width, 1)
        self.center = nn.Linear(width, 2)
        self.heading = nn.Linear(width, 1)
        self.size = nn.Linear(width, 2)
        with torch.no_grad():
            self.size.bias.copy_(torch.expm1(torch.tensor([4.5, 1.8])).log())

        self.center_scale = (
            LaplaceScaleHead(width, config.min_scale, config.max_scale) if config.use_od_center_laplace else None
        )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        reset_legacy_scale_head(state_dict, prefix, "center_scale", self.center_scale,
                                "keypoint_scale", "center_scale")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, bev_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        memory = positioned_bev_tokens(bev_feature, self.input_proj, self.position_proj)
        queries = self.queries.weight.unsqueeze(0).expand(bev_feature.shape[0], -1, -1)
        instance_features = self.decoder(queries, memory)

        centers = self._origin + self._extent * self.center(instance_features).float().sigmoid()
        angles = self.heading(instance_features).float()
        headings = torch.atan2(angles.sin(), angles.cos())
        sizes = F.softplus(self.size(instance_features).float()) + 1e-3
        outputs = {
            "od_exist_logits": self.exist(instance_features).squeeze(-1),
            "od_boxes": torch.cat((centers, headings, sizes), dim=-1),
        }

        if self.center_scale is not None:
            outputs["od_center_scale"] = self.center_scale(instance_features)
        return outputs


@torch.no_grad()
def match_od_boxes(
    logits: torch.Tensor, boxes: torch.Tensor, gt: torch.Tensor, *,
    focal=None, class_weight=1.0, center_weight=1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Match GT using the configured classification cost and center L1 in meters."""
    if not len(gt) or not len(boxes):
        empty = torch.empty(0, dtype=torch.long, device=boxes.device)
        return empty, empty
    classification = F.softplus(-logits.float()) if focal is None else focal_assignment_cost(logits, *focal)
    center = torch.cdist(boxes[:, :2].float(), gt[:, :2].float(), p=1)
    cost = class_weight * classification[:, None] + center_weight * center
    query, target = linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(query, device=boxes.device), torch.as_tensor(target, device=boxes.device)


def od_losses(
    predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    logits = predictions["od_exist_logits"].float()
    boxes = predictions["od_boxes"].float()
    gt_states = targets["agent_states"].float()
    gt_valid = targets["agent_labels"].bool()
    existence = torch.zeros_like(logits)
    matched_boxes, matched_gt = [], []
    scales = predictions.get("od_center_scale")
    matched_scale = []
    for i, (scene_logits, scene_boxes, scene_gt) in enumerate(zip(logits, boxes, gt_states)):
        gt = scene_gt[gt_valid[i]]
        query, target = match_od_boxes(scene_logits, scene_boxes, gt)
        existence[i, query] = 1
        matched_boxes.append(scene_boxes[query])
        matched_gt.append(gt[target])
        if scales is not None:
            matched_scale.append(scales[i, query])

    predicted = torch.cat(matched_boxes)
    expected = torch.cat(matched_gt)
    # Keep a valid zero-gradient graph for an all-background batch.
    if len(expected):
        center = F.l1_loss(predicted[:, :2], expected[:, :2])
        size = F.l1_loss(predicted[:, 3:], expected[:, 3:])
        heading = (1 - (predicted[:, 2] - expected[:, 2]).cos()).mean()
    else:
        center = predicted[:, :2].sum() * 0.0
        size = predicted[:, 3:].sum() * 0.0
        heading = predicted[:, 2].sum() * 0.0
    losses = {
        "od_exist_loss": F.binary_cross_entropy_with_logits(logits, existence),
        "od_center_l1": center,
        "od_size_loss": size,
        "od_heading_loss": heading,
    }
    if scales is not None:
        mu = predicted[:, :2].detach()
        scale = torch.cat(matched_scale)
        if len(expected):
            nll = -torch.distributions.Laplace(mu, scale).log_prob(expected[:, :2]).mean()
        else:
            nll = mu.sum() * 0.0 + scale.sum() * 0.0
        losses["od_center_nll"] = nll
    return losses
