"""Current-frame, single-class BEV vehicle detection."""

from typing import Dict, Optional, Tuple

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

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

    def __init__(self, config: MeanfuserConfig, *, center_scale_floor: Optional[float] = None):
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
        self.decoder = nn.TransformerDecoderLayer(
            d_model=width, nhead=config.tf_num_head, dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout, batch_first=True,
        )
        self.exist = nn.Linear(width, 1)
        self.center = nn.Linear(width, 2)
        self.heading = nn.Linear(width, 1)
        self.size = nn.Linear(width, 2)
        with torch.no_grad():
            self.size.bias.copy_(torch.expm1(torch.tensor([4.5, 1.8])).log())

        self.center_scale = nn.Linear(width, 2) if center_scale_floor is not None else None
        self.keypoint_scale = (
            nn.Linear(width, 10) if self.center_scale is None and config.use_od_keypoint_laplace else None
        )
        self.min_scale = config.od_keypoint_min_scale if self.center_scale is None else center_scale_floor
        if self.center_scale is not None and self.min_scale <= 0:
            raise ValueError("center_scale_floor must be positive")
        if self.keypoint_scale is not None and self.min_scale <= 0:
            raise ValueError("od_keypoint_min_scale must be positive")

    def forward(self, bev_feature: torch.Tensor, *, scale_anchor_head_only=False) -> Dict[str, torch.Tensor]:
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
            outputs["od_center_scale"] = F.softplus(self.center_scale(instance_features).float()) + self.min_scale
            if scale_anchor_head_only:
                anchor_scale = self.center_scale(instance_features.detach()).float()
                outputs["od_anchor_scale"] = F.softplus(anchor_scale) + self.min_scale
        if self.keypoint_scale is not None:
            scales = self.keypoint_scale(instance_features).float().unflatten(-1, (5, 2))
            outputs["od_keypoint_scale"] = F.softplus(scales) + self.min_scale
            outputs["od_keypoint_mu"] = box_keypoints(outputs["od_boxes"])
        return outputs


@torch.no_grad()
def match_od_boxes(
    logits: torch.Tensor, boxes: torch.Tensor, gt: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Match valid GT using positive BCE cost plus center L1 distance in meters."""
    if not len(gt):
        empty = torch.empty(0, dtype=torch.long, device=boxes.device)
        return empty, empty
    cost = F.softplus(-logits.float())[:, None] + torch.cdist(boxes[:, :2].float(), gt[:, :2].float(), p=1)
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
    matched_mu, matched_scale = [], []
    for i, (scene_logits, scene_boxes, scene_gt) in enumerate(zip(logits, boxes, gt_states)):
        gt = scene_gt[gt_valid[i]]
        query, target = match_od_boxes(scene_logits, scene_boxes, gt)
        existence[i, query] = 1
        matched_boxes.append(scene_boxes[query])
        matched_gt.append(gt[target])
        if "od_keypoint_scale" in predictions:
            matched_mu.append(predictions["od_keypoint_mu"][i, query])
            matched_scale.append(predictions["od_keypoint_scale"][i, query])

    predicted = torch.cat(matched_boxes)
    expected = torch.cat(matched_gt)
    # Keep a valid zero-gradient graph for an all-background batch.
    if len(expected):
        center = F.l1_loss(predicted[:, :2], expected[:, :2])
        size = F.l1_loss(predicted[:, 3:], expected[:, 3:])
        heading = (1 - (predicted[:, 2] - expected[:, 2]).cos()).mean()
    else:
        center = predicted[:, :2].sum()
        size = predicted[:, 3:].sum()
        heading = predicted[:, 2].sum()
    losses = {
        "od_exist_loss": F.binary_cross_entropy_with_logits(logits, existence),
        "od_center_loss": center,
        "od_size_loss": size,
        "od_heading_loss": heading,
    }
    if matched_scale:
        mu, scale = torch.cat(matched_mu), torch.cat(matched_scale)
        if len(expected):
            nll = -torch.distributions.Laplace(mu, scale).log_prob(box_keypoints(expected))
            center_nll, corner_nll = nll[:, 0].mean(), nll[:, 1:].mean()
        else:
            center_nll = corner_nll = mu.sum() + scale.sum()
        losses["od_center_mae"] = losses.pop("od_center_loss").detach()
        losses.update(od_center_nll=center_nll, od_corner_nll=corner_nll)
    return losses
