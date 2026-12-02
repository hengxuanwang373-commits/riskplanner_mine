from typing import Dict, Tuple

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from navsim.agents.meanfuser.laplace import LaplaceScaleHead, reset_legacy_scale_head
from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import positioned_bev_tokens


class VectorMapHead(nn.Module):
    """Decode road boundary instances and per-coordinate Laplace scales in meters."""

    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        if config.road_boundary_num_points < 2:
            raise ValueError("Road boundaries require at least two sample points")
        if not 0 < config.road_boundary_max_instances <= config.road_boundary_num_queries:
            raise ValueError("Road boundaries require 0 < max_instances <= num_queries")
        if config.road_boundary_query_margin < 0:
            raise ValueError("Road boundaries require a nonnegative query margin")
        if config.road_boundary_exist_pos_weight <= 0:
            raise ValueError("Road boundary existence requires a positive class weight")

        width = config.tf_d_model
        self.num_boundaries = config.road_boundary_num_queries
        self.num_points = config.road_boundary_num_points
        self._front_only = config.road_boundary_front_only
        bounds = config.road_boundary_bounds
        min_x, min_y, max_x, max_y = bounds
        self.register_buffer("_trained_bounds", torch.tensor(bounds, dtype=torch.float32))
        self.register_buffer("_origin", torch.tensor([min_x, min_y]), persistent=False)
        self.register_buffer("_extent", torch.tensor([max_x - min_x, max_y - min_y]), persistent=False)

        self.input_proj = nn.Linear(config.bev_features_channels, width)
        self.position_proj = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width))
        self.instance_queries = nn.Embedding(self.num_boundaries, width)
        self.point_queries = nn.Embedding(self.num_points, width)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=width,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.decoder = (decoder_layer if config.num_decoder_layers == 1
                        else nn.TransformerDecoder(decoder_layer, config.num_decoder_layers))
        self.exist = nn.Linear(width, 1)
        self.point_regression = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
        )
        self.location = nn.Linear(width, 2)
        self.scale = LaplaceScaleHead(width, config.min_scale, config.max_scale)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        reset_legacy_scale_head(state_dict, prefix, "scale", self.scale, "scale")
        bounds_key = prefix + "_trained_bounds"
        if prefix + "input_proj.weight" in state_dict:
            saved_bounds = state_dict.get(bounds_key)
            if saved_bounds is None:
                if self._front_only:
                    state_dict[bounds_key] = self._trained_bounds
                else:
                    error_msgs.append(
                        "Legacy road-boundary checkpoints used a forward-only range. "
                        "Set road_boundary_front_only=true to load them, "
                        "or train a full-range head from the MeanFuser baseline."
                    )
            elif not torch.equal(saved_bounds.cpu(), self._trained_bounds.cpu()):
                error_msgs.append("Road-boundary checkpoint bounds differ from the configured road_boundary_bounds.")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, bev_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size = bev_feature.shape[0]
        memory = positioned_bev_tokens(bev_feature, self.input_proj, self.position_proj)
        # Each boundary/point pair has its own decoder token and attends to BEV.
        queries = self.instance_queries.weight[:, None, :] + self.point_queries.weight[None, :, :]
        queries = queries.flatten(0, 1).unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.decoder(queries, memory)
        points = decoded.unflatten(1, (self.num_boundaries, self.num_points))

        point_features = self.point_regression(points)
        location = self.location(point_features)
        return {
            "road_boundary_exist_logits": self.exist(points.mean(dim=2)).squeeze(-1),
            "road_boundary_mu": self._origin + self._extent * location.float().sigmoid(),
            "road_boundary_scale": self.scale(point_features),
        }


@torch.no_grad()
def match_road_boundaries(mu: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return matched query indices, GT indices, and GT points in matched orientation."""
    if gt.shape[0] == 0 or mu.shape[0] == 0:
        empty = torch.empty(0, dtype=torch.long, device=mu.device)
        return empty, empty, gt[:0]

    reversed_gt = gt.flip(1)
    forward_cost = (mu[:, None] - gt).norm(dim=-1).mean(dim=-1)
    reverse_cost = (mu[:, None] - reversed_gt).norm(dim=-1).mean(dim=-1)
    query, target = linear_sum_assignment(torch.minimum(forward_cost, reverse_cost).cpu().numpy())
    query = torch.as_tensor(query, device=mu.device)
    target = torch.as_tensor(target, device=mu.device)
    reverse = reverse_cost[query, target] < forward_cost[query, target]
    ordered_gt = torch.where(reverse[:, None, None], reversed_gt[target], gt[target])
    return query, target, ordered_gt


def road_boundary_losses(
    predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], positive_weight: float = 2.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = predictions["road_boundary_exist_logits"].float()
    mu = predictions["road_boundary_mu"].float()
    scale = predictions["road_boundary_scale"].float()
    points = targets["road_boundary_points"].float()
    valid_mask = targets["road_boundary_valid_mask"]
    existence = torch.zeros_like(logits)
    matched_mu, matched_scale, matched_gt = [], [], []
    for i in range(logits.shape[0]):
        query, _, ordered_gt = match_road_boundaries(mu[i], points[i, valid_mask[i]])
        existence[i, query] = 1
        matched_mu.append(mu[i, query])
        matched_scale.append(scale[i, query])
        matched_gt.append(ordered_gt)

    exist_loss = F.binary_cross_entropy_with_logits(
        logits, existence, pos_weight=logits.new_tensor(positive_weight)
    )
    locations = torch.cat(matched_mu)
    scales = torch.cat(matched_scale)
    gt = torch.cat(matched_gt)
    if gt.numel():
        l1 = F.l1_loss(locations, gt)
        nll = -torch.distributions.Laplace(locations.detach(), scales).log_prob(gt).mean()
    else:
        l1 = locations.sum() * 0.0
        nll = locations.sum() * 0.0 + scales.sum() * 0.0
    return exist_loss, l1, nll
