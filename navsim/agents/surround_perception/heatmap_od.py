"""Ego BEV geometry, center heatmap supervision and OD queries."""

import math

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F

from navsim.agents.meanfuser.od_head import ODHead
from navsim.agents.meanfuser.utils import positioned_bev_tokens


# MeanfuserConfig.bev_semantic_classes, also used by SurroundBEVTargets.
ROAD_CLASSES = (1, 3)


def xy_to_cell(xy, shape, bounds):
    """Convert ego (x forward, y left) to (row, column). Include boundary GT."""
    origin = xy.new_tensor(bounds[:2])
    upper = xy.new_tensor(bounds[2:])
    size = xy.new_tensor(shape)
    valid = ((xy >= origin) & (xy <= upper)).all(dim=-1)
    cells = ((xy - origin) / (upper - origin) * size).floor().long()
    return torch.minimum(cells.clamp_min(0), size.long() - 1), valid


def cell_to_xy(cells, shape, bounds):
    """Invert row and column at cell centers, using the backbone's ij grid."""
    origin = cells.new_tensor(bounds[:2], dtype=torch.float32)
    extent = cells.new_tensor(bounds[2:], dtype=torch.float32) - origin
    return origin + (cells.float() + .5) / cells.new_tensor(shape) * extent


def in_corridor(xy, bounds):
    xmin, xmax, half_width = bounds
    x, y = xy.unbind(-1)
    return (x >= xmin) & (x <= xmax) & (y.abs() <= half_width)


def drivable_at(semantics, xy, bounds):
    cells, valid = xy_to_cell(xy.float(), semantics.shape[-2:], bounds)
    row, col = cells.unbind(-1)
    batch = torch.arange(len(semantics), device=semantics.device)[:, None]
    labels = semantics[batch, row, col]
    return valid & ((labels == ROAD_CLASSES[0]) | (labels == ROAD_CLASSES[1]))


@torch.no_grad()
def heatmap_targets(states, visible, shape, bounds, corridor, positive_weight, sigma=1.2):
    """Place Gaussians at quantized GT centers and max-combine overlapping targets."""
    height, width = shape
    cells, valid = xy_to_cell(states[..., :2], shape, bounds)
    batch, slot = (visible & valid).nonzero(as_tuple=True)
    row, col = cells[batch, slot].unbind(-1)
    radius = max(1, math.ceil(3 * sigma))
    offsets = torch.arange(-radius, radius + 1, device=states.device)
    dx, dy = torch.meshgrid(offsets, offsets, indexing="ij")
    rows, cols = row[:, None] + dx.flatten(), col[:, None] + dy.flatten()
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    flat = (batch[:, None] * height + rows) * width + cols
    gaussian = (-(dx.square() + dy.square()).float() / (2 * sigma ** 2)).exp().flatten()
    heat = states.new_zeros(len(states) * height * width, dtype=torch.float32)
    heat.scatter_reduce_(0, flat[inside], gaussian.expand_as(flat)[inside], reduce="amax")
    weights = torch.ones_like(heat)
    weight = torch.where(in_corridor(states[batch, slot, :2], corridor),
                         positive_weight, 1.).float()
    weights.scatter_reduce_(0, (batch * height + row) * width + col, weight, reduce="amax")
    return heat.reshape(-1, height, width), weights.reshape(-1, height, width)


def center_heatmap_loss(logits, states, visible, config):
    target, weights = heatmap_targets(
        states, visible, logits.shape[-2:], config.bev_bounds,
        config.od_corridor, config.corridor_pos_weight,
    )
    logits = logits.squeeze(1).float()
    positive = target.eq(1)
    p = logits.sigmoid()
    loss = torch.where(positive, F.softplus(-logits) * (1 - p).square() * weights,
                       F.softplus(logits) * p.square() * (1 - target).pow(4))
    count = positive.sum(dtype=torch.float32)
    if dist.is_initialized():
        dist.all_reduce(count)
        count /= dist.get_world_size()
    return loss.sum() / count.clamp_min(1)


class HeatmapODHead(ODHead):
    def __init__(self, config):
        super().__init__(config)
        del self.queries, self.center
        self.num_queries = config.od_num_queries
        self.bounds = config.bev_bounds
        channels = config.bev_features_channels
        self.heatmap = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(channels), nn.ReLU(), nn.Conv2d(channels, 1, 1))
        nn.init.constant_(self.heatmap[-1].bias, -2.19)
        self.center_delta = nn.Linear(config.tf_d_model, 2)
        nn.init.zeros_(self.center_delta.weight)
        nn.init.zeros_(self.center_delta.bias)
        for module in self.decoder.modules():
            if isinstance(module, nn.Dropout):
                module.p = config.od_decoder_dropout
            elif isinstance(module, nn.MultiheadAttention):
                module.dropout = config.od_decoder_dropout

    def forward(self, bev_feature):
        logits = self.heatmap(bev_feature)
        probability = logits.detach().float().sigmoid()
        peaks = probability.eq(F.max_pool2d(probability, 3, stride=1, padding=1))
        # Rank peaks first. If a frame has fewer than K, fill with distinct cells
        # in descending response order so every query still has a valid anchor.
        flat = (probability + peaks).flatten(1).topk(self.num_queries, dim=1).indices
        height, width = bev_feature.shape[-2:]
        cells = torch.stack((flat // width, flat % width), dim=-1)
        reference = cell_to_xy(cells, (height, width), self.bounds)
        memory = positioned_bev_tokens(bev_feature, self.input_proj, self.position_proj)
        queries = memory.gather(1, flat[..., None].expand(-1, -1, memory.shape[-1]))
        decoded = self.decoder(queries, memory)
        centers = reference + 4. * self.center_delta(decoded).float().tanh()
        centers = centers.clamp(min=self._origin, max=self._origin + self._extent)
        angle = self.heading(decoded).float()
        boxes = torch.cat((centers, torch.atan2(angle.sin(), angle.cos()),
                           F.softplus(self.size(decoded).float()) + 1e-3), dim=-1)
        return {"od_heatmap_logits": logits, "od_reference_xy": reference, "od_boxes": boxes,
                "od_exist_logits": self.exist(decoded).squeeze(-1),
                "od_center_scale": self.center_scale(decoded)}
