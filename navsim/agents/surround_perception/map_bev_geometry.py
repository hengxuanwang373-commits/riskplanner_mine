"""Geometry on the centered 64 m BEV, with rows along x and columns along y."""

import math

import torch
from torch.nn import functional as F

from .heatmap_od import cell_to_xy


BEV_HALF_EXTENT = 32.
BEV_BOUNDS = (-32., -32., 32., 32.)


def sample_bev(features, xy):
    """Sample ego (x, y) coordinates with align_corners=False cell centers."""
    with torch.autocast(device_type=features.device.type, enabled=False):
        sampled = F.grid_sample(features.float(), xy.float().flip(-1) / BEV_HALF_EXTENT,
                                mode="bilinear", padding_mode="zeros", align_corners=False)
    return sampled.to(features.dtype)


def bev_transform(flip, quarter_turns, radians):
    """Build the forward point transform, applying the y reflection first."""
    cosine = radians.new_tensor((1., 0., -1., 0.))[quarter_turns]
    sine = radians.new_tensor((0., 1., 0., -1.))[quarter_turns]
    c = cosine * radians.cos() - sine * radians.sin()
    s = sine * radians.cos() + cosine * radians.sin()
    sign = torch.where(flip, -1., 1.)
    return torch.stack((c, -s * sign, s, c * sign), dim=-1).unflatten(-1, (2, 2))


def random_bev_transform(batch_size, device):
    enabled = torch.rand(3, batch_size, device=device) < .5
    turns = torch.randint(4, (batch_size,), device=device) * enabled[1]
    angle = (torch.rand(batch_size, device=device) * 2 - 1) * math.radians(15) * enabled[2]
    return bev_transform(enabled[0], turns, angle)


@torch.no_grad()
def transform_map_inputs(bev, semantics, points, visible, matrix=None):
    points = points.float()
    if matrix is not None:
        with torch.autocast(device_type=bev.device.type, enabled=False):
            rows, cols = torch.meshgrid(*(torch.arange(size, device=bev.device)
                                          for size in bev.shape[-2:]), indexing="ij")
            centers = cell_to_xy(torch.stack((rows, cols), dim=-1), bev.shape[-2:], BEV_BOUNDS)
            # For row vectors the forward map is p @ A.T and the inverse is p @ A.
            source = (centers.flatten(0, 1) @ matrix).unflatten(1, bev.shape[-2:])
            combined = sample_bev(torch.cat((bev, semantics), dim=1), source)
            bev, semantics = combined.split((bev.shape[1], semantics.shape[1]), dim=1)
            points = (points.flatten(1, 2) @ matrix.transpose(-1, -2)).reshape_as(points)
    visible = visible & (points.abs() <= BEV_HALF_EXTENT).all(dim=-1)
    visible = visible & (visible.sum(dim=-1, keepdim=True) >= 2)
    return bev, semantics, points.clamp(-BEV_HALF_EXTENT, BEV_HALF_EXTENT), visible


@torch.no_grad()
def boundary_heatmap(points, visible, shape=(64, 64)):
    """Max-combine a smooth one-cell radius around visible vertices and segments."""
    height, width = shape
    heat = points.new_zeros(len(points) * height * width)
    batch, line, point = visible.nonzero(as_tuple=True)
    start_xy = points[batch, line, point]
    following = (point + 1).clamp_max(points.shape[-2] - 1)
    connected = (point != following) & visible[batch, line, following]
    end = torch.where(connected[:, None], points[batch, line, following], start_xy)
    if not len(start_xy):
        return heat.reshape(-1, 1, height, width)

    size = points.new_tensor(shape)
    cells_per_meter = size / (2 * BEV_HALF_EXTENT)
    start = (start_xy + BEV_HALF_EXTENT) * cells_per_meter - .5
    vector = (end - start_xy) * cells_per_meter
    # Sample candidates at half-cell intervals. Evaluate exact segment distances
    # at nearby cell centers so the mask does not depend on point order.
    steps = (vector.norm(dim=-1) * 2).ceil().long().clamp_min(1)
    samples = torch.arange(int(steps.max()) + 1, device=points.device)
    segment, sample = (samples <= steps[:, None]).nonzero(as_tuple=True)
    locations = start[segment] + vector[segment] * (sample / steps[segment])[:, None]
    offsets = torch.arange(-1, 2, device=points.device)
    offsets = torch.cartesian_prod(offsets, offsets)
    cells = locations.round().long()[:, None, :] + offsets
    delta = cells - start[segment, None, :]
    direction = vector[segment]
    fraction = ((delta * direction[:, None, :]).sum(-1) /
                direction.square().sum(-1, keepdim=True).clamp_min(1e-12)).clamp(0., 1.)
    distance_sq = (delta - fraction[..., None] * direction[:, None, :]).square().sum(-1)
    keep = ((cells >= 0) & (cells < size)).all(-1) & (distance_sq < 1.)
    index = (batch[segment, None] * height + cells[..., 0]) * width + cells[..., 1]
    weight = (1. - distance_sq).square()
    heat.scatter_reduce_(0, index[keep], weight[keep], reduce="amax")
    return heat.reshape(-1, 1, height, width)


def boundary_heatmap_loss(logits, target, alpha=.25, gamma=2.):
    logits = logits.float()
    prob = logits.sigmoid()
    positive = alpha * (1 - prob).pow(gamma) * F.softplus(-logits)
    negative = (1 - alpha) * prob.pow(gamma) * F.softplus(logits)
    focal = (positive * target + negative * (1 - target)).sum() / target.sum().clamp_min(1.)
    dims = (1, 2, 3)
    overlap = 2 * (prob * target).sum(dims) + 1.
    dice = 1 - overlap / (prob.sum(dims) + target.sum(dims) + 1.)
    return focal + dice.mean()
