"""Rasterize calibrated frozen OD and road-boundary outputs in ego coordinates."""

from dataclasses import dataclass
import json

import torch
from torch.nn import functional as F

from .config import CALIBRATION, GRID
from .gaussian_field import centers


@dataclass(frozen=True)
class Calibration:
    od_a: float = 1.0
    od_b: float = 0.0
    od_near: float = 1.0
    od_far: float = 1.0
    map_temperature: float = 1.0
    map_near: float = 1.0
    map_far: float = 1.0
    nms_radius: float = 1.5

    @classmethod
    def load(cls, calibrated=True, path=CALIBRATION):
        if not calibrated:
            return cls()
        report = json.loads(path.read_text())
        od, boundary = (report[key]["full_fit"] for key in ("od", "map"))
        return cls(od["platt_a"], od["platt_b"], od["laplace_alpha_le_15m"],
                   od["laplace_alpha_gt_15m"], boundary["temperature"],
                   boundary["laplace_alpha_le_15m"], boundary["laplace_alpha_gt_15m"], od["nms_radius_m"])


def _distance_scale(xy, near, far):
    return torch.where(xy.square().sum(dim=-1, keepdim=True) <= 15.0 ** 2, near, far)


def _center_nms(centers, probabilities, radius):
    if centers.shape[1] == 0:
        return torch.ones_like(probabilities, dtype=torch.bool)
    order = probabilities.argsort(dim=1, descending=True, stable=True)
    xy = centers.gather(1, order[..., None].expand_as(centers))
    overlaps = (xy[:, :, None] - xy[:, None, :]).square().sum(dim=-1) < radius ** 2
    kept = torch.ones_like(probabilities, dtype=torch.bool)
    for i in range(centers.shape[1] - 1):
        kept[:, i + 1:] &= ~(kept[:, i:i + 1] & overlaps[:, i, i + 1:])
    return kept.scatter(1, order, kept.clone())


def _scatter(xy, values):
    """Maximum on collisions, with one-metre containing-cell assignment."""
    indices = torch.floor(xy + 32.0).long().clamp_(0, GRID - 1)
    flat = indices[..., 0] * GRID + indices[..., 1]
    inside = (xy.abs() <= 32.0).all(dim=-1)
    maps = values.new_zeros(values.shape[0], values.shape[-1], GRID * GRID)
    values = values.masked_fill(~inside[..., None], 0).transpose(1, 2)
    return maps.scatter_reduce_(2, flat[:, None].expand_as(values), values, reduce="amax").unflatten(2, (GRID, GRID))


def _envelope(xy, probability, inverse_covariance):
    result = xy.new_zeros(len(xy), GRID * GRID)
    grid = centers(xy.device).flatten(0, 1)
    for start in range(0, xy.shape[1], 48):
        selection = slice(start, start + 48)
        dx, dy = (grid - xy[:, selection, None, :]).unbind(-1)
        xx, xy_coeff, yy = inverse_covariance[:, selection].unbind(-1)
        distance = xx[..., None] * dx.square() + (2.0 * xy_coeff[..., None]) * dx * dy + yy[..., None] * dy.square()
        response = probability[:, selection, None] * torch.exp(-0.5 * distance.clamp_min(0.0))
        result = torch.maximum(result, response.amax(dim=1))
    return result.reshape(len(xy), 1, GRID, GRID)


def _prior_group(xy, probability, variance, inverse_covariance):
    scatter = _scatter(xy, probability[..., None] * torch.cat(
        (torch.ones_like(probability[..., None]), torch.log1p(variance)), dim=-1))
    return torch.cat((scatter[:, :1], _envelope(xy, probability, inverse_covariance), scatter[:, 1:]), dim=1)


def _od_group(batch, calibration):
    boxes = batch["od_boxes"].float()
    xy, logits = boxes[..., :2], batch["od_exist_logits"].float()
    probability = (calibration.od_a * logits + calibration.od_b).sigmoid()
    probability = probability * _center_nms(xy, probability, calibration.nms_radius)
    scales = batch["od_center_scale"].float() * _distance_scale(xy, calibration.od_near, calibration.od_far)
    variance = 2.0 * scales.square()

    # Body-frame variances use the squared half-length and half-width in metres.
    heading, length, width = boxes[..., 2:].unbind(-1)
    vl, vw = (0.5 * length).square(), (0.5 * width).square()
    c, s = heading.cos(), heading.sin()
    a = vl * c.square() + vw * s.square() + variance[..., 0]
    b = (vl - vw) * c * s
    d = vl * s.square() + vw * c.square() + variance[..., 1]
    determinant = (a * d - b.square()).clamp_min(1e-12)
    inverse = torch.stack((d, -b, a), dim=-1) / determinant[..., None]
    return _prior_group(xy, probability, variance, inverse)


def _map_group(batch, calibration, line_radius):
    polyline = batch["road_boundary_mu"].float()
    xy = polyline.flatten(1, 2)
    probability = (batch["road_boundary_exist_logits"].float() / calibration.map_temperature).sigmoid()
    probability = probability[..., None].expand(polyline.shape[:-1]).flatten(1, 2)
    scales = batch["road_boundary_scale"].float().flatten(1, 2)
    scales = scales * _distance_scale(xy, calibration.map_near, calibration.map_far)
    variance = 2.0 * scales.square()
    xx, yy = (line_radius ** 2 + variance).reciprocal().unbind(-1)
    inverse = torch.stack((xx, torch.zeros_like(xx), yy), dim=-1)
    return _prior_group(xy, probability, variance, inverse)


@torch.no_grad()
def uncertainty_priors(batch, calibration, *, line_radius=0.5):
    """Return [B,10,64,64] channels in OD, map, static, VRU order."""
    with torch.autocast(batch["od_boxes"].device.type, enabled=False):
        od = _od_group(batch, calibration)
        boundary = _map_group(batch, calibration, line_radius)
        tail = F.adaptive_avg_pool2d(torch.cat((batch["static_prior"], batch["vru_prior"]), dim=1).float(),
                                     (GRID, GRID))
        return torch.cat((od, boundary, tail), dim=1)
