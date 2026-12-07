"""Calibrated Gaussian footprints and semantic risk priors in current ego coordinates."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .risk_config import GaussianRiskFieldConfig


try:
    from navsim.agents.surround_perception.od_postprocess import postprocess_od_predictions
except ModuleNotFoundError as error:
    if error.name != "navsim.agents.surround_perception.od_postprocess":
        raise
    postprocess_od_predictions = None


def _fallback_postprocess(outputs, calibration, *, nms_radius, score_threshold,
                          use_distance_bins, min_scale, max_scale):
    boxes = outputs["od_boxes"]
    scores = (calibration["platt_a"] * outputs["od_exist_logits"].float() + calibration["platt_b"]).sigmoid()
    alpha = calibration["laplace_alpha"]
    near, far = calibration["laplace_alpha_le_15m"], calibration["laplace_alpha_gt_15m"]
    centers = boxes[..., :2].float()
    if use_distance_bins and near is not None and far is not None:
        alpha = torch.where(centers.norm(dim=-1, keepdim=True) <= 15.0, near, far)
    scales = (outputs["od_center_scale"].float() * alpha).clamp(min_scale, max_scale)
    keep = scores >= score_threshold
    if nms_radius > 0 and scores.numel():
        nms_centers = boxes[..., :2] if boxes.dtype == torch.float64 else centers
        query_count = scores.shape[-1]
        batched_scores = scores.reshape(-1, query_count)
        nms_centers = nms_centers.reshape(-1, query_count, 2)
        order = batched_scores.argsort(dim=1, descending=True, stable=True)
        sorted_centers = nms_centers.gather(1, order[..., None].expand_as(nms_centers))
        remaining = keep.reshape_as(batched_scores).gather(1, order)
        kept = torch.empty_like(remaining)
        for rank in range(query_count):
            selected = remaining[:, rank]
            kept[:, rank] = selected
            delta = sorted_centers[:, rank + 1:] - sorted_centers[:, rank:rank + 1]
            overlaps = delta.square().sum(dim=-1) < nms_radius ** 2
            remaining[:, rank + 1:] &= ~(selected[:, None] & overlaps)
        keep = kept.scatter(1, order, kept).reshape_as(scores)
    return {"od_boxes": boxes, "od_probs": scores, "od_nms_keep_mask": keep,
            "od_effective_probs": scores * keep, "od_calibrated_scale": scales,
            "od_gaussian_var": 2.0 * scales.square()}


def box_covariance(boxes, laplace_scales, config: GaussianRiskFieldConfig):
    """Rotate body extent only. The added Laplace variances are in ego x/y."""
    with torch.autocast(device_type=boxes.device.type, enabled=False):
        boxes = boxes.float()
        heading, length, width = boxes[..., 2:].unbind(-1)
        lon = (config.body_lon_scale * length / 2 + config.safety_margin_m).square()
        lat = (config.body_lat_scale * width / 2 + config.safety_margin_m).square()
        c, s = heading.cos(), heading.sin()
        cross = (lon - lat) * c * s
        diagonal = config.covariance_epsilon
        if laplace_scales is not None:
            diagonal = diagonal + config.uncertainty_var_weight * 2.0 * laplace_scales.float().square()
            extra_x, extra_y = diagonal.unbind(-1)
        else:
            extra_x = extra_y = diagonal
        return torch.stack((lon * c.square() + lat * s.square() + extra_x, cross,
                            cross, lon * s.square() + lat * c.square() + extra_y), dim=-1).unflatten(-1, (2, 2))


def inverse_covariance(covariance):
    with torch.autocast(device_type=covariance.device.type, enabled=False):
        a, b, _, d = covariance.float().flatten(-2).unbind(-1)
        determinant = (a * d - b.square()).clamp_min(torch.finfo(torch.float32).tiny)
        return (torch.stack((d, -b, -b, a), dim=-1) / determinant[..., None]).unflatten(-1, (2, 2))


def bev_cell_centers(shape, bounds):
    xmin, ymin, xmax, ymax = bounds
    height, width = shape
    x = xmin + (torch.arange(height, dtype=torch.float32) + 0.5) * ((xmax - xmin) / height)
    y = ymin + (torch.arange(width, dtype=torch.float32) + 0.5) * ((ymax - ymin) / width)
    return torch.stack(torch.meshgrid(x, y, indexing="ij"), dim=-1)


def noisy_or(*fields):
    remaining = 1.0 - fields[0]
    for field in fields[1:]:
        remaining = remaining * (1.0 - field)
    return 1.0 - remaining


def gaussian_noisy_or(points, centers, inverse, weights):
    """Evaluate [B,T,N,2] points (or one shared [N,2] grid) against [B,T,Q,2] centers."""
    with torch.autocast(device_type=centers.device.type, enabled=False):
        delta = points.float().unsqueeze(-3) - centers.float().unsqueeze(-2)
        dx, dy = delta.unbind(-1)
        xx = inverse[..., 0, 0, None]
        xy = inverse[..., 0, 1, None]
        yy = inverse[..., 1, 1, None]
        mahalanobis = (xx * dx.square() + 2.0 * xy * dx * dy + yy * dy.square()).clamp_min(0)
        mass = weights.float().unsqueeze(-1) * (-0.5 * mahalanobis).exp()
        upper = 1 - torch.finfo(torch.float32).eps
        log_survival = torch.log1p(-mass.clamp(max=upper)).sum(dim=-2)
        return -torch.expm1(log_survival)


def render_gaussians(grid, centers, covariance, weights):
    """Keep dense rendering memory bounded over time during training."""
    inverse = inverse_covariance(covariance)
    points = grid.flatten(0, 1)
    slices = []
    for time in range(centers.shape[1]):
        args = (points, centers[:, time:time + 1], inverse[:, time:time + 1], weights[:, time:time + 1])
        if torch.is_grad_enabled() and any(value.requires_grad for value in args):
            rendered = checkpoint(gaussian_noisy_or, *args, use_reentrant=False)
        else:
            rendered = gaussian_noisy_or(*args)
        slices.append(rendered.reshape(centers.shape[0], 1, *grid.shape[:2]))
    return torch.cat(slices, dim=1)


def _gaussian_kernel(sigma_cells):
    radius = math.ceil(3 * sigma_cells)
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
    weights = (-0.5 * (offsets / sigma_cells).square()).exp()
    return weights / weights.sum()


class SemanticRiskSmoothing(nn.Module):
    """Shared metric-space filters for semantic predictions and GT labels."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        xmin, ymin, xmax, ymax = config.bev_bounds
        hx, wy = config.risk_grid_shape
        for i, sigma in enumerate((*config.static_sigmas_m, config.vru_sigma_m)):
            self.register_buffer(f"x_{i}", _gaussian_kernel(sigma * hx / (xmax - xmin)), persistent=False)
            self.register_buffer(f"y_{i}", _gaussian_kernel(sigma * wy / (ymax - ymin)), persistent=False)

    def _smooth(self, density, index):
        kx, ky = getattr(self, f"x_{index}").float(), getattr(self, f"y_{index}").float()
        rx, ry = kx.numel() // 2, ky.numel() // 2
        density = F.conv2d(F.pad(density, (0, 0, rx, rx), mode="replicate"), kx.view(1, 1, -1, 1))
        return F.conv2d(F.pad(density, (ry, ry, 0, 0), mode="replicate"), ky.view(1, 1, 1, -1))

    def forward(self, static_density, vru_density=None):
        config = self.config
        with torch.autocast(device_type=static_density.device.type, enabled=False):
            density = F.interpolate(static_density.float(), size=config.risk_grid_shape, mode="area")
            static = sum(weight * self._smooth(density, index)
                         for index, weight in enumerate(config.static_sigma_weights))
            static = (static / sum(config.static_sigma_weights)).clamp(0, 1)
            if vru_density is None:
                return static
            vru = F.interpolate(vru_density.float(), size=config.risk_grid_shape, mode="area")
            return static, self._smooth(vru, len(config.static_sigmas_m)).clamp(0, 1)

    def from_labels(self, labels):
        static = (labels == 0) | (labels == 2) | (labels == 4)
        return self(static[:, None])


class ExplicitGaussianRiskField(nn.Module):
    def __init__(self, config: GaussianRiskFieldConfig):
        super().__init__()
        self.config = config
        self.calibration = config.od_calibration()
        self.semantic = SemanticRiskSmoothing(config)
        self.register_buffer("grid_xy", bev_cell_centers(config.risk_grid_shape, config.bev_bounds), persistent=False)

    def forward(self, outputs):
        config = self.config
        postprocess = postprocess_od_predictions or _fallback_postprocess
        od = postprocess(outputs, self.calibration, nms_radius=self.calibration["nms_radius_m"],
                         score_threshold=config.min_od_prob, use_distance_bins=config.use_distance_bin_scale,
                         min_scale=config.min_od_scale, max_scale=config.max_od_scale)
        covariance = box_covariance(od["od_boxes"], od["od_calibrated_scale"], config)
        od["od_covariance"] = covariance
        probability = outputs["bev_semantic_logits"].float().softmax(dim=1)
        density = (probability[:, :1] + probability[:, 2:3]
                   + config.static_barrier_weight * probability[:, 4:5]).clamp(0, 1)
        static, vru = self.semantic(density, probability[:, 6:7])
        dynamic = render_gaussians(self.grid_xy, od["od_boxes"][:, None, :, :2], covariance[:, None],
                                   od["od_effective_probs"][:, None])
        return {"od_post": od, "static_prior": static, "vru_prior": vru, "dynamic_t0": dynamic}


def query_point_risk(risk_field, points, bounds=(-32.0, -32.0, 32.0, 32.0), *, higher_order=False):
    """Bilinearly sample [B,C,H_x,W_y] at [B,...,2] ego coordinates."""
    with torch.autocast(device_type=risk_field.device.type, enabled=False):
        risk_field, points = risk_field.float(), points.float()
        batch, channels, height, width = risk_field.shape
        xmin, ymin, xmax, ymax = bounds
        points_shape = points.shape[1:-1]
        x, y = points.reshape(batch, -1, 2).unbind(-1)
        x, y = (x - xmin) / (xmax - xmin), (y - ymin) / (ymax - ymin)
        if not higher_order:
            # grid_sample coordinates are (column, row), which means (ego y, ego x).
            grid = torch.stack((2 * y - 1, 2 * x - 1), dim=-1).unsqueeze(-2)
            sampled = F.grid_sample(risk_field, grid, align_corners=False, padding_mode="border")
        else:
            # CUDA grid_sample has no double backward. These are the same four bilinear weights.
            row = (x * height - 0.5).clamp(0, height - 1)
            col = (y * width - 0.5).clamp(0, width - 1)
            r0, c0 = row.floor().long(), col.floor().long()
            r1, c1 = (r0 + 1).clamp(max=height - 1), (c0 + 1).clamp(max=width - 1)
            flat = risk_field.flatten(2)
            i00, i01, i10, i11 = (r0 * width + c0, r0 * width + c1, r1 * width + c0, r1 * width + c1)
            v00, v01, v10, v11 = (flat.gather(2, index[:, None].expand(-1, channels, -1))
                                   for index in (i00, i01, i10, i11))
            fr, fc = (row - r0)[:, None], (col - c0)[:, None]
            sampled = torch.lerp(torch.lerp(v00, v01, fc), torch.lerp(v10, v11, fc), fr)
        return sampled.reshape(batch, channels, *points_shape)
