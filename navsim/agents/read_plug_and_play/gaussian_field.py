"""Grid-anchored, additive Gaussian field on ego-frame [x, y] axes."""

from math import log
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .config import DT, GRID, STEPS, VELOCITY


class Primitives(NamedTuple):
    weight: torch.Tensor  # [B, T, 64, 64]
    sigma_x: torch.Tensor
    sigma_y: torch.Tensor


def centers(device=None):
    axis = torch.arange(GRID, dtype=torch.float32, device=device) - 31.5
    return torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)


def _point_query(field, points, analytical_gradient):
    if points.ndim != 4 or points.shape[:2] != field.weight.shape[:2] or points.shape[-1] != 2:
        raise ValueError("Expected [batch, time, points, 2] aligned with the field")
    with torch.autocast(points.device.type, enabled=False):
        grid = centers(points.device).flatten(0, 1)
        weight, sigma_x, sigma_y = (value.float().flatten(-2).unsqueeze(-2) for value in field)
        inv_x, inv_y = sigma_x.square().reciprocal(), sigma_y.square().reciprocal()
        values, gradients = [], []
        # Bound the temporary workspace when callers query many continuous points.
        for chunk in points.float().split(128, dim=2):
            dx = chunk[..., :1] - grid[:, 0]
            dy = chunk[..., 1:] - grid[:, 1]
            kernel = weight * torch.exp(-0.5 * (dx.square() * inv_x + dy.square() * inv_y))
            values.append(kernel.sum(dim=-1))
            if analytical_gradient:
                gradients.append(torch.stack(((-dx * inv_x * kernel).sum(dim=-1),
                                              (-dy * inv_y * kernel).sum(dim=-1)), dim=-1))
        risk = torch.cat(values, dim=2)
        return (risk, torch.cat(gradients, dim=2)) if analytical_gradient else risk


def query_points(field, points):
    """Autograd-compatible, exact FP32 sum over all 4096 primitives."""
    return _point_query(field, points, False)


def query_points_with_gradient(field, points):
    """Return risk and its analytical gradient with respect to each point's x/y."""
    return _point_query(field, points, True)


def dense_risk(field):
    """Sum all sources in FP32 using separable factors and chunked batched GEMM."""
    with torch.autocast(field.weight.device.type, enabled=False):
        weight, sigma_x, sigma_y = (value.float().reshape(-1, GRID * GRID, 1) for value in field)
        axis = torch.arange(GRID, dtype=torch.float32, device=weight.device)
        squared_delta = (axis[:, None] - axis).square()
        dx2 = squared_delta.repeat_interleave(GRID, dim=0)
        dy2 = squared_delta.repeat((GRID, 1))
        x_factor = torch.exp(-0.5 * dx2 / sigma_x.square())
        y_factor = torch.exp(-0.5 * dy2 / sigma_y.square())
        # Each matrix product sums one source chunk. The second reduction
        # combines every chunk without forming a [query, primitive] tensor.
        chunk_size = 512
        chunks = GRID * GRID // chunk_size
        x_scaled = (x_factor * weight).reshape(-1, chunk_size, GRID)
        y_factor = y_factor.reshape_as(x_scaled)
        partial = torch.bmm(x_scaled.transpose(1, 2), y_factor)
        result = partial.reshape(-1, chunks, GRID, GRID).sum(dim=1)
        return result.reshape(field.weight.shape)


def ego_disc_centers(poses):
    heading = poses[..., 2]
    direction = torch.stack((heading.cos(), heading.sin()), dim=-1)
    return poses[..., None, :2] + direction[..., None, :] * poses.new_tensor((-1.1, 0.0, 1.1))[:, None]


def ego_risk(field, poses):
    """Query the three equally weighted disc centers for poses [B,T,3] or [B,T,M,3]."""
    with torch.autocast(poses.device.type, enabled=False):
        discs = ego_disc_centers(poses.float())
        risk = query_points(field, discs.reshape(*discs.shape[:2], -1, 2))
        return risk.reshape(discs.shape[:-1]).mean(dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


def _projection(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(8, out_channels), nn.SiLU(), ResidualBlock(out_channels))


class GaussianRiskField(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("coordinates", centers(), persistent=False)
        self.stem = _projection(74 + 4, 64)
        self.down1 = _projection(64, 128, stride=2)
        self.down2 = _projection(128, 256, stride=2)
        self.film = nn.Sequential(nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 512))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.up1 = _projection(256 + 128, 128)
        self.up2 = _projection(128 + 64, 96)
        self.head = nn.Conv2d(96, STEPS * 3, 1)
        nn.init.normal_(self.head.weight, std=0.001)
        with torch.no_grad():
            bias = self.head.bias.view(3, STEPS)
            bias[0].fill_(-4.0)
            bias[1:].fill_(log(0.7 / 6.8))

    def forward(self, bev_and_priors, ego_status):
        xy = self.coordinates.movedim(-1, 0)[None].expand(len(ego_status), -1, -1, -1)
        velocity = ego_status[:, VELOCITY, None, None]
        # The second pair locates a cell relative to the ego CV endpoint at 4 s.
        spatial = torch.cat((xy / 32.0, (xy - (STEPS * DT) * velocity) / 32.0), dim=1)
        x = torch.cat((bev_and_priors, spatial.to(bev_and_priors.dtype)), dim=1)
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        fine = self.stem(x)
        middle = self.down1(fine)
        coarse = self.down2(middle)
        gain, bias = self.film(ego_status).chunk(2, dim=1)
        coarse = coarse * (1.0 + gain[..., None, None]) + bias[..., None, None]
        x = self.up1(torch.cat((F.interpolate(coarse, scale_factor=2, mode="nearest"), middle), dim=1))
        x = self.up2(torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), fine), dim=1))
        weight, x_scale, y_scale = self.head(x).float().unflatten(1, (3, STEPS)).unbind(dim=1)
        return Primitives(weight.sigmoid(), 0.5 + 7.5 * x_scale.sigmoid(), 0.5 + 7.5 * y_scale.sigmoid())
