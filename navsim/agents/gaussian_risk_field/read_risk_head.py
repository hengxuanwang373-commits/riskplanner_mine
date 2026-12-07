"""Learned spatiotemporal risk and differentiable trajectory refinement."""

from dataclasses import fields
import hashlib
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .explicit_risk_field import (
    ExplicitGaussianRiskField, gaussian_noisy_or, inverse_covariance, noisy_or,
    query_point_risk, render_gaussians,
)


class TrajectoryRiskGeometry(NamedTuple):
    static_vru: torch.Tensor
    centers: torch.Tensor
    inverse: torch.Tensor
    weights: torch.Tensor


def ego_circle_centers(trajectories, offsets):
    heading = trajectories[..., 2]
    direction = torch.stack((heading.cos(), heading.sin()), dim=-1)
    return trajectories[..., None, :2] + direction[..., None, :] * trajectories.new_tensor(offsets)[:, None]


def query_trajectory_risk(risk_field, trajectories, bounds=(-32.0, -32.0, 32.0, 32.0),
                          offsets=(-1.1, 0.0, 1.1), *, geometry=None, higher_order=False):
    """Return one footprint risk per horizon step for [B,H,3] or [B,M,H,3] trajectories."""
    with torch.autocast(device_type=trajectories.device.type, enabled=False):
        squeeze = trajectories.ndim == 3
        trajectories = trajectories.float()
        if squeeze:
            trajectories = trajectories.unsqueeze(1)
        batch, modes, horizon, states = trajectories.shape
        if states != 3 or risk_field.shape[:2] != (batch, horizon + 1):
            raise ValueError("Trajectories need (x, y, heading) and a field with matching t0 plus future slices")
        points = ego_circle_centers(trajectories, offsets).transpose(1, 2)
        circles = len(offsets)
        points = points.reshape(batch, horizon, modes * circles, 2)
        if geometry is None:
            future_field = risk_field[:, 1:].flatten(0, 1).unsqueeze(1)
            sampled = query_point_risk(future_field, points.flatten(0, 1), bounds, higher_order=higher_order)
            sampled = sampled.reshape(batch, horizon, -1)
        else:
            static_vru = query_point_risk(geometry.static_vru, points, bounds, higher_order=higher_order)[:, 0]
            moving = gaussian_noisy_or(points, geometry.centers[:, 1:], geometry.inverse[:, 1:],
                                       geometry.weights[:, 1:])
            sampled = noisy_or(static_vru, moving)

        xmin, ymin, xmax, ymax = bounds
        # A differentiable rise in risk outside the known map prevents an off-grid shortcut.
        outside = (points.new_tensor((xmin, ymin)) - points).relu() + (
            points - points.new_tensor((xmax, ymax))).relu()
        sampled = noisy_or(sampled, -torch.expm1(-outside.sum(dim=-1)))
        per_circle = sampled.reshape(batch, horizon, modes, circles)
        # Smooth footprint union, with each circle's center evaluated at the matching time.
        per_step = 1 - (1 - per_circle).prod(dim=-1).transpose(1, 2)
        return per_step[:, 0] if squeeze else per_step


def _zero_last(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class READSpatiotemporalRiskHead(nn.Module):
    def __init__(self, config, bev_channels=64):
        super().__init__()
        self.config = config
        model_dim = config.d_model
        self.agent_encoder = nn.Sequential(nn.Linear(2 * bev_channels + 9, model_dim), nn.LayerNorm(model_dim),
                                           nn.GELU(), nn.Linear(model_dim, model_dim), nn.GELU())
        self.velocity = nn.Linear(model_dim, 2)
        self.motion_residual = _zero_last(nn.Linear(model_dim, config.horizon_steps * 2))
        self.growth = _zero_last(nn.Linear(model_dim, config.horizon_steps * 2))
        nn.init.constant_(self.growth.bias, -4.0)
        self.intensity = _zero_last(nn.Linear(model_dim, config.horizon_steps))
        self.static_residual = nn.Sequential(nn.Conv2d(bev_channels, model_dim // 2 or 1, 3, padding=1),
                                             nn.GELU(), _zero_last(nn.Conv2d(model_dim // 2 or 1, 1, 1)))
        self.register_buffer("times", config.dt * torch.arange(1, config.horizon_steps + 1, dtype=torch.float32),
                             persistent=False)

    def forward(self, bev_feature, explicit, grid_xy):
        config = self.config
        od = explicit["od_post"]
        boxes, scale = od["od_boxes"].float(), od["od_calibrated_scale"]
        centers_t0, heading = boxes[..., :2], boxes[..., 2]
        probability = od["od_effective_probs"]
        local = query_point_risk(bev_feature, centers_t0, config.bev_bounds).transpose(1, 2)
        context = bev_feature.mean(dim=(-2, -1))[:, None].expand_as(local)
        direction = torch.stack((heading.cos(), heading.sin()), dim=-1)
        features = torch.cat((local, context, centers_t0 / 32, direction, boxes[..., 3:] / 5,
                              torch.log1p(scale), probability[..., None]), dim=-1)
        hidden = self.agent_encoder(features)
        speed, sideways = self.velocity(hidden).float().tanh().unbind(-1)
        lateral = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        velocity = 12 * speed[..., None] * direction + 4 * sideways[..., None] * lateral
        times = self.times.float()[None, None, :, None]
        residual = self.motion_residual(hidden).float().unflatten(-1, (config.horizon_steps, 2))
        offsets = velocity[..., None, :] * times + 2 * times * residual.tanh()
        centers = torch.cat((centers_t0[:, None], centers_t0[:, None] + offsets.transpose(1, 2)), dim=1)

        # Add ego-axis variance to the t0 covariance using a cumulative nonnegative log growth.
        increments = F.softplus(self.growth(hidden).float().unflatten(-1, (config.horizon_steps, 2)))
        log_growth = (increments * config.dt).cumsum(dim=2).clamp(max=3.0)
        covariance_t0 = od["od_covariance"]
        base_variance = covariance_t0.diagonal(dim1=-2, dim2=-1)
        growth = base_variance[:, :, None] * log_growth.expm1()
        future_covariance = covariance_t0[:, None] + torch.diag_embed(growth.transpose(1, 2))
        covariance = torch.cat((covariance_t0[:, None], future_covariance), dim=1)

        logit = torch.logit(od["od_probs"].clamp(1e-5, 1 - 1e-5))
        future_weight = (logit[..., None] + self.intensity(hidden).float()).sigmoid()
        weight = torch.cat((probability[:, None], future_weight.transpose(1, 2) * od["od_nms_keep_mask"][:, None]),
                           dim=1)
        vehicle_future = render_gaussians(grid_xy, centers[:, 1:], covariance[:, 1:], weight[:, 1:])
        vehicle = torch.cat((explicit["dynamic_t0"], vehicle_future), dim=1)
        prior = explicit["static_prior"]
        residual = F.interpolate(self.static_residual(bev_feature).float(), size=prior.shape[-2:],
                                 mode="bilinear", align_corners=False)
        risk_static = (torch.logit(prior.clamp(1e-4, 1 - 1e-4)) + 4 * residual.tanh()).sigmoid()
        risk_dynamic = noisy_or(vehicle, explicit["vru_prior"])
        risk_total = noisy_or(risk_static, risk_dynamic)
        geometry = TrajectoryRiskGeometry(noisy_or(risk_static, explicit["vru_prior"]), centers,
                                          inverse_covariance(covariance), weight)
        return {"risk_static": risk_static, "risk_dynamic": risk_dynamic, "risk_vehicle": vehicle,
                "risk_total": risk_total, "motion_offsets": offsets, "motion_centers": centers,
                "motion_log_variance_growth": log_growth, "risk_geometry": geometry}


class RiskInformedTrajectoryHead(nn.Module):
    def __init__(self, config, bev_channels=64):
        super().__init__()
        self.config = config
        dim = config.d_model
        self.fusion = nn.Conv2d(bev_channels + config.horizon_steps + 1, dim, kernel_size=1)
        self.spatial_encoding = nn.Parameter(torch.zeros(1, 64, dim))
        self.ego_encoding = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mode_embedding = nn.Embedding(config.num_proposals, dim)
        self.attention = nn.MultiheadAttention(dim, config.num_heads, batch_first=True)
        self.decoder = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
        self.waypoints = nn.Linear(dim, config.horizon_steps * 3)
        self.mode_score = nn.Linear(dim, 1)

    def query_trajectory_risk(self, risk_field, trajectories, geometry=None, *, higher_order=False):
        return query_trajectory_risk(risk_field, trajectories, self.config.bev_bounds,
                                     self.config.ego_circle_offsets_m, geometry=geometry, higher_order=higher_order)

    def _cost(self, xy, heading, initial, risk_field, geometry):
        config = self.config
        risk = self.query_trajectory_risk(risk_field, torch.cat((xy, heading), dim=-1), geometry, higher_order=True)
        with_origin = F.pad(xy, (0, 0, 1, 0))
        acceleration = torch.diff(with_origin, n=2, dim=-2)
        smooth = acceleration.square().sum(dim=(-1, -2)) / max(1, acceleration.shape[-2])
        trust = (xy - initial).square().sum(dim=-1).mean(dim=-1)
        return config.refine_risk_weight * risk.mean(dim=-1) + config.refine_smooth_weight * smooth + (
            config.refine_trust_weight * trust)

    def refine_trajectories(self, risk_field, trajectories, geometry=None):
        config = self.config
        if not config.refine_steps or not config.refine_step_size or not config.max_refine_shift_m:
            return trajectories.float()
        create_graph = self.training and torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast(
            device_type=trajectories.device.type, enabled=False
        ):
            # Inference tensors cannot be saved by the local autograd graph.
            trajectories = trajectories.clone() if torch.is_inference(trajectories) else trajectories
            risk_field = risk_field.clone() if torch.is_inference(risk_field) else risk_field
            if geometry is not None:
                geometry = TrajectoryRiskGeometry(*(value.clone() if torch.is_inference(value) else value
                                                    for value in geometry))
            initial = trajectories[..., :2].float()
            heading = trajectories[..., 2:3].float()
            xy = initial if initial.requires_grad else initial.detach().requires_grad_(True)
            step_limit = config.max_refine_shift_m / config.refine_steps
            for _ in range(config.refine_steps):
                cost = self._cost(xy, heading, initial, risk_field, geometry)
                gradient, = torch.autograd.grad(cost.sum(), xy, create_graph=create_graph)
                shift = -config.refine_step_size * trajectories.shape[-2] * gradient
                scale = step_limit / shift.norm(dim=-1, keepdim=True).clamp_min(step_limit)
                shift = shift * scale
                candidate = xy + shift
                halfway = xy + 0.5 * shift
                with torch.no_grad():
                    accept = self._cost(candidate, heading, initial, risk_field, geometry) <= cost
                    accept_half = self._cost(halfway, heading, initial, risk_field, geometry) <= cost
                xy = torch.where(accept[..., None, None], candidate,
                                 torch.where(accept_half[..., None, None], halfway, xy))
                if not create_graph:
                    xy = xy.detach().requires_grad_(True)
            refined = torch.cat((xy, heading), dim=-1)
        return refined if create_graph else refined.detach()

    def forward(self, bev_feature, risk_field, ego_status, geometry=None):
        risk_tokens = F.adaptive_avg_pool2d(risk_field, bev_feature.shape[-2:])
        fused = self.fusion(torch.cat((bev_feature, risk_tokens), dim=1))
        tokens = F.adaptive_avg_pool2d(fused, (8, 8)).flatten(2).transpose(1, 2) + self.spatial_encoding
        ego_token = self.ego_encoding(ego_status)[:, None]
        query = self.mode_embedding.weight[None] + ego_token
        attended, _ = self.attention(query, tokens, tokens, need_weights=False)
        modes = self.decoder(query + attended)
        state = self.waypoints(modes).float().unflatten(-1, (self.config.horizon_steps, 3))
        ego_velocity = ego_status[:, None, None, 4:6].float()
        xy = (ego_velocity * self.config.dt + state[..., :2]).cumsum(dim=-2)
        proposals = torch.cat((xy, torch.pi * state[..., 2:3].tanh()), dim=-1)
        scores = self.mode_score(modes).squeeze(-1).float()
        batch_index = torch.arange(proposals.shape[0], device=proposals.device)
        initial = proposals[batch_index, scores.argmax(dim=1)]
        refined = self.refine_trajectories(risk_field, initial, geometry)
        return {"risk_tokens": risk_tokens, "traj_proposals": proposals, "mode_logits": scores,
                "traj_init": initial, "traj_refined": refined}


class FrozenPerceptionGaussianRiskModel(nn.Module):
    def __init__(self, config, perception=None, bev_channels=None):
        super().__init__()
        self.config = config
        if perception is None:
            from navsim.agents.surround_perception.surround_perception_agent import (
                SurroundPerceptionAgent, read_perception_checkpoint,
            )
            from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig

            _, saved = read_perception_checkpoint(config.perception_checkpoint, mmap=True)
            if saved is None:
                raise ValueError("The frozen perception checkpoint must include its model configuration")
            field_names = {field.name for field in fields(SurroundPerceptionConfig)}
            perception_config = SurroundPerceptionConfig(**{k: v for k, v in saved.items() if k in field_names})
            if tuple(perception_config.bev_bounds) != tuple(config.bev_bounds):
                raise ValueError("Risk and frozen perception must share BEV bounds")
            if not perception_config.use_bev_semantic or perception_config.task == "map":
                raise ValueError("Risk requires frozen semantic and OD outputs")
            perception = SurroundPerceptionAgent(perception_config, config.perception_checkpoint,
                                                  initialize_image=False)
            perception.initialize()
        self.perception = perception.requires_grad_(False).eval()
        if bev_channels is None:
            bev_channels = getattr(getattr(perception, "config", None), "bev_features_channels", 64)
        self.explicit_risk_field = ExplicitGaussianRiskField(config)
        self.read_risk_head = READSpatiotemporalRiskHead(config, bev_channels)
        self.traj_head = RiskInformedTrajectoryHead(config, bev_channels)

    def train(self, mode=True):
        super().train(mode)
        self.perception.eval()
        return self

    def perception_checksum(self):
        sha = hashlib.sha256()
        for name, tensor in sorted(self.perception.state_dict().items()):
            sha.update(repr((name, tuple(tensor.shape), str(tensor.dtype))).encode("utf-8"))
            data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            sha.update(memoryview(data))
        return sha.hexdigest()

    def forward(self, features, ego_status=None):
        if ego_status is None:
            ego_status = features["ego_status"]
        with torch.no_grad():
            perception = self.perception(features, calibrate_od=False, predict_bev_semantic=True)
            explicit = self.explicit_risk_field(perception)
        bev_feature = perception["bev_feature"]
        read = self.read_risk_head(bev_feature, explicit, self.explicit_risk_field.grid_xy)
        planned = self.traj_head(bev_feature, read["risk_total"], ego_status, read["risk_geometry"])
        return {**explicit, **read, **planned}
