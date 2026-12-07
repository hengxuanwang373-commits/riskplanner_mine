"""Shared imitation, READ field supervision and stop-gradient planning risk."""

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.gaussian_risk_field.explicit_risk_field import box_covariance, render_gaussians
from navsim.agents.gaussian_risk_field.read_risk_head import query_trajectory_risk
from navsim.agents.gaussian_risk_field.risk_losses_and_metrics import (
    GaussianRiskLoss, _path_risks, _velocity_residual, masked_mean,
)
from navsim.agents.meanfuser.utils import diff_traj


class _READFieldLoss(GaussianRiskLoss):
    """READ's explicit constraints with cached semantic and track-linked targets."""

    @torch.no_grad()
    def _dynamic_targets(self, batch):
        present = batch["agent_states"].float()
        present_valid = batch["agent_labels"].bool()
        future = batch["future_agent_boxes"].float()
        future_valid = batch["future_agent_valid"].bool()
        present_slots = present_valid.any(dim=0)
        future_slots = future_valid.any(dim=(0, 1))
        present = present[:, None, present_slots]
        future = future[:, :, future_slots]
        grid = self.grid_xy
        now = render_gaussians(grid, present[..., :2], box_covariance(present, None, self.config),
                               present_valid[:, None, present_slots].float())
        later = render_gaussians(grid, future[..., :2], box_covariance(future, None, self.config),
                                 future_valid[:, :, future_slots].float())
        return torch.cat((now, later), dim=1)

    def forward(self, outputs, batch, truth, mask):
        config = self.config
        static_gt, dynamic_gt = batch["static_gt"].float(), self._dynamic_targets(batch)
        present = batch.get("sample_valid", torch.ones_like(mask[:, 0])).bool()
        time_valid = torch.cat((present[:, None], mask), dim=1)
        safe = (batch["clear_drivable_128"].bool() & (static_gt < config.safe_risk_threshold)
                & (dynamic_gt < config.safe_risk_threshold) & time_valid[..., None, None])

        expert, negative = _path_risks(outputs, truth, config)
        count = mask.sum(dim=-1).clamp_min(1)
        expert_path = torch.where(mask, expert, 0.).sum(dim=-1) / count
        negative_path = torch.where(mask[:, None], negative, 0.).sum(dim=-1) / count[:, None]
        has_future = mask.any(dim=-1)

        residual = outputs["risk_vehicle"] - dynamic_gt
        temporal = torch.diff(residual, n=2, dim=1).abs()
        temporal_valid = time_valid[:, 2:] & time_valid[:, 1:-1] & time_valid[:, :-2]
        losses = {
            "static": masked_mean((outputs["risk_static"] - static_gt).square(), present[:, None, None, None]),
            "dynamic": masked_mean((1 + 8 * dynamic_gt) * residual.square(), time_valid[..., None, None]),
            "motion": self._motion_loss(outputs, batch, mask),
            "sparsity": masked_mean(outputs["risk_total"], safe),
            "demo": masked_mean(expert_path, has_future),
            "ranking": masked_mean((config.ranking_margin + expert_path[:, None] - negative_path).relu(),
                                   has_future[:, None]),
            "smooth_field": masked_mean(temporal, temporal_valid[..., None, None]),
        }
        total = sum(weight * losses[name] for name, weight in (
            ("static", config.static_loss_weight), ("dynamic", config.dynamic_loss_weight),
            ("motion", config.motion_loss_weight), ("sparsity", config.sparsity_loss_weight),
            ("demo", config.demo_loss_weight), ("ranking", config.ranking_loss_weight),
            ("smooth_field", config.smooth_loss_weight),
        ))
        return total, losses


class RiskPlannerLoss(nn.Module):
    """Return scalar losses keyed by name, with the optimization objective in 'loss'."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.use_read_loss:
            self.field_loss = _READFieldLoss(config)

    def risk_loss_scale(self, progress_epochs: Optional[float]) -> float:
        start = self.config.risk_warmup_start_epoch
        end = self.config.risk_warmup_end_epoch
        if progress_epochs is None:
            return 1.0
        if progress_epochs <= start:
            return 0.0
        if progress_epochs >= end or end <= start:
            return 1.0
        return (progress_epochs - start) / (end - start)

    def planning_risk_losses(self, outputs, truth, mask):
        config = self.config
        field = outputs["risk_total"].detach()
        geometry = type(outputs["risk_geometry"])(*(tensor.detach() for tensor in outputs["risk_geometry"]))
        kwargs = dict(bounds=config.bev_bounds, offsets=config.ego_circle_offsets_m, geometry=geometry)
        arm = outputs["trajectory"]
        meanflow = outputs["traj_mf_1step"]
        count = mask.sum(dim=-1).clamp_min(1)
        has_future = mask.any(dim=-1)

        def path_mean(values):
            return torch.where(mask, values, 0.).sum(dim=-1) / count

        def masked_peak(values):
            return torch.where(mask, values, torch.zeros_like(values)).amax(dim=-1)

        expert_step = query_trajectory_risk(field, truth, **kwargs)
        expert = path_mean(expert_step)
        safe_weight = torch.where(expert < config.expert_safe_threshold, 1., config.unsafe_expert_weight)
        threshold = (expert_step + config.expert_risk_margin).clamp_min(config.risk_clearance_threshold)

        def violation_loss(path):
            risk = query_trajectory_risk(field, path, **kwargs)
            excess = (risk - threshold).relu()
            violation = F.smooth_l1_loss(excess, torch.zeros_like(excess),
                                         beta=config.violation_huber_beta, reduction="none")
            return masked_mean(safe_weight * (path_mean(violation) + 0.5 * masked_peak(violation)), has_future)

        arm_loss = violation_loss(arm)
        if config.kinematic_loss_weight > 0:
            arm_loss = arm_loss + config.kinematic_loss_weight * _velocity_residual(arm, truth, mask, config)
        return arm_loss, violation_loss(meanflow)

    def forward(self, outputs, batch, *, progress_epochs: Optional[float] = None):
        config = self.config
        with torch.autocast(device_type=outputs["trajectory"].device.type, enabled=False):
            mask = batch["gt_trajectory_mask"].bool()
            if "sample_valid" in batch:
                mask = mask & batch["sample_valid"][:, None].bool()
            truth = torch.where(mask[..., None], batch["gt_trajectory"].float(), 0.)
            step_mask = mask & F.pad(mask[:, :-1], (1, 0), value=True)
            arm = masked_mean((outputs["diff_trajectory"] - diff_traj(truth)).abs(), step_mask[..., None])
            flow = outputs["meanflow_loss"]
            objective = config.arm_loss_weight * arm + config.meanflow_loss_weight * flow
            losses = {"arm_loss": arm, "meanflow_loss": flow}
            if config.use_read_loss:
                field, field_terms = self.field_loss(outputs, batch, truth, mask)
                arm_risk, mf_risk = self.planning_risk_losses(outputs, truth, mask)
                scale = self.risk_loss_scale(progress_epochs)
                objective = (objective + config.read_field_loss_weight * field
                             + scale * (config.arm_risk_loss_weight * arm_risk + config.mf_risk_loss_weight * mf_risk))
                losses.update({f"read_{name}": value for name, value in field_terms.items()})
                losses.update(read_field_loss=field, arm_risk_loss=arm_risk, mf_risk_loss=mf_risk,
                              risk_warmup_scale=outputs["trajectory"].new_tensor(scale))
            return {**losses, "loss": objective}
