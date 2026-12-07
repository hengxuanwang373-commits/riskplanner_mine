"""Gate frozen MeanFuser proposals and ARM trajectories with the learned Gaussian field."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn import functional as F

from navsim.agents.meanfuser.utils import diff_traj

from .explicit_risk_field import gaussian_noisy_or, noisy_or, query_point_risk
from .read_risk_head import TrajectoryRiskGeometry, ego_circle_centers


MODES = ("baseline", "pre_arm", "post_arm", "hybrid")


@dataclass(frozen=True)
class InjectionConfig:
    dynamic_gate: float = 0.75
    static_gate: float = 0.80
    total_gate: float = 0.86
    proposal_gate: float = 0.72
    switch_margin: float = 0.015
    refine_steps: int = 4
    refine_step_size: float = 0.65
    smooth_weight: float = 0.045
    jerk_weight: float = 0.09
    trust_weight: float = 0.035
    progress_weight: float = 0.08
    max_shift_m: float = 1.6
    min_progress_ratio: float = 0.78
    max_initial_velocity_change: float = 1.25
    max_jerk_increase: float = 2.5
    max_acceleration_increase: float = 1.4
    max_heading_change: float = 0.35
    tangent_min_length_m: float = 0.35


class FootprintRisk(NamedTuple):
    dynamic: torch.Tensor
    static: torch.Tensor
    total: torch.Tensor
    outside: torch.Tensor

    def peak(self):
        return torch.stack([value.amax(dim=-1) for value in self[:3]], dim=-1)


def _segments(xy):
    return torch.diff(F.pad(xy, (0, 0, 1, 0)), dim=-2)


def _wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def tangent_heading(reference, xy, config):
    """Carry the reference heading forward by the signed bend of each segment."""
    before, after = _segments(reference[..., :2]), _segments(xy)
    valid = (before.norm(dim=-1) > config.tangent_min_length_m) & (
        after.norm(dim=-1) > config.tangent_min_length_m
    )
    # Keep atan2 derivatives defined even for a stopped vehicle.
    straight = xy.new_tensor((1.0, 0.0))
    before = torch.where(valid[..., None], before, straight)
    after = torch.where(valid[..., None], after, straight)
    cross = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    angle = torch.atan2(cross, (before * after).sum(dim=-1))
    angle = angle.clamp(-config.max_heading_change, config.max_heading_change)
    heading = _wrap(reference[..., 2] + angle)
    heading = torch.where(valid, heading, reference[..., 2])
    return torch.cat((xy, heading.unsqueeze(-1)), dim=-1)


class MeanFuserRiskInjection:
    """Use one shared encoder and GMN/MeanFlow draw for all four paired modes."""

    def __init__(self, config, risk_config):
        self.config = config
        self.bounds = risk_config.bev_bounds
        self.offsets = risk_config.ego_circle_offsets_m
        self.dt = risk_config.dt

    def footprint_risk(self, fields, trajectories):
        """Query the calibrated three-circle footprint at each future time."""
        if trajectories.ndim == 3:
            return FootprintRisk(*(value[:, 0] for value in self.footprint_risk(fields, trajectories[:, None])))
        batch, modes, horizon, _ = trajectories.shape
        points = ego_circle_centers(trajectories, self.offsets).transpose(1, 2)
        points = points.reshape(batch, horizon, -1, 2)
        static = query_point_risk(fields["risk_static"], points, self.bounds)[:, 0]
        geometry = fields.get("risk_geometry")
        if geometry is not None and "vru_prior" in fields:
            vru = query_point_risk(fields["vru_prior"], points, self.bounds)[:, 0]
            moving = gaussian_noisy_or(points, geometry.centers[:, 1:], geometry.inverse[:, 1:],
                                       geometry.weights[:, 1:])
            dynamic = noisy_or(vru, moving)
        else:
            dynamic = self._sample_future(fields["risk_dynamic"], points)
        xmin, ymin, xmax, ymax = self.bounds
        outside = (points.new_tensor((xmin, ymin)) - points).relu() + (
            points - points.new_tensor((xmax, ymax))).relu()
        outside = outside.sum(dim=-1)
        # Beyond the observed grid, there is no evidence from its border cells.
        inside = outside == 0
        static = torch.where(inside, static, 0.0)
        dynamic = torch.where(inside, dynamic, 0.0)

        def union(values):
            per_circle = values.reshape(batch, horizon, modes, len(self.offsets))
            return (1 - (1 - per_circle).prod(dim=-1)).transpose(1, 2)

        return FootprintRisk(union(dynamic), union(static), union(noisy_or(static, dynamic)),
                             outside.reshape(batch, horizon, modes, -1).amax(dim=-1).transpose(1, 2))

    def _sample_future(self, field, points):
        future = field[:, 1:].flatten(0, 1).unsqueeze(1)
        sampled = query_point_risk(future, points.flatten(0, 1), self.bounds)
        return sampled.reshape(points.shape[:-1])

    def gate(self, risk):
        config = self.config
        return (risk.peak() > risk.dynamic.new_tensor((config.dynamic_gate, config.static_gate,
                                                      config.total_gate))).any(dim=-1)

    @staticmethod
    def _safety_cost(risk):
        return 0.55 * risk.total.amax(dim=-1) + 0.25 * risk.total.mean(dim=-1) + (
            0.10 * risk.dynamic.amax(dim=-1) + 0.10 * risk.static.amax(dim=-1)
        )

    def _motion(self, xy):
        velocity = _segments(xy) / self.dt
        acceleration = velocity.diff(dim=-2) / self.dt
        jerk = acceleration.diff(dim=-2) / self.dt
        return velocity, acceleration, jerk

    def _cost(self, risk, trajectory, reference):
        config = self.config
        xy, initial = trajectory[..., :2], reference[..., :2]
        delta = xy - initial
        _, acceleration, jerk = self._motion(xy)
        scale_smooth = self.dt ** 4
        scale_jerk = self.dt ** 6
        progress_axis = F.normalize(initial[..., -1, :], dim=-1, eps=0.35)
        progress_loss = (-(delta[..., -1, :] * progress_axis).sum(dim=-1)).relu()
        return (self._safety_cost(risk) + config.smooth_weight * scale_smooth *
                acceleration.square().sum(dim=-1).mean(dim=-1) + config.jerk_weight * scale_jerk *
                jerk.square().sum(dim=-1).mean(dim=-1) + config.trust_weight *
                delta.square().sum(dim=-1).mean(dim=-1) + config.progress_weight * progress_loss /
                initial[..., -1, :].norm(dim=-1).clamp_min(3.0))

    def _admissible(self, risk, reference_risk, trajectory, reference, ego_velocity, margin):
        config = self.config
        xy, initial = trajectory[..., :2], reference[..., :2]
        displacement = xy - initial
        velocity, acceleration, jerk = self._motion(xy)
        ref_velocity, ref_acceleration, ref_jerk = self._motion(initial)
        ref_endpoint = initial[..., -1, :]
        direction = F.normalize(ref_endpoint, dim=-1, eps=0.35)
        progress = (xy[..., -1, :] * direction).sum(dim=-1)
        reference_progress = (ref_endpoint * direction).sum(dim=-1)
        initial_error = (velocity[..., 0, :] - ego_velocity).norm(dim=-1)
        ref_initial_error = (ref_velocity[..., 0, :] - ego_velocity).norm(dim=-1)
        acceleration_limit = ref_acceleration.norm(dim=-1).amax(dim=-1) + config.max_acceleration_increase
        jerk_limit = ref_jerk.norm(dim=-1).amax(dim=-1) + config.max_jerk_increase
        return (
            torch.isfinite(trajectory).all(dim=(-1, -2))
            & (displacement.norm(dim=-1).amax(dim=-1) <= config.max_shift_m + 1e-5)
            & (_wrap(trajectory[..., 2] - reference[..., 2]).abs().amax(dim=-1) <= config.max_heading_change + 1e-5)
            & (progress >= config.min_progress_ratio * reference_progress - 0.15)
            & (initial_error <= ref_initial_error + config.max_initial_velocity_change)
            & (acceleration.norm(dim=-1).amax(dim=-1) <= acceleration_limit)
            & (jerk.norm(dim=-1).amax(dim=-1) <= jerk_limit)
            & (risk.outside <= reference_risk.outside + 1e-5).all(dim=-1)
            & (risk.dynamic.amax(dim=-1) <= reference_risk.dynamic.amax(dim=-1) + 1e-5)
            & (risk.static.amax(dim=-1) <= reference_risk.static.amax(dim=-1) + 1e-5)
            & (risk.total.amax(dim=-1) < reference_risk.total.amax(dim=-1))
            & (risk.total.mean(dim=-1) <= reference_risk.total.mean(dim=-1) + 1e-5)
            & (self._safety_cost(risk) < self._safety_cost(reference_risk) - margin)
        )

    def _refine(self, fields, trajectories, active):
        """READ descent with a temporally smoothed, origin-anchored displacement."""
        config = self.config
        if not config.refine_steps or not config.refine_step_size:
            return trajectories
        initial = trajectories.detach()
        original_xy = initial[..., :2]
        xy = original_xy
        times = torch.arange(1, xy.shape[-2] + 1, device=xy.device, dtype=xy.dtype)
        smoothing = torch.exp(-0.5 * ((times[:, None] - times) / 1.35).square())
        smoothing = smoothing / smoothing.sum(dim=-1, keepdim=True)
        ramp = (times / 3).clamp(max=1).square()
        # Optimization assembles a local autograd graph only for trajectory coordinates.
        for _ in range(config.refine_steps):
            with torch.enable_grad():
                xy = xy.detach().requires_grad_(True)
                path = tangent_heading(initial, xy, config)
                current_cost = self._cost(self.footprint_risk(fields, path), path, initial)
                gradient, = torch.autograd.grad((current_cost * active).sum(), xy)
            step = -config.refine_step_size * (smoothing @ gradient.nan_to_num()) * ramp[:, None]
            current_xy = xy.detach()
            for scale in (1.0, 0.5):
                delta = current_xy + scale * step - original_xy
                limit = config.max_shift_m
                candidate_xy = original_xy + delta * (limit / delta.norm(dim=-1, keepdim=True).clamp_min(limit))
                candidate = tangent_heading(initial, candidate_xy, config)
                risk = self.footprint_risk(fields, candidate)
                cost = self._cost(risk, candidate, initial)
                improve = (cost < current_cost.detach()) & active
                xy = torch.where(improve[..., None, None], candidate_xy, xy.detach())
                current_cost = torch.where(improve, cost, current_cost.detach())
        return tangent_heading(initial, xy, config)

    def _pre_arm(self, arm, encoder, proposals, base, base_risk, proposal_risk, fields, velocity):
        active = proposal_risk.total.amax(dim=-1) > self.config.proposal_gate
        refined = self._refine(fields, proposals["pred_trajectorys"], active)
        new_risk = self.footprint_risk(fields, refined)
        use = active & self._admissible(new_risk, proposal_risk, refined, proposals["pred_trajectorys"],
                                        velocity[:, None], 0.0)
        conditioned = torch.where(use[..., None, None], refined, proposals["pred_trajectorys"])
        conditioned_diff = diff_traj(conditioned.flatten(0, 1)).reshape_as(proposals["pred_diff_traj"])
        conditioned_diff = torch.where(use[..., None, None], conditioned_diff, proposals["pred_diff_traj"])
        result = arm({**proposals, "pred_trajectorys": conditioned,
                      "pred_diff_traj": conditioned_diff}, encoder)["trajectory"]
        result_risk = self.footprint_risk(fields, result)
        accept = use.any(dim=1) & self._admissible(result_risk, base_risk, result, base, velocity, 0.0)
        accept &= self._cost(result_risk, result, base) < self._cost(base_risk, base, base)
        return torch.where(accept[:, None, None], result, base), use.sum(dim=1)

    def _post_arm(self, start, base, proposals, fields, velocity):
        start_risk = self.footprint_risk(fields, start)
        gated = self.gate(start_risk)
        base_risk = self.footprint_risk(fields, base[:, None])
        candidates = torch.cat((start[:, None], proposals), dim=1)
        risk = self.footprint_risk(fields, candidates)
        start_risk = self.footprint_risk(fields, start[:, None])
        valid = self._admissible(risk, start_risk, candidates, start[:, None], velocity[:, None],
                                 self.config.switch_margin)
        valid &= self._admissible(risk, base_risk, candidates, base[:, None], velocity[:, None], 0.0)
        valid[:, 0] = True
        costs = self._cost(risk, candidates, base[:, None]).masked_fill(~valid, torch.inf)
        row = torch.arange(len(base), device=base.device)
        best = candidates[row, costs.argmin(dim=1)]
        refined = self._refine(fields, torch.stack((start, best), dim=1), gated[:, None])
        refined_risk = self.footprint_risk(fields, refined)
        valid = self._admissible(refined_risk, start_risk, refined, start[:, None], velocity[:, None], 0.0)
        valid &= self._admissible(refined_risk, base_risk, refined, base[:, None], velocity[:, None], 0.0)
        refined_costs = self._cost(refined_risk, refined, base[:, None]).masked_fill(~valid, torch.inf)
        best_refined = refined_costs.argmin(dim=1)
        best = torch.where((refined_costs[row, best_refined] < costs.amin(dim=1))[:, None, None],
                           refined[row, best_refined], best)
        return torch.where(gated[:, None, None], best, start), gated

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, arm, encoder, proposals, baseline, fields, ego_velocity):
        """Return each trajectory, its risks, and diagnostics without changing shared inputs."""
        # Cloning inference tensors permits gradients through risk sampling in READ.
        fields = {key: (TrajectoryRiskGeometry(*(part.clone() for part in value))
                        if isinstance(value, TrajectoryRiskGeometry) else value.clone()
                        if torch.is_inference(value) else value)
                  for key, value in fields.items() if key in ("risk_static", "risk_dynamic", "risk_geometry",
                                                               "vru_prior")}
        baseline = baseline.clone()
        base_risk = self.footprint_risk(fields, baseline)
        gated = self.gate(base_risk)
        index = gated.nonzero(as_tuple=True)[0]
        trajectories = {mode: baseline for mode in MODES}
        conditioned = torch.zeros_like(gated, dtype=torch.long)
        hybrid_post_gate = torch.zeros_like(gated)
        if index.numel():
            active_fields = {key: (TrajectoryRiskGeometry(*(part[index] for part in value))
                                   if isinstance(value, TrajectoryRiskGeometry) else value[index])
                             for key, value in fields.items()}
            active_proposals = {key: value[index] for key, value in proposals.items()}
            active_encoder = {key: value[index] if value is not None else None for key, value in encoder.items()}
            base, velocity = baseline[index], ego_velocity[index]
            active_base_risk = FootprintRisk(*(value[index] for value in base_risk))
            paths = active_proposals["pred_trajectorys"]
            pre, changed = self._pre_arm(arm, active_encoder, active_proposals, base, active_base_risk,
                                         self.footprint_risk(active_fields, paths), active_fields, velocity)
            post, _ = self._post_arm(base, base, paths, active_fields, velocity)
            hybrid = post.clone()
            changed_arm = (pre != base).any(dim=(-1, -2)).nonzero(as_tuple=True)[0]
            hybrid_gate = torch.ones_like(changed, dtype=torch.bool)
            if changed_arm.numel():
                local_fields = {key: (TrajectoryRiskGeometry(*(part[changed_arm] for part in value))
                                      if isinstance(value, TrajectoryRiskGeometry) else value[changed_arm])
                                for key, value in active_fields.items()}
                hybrid[changed_arm], hybrid_gate[changed_arm] = self._post_arm(
                    pre[changed_arm], base[changed_arm], paths[changed_arm], local_fields, velocity[changed_arm]
                )
            for mode, result in zip(MODES[1:], (pre, post, hybrid)):
                trajectories[mode] = baseline.index_copy(0, index, result)
            conditioned[index] = changed
            hybrid_post_gate[index] = hybrid_gate
        return {"trajectories": trajectories, "gated": gated, "conditioned_proposals": conditioned,
                "hybrid_post_gate": hybrid_post_gate,
                "risk_peaks": {mode: self.footprint_risk(fields, path).peak()
                               for mode, path in trajectories.items()}}
