"""FOV-masked trajectory optimization for frozen MeanFuser outputs."""

import torch

from .config import DT, FOV, STEPS, RefinerConfig
from .gaussian_field import Primitives, ego_disc_centers, ego_risk, query_points
from .losses import in_fov


def waypoint_risk(field, poses, footprint_half_width_m=0.0):
    """Average the footprint samples, with risk and derivatives masked at the waypoint center."""
    visible = in_fov(poses[..., :2])
    safe = torch.where(visible[..., None], poses, 0.0)
    if not footprint_half_width_m:
        return torch.where(visible, ego_risk(field, safe), 0.0)

    with torch.autocast(poses.device.type, enabled=False):
        safe = safe.float()
        heading = safe[..., 2]
        c, s = heading.cos(), heading.sin()
        forward = torch.stack((c, s), dim=-1)[..., None, :]
        left = torch.stack((-s, c), dim=-1)[..., None, :]
        longitudinal = safe.new_tensor((-1.3, 0.0, 1.3))[:, None]
        middle = safe[..., None, :2] + longitudinal * forward
        lateral = footprint_half_width_m * left
        points = torch.cat((ego_disc_centers(safe), middle + lateral, middle - lateral), dim=-2)
        risk = query_points(field, points.reshape(*points.shape[:2], -1, 2))
        risk = risk.reshape(points.shape[:-1]).mean(dim=-1)
    return torch.where(visible, risk, 0.0)


def mean_risk(field, poses):
    visible = in_fov(poses[..., :2])
    return waypoint_risk(field, poses).sum(dim=1) / visible.sum(dim=1).clamp_min(1)


def _segments(points):
    return torch.cat((points[:, :1], points.diff(dim=1)), dim=1)


def _smooth_heading(points, reference):
    segment = _segments(points)
    c, s = reference.cos(), reference.sin()
    dx, dy = segment.unbind(dim=-1)
    local_x, local_y = c * dx + s * dy, -s * dx + c * dy
    magnitude2 = segment.square().sum(dim=-1)
    stationary = magnitude2 <= 1e-8
    delta = torch.atan2(torch.where(stationary, 0.0, local_y), torch.where(stationary, 1.0, local_x))
    mix = ((magnitude2 - 1e-8) / ((0.3 * DT) ** 2 - 1e-8)).clamp(0.0, 1.0)
    mix = mix.square() * (3.0 - 2.0 * mix)
    angle = reference + mix * delta
    return torch.atan2(angle.sin(), angle.cos())


def _velocity_profile(points, v0):
    velocity = _segments(points) / DT
    acceleration = torch.cat((velocity[:, :1] - v0[:, None], velocity.diff(dim=1)), dim=1) / DT
    jerk = acceleration.diff(dim=1) / DT
    return velocity, acceleration, jerk


def _tangent(points, heading):
    segments = _segments(points)
    length = segments.norm(dim=-1, keepdim=True)
    fallback = torch.stack((heading.cos(), heading.sin()), dim=-1)
    return torch.where(length > 0.3 * DT, segments / length.clamp_min(1e-6), fallback)


def _dot(a, b):
    return (a * b).sum(dim=-1)


def _motion_scale(points, velocity):
    distance = points[:, -1].norm(dim=-1)
    speed = velocity.norm(dim=-1)
    stopped = (distance < 0.5) & (speed < 0.3)
    scale = torch.maximum(distance / (STEPS * DT), speed).clamp_max(1.0)
    return torch.where(stopped, 0.0, scale)


class TrajectoryRefiner:
    def __init__(self, config=RefinerConfig()):
        self.config = config

    def __call__(self, field, trajectory, velocity, *, candidates=None, arm_scores=None, baseline_risk=None):
        """Return refined [B,8,3] poses with exact fallback for skipped or rejected rows."""
        config = self.config
        if not config.enabled:
            return trajectory.clone()
        if trajectory.ndim != 3 or trajectory.shape[1:] != (STEPS, 3) or velocity.shape != (len(trajectory), 2):
            raise ValueError("Expected baseline [B,8,3] and current ego velocity [B,2]")
        if baseline_risk is not None and baseline_risk.shape != (len(trajectory),):
            raise ValueError("Expected one precomputed mean risk per baseline trajectory")
        with torch.inference_mode(False), torch.no_grad():
            original = trajectory.detach().clone()
            original_risk = mean_risk(field, original) if baseline_risk is None else baseline_risk.detach()
            triggered = original_risk > config.rho
            if config.motion_scaled_bounds:
                triggered &= _motion_scale(original[..., :2], velocity) > 0
            if not triggered.any():
                return trajectory.clone()
            # Indexing makes normal detached tensors even when the caller used inference_mode.
            chosen = Primitives(*(part.detach()[triggered] for part in field))
            base = original[triggered].float()
            visible = in_fov(original[triggered, :, :2])
            velocity = velocity[triggered].detach().float()
            start = base
            if config.mode == "candidate_plus_refine" and (candidates is not None or arm_scores is not None):
                if (candidates is None or arm_scores is None or candidates.ndim != 4
                        or candidates.shape[0] != len(original) or candidates.shape[2:] != (STEPS, 3)
                        or arm_scores.shape != candidates.shape[:2] or candidates.shape[1] == 0):
                    raise ValueError("Expected aligned candidates [B,M,8,3] and ARM scores [B,M]")
                start = self._select(chosen, base, candidates[triggered].detach().float(),
                                     arm_scores[triggered].detach().float())
            refined, accept = self._iterate(
                chosen, base, start, velocity, original_risk[triggered], visible, trajectory.dtype)
            result = trajectory.clone()
            replace_waypoint = accept[:, None] & visible
            result[triggered] = torch.where(replace_waypoint[..., None], refined.to(trajectory.dtype),
                                            trajectory[triggered])
            return result

    def _select(self, field, base, candidates, arm_scores):
        config = self.config
        risk = mean_risk(field, candidates.transpose(1, 2))
        delta = candidates - base[:, None]
        yaw = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos())
        distance = delta[..., :2].square().sum(dim=(-1, -2)) + yaw.square().sum(dim=-1)
        cost = config.lambda_cand_risk * risk - config.lambda_arm * arm_scores + config.lambda_cand_anchor * distance
        cost = cost.masked_fill(~torch.isfinite(cost), torch.inf)
        best = cost.argmin(dim=-1)
        row = torch.arange(len(best), device=best.device)
        return torch.where(torch.isfinite(cost[row, best, None, None]), candidates[row, best], base)

    def _iterate(self, field, base, start, velocity, original_risk, visible0, output_dtype):
        config = self.config
        xy0, heading0 = base[..., :2], base[..., 2]
        tangent = _tangent(xy0, heading0)
        side = torch.stack((-tangent[..., 1], tangent[..., 0]), dim=-1)
        profile = _velocity_profile(xy0, velocity)
        baseline_waypoint_risk = waypoint_risk(field, base)
        free = (1.0 - baseline_waypoint_risk / config.r_block).clamp(0.1, 1.0)
        scale = _motion_scale(xy0, velocity)[:, None] if config.motion_scaled_bounds else 1.0
        max_lon, max_lat = config.max_lon_shift_m * scale, config.max_lat_shift_m * scale
        max_accel = max_lon if config.max_lon_accel_m is None else config.max_lon_accel_m * scale
        path_heading0 = _smooth_heading(xy0, heading0)
        visible_count = visible0.sum(dim=1).clamp_min(1)
        kernel = None
        if config.temporal_smoothing:
            times = torch.arange(STEPS, device=base.device, dtype=base.dtype)
            lag = (times[:, None] - times) / config.temporal_smoothing
            kernel = torch.exp(-0.5 * lag.square())
            kernel = kernel / kernel.sum(dim=1).max()

        def project(xy):
            shift = xy - xy0
            lon = _dot(shift, tangent).clamp(-max_lon, max_accel)
            lat = _dot(shift, side).clamp(-max_lat, max_lat)
            offset = lon[..., None] * tangent + lat[..., None] * side
            # Preserve the original visibility set and both local displacement bounds.
            distance = (FOV - xy0 * offset.sign()).clamp_min(0.0)
            fraction = torch.where(offset != 0, distance / offset.abs().clamp_min(1e-12), 1.0)
            xy_projected = (xy0 + offset * fraction.amin(dim=-1, keepdim=True).clamp_max(1.0)).clamp(-FOV, FOV)
            return torch.where(visible0[..., None], xy_projected, xy0)

        def pose(xy):
            delta = _smooth_heading(xy, heading0) - path_heading0
            heading = heading0 + torch.atan2(delta.sin(), delta.cos())
            heading = torch.where(visible0, heading, heading0)
            return torch.cat((xy, heading[..., None]), dim=-1)

        def risk_for_objective(poses):
            risks = waypoint_risk(field, poses, config.footprint_half_width_m)
            return risks.masked_fill(~visible0, 0.0).sum(dim=1) / visible_count

        def objective(poses):
            xy = poses[..., :2]
            risk = risk_for_objective(poses)
            anchor = (xy - xy0).square().sum(dim=(1, 2))
            kin = sum((value - reference).square().sum(dim=-1).mean(dim=1)
                      for value, reference in zip(_velocity_profile(xy, velocity), profile))
            backshift = (_dot(xy0 - xy, tangent) - config.delta_allow).clamp_min(0)
            progress = (free * backshift.square()).mean(dim=1)
            cost = (config.lambda_risk * risk + config.lambda_anchor * anchor
                    + config.lambda_smooth * kin + config.lambda_prog * progress)
            return cost, risk

        def assess(proposed, cost, risk, best, best_cost, eligible=True):
            improve = (cost < best_cost) & (risk < acceptance_risk) & torch.isfinite(proposed).all(dim=(1, 2))
            if config.max_lon_accel_m is not None:
                # Projection and output rounding can leave a small forward overshoot.
                forward_shift = _dot(proposed[..., :2] - xy0, tangent)
                improve &= (forward_shift <= max_accel + 1e-6).all(dim=1)
            improve = improve & eligible
            return (torch.where(improve[:, None, None], proposed, best),
                    torch.where(improve, cost, best_cost), improve)

        baseline_risk = baseline_waypoint_risk.sum(dim=1) / visible_count
        acceptance_risk = original_risk
        if config.footprint_half_width_m:
            # A curb-side rescue can lower footprint risk while increasing centerline risk.
            baseline_risk = acceptance_risk = risk_for_objective(base)
        baseline_cost = config.lambda_risk * baseline_risk
        best, best_cost, xy = base, baseline_cost, xy0
        if start is not base:
            initial = pose(project(start[..., :2])).to(output_dtype).float()
            cost, risk = objective(initial)
            best, best_cost, accepted = assess(initial, cost, risk, best, best_cost)
            xy = torch.where(accepted[:, None, None], best[..., :2], xy0)
        for _ in range(config.steps):
            with torch.enable_grad():
                xy = xy.detach().requires_grad_()
                cost, _ = objective(pose(xy))
                gradient, = torch.autograd.grad(cost.sum(), xy)
            gradient = torch.where(visible0[..., None], gradient, 0.0)
            if kernel is not None:
                gradient = torch.where(visible0[..., None], kernel @ gradient, 0.0)
            norm = gradient.flatten(1).norm(dim=-1).clamp_min(1e-12)
            gradient = gradient * (config.max_grad_norm / norm).clamp_max(1.0)[:, None, None]
            update = config.step_size * gradient
            step = update.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            update = update * (config.max_step_m / step).clamp_max(1.0)
            previous = xy
            pending = torch.ones(len(xy), dtype=torch.bool, device=xy.device)
            for attempt in range(8):
                trial = project(previous - update * (0.5 ** attempt))
                trial_pose = pose(trial)
                # Reuse trial scores for acceptance when the returned dtype is FP32.
                trial_cost, trial_risk = objective(trial_pose)
                use = pending & (trial_cost < cost.detach())
                xy = torch.where(use[:, None, None], trial, xy.detach())
                proposed = trial_pose.to(output_dtype).float()
                if output_dtype != torch.float32:
                    trial_cost, trial_risk = objective(proposed)
                best, best_cost, _ = assess(proposed, trial_cost, trial_risk, best, best_cost, use)
                pending = pending & ~use
                if not pending.any():
                    break
        return best, best_cost < baseline_cost
