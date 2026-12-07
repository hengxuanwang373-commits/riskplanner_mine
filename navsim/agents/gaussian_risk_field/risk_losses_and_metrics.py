"""READ constraints and validation metrics derived from globally summed counts."""

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from .explicit_risk_field import (
    SemanticRiskSmoothing, bev_cell_centers, box_covariance, query_point_risk, render_gaussians,
)
from .read_risk_head import ego_circle_centers, query_trajectory_risk


def masked_mean(values, mask):
    mask = torch.broadcast_to(mask, values.shape)
    total = torch.where(mask, values, 0.).sum()
    return total / mask.sum().clamp_min(1)


def _negative_trajectories(trajectory):
    """Time-ramped lateral and longitudinal deviations defined in the expert heading frame."""
    shifts = trajectory.new_tensor(((0., 3.), (0., -3.), (0., 5.), (0., -5.), (4., 0.), (-4., 0.)))
    horizon = trajectory.shape[1]
    ramp = torch.arange(1, horizon + 1, device=trajectory.device, dtype=trajectory.dtype) / horizon
    cosine, sine = trajectory[..., 2].cos()[:, None], trajectory[..., 2].sin()[:, None]
    lon, lat = shifts[None, :, None, 0], shifts[None, :, None, 1]
    xy = torch.stack((lon * cosine - lat * sine, lon * sine + lat * cosine), dim=-1)
    xy = trajectory[:, None, :, :2] + ramp[None, None, :, None] * xy
    heading = trajectory[:, None, :, 2:3].expand(-1, len(shifts), -1, -1)
    return torch.cat((xy, heading), dim=-1)


def _path_risks(outputs, trajectory, config):
    paths = torch.cat((trajectory[:, None], _negative_trajectories(trajectory)), dim=1)
    risk = query_trajectory_risk(outputs["risk_total"], paths, config.bev_bounds,
                                 config.ego_circle_offsets_m, geometry=outputs.get("risk_geometry"))
    return risk[:, 0], risk[:, 1:]


def _velocity_residual(trajectory, truth, mask, config):
    xy = F.pad(trajectory[..., :2], (0, 0, 1, 0))
    gt_xy = F.pad(truth[..., :2], (0, 0, 1, 0))
    valid = F.pad(mask, (1, 0), value=True)
    xy_residual = xy - gt_xy
    loss = xy.sum() * 0.0
    for order in (1, 2, 3):
        xy_residual = torch.diff(xy_residual, dim=-2) / config.dt
        valid = valid[:, 1:] & valid[:, :-1]
        if order > 1:
            loss = loss + masked_mean(F.smooth_l1_loss(xy_residual, torch.zeros_like(xy_residual),
                                                       reduction="none").mean(-1), valid)
    return loss


def _imitation_error(predicted, target):
    delta = predicted - target
    xy = F.smooth_l1_loss(delta[..., :2], torch.zeros_like(delta[..., :2]), reduction="none").sum(dim=-1)
    return xy + 0.25 * (1 - delta[..., 2].cos())


class GaussianRiskLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.semantic = SemanticRiskSmoothing(config)
        self.register_buffer("grid_xy", bev_cell_centers(config.risk_grid_shape, config.bev_bounds), persistent=False)

    @torch.no_grad()
    def make_targets(self, targets):
        config = self.config
        labels = targets["bev_semantic_map"]
        static = self.semantic.from_labels(labels)
        present = targets["agent_states"].float()
        present_valid = targets["agent_labels"].bool()
        future = targets["future_agent_boxes"].float()
        future_valid = targets["future_agent_valid"].bool()
        # Padded slots are placed at the end by the dataset.
        present_slots = present_valid.any(0)
        future_slots = future_valid.any((0, 1))
        vehicle_parts = []
        for boxes, valid in ((present[:, None, present_slots], present_valid[:, None, present_slots]),
                             (future[:, :, future_slots], future_valid[:, :, future_slots])):
            covariance = box_covariance(boxes, None, config)
            vehicle_parts.append(render_gaussians(self.grid_xy, boxes[..., :2], covariance, valid.float()))
        vehicle = torch.cat(vehicle_parts, dim=1)
        drive = targets["gt_drivable_mask"].bool()
        clear_drive = drive & (labels != 6)
        drivable = F.interpolate(clear_drive[:, None].float(), size=config.risk_grid_shape, mode="area") >= 0.99
        frame_valid = targets.get("sample_valid", torch.ones_like(present_valid[:, 0]))
        time_valid = torch.cat((frame_valid[:, None], targets["gt_trajectory_mask"].bool() & frame_valid[:, None]),
                               dim=1)
        safe = (drivable & (static < config.safe_risk_threshold) & (vehicle < config.safe_risk_threshold)
                & time_valid[..., None, None])
        return {"static": static, "vehicle": vehicle, "safe": safe, "time_valid": time_valid}

    def _motion_loss(self, outputs, targets, future_mask):
        config = self.config
        od = outputs["od_post"]
        pred_xy = od["od_boxes"][..., :2].float()
        gt_xy = targets["agent_states"][..., :2].float()
        visible = targets["agent_visible_mask"] & targets["agent_labels"]
        with torch.no_grad():
            eligible = od["od_nms_keep_mask"][..., None] & visible[:, None]
            distance = torch.cdist(pred_xy, gt_xy)
            eligible = eligible & (distance <= config.match_radius_m)
            # A sufficiently high invalid cost maximizes the number of gated pairs before distance.
            invalid_cost = (pred_xy.shape[1] + 1) * config.match_radius_m
            gated = distance.masked_fill(~eligible, invalid_cost).cpu().numpy()
            py, gy = [], []
            for cost in gated:
                rows, cols = linear_sum_assignment(cost)
                py.append(rows)
                gy.append(cols)
            rows = torch.as_tensor(np.stack(py), device=pred_xy.device)
            cols = torch.as_tensor(np.stack(gy), device=pred_xy.device)
            batch = torch.arange(len(pred_xy), device=pred_xy.device)[:, None]
            valid = eligible[batch, rows, cols][..., None] & targets["matched_gt_future_mask"][batch, cols]
            valid = valid & future_mask[:, None]
            truth = targets["matched_gt_future_xy"][batch, cols] - gt_xy[batch, cols, None]
        error = F.smooth_l1_loss(outputs["motion_offsets"][batch, rows], truth, reduction="none")
        return masked_mean(error.mean(dim=-1), valid)

    def forward(self, outputs, targets, risk_targets=None):
        config = self.config
        with torch.autocast(device_type=outputs["risk_total"].device.type, enabled=False):
            risk_targets = self.make_targets(targets) if risk_targets is None else risk_targets
            risk_static, vehicle = outputs["risk_static"].float(), outputs["risk_vehicle"].float()
            static_gt, dynamic_gt = risk_targets["static"], risk_targets["vehicle"]
            time_valid, safe = risk_targets["time_valid"], risk_targets["safe"]
            future_mask = time_valid[:, 1:]
            truth = targets["gt_trajectory"].float()
            expert, negative = _path_risks(outputs, truth, config)
            time_count = future_mask.sum(dim=-1).clamp_min(1)
            expert_path = torch.where(future_mask, expert, 0.).sum(dim=-1) / time_count
            negative_path = torch.where(future_mask[:, None], negative, 0.).sum(dim=-1) / time_count[:, None]
            has_future = future_mask.any(dim=-1)

            # Give sparse positive footprints weight while supervising every labeled pixel.
            dynamic_error = (vehicle - dynamic_gt).square() * (1 + 8 * dynamic_gt)
            risk_residual = vehicle - dynamic_gt
            temporal = torch.diff(risk_residual, n=2, dim=1).abs()
            temporal_valid = time_valid[:, 2:] & time_valid[:, 1:-1] & time_valid[:, :-2]
            refined = outputs["traj_refined"].float()
            proposal_error = _imitation_error(outputs["traj_proposals"].float(), truth[:, None])
            mode_error = torch.where(future_mask[:, None], proposal_error, 0.).sum(dim=-1) / time_count[:, None]
            best = mode_error.detach().argmin(dim=1)

            losses = {
                "static": masked_mean((risk_static - static_gt).square(), time_valid[:, :1, None, None]),
                "dynamic": masked_mean(dynamic_error, time_valid[..., None, None]),
                "motion": self._motion_loss(outputs, targets, future_mask),
                "sparsity": masked_mean(outputs["risk_total"].float(), safe),
                "demo": masked_mean(expert_path, has_future),
                "ranking": masked_mean((config.ranking_margin + expert_path[:, None] - negative_path).relu(),
                                       has_future[:, None]),
                "smooth": (masked_mean(temporal, temporal_valid[..., None, None])
                           + _velocity_residual(refined, truth, future_mask, config)),
                "traj_wta": masked_mean(mode_error.gather(1, best[:, None]).squeeze(1), has_future),
                "traj_refined": masked_mean(_imitation_error(refined, truth), future_mask),
                "mode": masked_mean(F.cross_entropy(outputs["mode_logits"].float(), best, reduction="none"),
                                    has_future),
            }
            objective = sum(loss * getattr(config, f"{name}_loss_weight") for name, loss in losses.items())
        return objective, losses


class GaussianRiskMetrics(nn.Module):
    """Accumulate numerator/denominator pairs, then all-reduce them once per epoch."""

    names = (
        "risk_static_iou_050", "risk_dynamic_t0_obstacle_mean", "risk_dynamic_t0_safe_mean",
        "risk_dynamic_t0_recall_030", "risk_dynamic_future_recall_030", "risk_expert_path_mean",
        "risk_perturbed_path_mean", "risk_demo_margin_win_rate", "risk_free_space_mean",
        "traj_init_ade", "traj_init_fde", "traj_refined_ade", "traj_refined_fde",
        "traj_init_risk", "traj_refined_risk", "traj_collision_rate_init", "traj_collision_rate_refined",
        "traj_offroad_rate_init", "traj_offroad_rate_refined", "frames", "full_horizon_frames",
    )

    def __init__(self, config):
        super().__init__()
        self.config = config
        # Keep this accumulator out of DDP buffer broadcasts between validation steps.
        self.totals = None

    def reset(self, device=None):
        self.totals = torch.zeros(len(self.names), 2, dtype=torch.float64, device=device)

    def _add(self, name, values, mask):
        mask = torch.broadcast_to(mask, values.shape)
        slot = self.totals[self.names.index(name)]
        slot[0] += torch.where(mask, values, 0.).sum(dtype=torch.float64)
        slot[1] += mask.sum()

    def _touches_obstacle(self, circles, boxes, valid):
        dx, dy = (circles[..., None, :] - boxes[:, :, None, :, :2]).unbind(-1)
        heading = boxes[:, :, None, :, 2]
        c, s = heading.cos(), heading.sin()
        longitudinal = (dx * c + dy * s).abs() - 0.5 * boxes[:, :, None, :, 3]
        lateral = (-dx * s + dy * c).abs() - 0.5 * boxes[:, :, None, :, 4]
        distance_sq = longitudinal.relu().square() + lateral.relu().square()
        return ((distance_sq <= self.config.ego_circle_radius_m ** 2) & valid[:, :, None]).any(dim=(1, 2, 3))

    def _touches_offroad(self, circles, drivable):
        radius = self.config.ego_circle_radius_m
        offsets = circles.new_tensor(((0, 0), (-radius, 0), (radius, 0), (0, -radius), (0, radius)))
        probes = circles[..., None, :] + offsets
        xmin, ymin, xmax, ymax = self.config.bev_bounds
        outside = ((probes < probes.new_tensor((xmin, ymin))) |
                   (probes > probes.new_tensor((xmax, ymax)))).any(dim=-1)
        sampled = query_point_risk(drivable[:, None], probes, self.config.bev_bounds)[:, 0]
        return (outside | (sampled < 0.5)).any(dim=(1, 2, 3))

    @torch.no_grad()
    def update(self, outputs, targets, risk_targets):
        config = self.config
        if self.totals is None:
            self.reset(outputs["risk_total"].device)
        valid = risk_targets["time_valid"]
        full = valid.all(dim=1)
        static = outputs["risk_static"] >= 0.5
        gt_static = risk_targets["static"] >= 0.5
        self._add("risk_static_iou_050", static & gt_static, (static | gt_static) & valid[:, :1, None, None])
        vehicle = outputs["risk_vehicle"]
        current_xy = targets["agent_states"][..., :2]
        present = query_point_risk(vehicle[:, :1], current_xy, config.bev_bounds)[:, 0]
        current_valid = targets["agent_labels"] & valid[:, :1]
        safe = risk_targets["safe"]
        self._add("risk_dynamic_t0_obstacle_mean", present, current_valid)
        self._add("risk_dynamic_t0_safe_mean", vehicle[:, 0], safe[:, 0])
        self._add("risk_dynamic_t0_recall_030", present > 0.3, current_valid)
        future_xy = targets["future_agent_boxes"][..., :2]
        future = query_point_risk(vehicle[:, 1:].flatten(0, 1)[:, None], future_xy.flatten(0, 1),
                                  config.bev_bounds).reshape_as(targets["future_agent_valid"])
        future_mask = targets["future_agent_valid"] & valid[:, 1:, None]
        self._add("risk_dynamic_future_recall_030", future > 0.3, future_mask)

        trajectory = targets["gt_trajectory"].float()
        expert, perturbed = _path_risks(outputs, trajectory, config)
        time_mask = valid[:, 1:]
        self._add("risk_expert_path_mean", expert, time_mask)
        self._add("risk_perturbed_path_mean", perturbed, time_mask[:, None])
        diff = torch.where(time_mask[:, None], perturbed - expert[:, None], 0.).sum(dim=-1)
        diff = diff / time_mask.sum(dim=-1).clamp_min(1)[:, None]
        self._add("risk_demo_margin_win_rate", diff >= config.ranking_margin, time_mask.any(dim=1)[:, None])
        self._add("risk_free_space_mean", outputs["risk_total"], safe)

        for name in ("init", "refined"):
            waypoints = outputs[f"traj_{name}"].float()
            error = (waypoints[..., :2] - trajectory[..., :2]).norm(dim=-1)
            self._add(f"traj_{name}_ade", error.mean(dim=-1), full)
            self._add(f"traj_{name}_fde", error[:, -1], full)
            risk = query_trajectory_risk(outputs["risk_total"], waypoints, config.bev_bounds,
                                         config.ego_circle_offsets_m, geometry=outputs.get("risk_geometry"))
            self._add(f"traj_{name}_risk", risk.mean(dim=-1), full)
            circles = ego_circle_centers(waypoints, config.ego_circle_offsets_m)
            collision = self._touches_obstacle(circles, targets["future_agent_boxes"], future_mask)
            offroad = self._touches_offroad(circles, targets["gt_drivable_mask"])
            self._add(f"traj_collision_rate_{name}", collision, full)
            self._add(f"traj_offroad_rate_{name}", offroad, full)
        self._add("frames", valid[:, 0], valid[:, 0])
        self._add("full_horizon_frames", full, full)

    @torch.no_grad()
    def compute(self):
        if self.totals is None:
            self.reset()
        totals = self.totals.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(totals)
        sums, counts = totals.cpu().unbind(dim=1)
        means = sums / counts.clamp_min(1)
        metrics = {f"val/{name}": means[i].item() for i, name in enumerate(self.names)}
        for name in ("frames", "full_horizon_frames"):
            metrics[f"val/{name}"] = int(sums[self.names.index(name)].item())
        positive = self.names.index("risk_dynamic_t0_obstacle_mean")
        negative = self.names.index("risk_dynamic_t0_safe_mean")
        metrics["val/risk_dynamic_t0_auroc_proxy"] = (
            float((1 + means[positive] - means[negative]) / 2) if counts[positive] and counts[negative] else 0.0)
        return metrics
