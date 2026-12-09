"""The five READ supervision terms, normalized over their own valid support."""

import torch
import torch.distributed as dist

from .config import DT, FOV, LOSS_WEIGHTS, STEPS, VELOCITY
from .gaussian_field import dense_risk, ego_risk


def in_fov(xy):
    return (xy.detach().abs() <= FOV).all(dim=-1)


def _masked_sum(values, mask):
    return values.masked_fill(~mask, 0.0).sum(), mask.sum()


def _yaw_weight(heading, valid):
    previous = torch.zeros_like(heading[:, 0])
    total = torch.zeros_like(previous)
    for k in range(STEPS):
        delta = heading[:, k] - previous
        turn = torch.atan2(delta.sin(), delta.cos()).abs()
        total = total + torch.where(valid[:, k], turn, 0.0)
        previous = torch.where(valid[:, k], heading[:, k], previous)
    return torch.exp(-total / 0.35)


def read_loss_sums(field, batch, residual_scales):
    dense = dense_risk(field)
    gt = batch["gt_trajectory"].float()
    valid = batch["gt_trajectory_mask"].bool()
    gt_valid = valid & in_fov(gt[..., :2])
    gt_query = torch.where(gt_valid[..., None], gt, 0.0)
    gt_term = ego_risk(field, gt_query).square()

    velocity = batch["ego_status"][:, VELOCITY].float()
    t = DT * torch.arange(1, STEPS + 1, device=velocity.device, dtype=torch.float32)
    cv_xy = velocity[:, None, :] * t[None, :, None]
    cv_heading = torch.where(velocity.norm(dim=-1) > 0.1,
                             torch.atan2(velocity[:, 1], velocity[:, 0]), 0.0)
    cv_valid = valid & in_fov(cv_xy)
    cv_pose = torch.cat((cv_xy, cv_heading[:, None, None].expand(-1, STEPS, 1)), dim=-1)
    cv_pose = torch.where(cv_valid[..., None], cv_pose, 0.0)
    gt_xy = torch.where(valid[..., None], gt[..., :2], 0.0)
    residual = ((cv_xy - gt_xy).norm(dim=-1) / residual_scales).clamp(0.0, 1.0)
    res_term = _yaw_weight(gt[..., 2], valid)[:, None] * (ego_risk(field, cv_pose) - residual).square()

    return {
        "ndr": _masked_sum((dense.mean(dim=1) - 1.0).square(), batch["static_mask"].bool()),
        "agent": _masked_sum((dense - 1.0).square(), batch["dynamic_mask"].bool()),
        "reg": (dense.sum(), dense.new_tensor(dense.numel(), dtype=torch.int64)),
        "gt": _masked_sum(gt_term, gt_valid),
        "res": _masked_sum(res_term, cv_valid),
    }


def read_losses(field, batch, residual_scales, *, distributed=False):
    sums = read_loss_sums(field, batch, residual_scales)
    counts = torch.stack([count for _, count in sums.values()])
    # DDP averages gradients. Scale each rank's numerator by world size so the
    # resulting gradient uses the true global denominator even on sparse masks.
    world = 1
    if distributed:
        dist.all_reduce(counts)
        world = dist.get_world_size()
    return {key: numerator * world / count.clamp_min(1) for (key, (numerator, _)), count in zip(sums.items(), counts)}


def total_loss(losses, weights=LOSS_WEIGHTS):
    if losses.keys() != LOSS_WEIGHTS.keys() or weights.keys() != LOSS_WEIGHTS.keys():
        raise ValueError("READ expects exactly ndr, agent, reg, gt and res")
    return sum(losses[key] * weights[key] for key in LOSS_WEIGHTS)
