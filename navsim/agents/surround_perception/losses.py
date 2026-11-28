import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from navsim.agents.meanfuser.od_head import match_od_boxes

from .camera_geometry import visible, xy_at_height


def laplace_nll(mu, scale, gt):
    return (mu - gt).abs() / scale + torch.log(2 * scale)


def masked_mean(values, mask):
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def match_boundaries(mu, gt, point_mask):
    if not len(gt) or not len(mu):
        empty = torch.empty(0, device=mu.device, dtype=torch.long)
        return empty, empty, gt[:0], point_mask[:0]
    reversed_gt, reversed_mask = gt.flip(1), point_mask.flip(1)
    count = point_mask.sum(-1).clamp_min(1)
    forward = ((mu[:, None] - gt).norm(dim=-1) * point_mask).sum(-1) / count
    backward = ((mu[:, None] - reversed_gt).norm(dim=-1) * reversed_mask).sum(-1) / count
    query, target = linear_sum_assignment(torch.minimum(forward, backward).cpu().numpy())
    query = torch.as_tensor(query, device=mu.device)
    target = torch.as_tensor(target, device=mu.device)
    reverse = backward[query, target] < forward[query, target]
    return (query, target, torch.where(reverse[:, None, None], reversed_gt[target], gt[target]),
            torch.where(reverse[:, None], reversed_mask[target], point_mask[target]))


def perception_losses(features, targets, pred, od_positive_weight=4., map_positive_weight=4.):
    losses = {}
    if "od_boxes" in pred:
        boxes, scale = pred["od_boxes"].float(), pred["od_center_scale"].float()
        logits = pred["od_exist_logits"].float()
        existence = torch.zeros_like(logits)
        with torch.no_grad():
            supervised = visible(xy_at_height(boxes[..., :2], .5), features)
        matches = []
        for i in range(len(boxes)):
            # Nominal-height coverage can differ from a labeled center's true-height coverage.
            unseen = targets["agent_labels"][i] & ~targets["agent_visible_mask"][i]
            ignored = targets["agent_states"][i, unseen, :2]
            with torch.no_grad():
                supervised[i] &= (torch.cdist(boxes[i, :, :2], ignored) > 2.).all(dim=1)
            gt = targets["agent_states"][i, targets["agent_visible_mask"][i]]
            queries, indices = match_od_boxes(logits[i], boxes[i], gt)
            existence[i, queries] = 1
            matches.append((boxes[i, queries], scale[i, queries], gt[indices]))
        mu, scale, gt = map(torch.cat, zip(*matches))
        count = max(len(gt), 1)
        losses.update(
            od_exist_loss=masked_mean(F.binary_cross_entropy_with_logits(
                logits, existence, reduction="none", pos_weight=logits.new_tensor(od_positive_weight)
            ), supervised | existence.bool()),
            od_center_nll=laplace_nll(mu[:, :2], scale, gt[:, :2]).sum() / (2 * count),
            od_center_mae=(mu[:, :2] - gt[:, :2]).abs().sum().detach() / (2 * count),
            od_size_loss=(mu[:, 3:] - gt[:, 3:]).abs().sum() / (2 * count),
            od_heading_loss=(1 - (mu[:, 2] - gt[:, 2]).cos()).sum() / count,
        )
    if "road_boundary_mu" in pred:
        mu, scale = pred["road_boundary_mu"].float(), pred["road_boundary_scale"].float()
        logits = pred["road_boundary_exist_logits"].float()
        existence = torch.zeros_like(logits)
        with torch.no_grad():
            supervised = visible(xy_at_height(mu.flatten(1, 2), 0.), features)
            supervised = supervised.reshape(mu.shape[:3]).any(-1)
        matches = []
        for i in range(len(mu)):
            mask = targets["road_boundary_point_visible_mask"][i]
            instances = mask.any(dim=-1)
            gt = targets["road_boundary_points"][i, instances]
            queries, _, points, point_mask = match_boundaries(mu[i], gt, mask[instances])
            existence[i, queries] = 1
            matches.append((mu[i, queries], scale[i, queries], points, point_mask))
        mu, scale, gt, point_mask = map(torch.cat, zip(*matches))
        losses.update(
            map_exist_loss=masked_mean(F.binary_cross_entropy_with_logits(
                logits, existence, reduction="none", pos_weight=logits.new_tensor(map_positive_weight)
            ), supervised | existence.bool()),
            map_point_nll=masked_mean(laplace_nll(mu, scale, gt), point_mask[..., None]),
            map_point_mae=masked_mean((mu - gt).abs(), point_mask[..., None]).detach(),
        )
    return losses
