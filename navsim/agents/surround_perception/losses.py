import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from navsim.agents.meanfuser.od_head import match_od_boxes
from navsim.agents.meanfuser.vector_map_head import road_boundary_losses

from .camera_geometry import visible, xy_at_height


def laplace_nll(mu, scale, gt):
    return (mu - gt).abs() / scale + torch.log(2 * scale)


def masked_mean(values, mask):
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1)


def existence_bce(logits, labels, supervised, positive_weight):
    element_loss = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=logits.new_tensor(positive_weight))
    return masked_mean(element_loss, supervised | labels.bool())


def scale_shrink_penalty(scale, reference):
    return (reference.detach().clamp_min(1e-8).log() - scale.log()).clamp_min(0).square()


def visible_centroid_delta(mu, gt, point_mask):
    """Predict minus target centroid over the aligned visible points of each instance."""
    count = point_mask.sum(-1, keepdim=True).clamp_min(1)
    return ((mu - gt) * point_mask[..., None]).sum(-2) / count


def _mean_point_to_visible_polyline(points, line, mask):
    """Use visible vertices and segments with two visible endpoints."""
    vertices = (points[..., :, None, :] - line[..., None, :, :]).square().sum(-1)
    nearest_vertex = vertices.masked_fill(~mask[None, :, None, :], float("inf")).amin(-1)
    start = line[..., :-1, :]
    vector = line[..., 1:, :] - start
    offset = points[..., :, None, :] - start[..., None, :, :]
    length_sq = vector.square().sum(-1).clamp_min(1e-12)
    fraction = ((offset * vector[..., None, :, :]).sum(-1) / length_sq[..., None, :]).clamp(0, 1)
    segment_sq = (offset - fraction[..., None] * vector[..., None, :, :]).square().sum(-1)
    segment_valid = mask[:, :-1] & mask[:, 1:]
    segment_sq = segment_sq.masked_fill(~segment_valid[None, :, None, :], float("inf"))
    distance = torch.cat((nearest_vertex[..., None], segment_sq), dim=-1).amin(-1).sqrt()
    distance = distance.masked_fill(~mask[None, :, :], 0.)
    return distance.sum(-1) / mask.sum(-1).clamp_min(1)


def _symmetric_visible_distance(mu, gt, mask):
    prediction, target = mu[:, None], gt[None, :]
    return .5 * (_mean_point_to_visible_polyline(prediction, target, mask) +
                 _mean_point_to_visible_polyline(target, prediction, mask))


@torch.no_grad()
def match_boundaries(mu, gt, point_mask, matching_cost="ordered", *, return_reverse=False):
    if not len(gt) or not len(mu):
        empty = torch.empty(0, device=mu.device, dtype=torch.long)
        result = (empty, empty, gt[:0], point_mask[:0])
        return (*result, empty.bool()) if return_reverse else result
    reversed_gt, reversed_mask = gt.flip(1), point_mask.flip(1)
    count = point_mask.sum(-1).clamp_min(1)
    forward = ((mu[:, None] - gt).norm(dim=-1) * point_mask).sum(-1) / count
    backward = ((mu[:, None] - reversed_gt).norm(dim=-1) * reversed_mask).sum(-1) / count
    if matching_cost == "ordered":
        cost = torch.minimum(forward, backward)
    elif matching_cost == "point_to_polyline":
        cost = torch.minimum(_symmetric_visible_distance(mu, gt, point_mask),
                             _symmetric_visible_distance(mu, reversed_gt, reversed_mask))
    else:
        raise ValueError(f"Unknown Map matching cost: {matching_cost}")
    query, target = linear_sum_assignment(cost.cpu().numpy())
    query = torch.as_tensor(query, device=mu.device)
    target = torch.as_tensor(target, device=mu.device)
    reverse = backward[query, target] < forward[query, target]
    result = (query, target, torch.where(reverse[:, None, None], reversed_gt[target], gt[target]),
              torch.where(reverse[:, None], reversed_mask[target], point_mask[target]))
    return (*result, reverse) if return_reverse else result


def perception_losses(features, targets, pred, od_positive_weight=4., map_positive_weight=4.,
                      map_matching_cost="ordered", map_centroid_weight=0.,
                      map_bce_positive_max_distance=None, supervision_stats=None,
                      compare_map_bce_gate=False, scale_anchor_weight=0., map_use_meanfuser_settings=False):
    losses = {}
    if "od_boxes" in pred:
        boxes, scale = pred["od_boxes"].float(), pred["od_center_scale"].float()
        logits = pred["od_exist_logits"].float()
        existence = torch.zeros_like(logits)
        with torch.no_grad():
            supervised = visible(xy_at_height(boxes[..., :2], .5), features)
        matches = []
        references = []
        anchor_scales = []
        anchor_output = pred.get("od_anchor_scale", scale)
        for i in range(len(boxes)):
            # Nominal-height coverage can differ from a labeled center's true-height coverage.
            unseen = targets["agent_labels"][i] & ~targets["agent_visible_mask"][i]
            ignored = targets["agent_states"][i, unseen, :2]
            with torch.no_grad():
                supervised[i] &= (torch.cdist(boxes[i, :, :2], ignored) > 2.).all(dim=1)
            eligible = targets["agent_visible_mask"][i]
            gt = targets["agent_states"][i, eligible]
            queries, indices = match_od_boxes(logits[i], boxes[i], gt)
            existence[i, queries] = 1
            matches.append((boxes[i, queries], scale[i, queries], gt[indices]))
            if scale_anchor_weight:
                references.append(targets["od_reference_scale"][i, eligible][indices])
                anchor_scales.append(anchor_output[i, queries])
        mu, scale, gt = map(torch.cat, zip(*matches))
        count = max(len(gt), 1)
        losses.update(
            od_exist_loss=existence_bce(logits, existence, supervised, od_positive_weight),
            od_center_nll=laplace_nll(mu[:, :2], scale, gt[:, :2]).sum() / (2 * count),
            od_center_mae=(mu[:, :2] - gt[:, :2]).abs().sum().detach() / (2 * count),
            od_size_loss=(mu[:, 3:] - gt[:, 3:]).abs().sum() / (2 * count),
            od_heading_loss=(1 - (mu[:, 2] - gt[:, 2]).cos()).sum() / count,
        )
        if scale_anchor_weight:
            penalty = scale_shrink_penalty(torch.cat(anchor_scales), torch.cat(references))
            losses["od_scale_anchor_loss"] = scale_anchor_weight * penalty.sum() / (2 * count)
    if "road_boundary_mu" in pred:
        if map_use_meanfuser_settings:
            exist, nll = road_boundary_losses(pred, targets, map_positive_weight)
            losses.update(map_exist_loss=exist, map_point_nll=nll)
            return losses
        mu, scale = pred["road_boundary_mu"].float(), pred["road_boundary_scale"].float()
        logits = pred["road_boundary_exist_logits"].float()
        existence = torch.zeros_like(logits)
        with torch.no_grad():
            supervised = visible(xy_at_height(mu.flatten(1, 2), 0.), features)
            supervised = supervised.reshape(mu.shape[:3]).any(-1)
        compare_map_bce_gate = (compare_map_bce_gate and supervision_stats is not None
                                and map_bce_positive_max_distance is not None)
        legacy_labels = torch.zeros_like(logits) if compare_map_bce_gate else None
        legacy_supervised = supervised.clone() if compare_map_bce_gate else None
        matches = []
        references = []
        anchor_scales = []
        anchor_output = pred.get("map_anchor_scale", scale)
        for i in range(len(mu)):
            mask = targets["road_boundary_point_visible_mask"][i]
            instances = mask.any(dim=-1)
            gt = targets["road_boundary_points"][i, instances]
            queries, matched, points, point_mask, reverse = match_boundaries(
                mu[i], gt, mask[instances], map_matching_cost, return_reverse=True)
            if scale_anchor_weight:
                reference = targets["map_reference_scale"][i, instances][matched]
                references.append(torch.where(reverse[:, None, None], reference.flip(1), reference))
                anchor_scales.append(anchor_output[i, queries])
            if legacy_labels is not None:
                legacy_labels[i, queries] = 1
            positive_queries = queries
            if map_bce_positive_max_distance is not None:
                with torch.no_grad():
                    error = (mu[i, queries] - points).norm(dim=-1)
                    distance = (error * point_mask).sum(-1) / point_mask.sum(-1).clamp_min(1)
                    keep = distance <= map_bce_positive_max_distance
                    supervised[i, queries[~keep]] = False
                    positive_queries = queries[keep]
            existence[i, positive_queries] = 1
            matches.append((mu[i, queries], scale[i, queries], points, point_mask))
        mu, scale, gt, point_mask = map(torch.cat, zip(*matches))
        if supervision_stats is not None and map_bce_positive_max_distance is not None:
            supervision_stats["map_bce_positive_keep_rate"] = existence.sum() / max(len(gt), 1)
        if legacy_labels is not None:
            supervision_stats["map_exist_loss_legacy"] = existence_bce(
                logits, legacy_labels, legacy_supervised, map_positive_weight)
        losses.update(
            map_exist_loss=existence_bce(logits, existence, supervised, map_positive_weight),
            map_point_nll=masked_mean(laplace_nll(mu, scale, gt), point_mask[..., None]),
            map_point_mae=masked_mean((mu - gt).abs(), point_mask[..., None]).detach(),
        )
        if scale_anchor_weight:
            penalty = scale_shrink_penalty(torch.cat(anchor_scales), torch.cat(references))
            losses["map_scale_anchor_loss"] = scale_anchor_weight * masked_mean(penalty, point_mask[..., None])
        if map_centroid_weight:
            centroid_delta = visible_centroid_delta(mu, gt, point_mask)
            loss = F.smooth_l1_loss(centroid_delta, torch.zeros_like(centroid_delta),
                                    beta=1., reduction="sum")
            losses["map_centroid_loss"] = map_centroid_weight * loss / max(centroid_delta.numel(), 1)
    return losses
