import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from navsim.agents.meanfuser.focal import focal_assignment_cost, normalized_focal_loss
from navsim.agents.meanfuser.od_head import match_od_boxes
from navsim.agents.meanfuser.vector_map_head import road_boundary_losses

from .camera_geometry import visible, xy_at_height
from .heatmap_od import drivable_at, in_corridor


def laplace_nll(mu, scale, gt):
    return -torch.distributions.Laplace(mu.detach(), scale).log_prob(gt)


def masked_mean(values, mask):
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1)


def existence_bce(logits, labels, supervised, positive_weight):
    element_loss = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=logits.new_tensor(positive_weight))
    return masked_mean(element_loss, supervised | labels.bool())


@torch.no_grad()
def od_background_mask(centers, visible_gt, unseen_gt):
    """Ignore only queries inside a closer, non-observable labeled vehicle."""
    if not len(unseen_gt):
        return torch.ones_like(centers[:, 0], dtype=torch.bool)
    offset = centers[:, None] - unseen_gt[:, :2]
    cos, sin = unseen_gt[:, 2].cos(), unseen_gt[:, 2].sin()
    local_x = offset[..., 0] * cos + offset[..., 1] * sin
    local_y = -offset[..., 0] * sin + offset[..., 1] * cos
    inside = (local_x.abs() <= unseen_gt[:, 3] / 2) & (local_y.abs() <= unseen_gt[:, 4] / 2)
    if len(visible_gt):
        nearest_visible = torch.cdist(centers, visible_gt[:, :2]).amin(dim=1, keepdim=True)
        inside &= offset.norm(dim=-1) < nearest_visible
    return ~inside.any(dim=1)


def foreground_dice_loss(logits, labels):
    probabilities = logits.float().softmax(dim=1)[:, 1:]
    classes = torch.arange(1, logits.shape[1], device=labels.device)
    foreground = labels[:, None] == classes[None, :, None, None]
    overlap = (probabilities * foreground).sum(dim=(0, 2, 3))
    target_pixels = foreground.sum(dim=(0, 2, 3))
    predicted_pixels = probabilities.sum(dim=(0, 2, 3))
    dice = 2 * overlap / (predicted_pixels + target_pixels).clamp_min(1e-6)
    present = target_pixels > 0
    return ((1 - dice) * present).sum() / present.sum().clamp_min(1)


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
def match_boundaries(mu, gt, point_mask, matching_cost="ordered", *, return_reverse=False,
                     logits=None, focal=None, class_weight=1., point_weight=1.):
    if not len(gt) or not len(mu):
        empty = torch.empty(0, device=mu.device, dtype=torch.long)
        result = (empty, empty, gt[:0], point_mask[:0])
        return (*result, empty.bool()) if return_reverse else result
    reversed_gt, reversed_mask = gt.flip(1), point_mask.flip(1)
    count = point_mask.sum(-1).clamp_min(1)
    p = 2 if focal is None else 1
    forward = ((mu[:, None] - gt).norm(p=p, dim=-1) * point_mask).sum(-1) / count
    backward = ((mu[:, None] - reversed_gt).norm(p=p, dim=-1) * reversed_mask).sum(-1) / count
    if matching_cost == "ordered":
        cost = torch.minimum(forward, backward)
    elif matching_cost == "point_to_polyline":
        cost = torch.minimum(_symmetric_visible_distance(mu, gt, point_mask),
                             _symmetric_visible_distance(mu, reversed_gt, reversed_mask))
    else:
        raise ValueError(f"Unknown Map matching cost: {matching_cost}")
    if focal is not None:
        cost = point_weight * cost + class_weight * focal_assignment_cost(logits, *focal)[:, None]
    query, target = linear_sum_assignment(cost.cpu().numpy())
    query = torch.as_tensor(query, device=mu.device)
    target = torch.as_tensor(target, device=mu.device)
    reverse = backward[query, target] < forward[query, target]
    result = (query, target, torch.where(reverse[:, None, None], reversed_gt[target], gt[target]),
              torch.where(reverse[:, None], reversed_mask[target], point_mask[target]))
    return (*result, reverse) if return_reverse else result


def perception_losses(features, targets, pred, od_positive_weight=4., map_positive_weight=2.,
                      map_matching_cost="ordered", map_centroid_weight=0.,
                      map_bce_positive_max_distance=None, supervision_stats=None,
                      compare_map_bce_gate=False, scale_anchor_weight=0., map_use_meanfuser_settings=False,
                      focal=None, od_match_weights=(1., 1.), map_match_weights=(2., .5),
                      with_map_direction=False, heatmap_config=None):
    losses = {}
    if "od_boxes" in pred:
        boxes, scale = pred["od_boxes"].float(), pred["od_center_scale"].float()
        logits = pred["od_exist_logits"].float()
        existence = torch.zeros_like(logits)
        with torch.no_grad():
            supervised = (visible(xy_at_height(boxes[..., :2], .5), features) if focal is None
                          else torch.empty_like(existence, dtype=torch.bool))
        matches = []
        positive_weights = []
        references = []
        anchor_scales = []
        for i in range(len(boxes)):
            # Nominal-height coverage can differ from a labeled center's true-height coverage.
            unseen = targets["agent_labels"][i] & ~targets["agent_visible_mask"][i]
            ignored = targets["agent_states"][i, unseen]
            eligible = targets["agent_visible_mask"][i]
            gt = targets["agent_states"][i, eligible]
            with torch.no_grad():
                if focal is None:
                    supervised[i] &= (torch.cdist(boxes[i, :, :2], ignored[:, :2]) > 2.).all(dim=1)
                else:
                    supervised[i] = od_background_mask(boxes[i, :, :2], gt, ignored)
            queries, indices = match_od_boxes(logits[i], boxes[i], gt, focal=focal,
                                              class_weight=od_match_weights[0], center_weight=od_match_weights[1])
            existence[i, queries] = 1
            matches.append((boxes[i, queries], scale[i, queries], gt[indices]))
            if heatmap_config is not None:
                corridor = in_corridor(gt[indices, :2], heatmap_config.od_corridor)
                positive_weights.append((queries, torch.where(corridor, heatmap_config.corridor_pos_weight, 1.)))
            if scale_anchor_weight:
                references.append(targets["od_reference_scale"][i, eligible][indices])
                anchor_scales.append(scale[i, queries])
        mu, scale, gt = map(torch.cat, zip(*matches))
        count = max(len(gt), 1)
        center_error = (mu[:, :2] - gt[:, :2]).abs()
        element_weight = None
        if heatmap_config is not None:
            road = drivable_at(targets["bev_semantic_map"], boxes[..., :2].detach(), heatmap_config.bev_bounds)
            element_weight = torch.where(road & ~existence.bool(), heatmap_config.drivable_fp_weight, 1.)
            # Scatter by match order; boolean indexing would sort within each frame.
            for i, (queries, weight) in enumerate(positive_weights):
                element_weight[i, queries] = weight
            center_error = center_error * torch.cat([weight for _, weight in positive_weights])[:, None]
        losses.update(
            od_exist_loss=(existence_bce(logits, existence, supervised, od_positive_weight) if focal is None
                           else normalized_focal_loss(logits, existence, supervised, *focal,
                                                      element_weight=element_weight)),
            od_center_nll=laplace_nll(mu[:, :2], scale, gt[:, :2]).sum() / (2 * count),
            od_center_l1=center_error.sum() / (2 * count),
            od_size_loss=(mu[:, 3:] - gt[:, 3:]).abs().sum() / (2 * count),
            od_heading_loss=(1 - (mu[:, 2] - gt[:, 2]).cos()).sum() / count,
        )
        if scale_anchor_weight:
            penalty = scale_shrink_penalty(torch.cat(anchor_scales), torch.cat(references))
            losses["od_scale_anchor_loss"] = scale_anchor_weight * penalty.sum() / (2 * count)
    if "road_boundary_mu" in pred:
        if map_use_meanfuser_settings:
            result = road_boundary_losses(
                pred, targets, map_positive_weight, focal=focal, class_weight=map_match_weights[0],
                point_weight=map_match_weights[1], with_direction=with_map_direction,
            )
            losses.update(zip(("map_exist_loss", "map_point_l1", "map_point_nll", "map_dir_loss"), result))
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
        for i in range(len(mu)):
            mask = targets["road_boundary_point_visible_mask"][i]
            instances = mask.any(dim=-1)
            gt = targets["road_boundary_points"][i, instances]
            queries, matched, points, point_mask, reverse = match_boundaries(
                mu[i], gt, mask[instances], map_matching_cost, return_reverse=True)
            if scale_anchor_weight:
                reference = targets["map_reference_scale"][i, instances][matched]
                references.append(torch.where(reverse[:, None, None], reference.flip(1), reference))
                anchor_scales.append(scale[i, queries])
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
            map_point_l1=masked_mean((mu - gt).abs(), point_mask[..., None]),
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
