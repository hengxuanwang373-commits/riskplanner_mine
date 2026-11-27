"""One-to-one, center-distance-gated metrics for BEV vehicle boxes."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from navsim.agents.meanfuser.od_camera_fov import centers_in_view


GATES = (1.0, 2.0)
SCORE_THRESHOLDS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
DISTANCE_GROUPS = ("all", "[0,10)", "[10,20)", "[20,+inf)")


def center_distances(boxes, targets):
    delta = boxes[:, None, :2] - targets[None, :, :2]
    return np.hypot(delta[..., 0], delta[..., 1])


def gated_assignment(distances, gate):
    """Maximize the number of pairs within gate, then minimize their total distance."""
    max_matches = min(distances.shape)
    if not max_matches:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    eligible = distances <= gate
    # Even trading all valid edges for zero-cost ones cannot make up for one invalid edge.
    costs = np.where(eligible, distances, (max_matches + 1) * gate)
    pred, gt = linear_sum_assignment(costs)
    valid = eligible[pred, gt]
    return pred[valid], gt[valid]


def rotated_bev_iou(boxes, targets):
    """Exact polygon IoU for corresponding pairs of oriented BEV boxes."""
    import shapely
    import torch
    from navsim.agents.meanfuser.od_head import box_keypoints

    pred_polygon = shapely.polygons(box_keypoints(torch.as_tensor(boxes))[:, 1:].numpy())
    gt_polygon = shapely.polygons(box_keypoints(torch.as_tensor(targets))[:, 1:].numpy())
    intersection = shapely.area(shapely.intersection(pred_polygon, gt_polygon))
    union = shapely.area(pred_polygon) + shapely.area(gt_polygon) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def matched_bev_iou(boxes, scores, targets, gt_in_view, projection, bounds, threshold=0.5):
    pred_keep = centers_in_view(boxes[..., :2], projection, bounds) & (scores >= threshold)
    pred_pairs = [[] for _ in GATES]
    gt_pairs = [[] for _ in GATES]
    for pred_boxes, gt_boxes, keep_pred, keep_gt in zip(boxes, targets, pred_keep, gt_in_view):
        pred_boxes, gt_boxes = pred_boxes[keep_pred], gt_boxes[keep_gt]
        distances = center_distances(pred_boxes, gt_boxes)
        for i, gate in enumerate(GATES):
            pred, gt = gated_assignment(distances, gate)
            pred_pairs[i].append(pred_boxes[pred])
            gt_pairs[i].append(gt_boxes[gt])
    result = {}
    for gate, pred, gt in zip(GATES, pred_pairs, gt_pairs):
        paired_boxes, paired_targets = np.concatenate(pred), np.concatenate(gt)
        result[str(gate)] = {
            "pairs": len(paired_boxes),
            "mean_iou": float(rotated_bev_iou(paired_boxes, paired_targets).mean()) if len(paired_boxes) else None,
        }
    return result


def _stats(counts):
    tp, fp, fn, error_sum = map(float, counts)
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "mean_center_error_m": error_sum / tp if tp else None,
    }


def evaluate_boxes(boxes, scores, targets, gt_valid, gt_in_view, projection, bounds, *,
                   thresholds=SCORE_THRESHOLDS, partitions=("in_view", "out_of_view"), by_distance=True):
    """Score each view partition independently under identical center inclusion rules."""
    pred_in_view = centers_in_view(boxes[..., :2], projection, bounds)
    pred_in_bounds = ((boxes[..., :2] >= bounds[:2]) & (boxes[..., :2] <= bounds[2:])).all(axis=-1)
    stats = np.zeros((len(partitions), len(thresholds), len(GATES), len(DISTANCE_GROUPS), 4), dtype=np.float64)
    pred_bins = np.digitize(np.linalg.norm(boxes[..., :2], axis=-1), (10, 20))
    gt_bins = np.digitize(np.linalg.norm(targets[..., :2], axis=-1), (10, 20))
    for vi, view in enumerate(partitions):
        inside = view == "in_view"
        pred_mask = (pred_in_view == inside) & pred_in_bounds
        gt_mask = (gt_in_view == inside) & gt_valid
        for i, (scene_pred_mask, scene_gt_mask) in enumerate(zip(pred_mask, gt_mask)):
            gt_ids = np.flatnonzero(scene_gt_mask)
            pred_ids = np.flatnonzero(scene_pred_mask)
            distances = center_distances(boxes[i, pred_ids], targets[i, gt_ids])
            local_scores = scores[i, pred_ids]
            truth_bins = gt_bins[i, gt_ids]
            for ti, threshold in enumerate(thresholds):
                above = local_scores >= threshold
                kept_distances = distances[above]
                kept_bins = pred_bins[i, pred_ids[above]]
                for gi, gate in enumerate(GATES):
                    pred, gt = gated_assignment(kept_distances, gate)
                    error = kept_distances[pred, gt]
                    stats[vi, ti, gi, 0] += (len(gt), len(kept_bins) - len(pred), len(gt_ids) - len(gt), error.sum())
                    if by_distance:
                        gt_tp_bins = truth_bins[gt]
                        n_tp = np.bincount(gt_tp_bins, minlength=3)
                        n_fp = np.bincount(kept_bins, minlength=3) - np.bincount(kept_bins[pred], minlength=3)
                        n_fn = np.bincount(truth_bins, minlength=3) - n_tp
                        err = np.bincount(gt_tp_bins, weights=error, minlength=3)
                        stats[vi, ti, gi, 1:] += np.column_stack((n_tp, n_fp, n_fn, err))
    groups = DISTANCE_GROUPS if by_distance else DISTANCE_GROUPS[:1]
    return {
        view: {
            str(threshold): {
                str(gate): {group: _stats(stats[vi, ti, gi, ri]) for ri, group in enumerate(groups)}
                for gi, gate in enumerate(GATES)
            }
            for ti, threshold in enumerate(thresholds)
        }
        for vi, view in enumerate(partitions)
    }
