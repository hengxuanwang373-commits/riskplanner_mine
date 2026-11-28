"""Validation metrics from confidence-filtered, distance-gated one-to-one matches."""

from collections import defaultdict
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from navsim.agents.meanfuser.od_head import match_od_boxes

from .camera_geometry import visible, xy_at_height
from .losses import laplace_nll, match_boundaries


SECTORS = ("front", "left", "rear", "right")
SCALE_EDGES = (0., .25, .5, 1., 2., 4., float("inf"))
COVERAGES = (.5, .8, .9, .95)


def sectors(xy):
    angle = torch.atan2(xy[..., 1], xy[..., 0])
    return ((angle + math.pi / 4) / (math.pi / 2)).floor().long() % 4


def assignments(cost, radius):
    if not cost.numel():
        return np.empty(0, int), np.empty(0, int)
    valid = cost <= radius
    penalized = cost.masked_fill(~valid, radius * (min(cost.shape) + 1) + 1)
    qi, ti = linear_sum_assignment(penalized.numpy())
    keep = valid[qi, ti].numpy()
    return qi[keep], ti[keep]


class PerceptionMetrics:
    def __init__(self, confidence=.5, od_distance=2., map_distance=2., map_positive_weight=4.):
        self.confidence = confidence
        self.od_distance = od_distance
        self.map_distance = map_distance
        self.map_positive_weight = map_positive_weight
        self.stats = defaultdict(lambda: defaultdict(float))
        self.calibration = defaultdict(lambda: defaultdict(float))

    def _record(self, task, region, predicted_centers, gt_centers, qi, ti, mu, scale, gt, mask):
        pred_sector, gt_sector = sectors(predicted_centers), sectors(gt_centers)
        for index, label in enumerate(("all", *SECTORS), start=-1):
            stats = self.stats[f"{task}/{region}/{label}"]
            if index == -1:
                stats["pred"] += len(pred_sector)
                stats["gt"] += len(gt_sector)
                stats["tp_pred"] += len(qi)
                stats["tp_gt"] += len(ti)
            else:
                stats["pred"] += int((pred_sector == index).sum())
                stats["gt"] += int((gt_sector == index).sum())
                stats["tp_pred"] += int((pred_sector[qi] == index).sum())
                stats["tp_gt"] += int((gt_sector[ti] == index).sum())
        self._record_uncertainty(self.stats, task, region, mu, scale, gt, mask)

    def _record_uncertainty(self, totals, task, region, mu, scale, gt, mask):
        error = (mu - gt).abs()
        nll = laplace_nll(mu, scale, gt)
        point_sector = sectors(gt)
        for index, label in enumerate(("all", *SECTORS), start=-1):
            stats = totals[f"{task}/{region}/{label}"]
            use = mask if index == -1 else mask & (point_sector == index)
            errors, scales = error[use].flatten(), scale[use].flatten()
            stats["coordinates"] += len(errors)
            stats["error"] += float(errors.sum())
            stats["nll"] += float(nll[use].sum())
            for level in COVERAGES:
                stats[f"covered_{level}"] += int((errors <= -scales * math.log1p(-level)).sum())
            for lower, upper in zip(SCALE_EDGES, SCALE_EDGES[1:]):
                subset = (scales >= lower) & (scales < upper)
                stats[f"count_{lower}"] += int(subset.sum())
                stats[f"error_{lower}"] += float(errors[subset].sum())
                stats[f"scale_{lower}"] += float(scales[subset].sum())
            for name, values in (("b", scales), ("b2", scales.square()), ("e2", errors.square()),
                                 ("be", scales * errors)):
                stats[name] += float(values.sum())

    def _record_existence(self, task, region, logits, predicted, gt, query, target, supervised, weight):
        existence = torch.zeros_like(logits)
        existence[query] = 1.
        supervised = supervised | existence.bool()
        location = predicted.clone()
        location[query] = gt[target]
        location_sector = sectors(location)
        loss = F.binary_cross_entropy_with_logits(logits, existence, reduction="none",
                                                  pos_weight=logits.new_tensor(weight))
        for index, label in enumerate(("all", *SECTORS), start=-1):
            use = supervised if index == -1 else supervised & (location_sector == index)
            stats = self.stats[f"{task}/{region}/{label}"]
            stats["exist_loss"] += float(loss[use].sum())
            stats["exist_queries"] += int(use.sum())

    @torch.no_grad()
    def update(self, features, targets, outputs):
        predictions = {key: value.detach().float().cpu() for key, value in outputs.items()
                       if key != "bev_feature"}
        targets = {key: value.cpu() for key, value in targets.items()}
        # Image contents are unnecessary for projection; only their dimensions are used.
        features = {key: value.cpu() if key != "images" else value for key, value in features.items()}
        for region in ("full", "observable"):
            observable = region == "observable"
            if "od_boxes" in predictions:
                boxes = predictions["od_boxes"]
                mu, logits = boxes[..., :2], predictions["od_exist_logits"]
                gt_keep = targets["agent_visible_mask"] if observable else targets["agent_labels"]
                coverage = visible(xy_at_height(mu, .5), features) if observable else torch.ones_like(logits).bool()
                for i in range(len(mu)):
                    gt_boxes = targets["agent_states"][i, gt_keep[i]]
                    query, target = match_od_boxes(logits[i], boxes[i], gt_boxes)
                    supervised = coverage[i]
                    if observable:
                        unseen = targets["agent_labels"][i] & ~gt_keep[i]
                        ignored = targets["agent_states"][i, unseen, :2]
                        supervised = supervised & (torch.cdist(mu[i], ignored) > 2.).all(dim=1)
                    gt = gt_boxes[:, :2]
                    self._record_uncertainty(self.calibration, "od", region, mu[i, query],
                                             predictions["od_center_scale"][i, query], gt[target],
                                             torch.ones(len(query), dtype=torch.bool))
                    self._record_existence("od", region, logits[i], mu[i], gt, query, target, supervised, 4.)
                    keep = (logits[i].sigmoid() >= self.confidence) & coverage[i]
                    points, scales = mu[i, keep], predictions["od_center_scale"][i, keep]
                    qi, ti = assignments(torch.cdist(points, gt), self.od_distance)
                    self._record("od", region, points, gt, qi, ti, points[qi], scales[qi], gt[ti],
                                 torch.ones(len(qi), dtype=torch.bool))
            if "road_boundary_mu" in predictions:
                mu, logits = predictions["road_boundary_mu"], predictions["road_boundary_exist_logits"]
                mask = targets["road_boundary_point_visible_mask"] if observable else (
                    targets["road_boundary_valid_mask"][..., None].expand_as(
                        targets["road_boundary_point_visible_mask"]))
                if observable:
                    coverage = visible(xy_at_height(mu.flatten(1, 2), 0.), features).reshape(mu.shape[:3])
                else:
                    coverage = torch.ones(mu.shape[:3], dtype=torch.bool)
                predicted_centers = ((mu * coverage[..., None]).sum(2) /
                                     coverage.sum(2, keepdim=True).clamp_min(1))
                for i in range(len(mu)):
                    valid = mask[i].any(-1)
                    gt, point_mask = targets["road_boundary_points"][i, valid], mask[i, valid]
                    gt_centers = (gt * point_mask[..., None]).sum(1) / point_mask.sum(1, keepdim=True)
                    query, target, ordered, ordered_mask = match_boundaries(mu[i], gt, point_mask)
                    self._record_uncertainty(self.calibration, "map", region, mu[i, query],
                                             predictions["road_boundary_scale"][i, query], ordered, ordered_mask)
                    supervised = coverage[i].any(-1)
                    self._record_existence("map", region, logits[i], predicted_centers[i], gt_centers,
                                           query, target, supervised, self.map_positive_weight)
                    keep = (logits[i].sigmoid() >= self.confidence) & supervised
                    points, scales = mu[i, keep], predictions["road_boundary_scale"][i, keep]
                    forward = ((points[:, None] - gt).norm(dim=-1) * point_mask).sum(-1) / point_mask.sum(-1)
                    backward = ((points[:, None] - gt.flip(1)).norm(dim=-1) *
                                point_mask.flip(1)).sum(-1) / point_mask.sum(-1)
                    qi, ti = assignments(torch.minimum(forward, backward), self.map_distance)
                    reverse = backward[qi, ti] < forward[qi, ti]
                    matched = torch.where(reverse[:, None, None], gt[ti].flip(1), gt[ti])
                    matched_mask = torch.where(reverse[:, None], point_mask[ti].flip(1), point_mask[ti])
                    self._record("map", region, predicted_centers[i, keep], gt_centers,
                                 qi, ti, points[qi], scales[qi], matched, matched_mask)

    def report(self):
        result = {}
        for label, stats in self.stats.items():
            p = stats["tp_pred"] / stats["pred"] if stats["pred"] else None
            r = stats["tp_gt"] / stats["gt"] if stats["gt"] else None
            f1 = None
            if stats["pred"] or stats["gt"]:
                precision, recall = p or 0., r or 0.
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
            row = dict(precision=p, recall=r, f1=f1, predicted=int(stats["pred"]), gt=int(stats["gt"]),
                       existence_loss=stats["exist_loss"] / stats["exist_queries"]
                       if stats["exist_queries"] else None)
            row.update(self._uncertainty_report(stats))
            row["ungated_calibration"] = self._uncertainty_report(self.calibration[label])
            result[label] = row
        return result

    @staticmethod
    def _uncertainty_report(stats):
        count = stats["coordinates"]
        row = dict(matched_coordinates=int(count), mae=stats["error"] / count if count else None,
                   nll=stats["nll"] / count if count else None)
        variance_product = ((stats["b2"] * count - stats["b"] ** 2) *
                            (stats["e2"] * count - stats["error"] ** 2))
        row["scale_error_pearson"] = ((stats["be"] * count - stats["b"] * stats["error"]) /
                                      math.sqrt(variance_product)) if variance_product > 0 else None
        row["coverage"] = {str(level): stats[f"covered_{level}"] / count if count else None
                           for level in COVERAGES}
        row["scale_bins"] = {}
        for lower, upper in zip(SCALE_EDGES, SCALE_EDGES[1:]):
            n = stats[f"count_{lower}"]
            row["scale_bins"][f"{lower}-{upper}"] = dict(
                count=int(n), mae=stats[f"error_{lower}"] / n if n else None,
                mean_scale=stats[f"scale_{lower}"] / n if n else None)
        return row
