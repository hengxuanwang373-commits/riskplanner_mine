"""Order-equivalent, visibility-aware matching for vector Map targets."""

from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from navsim.agents.meanfuser.focal import focal_assignment_cost, normalized_focal_loss

from .losses import laplace_nll, masked_mean
from .map_bev_geometry import boundary_heatmap, boundary_heatmap_loss


def boundary_closure(points):
    gap = (points[..., 0, :] - points[..., -1, :]).norm(dim=-1)
    return gap <= 2.5, gap <= 1e-4


@torch.no_grad()
def equivalent_boundary_distances(mu, gt, mask, *, p=2, closure=None):
    """Return best distances and point indices per prediction/GT pair.

    An explicitly repeated endpoint is regenerated after shifting the unique
    vertices. Otherwise a cyclic shift uses all vertices of a near-closed line.
    """
    points = gt.shape[-2]
    sequence = torch.arange(points, device=gt.device)
    open_orders = torch.stack((sequence, sequence.flip(0)))

    def best(candidates, valid, orders):
        ordered = candidates[:, orders]
        ordered_mask = valid[:, orders]
        delta = mu[:, None, None] - ordered
        distance = (delta.norm(p=p, dim=-1) * ordered_mask).sum(-1) / ordered_mask.sum(-1).clamp_min(1)
        cost, order = distance.min(dim=-1)
        return cost, orders[order]

    if not len(gt) or not len(mu):
        return mu.new_empty(len(mu), len(gt)), sequence.expand(len(mu), len(gt), points)

    closed, repeated = boundary_closure(gt) if closure is None else closure
    cost, orders = best(gt, mask, open_orders)
    for use, distinct in ((closed & ~repeated, points), (repeated, points - 1)):
        indices = use.nonzero().flatten()
        if indices.numel() == 0 or distinct < 2:
            continue
        starts = torch.arange(distinct, device=gt.device)[:, None]
        cyclic = torch.cat(((starts + sequence) % distinct, (starts - sequence) % distinct))
        cost[:, indices], orders[:, indices] = best(gt[indices], mask[indices], cyclic)
    return cost, orders


@torch.no_grad()
def match_map_boundaries(mu, gt, mask, logits, config, closure=None):
    distance, orders = equivalent_boundary_distances(mu, gt, mask, p=1, closure=closure)
    focal_cost = focal_assignment_cost(logits, config.focal_alpha, config.focal_gamma)
    cost = config.map_match_point_weight * distance + config.map_match_class_weight * focal_cost[:, None]
    query, target = linear_sum_assignment(cost.cpu().numpy())
    query = torch.as_tensor(query, device=mu.device)
    target = torch.as_tensor(target, device=mu.device)
    order = orders[query, target]
    return query, gt[target[:, None], order], mask[target[:, None], order]


def map_only_losses(prediction, config):
    points = prediction["_map_target_points"]
    visible = prediction["_map_target_visible"]
    labels = [mask.sum(-1) >= 2 for mask in visible]
    truth = [(xy[keep], mask[keep], (closed[keep], repeated[keep]))
             for xy, mask, closed, repeated, keep in zip(points, visible, *prediction["_map_closure"], labels)]
    logits = (*prediction["_map_aux_logits"].float(), prediction["road_boundary_exist_logits"].float())
    locations = (*prediction["_map_aux_points"].float(), prediction["road_boundary_mu"].float())
    losses = {}
    for layer, (logit, mu) in enumerate(zip(logits, locations)):
        existence = torch.zeros_like(logit)
        matches, queries = [], []
        for frame, (gt, mask, closure) in enumerate(truth):
            query, ordered, ordered_mask = match_map_boundaries(mu[frame], gt, mask, logit[frame], config, closure)
            existence[frame, query] = 1
            matches.append((mu[frame, query], ordered, ordered_mask))
            queries.append(query)
        pred, gt, mask = map(torch.cat, zip(*matches))
        pred_dir, gt_dir = pred.diff(dim=-2), gt.diff(dim=-2)
        direction_mask = mask[:, 1:] & mask[:, :-1] & (gt_dir.norm(dim=-1) >= 1e-3)
        direction_error = 1. - F.cosine_similarity(pred_dir, gt_dir, dim=-1, eps=1e-3).clamp(-1., 1.)
        layer_losses = {
            "map_exist_loss": config.focal_loss_weight * normalized_focal_loss(
                logit, existence, torch.ones_like(existence, dtype=torch.bool), config.focal_alpha, config.focal_gamma),
            "map_point_l1": masked_mean((pred - gt).abs(), mask[..., None]),
            "map_dir_loss": masked_mean(direction_error, direction_mask),
        }
        losses.update({f"{key}_layer{layer}": value for key, value in layer_losses.items()})
        if layer == len(logits) - 1:
            # Retain the legacy final-layer names for existing log consumers.
            losses.update(layer_losses)
            scale = torch.cat([frame[query] for frame, query in zip(prediction["road_boundary_scale"], queries)])
            losses["map_point_nll"] = masked_mean(laplace_nll(pred, scale.float(), gt), mask[..., None])
    heatmap_logits = prediction["map_boundary_heatmap_logits"]
    heatmap = boundary_heatmap(points, visible, heatmap_logits.shape[-2:])
    losses["map_boundary_heatmap_loss"] = boundary_heatmap_loss(heatmap_logits, heatmap)
    return losses
