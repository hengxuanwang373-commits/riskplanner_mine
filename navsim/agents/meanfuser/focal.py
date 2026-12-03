"""Binary sigmoid focal loss and its assignment cost."""

import torch
from torch import distributed as dist
from torch.nn import functional as F


def sigmoid_focal_loss(logits, labels, alpha, gamma):
    logits = logits.float()
    # Signed logits keep the modulation stable even at very confident predictions.
    signed = torch.where(labels.bool(), logits, -logits)
    weight = torch.where(labels.bool(), alpha, 1.0 - alpha)
    return weight * (-signed).sigmoid().pow(gamma) * F.softplus(-signed)


def focal_assignment_cost(logits, alpha, gamma):
    positive = sigmoid_focal_loss(logits, torch.ones_like(logits), alpha, gamma)
    negative = sigmoid_focal_loss(logits, torch.zeros_like(logits), alpha, gamma)
    return positive - negative


def normalized_focal_loss(logits, labels, supervised, alpha, gamma, *, element_weight=None):
    loss = sigmoid_focal_loss(logits, labels, alpha, gamma)
    if element_weight is not None:
        loss = loss * element_weight
    count = labels.sum()
    if dist.is_initialized():
        # DDP averages gradients, so use the mean positive count across ranks.
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        count /= dist.get_world_size()
    return loss.masked_fill(~(supervised | labels.bool()), 0.0).sum() / count.clamp_min(1.0)
