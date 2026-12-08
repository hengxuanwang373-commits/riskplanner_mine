"""Optimizer groups and planning metrics for heatmap OD training."""

import math

import torch

from .heatmap_od import drivable_at, in_corridor
from .metrics import assignments


FREEZE_EPOCHS = 2
LR_GROUPS = (
    ("resnet34", "backbone.image_encoder.", "image_lr", False),
    ("fusion", "backbone.", "bev_finetune_lr", False),
    ("bev_encoder", "bev_encoder.", "bev_finetune_lr", False),
    ("semantic_head", "semantic_head.", "image_lr", False),
    ("map_scale", "map_head.scale.", "image_lr", False),
    ("map_head", "map_head.", "image_lr", False),
    ("heatmap", "od_head.heatmap.", "lr", True),
    ("od_scale", "od_head.center_scale.", "scale_lr", True),
    ("od_head", "od_head.", "lr", True),
)
JOINT_LR_GROUPS = (
    ("resnet34", "backbone.image_encoder.", "image_lr"),
    ("fusion", "backbone.", "bev_finetune_lr"),
    ("bev_encoder", "bev_encoder.", "bev_finetune_lr"),
    ("od_scale", "od_head.center_scale.", "scale_lr"),
    ("map_scale", "map_head.scale.", "scale_lr"),
    ("od_head", "od_head.", "lr"),
    ("semantic_head", "semantic_head.", "lr"),
    ("map_head", "map_head.", "lr"),
)
THRESHOLDS = (.40, .50)


def scheduled_lr(step, steps_per_epoch, total_steps, peak, early, *, early_peak=1e-4, min_lr=5e-6):
    transition = FREEZE_EPOCHS * steps_per_epoch
    if step < transition:
        if not early:
            return 0.
        warmup = max(.5 * steps_per_epoch, 1.)
        return early_peak * min((step + 1) / warmup, 1.)
    fraction = min((step - transition) / max(total_steps - transition - 1, 1), 1.)
    return min_lr + (peak - min_lr) * (1 + math.cos(math.pi * fraction)) / 2


def staged_optimizer(model, steps_per_epoch, total_steps, config):
    groups = {name: {"name": name, "params": [], "lr": getattr(config, lr), "early": early}
              for name, _, lr, early in LR_GROUPS}
    for name, parameter in model.named_parameters():
        group = next(group for group, prefix, _, _ in LR_GROUPS if name.startswith(prefix))
        groups[group]["params"].append(parameter)
    optimizer = torch.optim.AdamW(list(groups.values()), weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [(lambda step, peak=peak, early=early:
                     scheduled_lr(step, steps_per_epoch, total_steps, peak, early,
                                  early_peak=config.lr, min_lr=config.min_lr) / peak)
                    for peak, early in ((group["lr"], group["early"]) for group in groups.values())],
    )
    return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def joint_heatmap_optimizer(model, steps_per_epoch, total_steps, config):
    groups = {
        name: {
            "name": name, "params": [], "lr": getattr(config, lr),
            "weight_decay": config.scale_weight_decay if lr == "scale_lr" else config.weight_decay,
        }
        for name, _, lr in JOINT_LR_GROUPS
    }
    for name, parameter in model.named_parameters():
        # Match specialized submodules before their enclosing backbone or head.
        group = next((group for group, prefix, _ in JOINT_LR_GROUPS if name.startswith(prefix)), None)
        if group is None:
            raise ValueError(f"No joint heatmap optimizer group for {name}")
        groups[group]["params"].append(parameter)

    assigned = [id(parameter) for group in groups.values() for parameter in group["params"]]
    if len(assigned) != len(set(assigned)) or set(assigned) != {id(p) for p in model.parameters()}:
        raise ValueError("Joint heatmap optimizer must assign every model parameter exactly once")
    model.requires_grad_(True)
    optimizer = torch.optim.AdamW(list(groups.values()))

    warmup_steps = max(int(round(config.lr_warmup_epochs * steps_per_epoch)), 1)
    decay_steps = max(total_steps - warmup_steps, 1)

    def lr_factor(step, peak):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        fraction = min((step - warmup_steps + 1) / decay_steps, 1.)
        floor = min(config.min_lr, peak) / peak
        return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [lambda step, peak=group["lr"]: lr_factor(step, peak) for group in groups.values()],
    )
    return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def apply_training_stage(model, optimizer, epoch):
    """DDP must wrap the all-trainable module before this per-epoch switch."""
    early = epoch < FREEZE_EPOCHS
    for group in optimizer.param_groups:
        trainable = not early or group["early"]
        for parameter in group["params"]:
            parameter.requires_grad_(trainable)
    for module in (model.backbone, model.bev_encoder, model.semantic_head, model.map_head):
        module.train(not early)


def od_nll_multiplier(epoch, batch_idx, batches):
    if epoch == 0:
        return 0.
    if epoch == 1:
        return batch_idx / max(batches - 1, 1) if batches > 1 else 1.
    return 1.


@torch.no_grad()
def planning_counts(targets, outputs, config):
    xy = outputs["od_boxes"][..., :2].float()
    road = drivable_at(targets["bev_semantic_map"], xy, config.bev_bounds).cpu()
    centers = xy.cpu()
    scores = outputs["od_exist_logits"].float().sigmoid().cpu()
    gt_centers = targets["agent_states"][..., :2].float().cpu()
    gt_visible = targets["agent_visible_mask"].cpu()
    counts = torch.zeros((len(THRESHOLDS), 5), dtype=torch.long)
    for pred, score, road_mask, gt, visible in zip(centers, scores, road, gt_centers, gt_visible):
        gt = gt[visible]
        corridor_gt = gt[in_corridor(gt, config.od_corridor)]
        corridor_pred = in_corridor(pred, config.od_corridor)
        for i, threshold in enumerate(THRESHOLDS):
            selected = score >= threshold
            retained = pred[selected]
            inside = pred[selected & corridor_pred]
            _, corridor_matches = assignments(torch.cdist(inside, corridor_gt), 2.)
            matched, _ = assignments(torch.cdist(retained, gt), 2.)
            false_positives = road_mask[selected].clone()
            false_positives[matched] = False
            counts[i] += counts.new_tensor((1, len(inside), len(corridor_gt), len(corridor_matches),
                                            int(false_positives.sum())))
    return counts
