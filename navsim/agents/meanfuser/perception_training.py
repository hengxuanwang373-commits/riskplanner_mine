import math

from torch.optim.lr_scheduler import LRScheduler


def nll_warmup_multiplier(enabled: bool, epoch_progress: float, warmup_epochs: int = 2) -> float:
    return min(1.0, max(0.0, epoch_progress - warmup_epochs)) if enabled else 1.0


class WarmupCosLR(LRScheduler):
    """Linearly warm up each group's own LR, then decay to the common floor."""

    def __init__(self, optimizer, min_lr, total_steps, warmup_steps):
        self.min_lr = min_lr
        self.total_steps = max(1, total_steps)
        self.warmup_steps = min(warmup_steps, self.total_steps)
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_steps:
            return [lr * (step + 1) / self.warmup_steps for lr in self.base_lrs]
        decay_steps = max(1, self.total_steps - self.warmup_steps - 1)
        progress = min(1.0, (step - self.warmup_steps) / decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            min(self.min_lr, lr) + (lr - min(self.min_lr, lr)) * cosine
            for lr in self.base_lrs
        ]


def perception_parameter_groups(named_parameters, scale_prefixes, scale_lr, scale_weight_decay):
    base_params, scale_params = [], []
    for name, parameter in named_parameters:
        if parameter.requires_grad:
            (scale_params if name.startswith(scale_prefixes) else base_params).append(parameter)
    groups = [{"params": base_params}]
    if scale_params:
        groups.append({"params": scale_params, "lr": scale_lr, "weight_decay": scale_weight_decay})
    return groups
