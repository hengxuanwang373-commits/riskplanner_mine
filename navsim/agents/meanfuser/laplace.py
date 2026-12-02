import math
import warnings

import torch
from torch import nn


class LaplaceScaleHead(nn.Sequential):
    """Predict a bounded per-axis Laplace scale from detached features."""

    def __init__(self, width, min_scale, max_scale):
        if not 0 < min_scale <= max_scale < math.inf:
            raise ValueError("Require finite bounds with 0 < min_scale <= max_scale")
        hidden = min(width, 64)
        super().__init__(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.reinitialized_from_legacy = False
        nn.init.zeros_(self[-1].bias)

    def forward(self, features):
        raw_scale = super().forward(features.detach()).float()
        log_scale = raw_scale.clamp(min=math.log(self.min_scale), max=math.log(self.max_scale))
        # Guard against rounding outside the configured bounds after exp in FP32.
        return log_scale.exp().clamp(min=self.min_scale, max=self.max_scale)


def reset_legacy_scale_head(state_dict, prefix, scale_name, head, *legacy_names):
    """Warm-start geometry while initializing the new log-scale MLP from scratch."""
    found = False
    for name in legacy_names:
        for parameter in ("weight", "bias"):
            found |= state_dict.pop(f"{prefix}{name}.{parameter}", None) is not None
    if found and head is not None:
        head.reinitialized_from_legacy = True
        warnings.warn(f"Initialized {prefix}{scale_name} afresh for the log-scale parameterization.", stacklevel=2)
        for name, value in head.state_dict().items():
            state_dict.setdefault(f"{prefix}{scale_name}.{name}", value)
