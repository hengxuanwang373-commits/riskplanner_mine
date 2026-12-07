"""Configuration for the four nested camera-only planning ablations."""

from dataclasses import dataclass
from typing import Optional

from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig


@dataclass
class RiskPlannerConfig(GaussianRiskFieldConfig):
    variant: str = "M0"
    use_uncertainty_tokens: bool = False
    use_gaussian_risk_field: bool = False
    use_read_loss: bool = False

    calibration_json: Optional[str] = "logs/1205/calibration/epoch05_calibration.json"
    meanfuser_pretrained_checkpoint: str = "exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt"
    read_risk_pretrained_checkpoint: Optional[str] = None
    warm_start_meanfuser: bool = True
    warm_start_read_head: bool = False

    lr: float = 2.5e-4
    pretrained_lr: float = 1e-4
    meanflow_loss_weight: float = 7.0
    arm_loss_weight: float = 2.0
    read_field_loss_weight: float = 0.5
    arm_risk_loss_weight: float = 0.05
    mf_risk_loss_weight: float = 0.04
    kinematic_loss_weight: float = 0.0
    risk_clearance_threshold: float = 0.28
    expert_risk_margin: float = 0.03
    violation_huber_beta: float = 0.05
    risk_warmup_start_epoch: float = 1.0
    risk_warmup_end_epoch: float = 2.0
    expert_safe_threshold: float = 0.35
    unsafe_expert_weight: float = 0.25
    max_grad_norm: float = 10.0

    # Keep accepting these keys from checkpoints saved with the old risk loss.
    expert_risk_floor: float = 0.12
    excess_softness: float = 0.04
    peak_temperature: float = 0.10

    def __post_init__(self):
        super().__post_init__()
        if self.variant not in ("M0", "M1", "M2", "M3"):
            raise ValueError(f"Unknown RiskPlanner variant: {self.variant}")
        if self.use_gaussian_risk_field and not self.use_uncertainty_tokens:
            raise ValueError("Gaussian risk fields require calibrated uncertainty")
        if self.use_read_loss and not self.use_gaussian_risk_field:
            raise ValueError("READ supervision requires a Gaussian risk field")
        if (self.d_model, self.horizon_steps, self.num_proposals, self.num_heads) != (128, 8, 8, 8):
            raise ValueError("The MeanFuser checkpoint requires 128 dimensions, 8 steps, proposals and heads")
        if tuple(self.bev_bounds) != (-32.0, -32.0, 32.0, 32.0) or tuple(self.risk_grid_shape) != (128, 128):
            raise ValueError("RiskPlanner requires the frozen perception BEV frame and 128×128 risk grid")
        if not all(value > 0 for value in (self.pretrained_lr, self.violation_huber_beta, self.max_grad_norm)):
            raise ValueError("pretrained_lr, violation_huber_beta, and max_grad_norm must be positive")
        if not self.kinematic_loss_weight >= 0:
            raise ValueError("kinematic_loss_weight must be nonnegative")
        if not 0 <= self.risk_warmup_start_epoch <= self.risk_warmup_end_epoch:
            raise ValueError("Risk warmup epochs must satisfy 0 <= start <= end")

    @classmethod
    def for_variant(cls, variant: str, **overrides):
        variants = {"M0": (False, False, False), "M1": (True, False, False),
                    "M2": (True, True, False), "M3": (True, True, True)}
        variant = variant.upper()
        if variant not in variants:
            raise ValueError(f"Unknown RiskPlanner variant: {variant}")
        uncertainty, gaussian, read = variants[variant]
        settings = dict(use_uncertainty_tokens=uncertainty, use_gaussian_risk_field=gaussian,
                        use_read_loss=read)
        return cls(variant=variant, **{**settings, **overrides})
