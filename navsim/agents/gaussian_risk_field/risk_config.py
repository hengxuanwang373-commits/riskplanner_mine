"""Configuration for calibrated risk fields and READ planning."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass
class GaussianRiskFieldConfig:
    perception_checkpoint: str = (
        "logs/1203/heatmap_od/20261203_170026_cam6_ddp4_10e_rerun.5nzlP5/"
        "checkpoints/epoch05-step3810.ckpt"
    )
    calibration_json: Optional[str] = None
    platt_a: float = 1.0
    platt_b: float = 0.0
    laplace_alpha: float = 1.0
    laplace_alpha_le_15m: Optional[float] = None
    laplace_alpha_gt_15m: Optional[float] = None
    use_distance_bin_scale: bool = True
    nms_radius_m: float = 1.5
    calibration_overrides: Optional[Dict[str, Optional[float]]] = None
    min_od_prob: float = 0.05
    min_od_scale: float = 0.3
    max_od_scale: float = 10.0

    bev_bounds: Tuple[float, float, float, float] = (-32.0, -32.0, 32.0, 32.0)
    risk_grid_shape: Tuple[int, int] = (128, 128)
    horizon_steps: int = 8
    dt: float = 0.5
    future_timestamp_tolerance_s: float = 0.2
    require_full_horizon: bool = True
    max_future_agents: int = 128
    body_lon_scale: float = 0.65
    body_lat_scale: float = 0.65
    safety_margin_m: float = 0.5
    covariance_epsilon: float = 1e-4
    uncertainty_var_weight: float = 1.0
    static_sigmas_m: Tuple[float, ...] = (0.5, 1.25, 2.5)
    static_sigma_weights: Tuple[float, ...] = (0.50, 0.30, 0.20)
    static_barrier_weight: float = 1.25
    vru_sigma_m: float = 0.75

    d_model: int = 128
    num_heads: int = 8
    num_proposals: int = 8
    refine_steps: int = 3
    refine_step_size: float = 0.35
    max_refine_shift_m: float = 2.5
    refine_risk_weight: float = 1.0
    refine_smooth_weight: float = 0.03
    refine_trust_weight: float = 0.02
    ego_circle_offsets_m: Tuple[float, ...] = (-1.1, 0.0, 1.1)
    ego_circle_radius_m: float = 1.0

    match_radius_m: float = 2.0
    safe_risk_threshold: float = 0.10
    ranking_margin: float = 0.10
    static_loss_weight: float = 1.0
    dynamic_loss_weight: float = 2.0
    motion_loss_weight: float = 0.5
    sparsity_loss_weight: float = 0.5
    demo_loss_weight: float = 0.2
    ranking_loss_weight: float = 0.2
    smooth_loss_weight: float = 0.05
    traj_wta_loss_weight: float = 1.0
    traj_refined_loss_weight: float = 1.0
    mode_loss_weight: float = 0.2
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-2
    warmup_epochs: float = 1.0

    def __post_init__(self):
        if any(not math.isfinite(value) for value in self.bev_bounds):
            raise ValueError("BEV bounds must be finite")
        xmin, ymin, xmax, ymax = self.bev_bounds
        if xmin >= xmax or ymin >= ymax or min(self.risk_grid_shape) < 2:
            raise ValueError("BEV bounds and grid size must define a nonempty grid")
        if min(self.horizon_steps, self.num_heads, self.d_model, self.num_proposals, self.max_future_agents) < 1:
            raise ValueError("Horizon, network dimensions and future agent capacity must be positive")
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if not self.static_sigmas_m or len(self.static_sigmas_m) != len(self.static_sigma_weights):
            raise ValueError("Provide one weight per static Gaussian scale")
        if any(weight < 0 or not math.isfinite(weight) for weight in self.static_sigma_weights) or not sum(
            self.static_sigma_weights
        ):
            raise ValueError("Static Gaussian weights must be nonnegative with positive sum")
        positive = (*self.static_sigmas_m, self.vru_sigma_m, self.dt, self.future_timestamp_tolerance_s,
                    self.covariance_epsilon, self.min_od_scale, self.max_od_scale, self.ego_circle_radius_m,
                    self.match_radius_m, self.lr)
        if not all(math.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Gaussian scales, timing, radii and lr must be finite and positive")
        if not 0 <= self.min_od_prob <= 1 or not 0 <= self.safe_risk_threshold <= 1:
            raise ValueError("Risk and probability thresholds must be in [0, 1]")
        if self.min_od_scale > self.max_od_scale or not 0 <= self.min_lr <= self.lr:
            raise ValueError("Check OD scale and learning-rate intervals")
        nonnegative = (self.body_lon_scale, self.body_lat_scale, self.safety_margin_m, self.uncertainty_var_weight,
                       self.refine_steps, self.refine_step_size, self.max_refine_shift_m, self.warmup_epochs)
        if not all(math.isfinite(value) and value >= 0 for value in nonnegative) or not self.ego_circle_offsets_m:
            raise ValueError("Invalid covariance or refinement settings")

    def od_calibration(self):
        """Resolve fit parameters, supporting explicit overrides that equal fallback defaults."""
        fit = {}
        if self.calibration_json is not None:
            with Path(self.calibration_json).open() as stream:
                report = json.load(stream)
            fit = report["od"]["full_fit"] if "od" in report else report
        defaults = type(self).__dataclass_fields__
        result = {}
        for name in ("platt_a", "platt_b", "laplace_alpha", "laplace_alpha_le_15m",
                     "laplace_alpha_gt_15m", "nms_radius_m"):
            value = getattr(self, name)
            result[name] = fit.get(name, value) if value == defaults[name].default else value
        overrides = self.calibration_overrides or {}
        if overrides.keys() - result.keys():
            raise ValueError(f"Unknown calibration overrides: {sorted(overrides.keys() - result.keys())}")
        result.update(overrides)
        for name, value in result.items():
            if value is None and name in ("laplace_alpha_le_15m", "laplace_alpha_gt_15m"):
                continue
            if value is None or not math.isfinite(value):
                raise ValueError(f"OD calibration {name} must be finite")
            if name.startswith("laplace_alpha") and value <= 0:
                raise ValueError(f"OD calibration {name} must be positive")
        return result
