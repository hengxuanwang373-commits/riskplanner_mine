"""Option 2A configuration and frozen inputs."""

from dataclasses import dataclass
from pathlib import Path

from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig

ROOT = Path(__file__).resolve().parents[3]
DAY = ROOT / "logs/1208"
DATASET_ROOT = ROOT.parent / "dataset"
CACHE_3CAM = DAY / "dual_branch_3cam_cache"
CACHE_6CAM = ROOT / "logs/1207/frozen_full_perception_cache"
NAVTEST_FEATURES = ROOT / "test/2026-11-24_17-57-46/cache/navtest_v1_feature_cache"
MEANFUSER = ROOT / "exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt"
MEANFUSER_CONFIG = ROOT / "navsim/planning/script/config/common/agent/meanfuser_agent.yaml"
NOISE = ROOT / "tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl"
PERCEPTION = ROOT / "logs/1207/perception_full_trainval_8e/checkpoints/best_full_perception.ckpt"
PERCEPTION_STATE_SHA256 = "ae528e40263a989a61c05b35d8ba875c3d0cb74c7afff81e16b2ba7534627619"
CALIBRATION = ROOT / "logs/1207/calibration/full_perception_calibration.json"
READ = ROOT / "logs/1207/ablation_full_perception_m3_m0/M3/checkpoints/best.ckpt"
VARIANTS = ("M0_2A", "M1_2A", "M2_2A", "M3_2A")


@dataclass
class DualBranchConfig(GaussianRiskFieldConfig):
    variant: str = "M0_2A"
    perception_checkpoint: str = str(PERCEPTION)
    calibration_json: str = str(CALIBRATION)
    meanfuser_checkpoint: str = str(MEANFUSER)
    read_checkpoint: str = str(READ)
    arm_loss_weight: float = 2.0
    meanflow_loss_weight: float = 7.0
    read_field_loss_weight: float = 0.5
    arm_risk_loss_weight: float = 0.0
    mf_risk_loss_weight: float = 0.0
    weight_decay: float = 1e-4
    warmup_epochs: float = 0.5
    max_grad_norm: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown Option 2A variant: {self.variant}")
        if self.arm_risk_loss_weight != 0 or self.mf_risk_loss_weight != 0:
            raise ValueError("Option 2A requires both trajectory risk-loss weights to be zero")
        if (self.d_model, self.horizon_steps, self.num_proposals, self.num_heads) != (128, 8, 8, 8):
            raise ValueError("Option 2A requires the official MeanFuser dimensions")
        if tuple(self.bev_bounds) != (-32., -32., 32., 32.) or tuple(self.risk_grid_shape) != (128, 128):
            raise ValueError("Option 2A requires the native perception bounds and 128x128 risk grid")

    @property
    def use_uncertainty(self):
        return self.variant != "M0_2A"

    @property
    def use_risk(self):
        return self.variant in ("M2_2A", "M3_2A")

    @property
    def use_read(self):
        return self.variant == "M3_2A"
