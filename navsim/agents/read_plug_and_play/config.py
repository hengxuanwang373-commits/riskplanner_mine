from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[3]
DAY = REPO / "logs/1209"
OUTPUT = DAY / "read_plug_and_play_v1"
AUX = OUTPUT / "cache_aux"
FROZEN_CACHE = REPO / "logs/1207/frozen_full_perception_cache"
DATASET = REPO.parent / "dataset"
MEANFUSER = REPO / "exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt"
PERCEPTION = REPO / "logs/1207/perception_full_trainval_8e/checkpoints/best_full_perception.ckpt"
CALIBRATION = REPO / "logs/1207/calibration/full_perception_calibration.json"
FROZEN_SHA256 = {
    MEANFUSER: "023d3e7de4e5ed9bb2f7a00ac3e22e219ad8ef436883f390802a12aa759732bc",
    PERCEPTION: "72bfbd622d75debbcfd54becf752ae606f07238882a67b0d01ab345fd047f133",
    CALIBRATION: "b2977796c874e851c052dd173f1d7f2270716557fa1bc7f19693dd1fdfd9b8eb",
}
PERCEPTION_STATE_SHA = "ae528e40263a989a61c05b35d8ba875c3d0cb74c7afff81e16b2ba7534627619"
FRAMES = {"train": 142982, "val": 8444, "navtest_pdms": 12146}
LOGS = {"train": 1132, "val": 60, "navtest_pdms": 136}
GRID = 64
STEPS = 8
DT = 0.5
FOV = 30.0
VELOCITY = slice(4, 6)
LOSS_WEIGHTS = {"ndr": 1.0, "agent": 2.0, "reg": 0.5, "gt": 1.0, "res": 1.0}


@dataclass(frozen=True)
class RefinerConfig:
    enabled: bool = True
    mode: str = "single"
    rho: float = 0.25
    steps: int = 12
    step_size: float = 0.35
    max_grad_norm: float = 2.0
    max_step_m: float = 0.2
    max_lat_shift_m: float = 0.75
    max_lon_shift_m: float = 0.6
    lambda_risk: float = 1.0
    lambda_anchor: float = 0.15
    lambda_smooth: float = 0.10
    lambda_prog: float = 0.5
    delta_allow: float = 0.15
    r_block: float = 0.75
    lambda_cand_risk: float = 1.0
    lambda_arm: float = 1.0
    lambda_cand_anchor: float = 0.15
    temporal_smoothing: float = 0.0  # Gaussian bandwidth in waypoints, zero for the original update.
    motion_scaled_bounds: bool = False
    footprint_half_width_m: float = 0.0
    max_lon_accel_m: Optional[float] = None

    def __post_init__(self):
        if self.mode not in ("single", "candidate_plus_refine"):
            raise ValueError(f"Unsupported refiner mode: {self.mode}")
        if self.steps < 0 or min(self.step_size, self.max_step_m, self.max_grad_norm,
                                  self.max_lat_shift_m, self.max_lon_shift_m) <= 0 or self.r_block <= 0:
            raise ValueError("Invalid refinement bounds or step configuration")
        if not math.isfinite(self.temporal_smoothing) or self.temporal_smoothing < 0:
            raise ValueError("Temporal smoothing must be finite and nonnegative")
        if not math.isfinite(self.footprint_half_width_m) or self.footprint_half_width_m < 0:
            raise ValueError("Footprint half-width must be finite and nonnegative")
        if self.max_lon_accel_m is not None and (
            not math.isfinite(self.max_lon_accel_m) or self.max_lon_accel_m < 0
        ):
            raise ValueError("Maximum longitudinal acceleration shift must be finite and nonnegative")
