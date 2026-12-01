import math
from dataclasses import dataclass
from typing import Optional, Tuple


CAMERAS = ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_b0", "cam_r2", "cam_r1", "cam_r0")


@dataclass
class SurroundPerceptionConfig:
    camera_names: Tuple[str, ...] = ("cam_f0", "cam_l0", "cam_l1", "cam_b0", "cam_r1", "cam_r0")
    image_height: int = 192
    image_width: int = 320
    bev_bounds: Tuple[float, float, float, float] = (-32., -32., 32., 32.)
    bev_features_channels: int = 64
    tf_d_model: int = 64
    tf_d_ffn: int = 128
    tf_num_head: int = 4
    tf_dropout: float = 0.
    od_num_queries: int = 64
    num_bounding_boxes: int = 64
    od_center_min_scale: float = 0.05
    road_boundary_num_queries: int = 32
    road_boundary_max_instances: int = 32
    road_boundary_num_points: int = 20
    road_boundary_front_only: bool = False
    road_boundary_query_margin: float = 10.
    road_boundary_min_scale: float = 0.05
    road_boundary_exist_pos_weight: float = 4.
    map_matching_cost: str = "ordered"
    task: str = "joint"
    train_image_from: str = "frozen"
    lr: float = 3e-4
    image_lr: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.01
    road_boundary_centroid_loss_weight: float = 0.
    road_boundary_bce_positive_max_distance: Optional[float] = None
    od_scale_calibration: Optional[Tuple[float, float, float]] = None
    scale_anchor_weight: float = 0.
    map_use_meanfuser_settings: bool = False

    def __post_init__(self):
        if not self.camera_names or set(self.camera_names) - set(CAMERAS):
            raise ValueError("Select valid NAVSIM cameras")
        if len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("Camera names must be unique")
        if self.task not in ("od", "map", "joint"):
            raise ValueError("task must be od, map or joint")
        if self.map_matching_cost not in ("ordered", "point_to_polyline"):
            raise ValueError("map_matching_cost must be ordered or point_to_polyline")
        if not math.isfinite(self.road_boundary_centroid_loss_weight) or self.road_boundary_centroid_loss_weight < 0:
            raise ValueError("road_boundary_centroid_loss_weight must be finite and nonnegative")
        if self.road_boundary_bce_positive_max_distance is not None:
            distance = self.road_boundary_bce_positive_max_distance
            if not math.isfinite(distance) or distance <= 0:
                raise ValueError("road_boundary_bce_positive_max_distance must be finite and positive")
        if self.od_scale_calibration is not None:
            if len(self.od_scale_calibration) != 3 or not all(
                math.isfinite(value) and value > 0 for value in self.od_scale_calibration
            ):
                raise ValueError("od_scale_calibration requires positive (range_m, near_alpha, far_alpha)")
        if not math.isfinite(self.scale_anchor_weight) or self.scale_anchor_weight < 0:
            raise ValueError("scale_anchor_weight must be finite and nonnegative")
        if self.map_use_meanfuser_settings and (
            self.map_matching_cost != "ordered"
            or self.road_boundary_bce_positive_max_distance is not None
            or self.road_boundary_centroid_loss_weight
            or self.scale_anchor_weight
        ):
            raise ValueError("MeanFuser Map settings require ordered matching and disable the BCE gate, "
                             "centroid loss, and scale anchors")
        if self.train_image_from not in ("frozen", "layer3", "layer4", "all"):
            raise ValueError("train_image_from must be frozen, layer3, layer4 or all")
        if self.od_center_min_scale <= 0 or not 0 < self.num_bounding_boxes <= self.od_num_queries:
            raise ValueError("OD requires a positive scale floor and enough queries for the target slots")

    @property
    def road_boundary_bounds(self):
        return self.bev_bounds
