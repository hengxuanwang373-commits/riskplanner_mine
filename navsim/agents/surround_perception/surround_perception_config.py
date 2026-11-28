from dataclasses import dataclass
from typing import Tuple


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
    task: str = "joint"
    train_image_from: str = "frozen"
    lr: float = 3e-4
    image_lr: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.01

    def __post_init__(self):
        if not self.camera_names or set(self.camera_names) - set(CAMERAS):
            raise ValueError("Select valid NAVSIM cameras")
        if len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("Camera names must be unique")
        if self.task not in ("od", "map", "joint"):
            raise ValueError("task must be od, map or joint")
        if self.train_image_from not in ("frozen", "layer3", "layer4", "all"):
            raise ValueError("train_image_from must be frozen, layer3, layer4 or all")
        if self.od_center_min_scale <= 0 or not 0 < self.num_bounding_boxes <= self.od_num_queries:
            raise ValueError("OD requires a positive scale floor and enough queries for the target slots")

    @property
    def road_boundary_bounds(self):
        return self.bev_bounds
