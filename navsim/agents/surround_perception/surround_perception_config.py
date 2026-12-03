import math
from dataclasses import dataclass
from typing import Optional, Tuple

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig


CAMERAS = ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_b0", "cam_r2", "cam_r1", "cam_r0")


@dataclass
class SurroundPerceptionConfig:
    camera_names: Tuple[str, ...] = ("cam_f0", "cam_l0", "cam_l1", "cam_b0", "cam_r1", "cam_r0")
    image_height: int = 192
    image_width: int = 320
    bev_bounds: Tuple[float, float, float, float] = (-32., -32., 32., 32.)
    bev_features_channels: int = 64
    fusion_num_heads: int = 4
    tf_d_model: int = 128
    tf_d_ffn: int = 1024
    tf_num_head: int = 8
    tf_dropout: float = 0.
    num_decoder_layers: int = 2
    use_bev_semantic: bool = True
    bev_semantic_weight: float = 1.0
    bev_semantic_dice_weight: float = 0.0
    bev_semantic_frame = (256, 256)
    bev_semantic_classes = MeanfuserConfig.bev_semantic_classes
    num_bev_classes = MeanfuserConfig.num_bev_classes
    use_focal_existence: bool = False
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    focal_loss_weight: float = 1.0
    od_match_class_weight: float = 2.0
    od_match_center_weight: float = 0.25
    map_match_class_weight: float = 2.0
    map_match_point_weight: float = 0.5
    map_dir_loss_weight: float = 0.0
    od_num_queries: int = 64
    num_bounding_boxes: int = 64
    use_od_center_laplace: bool = True
    min_scale: float = 0.3
    max_scale: float = 10.0
    road_boundary_num_queries: int = 32
    road_boundary_max_instances: int = 32
    road_boundary_num_points: int = 20
    road_boundary_front_only: bool = False
    road_boundary_query_margin: float = 10.
    road_boundary_exist_pos_weight: float = 2.
    map_matching_cost: str = "ordered"
    task: str = "joint"
    image_init_mode: str = "imagenet"
    backbone_grad_checkpointing: bool = False
    lr: float = 3e-4
    image_lr: float = 1e-4
    scale_lr: float = 1e-4
    scale_weight_decay: float = 1e-2
    min_lr: float = 1e-5
    lr_warmup_epochs: int = 2
    nll_warmup: bool = True
    nll_warmup_epochs: int = 2
    od_center_nll_weight: float = 1.0
    road_boundary_nll_loss_weight: float = 1.0
    weight_decay: float = 0.01
    road_boundary_centroid_loss_weight: float = 0.
    road_boundary_bce_positive_max_distance: Optional[float] = None
    od_scale_calibration: Optional[Tuple[float, float, float]] = None
    scale_anchor_weight: float = 0.
    map_use_meanfuser_settings: bool = True
    use_heatmap_od: bool = False
    od_decoder_dropout: float = 0.15
    od_heatmap_loss_weight: float = 1.0
    od_corridor: Tuple[float, float, float] = (-10., 32., 12.)
    corridor_pos_weight: float = 1.75
    drivable_fp_weight: float = 1.75
    bev_finetune_lr: float = 3e-5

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
        if self.image_init_mode not in ("imagenet", "random"):
            raise ValueError("image_init_mode must be imagenet or random")
        if self.num_decoder_layers < 1:
            raise ValueError("num_decoder_layers must be positive")
        if not math.isfinite(self.bev_semantic_weight) or self.bev_semantic_weight < 0:
            raise ValueError("bev_semantic_weight must be finite and nonnegative")
        if not (0 < self.focal_alpha < 1 and math.isfinite(self.focal_gamma) and self.focal_gamma >= 0):
            raise ValueError("Focal requires 0 < alpha < 1 and finite nonnegative gamma")
        for name in ("focal_loss_weight", "od_match_class_weight", "od_match_center_weight", "map_match_class_weight",
                     "map_match_point_weight", "map_dir_loss_weight", "bev_semantic_dice_weight",
                     "nll_warmup_epochs"):
            weight = getattr(self, name)
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (self.use_focal_existence or self.map_dir_loss_weight) and not self.map_use_meanfuser_settings:
            raise ValueError("Focal and direction loss require the full-range Map supervision path")
        if not self.use_od_center_laplace or not 0 < self.num_bounding_boxes <= self.od_num_queries:
            raise ValueError("Surround OD requires center scales and enough queries for the target slots")
        if self.use_heatmap_od:
            if (self.task != "joint" or not self.use_focal_existence or not self.use_bev_semantic
                    or self.od_num_queries != 64 or not 0.15 <= self.od_decoder_dropout < 1.):
                raise ValueError("Heatmap OD requires joint focal training with semantics, 64 queries and dropout >= 0.15")
            xmin, xmax, half_width = self.od_corridor
            if not all(map(math.isfinite, self.od_corridor)) or xmin >= xmax or half_width <= 0.:
                raise ValueError("OD corridor requires finite (min_x, max_x, half_width)")
            for weight in (self.od_heatmap_loss_weight, self.corridor_pos_weight, self.drivable_fp_weight):
                if not math.isfinite(weight) or weight <= 0.:
                    raise ValueError("Heatmap OD loss weights must be positive and finite")
            rates = (self.min_lr, self.lr, self.image_lr, self.scale_lr, self.bev_finetune_lr)
            if not 0. < self.min_lr or any(not math.isfinite(lr) or lr < self.min_lr for lr in rates):
                raise ValueError("Heatmap fine-tune learning rates must be finite and at least min_lr")

    @property
    def bev_radius(self):
        xmin, ymin, xmax, ymax = self.bev_bounds
        return math.hypot(max(abs(xmin), abs(xmax)), max(abs(ymin), abs(ymax)))

    @property
    def road_boundary_bounds(self):
        return self.bev_bounds
