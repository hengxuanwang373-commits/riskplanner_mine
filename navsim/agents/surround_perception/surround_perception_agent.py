import math

import torch

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig

from .losses import perception_losses
from .od_scale_calibration import calibrate_od_scale
from .surround_perception_features import SurroundFeatureBuilder
from .surround_perception_model import SurroundPerceptionModel
from .surround_perception_targets import SurroundTargetBuilder


class SurroundPerceptionAgent(AbstractAgent):
    def __init__(self, config, checkpoint=None):
        super().__init__()
        self.config = config
        self.checkpoint = checkpoint
        self.model = SurroundPerceptionModel(config)

    def name(self):
        return type(self).__name__

    def get_sensor_config(self):
        sensors = SensorConfig.build_no_sensors()
        for name in self.config.camera_names:
            setattr(sensors, name, True)
        return sensors

    def initialize(self):
        if self.checkpoint is None:
            return
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"]
        saved = checkpoint["config"]
        for name in ("camera_names", "bev_bounds", "image_width", "image_height"):
            current = getattr(self.config, name)
            value = saved[name]
            if (tuple(current) != tuple(value) if isinstance(current, (tuple, list)) else current != value):
                raise ValueError(f"Checkpoint {name} differs from the perception configuration")
        # An initialization checkpoint can contain both heads for single-task runs.
        for prefix, head in (("od_head.", self.model.od_head), ("map_head.", self.model.map_head)):
            if head is None:
                state = {key: value for key, value in state.items() if not key.startswith(prefix)}
        self.model.load_state_dict(state, strict=True)

    def forward(self, features, *, calibrate_od=True, scale_anchor_head_only=False):
        outputs = self.model(features, scale_anchor_head_only=scale_anchor_head_only)
        calibration = self.config.od_scale_calibration
        if calibrate_od and not self.training and calibration is not None and "od_center_scale" in outputs:
            outputs["od_center_scale"] = calibrate_od_scale(
                outputs["od_boxes"][..., :2], outputs["od_center_scale"], calibration)
        return outputs

    def get_feature_builders(self):
        return [SurroundFeatureBuilder(self.config)]

    def get_target_builders(self):
        return [SurroundTargetBuilder(self.config)]

    def compute_loss(self, features, targets, predictions, *, use_bce_gate=True, supervision_stats=None,
                     compare_map_bce_gate=False, scale_anchor_weight=0.):
        return perception_losses(features, targets, predictions,
                                 map_positive_weight=self.config.road_boundary_exist_pos_weight,
                                 map_matching_cost=self.config.map_matching_cost,
                                 map_centroid_weight=self.config.road_boundary_centroid_loss_weight,
                                 map_bce_positive_max_distance=(
                                     self.config.road_boundary_bce_positive_max_distance if use_bce_gate else None),
                                 supervision_stats=supervision_stats, compare_map_bce_gate=compare_map_bce_gate,
                                 scale_anchor_weight=scale_anchor_weight,
                                 map_use_meanfuser_settings=self.config.map_use_meanfuser_settings)

    def get_optimizers(self, total_steps=None):
        config = self.config
        image = [parameter for parameter in self.model.backbone.image_encoder.parameters()
                 if parameter.requires_grad]
        perception = [parameter for name, parameter in self.model.named_parameters()
                      if not name.startswith("backbone.image_encoder.") and parameter.requires_grad]
        groups = [{"params": perception, "lr": config.lr}]
        if image:
            groups.append({"params": image, "lr": config.image_lr})
        optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
        if total_steps is None:
            return optimizer
        warmup = min(config.warmup_steps, max(0, total_steps - 1))

        def multiplier(step):
            if step < warmup:
                return (step + 1) / warmup
            fraction = min(1., (step - warmup) / max(1, total_steps - warmup - 1))
            return .1 + .9 * (1 + math.cos(math.pi * fraction)) / 2

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
