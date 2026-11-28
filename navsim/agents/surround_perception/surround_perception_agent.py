import math

import torch

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig

from .losses import perception_losses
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

    def forward(self, features):
        return self.model(features)

    def get_feature_builders(self):
        return [SurroundFeatureBuilder(self.config)]

    def get_target_builders(self):
        return [SurroundTargetBuilder(self.config)]

    def compute_loss(self, features, targets, predictions):
        return perception_losses(features, targets, predictions,
                                 map_positive_weight=self.config.road_boundary_exist_pos_weight)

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
