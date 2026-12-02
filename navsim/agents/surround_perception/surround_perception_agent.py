import json
from pathlib import Path

import torch
from torch.nn import functional as F

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.meanfuser.perception_training import WarmupCosLR, perception_parameter_groups
from navsim.common.dataclasses import SensorConfig

from .losses import perception_losses
from .od_scale_calibration import calibrate_od_scale
from .surround_perception_features import SurroundFeatureBuilder
from .surround_perception_model import SurroundPerceptionModel
from .surround_perception_targets import SurroundTargetBuilder


def read_perception_checkpoint(path):
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint.get("config")
    if saved is None and path.parent.name == "checkpoints":
        config_path = path.parent.parent / "model_config.json"
        if config_path.is_file():
            saved = json.loads(config_path.read_text())
    state = checkpoint["state_dict"]
    prefix = "agent.model."
    if any(key.startswith(prefix) for key in state):
        state = {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}
    return state, saved


class SurroundPerceptionAgent(AbstractAgent):
    def __init__(self, config, checkpoint=None, *, initialize_image=True):
        super().__init__()
        self.config = config
        self.checkpoint = checkpoint
        self.model = SurroundPerceptionModel(config, initialize_image=initialize_image and checkpoint is None)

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
        state, saved = read_perception_checkpoint(self.checkpoint)
        if saved is not None:
            for name in ("camera_names", "bev_bounds", "image_width", "image_height"):
                current = getattr(self.config, name)
                value = saved[name]
                if (tuple(current) != tuple(value) if isinstance(current, (tuple, list)) else current != value):
                    raise ValueError(f"Checkpoint {name} differs from the perception configuration")
        # An initialization checkpoint can contain both heads for single-task runs.
        for prefix, head in (("od_head.", self.model.od_head), ("map_head.", self.model.map_head),
                             ("semantic_head.", self.model.semantic_head)):
            if head is None:
                state = {key: value for key, value in state.items() if not key.startswith(prefix)}
        self.model.load_state_dict(state, strict=True)

    def forward(self, features, *, calibrate_od=True, predict_bev_semantic=None):
        outputs = self.model(features, predict_bev_semantic=predict_bev_semantic)
        calibration = self.config.od_scale_calibration
        if calibrate_od and not self.training and calibration is not None and "od_center_scale" in outputs:
            outputs["od_center_scale"] = calibrate_od_scale(
                outputs["od_boxes"][..., :2], outputs["od_center_scale"], calibration,
                bounds=(self.config.min_scale, self.config.max_scale),
            )
        return outputs

    def get_feature_builders(self):
        return [SurroundFeatureBuilder(self.config)]

    def get_target_builders(self):
        return [SurroundTargetBuilder(self.config)]

    def compute_loss(self, features, targets, predictions, *, use_bce_gate=True, supervision_stats=None,
                     compare_map_bce_gate=False, scale_anchor_weight=0.):
        config = self.config
        losses = perception_losses(
            features, targets, predictions,
            map_positive_weight=config.road_boundary_exist_pos_weight,
            map_matching_cost=config.map_matching_cost,
            map_centroid_weight=config.road_boundary_centroid_loss_weight,
            map_bce_positive_max_distance=config.road_boundary_bce_positive_max_distance if use_bce_gate else None,
            supervision_stats=supervision_stats, compare_map_bce_gate=compare_map_bce_gate,
            scale_anchor_weight=scale_anchor_weight, map_use_meanfuser_settings=config.map_use_meanfuser_settings,
        )
        if "bev_semantic_logits" in predictions:
            losses["bev_semantic_loss"] = F.cross_entropy(
                predictions["bev_semantic_logits"], targets["bev_semantic_map"].long())
        return losses

    def get_optimizers(self, total_steps=None, steps_per_epoch=None):
        config = self.config
        image = [parameter for parameter in self.model.backbone.image_encoder.parameters()
                 if parameter.requires_grad]
        perception = ((name, parameter) for name, parameter in self.model.named_parameters()
                      if not name.startswith("backbone.image_encoder."))
        groups = perception_parameter_groups(
            perception, ("od_head.center_scale.", "map_head.scale."),
            config.scale_lr, config.scale_weight_decay,
        )
        if image:
            groups.append({"params": image, "lr": config.image_lr})
        optimizer = torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay)
        if total_steps is None:
            return optimizer
        if steps_per_epoch is None:
            raise ValueError("steps_per_epoch is required for epoch-based warmup")
        scheduler = WarmupCosLR(optimizer, config.min_lr, total_steps, config.lr_warmup_epochs * steps_per_epoch)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
