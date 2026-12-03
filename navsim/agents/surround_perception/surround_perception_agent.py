from collections import OrderedDict
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.meanfuser.perception_training import WarmupCosLR, perception_parameter_groups
from navsim.common.dataclasses import SensorConfig

from .heatmap_od import center_heatmap_loss
from .losses import foreground_dice_loss, perception_losses
from .od_scale_calibration import calibrate_od_scale
from .surround_perception_features import SurroundFeatureBuilder
from .surround_perception_model import SurroundPerceptionModel
from .surround_perception_targets import SurroundTargetBuilder


def read_perception_checkpoint(path, *, mmap=False):
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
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
    def __init__(self, config, checkpoint=None, *, initialize_image=True, legacy_bce_warm_start=False):
        super().__init__()
        self.config = config
        self.checkpoint = checkpoint
        self.legacy_bce_warm_start = legacy_bce_warm_start
        self.legacy_bias_shifts = {}
        self.heatmap_warm_start_report = None
        self._checkpoint_initialized = False
        self.model = SurroundPerceptionModel(config, initialize_image=initialize_image and checkpoint is None)

    def name(self):
        return type(self).__name__

    def get_sensor_config(self):
        sensors = SensorConfig.build_no_sensors()
        for name in self.config.camera_names:
            setattr(sensors, name, True)
        return sensors

    def initialize(self):
        if self.checkpoint is None or self._checkpoint_initialized:
            return
        state, saved = read_perception_checkpoint(self.checkpoint,
                                                  mmap=self.legacy_bce_warm_start or self.config.use_heatmap_od)
        if self.legacy_bce_warm_start:
            if not self.config.use_focal_existence or saved is None or saved.get("use_focal_existence", False):
                raise ValueError("BCE bias correction requires a legacy BCE checkpoint and focal supervision")
            if (saved.get("image_width"), saved.get("image_height")) != (320, 192):
                raise ValueError("The legacy BCE initialization requires a 320x192 source checkpoint")
            model_state = self.model.state_dict()
            missing = sorted(model_state.keys() - state.keys())
            unexpected = sorted(state.keys() - model_state.keys())
            if missing or unexpected:
                raise RuntimeError(f"Legacy checkpoint key mismatch: missing={missing}, unexpected={unexpected}")
            for name in ("map_use_meanfuser_settings", "road_boundary_front_only", "min_scale", "max_scale"):
                if getattr(self.config, name) != saved.get(name):
                    raise ValueError(f"Checkpoint {name} differs from the perception configuration")
        if saved is not None:
            fields = ("camera_names", "bev_bounds")
            if not self.legacy_bce_warm_start:
                fields += ("image_width", "image_height")
            for name in fields:
                current = getattr(self.config, name)
                value = saved[name]
                if (tuple(current) != tuple(value) if isinstance(current, (tuple, list)) else current != value):
                    raise ValueError(f"Checkpoint {name} differs from the perception configuration")
        # An initialization checkpoint can contain both heads for single-task runs.
        for prefix, head in (("od_head.", self.model.od_head), ("map_head.", self.model.map_head),
                             ("semantic_head.", self.model.semantic_head)):
            if head is None:
                state = {key: value for key, value in state.items() if not key.startswith(prefix)}
        if self.config.use_heatmap_od and saved is not None and not saved.get("use_heatmap_od", False):
            self.heatmap_warm_start_report = self._load_heatmap_base(state)
        else:
            self.model.load_state_dict(state, strict=True)
        if self.legacy_bce_warm_start:
            weights = (
                ("od_exist_logits", self.model.od_head.exist, 4.0),
                ("road_boundary_exist_logits", self.model.map_head.exist, saved["road_boundary_exist_pos_weight"]),
            )
            with torch.no_grad():
                for key, layer, weight in weights:
                    shift = math.log(weight)
                    before = layer.bias.item()
                    layer.bias.sub_(shift)
                    self.legacy_bias_shifts[key] = shift
                    print(f"{key}: bias {before:.6f} -> {layer.bias.item():.6f}", flush=True)
            print(f"Loaded {len(state)}/{len(model_state)} model keys strictly from {self.checkpoint}; "
                  "missing=0, unexpected=0", flush=True)
        self._checkpoint_initialized = True

    def _load_heatmap_base(self, state):
        removed = {"od_head.queries.weight", "od_head.center.weight", "od_head.center.bias"}
        new = {key for key in self.model.state_dict()
               if key.startswith(("od_head.heatmap.", "od_head.center_delta."))}
        expected = (self.model.state_dict().keys() - new) | removed
        missing, unexpected = sorted(expected - state.keys()), sorted(state.keys() - expected)
        if missing or unexpected:
            raise RuntimeError(f"Heatmap source key mismatch: missing={missing}, unexpected={unexpected}")
        report = {"checkpoint": str(Path(self.checkpoint).resolve()), "strict_modules": {},
                  "new_state_keys": sorted(new), "removed_state_keys": sorted(removed)}
        modules = {"resnet34": ("backbone.image_encoder.", self.model.backbone.image_encoder),
                   "fusion": ("backbone.", self.model.backbone),
                   "bev_encoder": ("bev_encoder.", self.model.bev_encoder),
                   "semantic_head": ("semantic_head.", self.model.semantic_head),
                   "map_head": ("map_head.", self.model.map_head)}
        for name, (prefix, module) in modules.items():
            values = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            result = module.load_state_dict(values, strict=True)
            count = len(values)
            if name == "fusion":
                count -= report["strict_modules"]["resnet34"]["keys"]
            report["strict_modules"][name] = {
                "keys": count, "missing": len(result.missing_keys), "unexpected": len(result.unexpected_keys),
            }
        od = OrderedDict((key[len("od_head."):], value) for key, value in state.items()
                         if key.startswith("od_head.") and key not in removed)
        od._metadata = self.model.od_head.state_dict()._metadata
        result = self.model.od_head.load_state_dict(od, strict=False)
        if {"od_head." + key for key in result.missing_keys} != new or result.unexpected_keys:
            raise RuntimeError(f"Unexpected OD initialization result: {result}")
        report["od_reused_keys"] = len(od)
        return report

    def existence_warm_start_stats(self, predictions):
        report = {}
        for key, shift in self.legacy_bias_shifts.items():
            after = predictions[key].detach().float()
            before = after + shift
            report[key] = {
                "mean_probability_before": before.sigmoid().mean().item(),
                "mean_probability_after": after.sigmoid().mean().item(),
                "predictions_per_frame_before": (before >= 0).sum(dim=-1).float().mean().item(),
                "predictions_per_frame_after": (after >= 0).sum(dim=-1).float().mean().item(),
            }
        return report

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
            focal=(config.focal_alpha, config.focal_gamma) if config.use_focal_existence else None,
            od_match_weights=(config.od_match_class_weight, config.od_match_center_weight)
            if config.use_focal_existence else (1.0, 1.0),
            map_match_weights=(config.map_match_class_weight, config.map_match_point_weight),
            with_map_direction=config.map_dir_loss_weight > 0,
            heatmap_config=config if config.use_heatmap_od else None,
        )
        if "od_heatmap_logits" in predictions:
            losses["od_heatmap_loss"] = center_heatmap_loss(
                predictions["od_heatmap_logits"], targets["agent_states"], targets["agent_visible_mask"], config,
            )
        if config.use_focal_existence:
            for name in ("od_exist_loss", "map_exist_loss"):
                if name in losses:
                    losses[name] = config.focal_loss_weight * losses[name]
        if "bev_semantic_logits" in predictions:
            logits = predictions["bev_semantic_logits"]
            labels = targets["bev_semantic_map"].long()
            losses["bev_semantic_loss"] = F.cross_entropy(logits, labels)
            if config.bev_semantic_dice_weight:
                losses["bev_semantic_dice_loss"] = foreground_dice_loss(logits, labels)
        return losses

    def objective_weights(self, nll_multiplier):
        config = self.config
        return {
            "od_center_nll": nll_multiplier * config.od_center_nll_weight,
            "map_point_nll": nll_multiplier * config.road_boundary_nll_loss_weight,
            "bev_semantic_loss": config.bev_semantic_weight,
            "bev_semantic_dice_loss": config.bev_semantic_dice_weight,
            "map_dir_loss": config.map_dir_loss_weight,
            "od_heatmap_loss": config.od_heatmap_loss_weight,
        }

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
