# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Union, Dict, List
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder, MFTargetBuilder
from navsim.common.dataclasses import SensorConfig
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)
from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel
from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.perception_training import (
    WarmupCosLR,
    nll_warmup_multiplier,
    perception_parameter_groups,
)


class MeanfuserAgent(AbstractAgent):
    def __init__(
            self,
            config: MeanfuserConfig,
            lr: float,
            max_epochs: int = 150,
            checkpoint_path: str = None,
            **kwargs,
    ):
        super().__init__()
        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path
        self._epoch_progress = 0.0
        if checkpoint_path and config.train_auxiliary_only:
            config.image_pretrained = False
        self.meanfuser_model = MeanfuserModel(config)
        self.max_epochs = max_epochs

        self.pdm_score_computer = None
        if config.train_auxiliary_only:
            if not checkpoint_path:
                raise ValueError("Head-only training requires agent.checkpoint_path")
            self.initialize()
        else:
            from navsim.agents.meanfuser.pdm_score import ComputePDMScore
            self.pdm_score_computer = ComputePDMScore(cache_path='navtest_v1_metric_cache')

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def initialize(self) -> None:
        """Inherited, see superclass."""
        state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        state_dict = {k.removeprefix("agent."): v for k, v in state_dict.items()}
        current = self.state_dict()
        config = self._config
        map_prefix = "meanfuser_model._vector_map_head."
        od_prefix = "meanfuser_model._od_head."
        if config.train_auxiliary_only:
            # Ignore inactive heads when transferring shared MeanFuser weights.
            for prefix, enabled in ((map_prefix, config.use_road_boundary), (od_prefix, config.use_od)):
                if not enabled:
                    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(prefix)}
        if not config.use_od_center_laplace:
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith(f"{od_prefix}center_scale.")}
        new_prefixes = []
        if config.train_road_boundary_only or config.train_perception_only:
            new_prefixes.append(map_prefix)
        if config.train_od_only or config.train_perception_only:
            new_prefixes.append(od_prefix)
            if not any(k.startswith((f"{od_prefix}keypoint_scale.", f"{od_prefix}center_scale."))
                       for k in state_dict):
                new_prefixes.append(f"{od_prefix}center_scale.")
        # An entire new head or the entire new scale layer may be absent from a warm-start checkpoint.
        for prefix in new_prefixes:
            keys = {k for k in current if k.startswith(prefix)}
            if keys.isdisjoint(state_dict):
                state_dict.update({k: current[k] for k in keys})
        self.load_state_dict(state_dict, strict=True)
        print(f"Loaded model from {self._checkpoint_path}")

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
        return SensorConfig(
            cam_f0=[3],
            cam_l0=[3],
            cam_l1=[],
            cam_l2=[],
            cam_r0=[3],
            cam_r1=[3],
            cam_r2=[],
            cam_b0=[],
            lidar_pc=[3],
        )

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        return [MFTargetBuilder(config=self._config)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [MFFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None) -> Dict[str, torch.Tensor]:
        return self.meanfuser_model(features, targets)

    def set_training_progress(self, epoch_progress: float) -> None:
        self._epoch_progress = epoch_progress

    def compute_loss(
            self,
            features: Dict[str, torch.Tensor],
            targets: Dict[str, torch.Tensor],
            predictions: Dict[str, torch.Tensor],
            tokens=None
    ):
        nll_multiplier = nll_warmup_multiplier(self._config.nll_warmup and self.training, self._epoch_progress)
        loss_dict = self.meanfuser_model.get_meanfuser_loss(predictions, targets, nll_multiplier=nll_multiplier)
        if "od_center_nll" in loss_dict or "road_boundary_nll_loss" in loss_dict:
            loss_dict["nll_multiplier"] = loss_dict["loss"].new_tensor(nll_multiplier)

        if not self.training:
            if self.pdm_score_computer is not None:
                pdm_scores = self.pdm_score_computer.get_pdm_scores(predictions["trajectory"], targets["token"])
                loss_dict.update(pdm_scores)
        
        return loss_dict

    def get_optimizers(self) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        config = self._config
        backbone_prefix = "_backbone.image_encoder."
        trainable = [(name, param) for name, param in self.meanfuser_model.named_parameters()
                     if param.requires_grad]
        groups = perception_parameter_groups(
            ((name, param) for name, param in trainable if not name.startswith(backbone_prefix)),
            ("_od_head.center_scale.", "_vector_map_head.scale."),
            config.scale_lr, config.scale_weight_decay,
        )
        backbone_params = [param for name, param in trainable if name.startswith(backbone_prefix)]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": self._lr * config.lr_mult_backbone,
                           "weight_decay": config.backbone_wd})
        has_perception = config.use_od or config.use_road_boundary
        if config.scheduler_type == "constant":
            optimizer_cls = torch.optim.AdamW if has_perception else torch.optim.Adam
            return optimizer_cls(groups, lr=self._lr, weight_decay=config.weight_decay)
        if config.scheduler_type == "warmup_cos":
            optimizer = torch.optim.AdamW(groups, lr=self._lr, weight_decay=config.weight_decay)
            scheduler = WarmupCosLR(
                optimizer, config.min_lr if has_perception else 1e-7,
                total_steps=self.max_epochs, warmup_steps=config.lr_warmup_epochs if has_perception else 3,
            )
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        raise ValueError("Unsupported lr scheduler")

    def get_training_callbacks(self) -> List[pl.Callback]:

        # val_score = "val_loss"
        # filename = "{epoch:02d}-{val_loss:.4f}"
        # mode='min'
        val_score = "val_score"
        filename = "{epoch:02d}-{val_score:.4f}"
        mode='max'
        if self._config.train_auxiliary_only:
            val_score = "val_loss"
            filename = "{epoch:02d}-{val_loss:.4f}"
            mode = "min"

        ckpt_callback = ModelCheckpoint(
            save_top_k=10,
            save_last=self._config.train_perception_only,
            monitor=val_score,
            mode=mode,
            dirpath=f"{self._config.output_dir}/",
            filename=filename,
        )

        lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval="step")
        return [ckpt_callback, lr_monitor,]
