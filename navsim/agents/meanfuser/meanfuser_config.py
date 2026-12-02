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

import os
from dataclasses import dataclass
from typing import Tuple
import numpy as np
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


@dataclass
class MeanfuserConfig:
    scheduler_type: str = 'warmup_cos'  # 'constant', 'warmup_cos', 'cycle'
    
    noise_type: str = 'multi_gaussian'  # 'gaussian', 'norm_trajs', 'multi_gaussian'
    noise_std: float = 1
    
    use_fm_cfg: bool = False  # Use Classifier-free Guidance for the mean flow model
    num_sample_steps: int = 1  # Number of sample steps for the mean flow model
    num_proposals: int = 8  # Number of proposals for the mean flow model
    navtrain_mean_std_path: str = 'tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl'

    decoder_layers: int = 1  # Number of layers in the meanflow decoder
    decoder_nhead: int = 8  # Number of heads in the meanflow decoder

    seq_len: int = 1  # Number of past steps to consider
    num_ego_status: int = 1  # Number of past ego status to consider

    trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
    
    ckpt_path: str = None
    output_dir: str = None

    # image encoder architecture
    image_architecture: str = "resnet34"
    image_pretrained: bool = True
    resnet18_ckpt_path: str = "xxx/resnet18_model.bin"
    resnet34_ckpt_path: str = "xxx/resnet34_model.bin"
    resnet50_ckpt_path: str = "xxx/resnet50_model.bin"

    # lidar encoder architecture
    lidar_architecture: str = "resnet34"
    latent: bool = True
    lidar_seq_len: int = 1
    latent_rad_thresh: float = 4 * np.pi / 9
    
    lr_mult_backbone: float = 1.0
    backbone_wd: float = 0
    weight_decay: float = 0

    max_height_lidar: float = 100.0
    pixels_per_meter: float = 4.0
    hist_max_per_pixel: int = 5

    lidar_min_x: float = -32
    lidar_max_x: float = 32
    lidar_min_y: float = -32
    lidar_max_y: float = 32

    lidar_split_height: float = 0.2
    use_ground_plane: bool = False
    
    camera_width: int = 1024
    camera_height: int = 256
    lidar_resolution_width: int = 256
    lidar_resolution_height: int = 256

    img_vert_anchors: int = camera_height // 32
    img_horz_anchors: int = camera_width // 32
    lidar_vert_anchors: int = lidar_resolution_height // 32
    lidar_horz_anchors: int = lidar_resolution_width // 32

    block_exp = 4
    n_layer = 2  # Number of transformer layers used in the vision backbone
    n_head = 4
    n_scale = 4
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1
    # Mean of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_mean = 0.0
    # Std of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_std = 0.02
    # Initial weight of the layer norms in the gpt.
    gpt_layer_norm_init_weight = 1.0

    perspective_downsample_factor = 1
    transformer_decoder_join = True
    detect_boxes = True
    use_bev_semantic = True
    use_semantic = False
    use_depth = False
    add_features = True

    # Transformer
    tf_d_model: int = 128
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    num_decoder_layers: int = 1  # Optional OD and vector map heads
    tf_num_head: int = 8
    tf_dropout: float = 0.0

    # detection
    num_bounding_boxes: int = 30

    # loss weights
    bev_semantic_loss_weight: float = 1.0
    meanflow_loss_weight: float = 7.0
    arm_loss_weight: float = 2.0

    # Shared Laplace scale and perception training settings
    min_scale: float = 0.3
    max_scale: float = 10.0
    scale_lr: float = 1e-4
    scale_weight_decay: float = 1e-2
    min_lr: float = 1e-5
    lr_warmup_epochs: int = 2
    nll_warmup: bool = True

    # Vector road boundaries in ego-frame meters
    use_road_boundary: bool = False
    train_road_boundary_only: bool = False
    road_boundary_front_only: bool = False
    road_boundary_num_points: int = 20
    road_boundary_max_instances: int = 32
    road_boundary_num_queries: int = 32
    road_boundary_query_margin: float = 10.0
    road_boundary_exist_pos_weight: float = 2.0
    road_boundary_exist_loss_weight: float = 1.0
    road_boundary_l1_loss_weight: float = 1.0
    road_boundary_nll_loss_weight: float = 1.0

    # Current-frame vehicle detection
    use_od: bool = False
    use_od_center_laplace: bool = True
    od_center_nll_weight: float = 1.0
    train_od_only: bool = False
    od_train_camera_fov_only: bool = False
    train_perception_only: bool = False
    od_num_queries: int = 30
    od_exist_loss_weight: float = 1.0
    od_center_loss_weight: float = 1.0
    od_size_loss_weight: float = 1.0
    od_heading_loss_weight: float = 1.0

    @property
    def train_auxiliary_only(self) -> bool:
        return self.train_road_boundary_only or self.train_od_only or self.train_perception_only

    # BEV mapping
    bev_semantic_classes = {
        1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),  # road
        2: ("polygon", [SemanticMapLayer.WALKWAYS]),  # walkways
        3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),  # centerline
        4: (
            "box",
            [
                TrackedObjectType.CZONE_SIGN,
                TrackedObjectType.BARRIER,
                TrackedObjectType.TRAFFIC_CONE,
                TrackedObjectType.GENERIC_OBJECT,
            ],
        ),  # static_objects
        5: ("box", [TrackedObjectType.VEHICLE]),  # vehicles
        6: ("box", [TrackedObjectType.PEDESTRIAN]),  # pedestrians
    }

    bev_pixel_width: int = lidar_resolution_width
    bev_pixel_height: int = lidar_resolution_height // 2
    bev_pixel_size: float = 1 / pixels_per_meter

    num_bev_classes = 7
    bev_features_channels: int = 64
    bev_down_sample_factor: int = 4
    bev_upsample_factor: int = 2

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_bounds(self) -> Tuple[float, float, float, float]:
        """Ego-frame extent shared by OD and the vector map by default."""
        return (
            float(self.lidar_min_x), float(self.lidar_min_y),
            float(self.lidar_max_x), float(self.lidar_max_y),
        )

    @property
    def road_boundary_bounds(self) -> Tuple[float, float, float, float]:
        """Allow explicit reproduction of checkpoints from the forward-only map head."""
        if not self.road_boundary_front_only:
            return self.bev_bounds
        half_width = self.bev_pixel_width * self.bev_pixel_size / 2
        return (0.0, -half_width, self.bev_pixel_height * self.bev_pixel_size, half_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])
