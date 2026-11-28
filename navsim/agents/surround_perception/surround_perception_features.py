import cv2
import numpy as np
import torch

from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder

from .camera_geometry import calibration


class SurroundFeatureBuilder(AbstractFeatureBuilder):
    def __init__(self, config):
        self.config = config

    def get_unique_name(self):
        size = f"{self.config.image_height}x{self.config.image_width}"
        return f"surround_rgb_v1_{size}_" + "_".join(self.config.camera_names)

    def compute_features(self, agent_input, lidar_to_ego=None):
        return self.from_cameras(agent_input.cameras[-1], lidar_to_ego)

    def from_cameras(self, cameras, lidar_to_ego=None):
        height, width = self.config.image_height, self.config.image_width
        images, intrinsics, extrinsics, distortions, radii, valid = [], [], [], [], [], []
        for name in self.config.camera_names:
            camera = getattr(cameras, name)
            present = camera.image is not None and camera.image.size > 0
            if present:
                image = camera.image
                if image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError(f"{name} must be an RGB image")
                k, transform, distortion, radius = calibration(camera, (height, width), lidar_to_ego)
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            else:
                image = np.zeros((height, width, 3), dtype=np.uint8)
                k, transform, distortion, radius = np.eye(3), np.eye(4), np.zeros(5), 0.
            images.append(image)
            intrinsics.append(k)
            extrinsics.append(transform)
            distortions.append(distortion)
            radii.append(radius)
            valid.append(present)
        if not any(valid):
            raise ValueError("No configured surround camera images are available")
        return {
            "images": torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous(),
            "camera_intrinsics": torch.tensor(np.stack(intrinsics), dtype=torch.float32),
            "camera_extrinsics": torch.tensor(np.stack(extrinsics), dtype=torch.float32),
            "camera_distortion": torch.tensor(np.stack(distortions), dtype=torch.float32),
            "camera_ray_radius": torch.tensor(radii, dtype=torch.float32),
            "camera_valid_mask": torch.tensor(valid),
        }
