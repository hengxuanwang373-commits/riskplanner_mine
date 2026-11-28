"""Current-frame NAVSIM data for the standalone perception branch."""

from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np
from torch.utils.data import Dataset

from navsim.common.dataclasses import Cameras, Scene

from .surround_perception_features import SurroundFeatureBuilder
from .surround_perception_targets import SurroundTargetBuilder


@lru_cache(maxsize=8)
def map_for_location(name):
    return Scene._build_map_api(name)


class SurroundDataset(Dataset):
    def __init__(self, log_paths, sensor_path, config, limit=None, stride=1, cache=False,
                 readable_only=False, enforce_capacity=True):
        self.sensor_path = Path(sensor_path)
        self.features = SurroundFeatureBuilder(config)
        self.targets = SurroundTargetBuilder(config)
        self.cache = {} if cache else None
        self.enforce_capacity = enforce_capacity
        self.frames = []
        self.skipped_missing = 0
        for path in log_paths:
            with path.open("rb") as stream:
                frames = pickle.load(stream)
            for frame in frames[::stride]:
                if readable_only and not all(
                    (self.sensor_path / frame["cams"][name.upper()]["data_path"]).is_file()
                    for name in config.camera_names
                ):
                    self.skipped_missing += 1
                    continue
                self.frames.append(frame)
                if limit is not None and len(self.frames) >= limit:
                    break
            if limit is not None and len(self.frames) >= limit:
                break
        if not self.frames:
            raise ValueError("No perception frames. Check the selected logs and sensor paths.")

    def __len__(self):
        return len(self.frames)

    def load_cameras(self, frame, names):
        return Cameras.from_camera_dict(self.sensor_path, frame["cams"], list(names))

    def __getitem__(self, index):
        if self.cache is not None and index in self.cache:
            return self.cache[index]
        frame = self.frames[index]
        cameras = self.load_cameras(frame, self.features.config.camera_names)
        transform = np.asarray(frame["lidar2ego"], dtype=np.float64)
        features = self.features.from_cameras(cameras, transform)
        targets = self.targets.from_frame(
            Scene._build_annotations(frame), Scene._build_ego_status(frame).ego_pose,
            map_for_location(frame["map_location"]), features, self.enforce_capacity,
        )
        sample = features, targets
        if self.cache is not None:
            self.cache[index] = sample
        return sample
