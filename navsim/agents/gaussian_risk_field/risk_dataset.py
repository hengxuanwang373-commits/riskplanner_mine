"""Current-frame surround inputs and linked NAVSIM future supervision."""

from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from nuplan.common.actor_state.state_representation import StateSE2
from navsim.agents.surround_perception.camera_geometry import visible
from navsim.agents.surround_perception.dataset import map_for_location
from navsim.agents.surround_perception.surround_perception_features import SurroundFeatureBuilder
from navsim.agents.surround_perception.surround_perception_targets import SurroundTargetBuilder
from navsim.common.dataclasses import Cameras, Scene
from navsim.common.enums import BoundingBoxIndex as Box


def linked_future(frame, frames_by_token, config):
    """Follow the provided log links until a missing, stale or mistimed sample."""
    result = []
    timestamp = frame["timestamp"]
    log_name = frame["log_name"]
    for step in range(1, config.horizon_steps + 1):
        next_frame = frames_by_token.get(frame["sample_next"])
        if next_frame is None or next_frame["log_name"] != log_name:
            break
        elapsed = (next_frame["timestamp"] - timestamp) * 1e-6
        interval = (next_frame["timestamp"] - frame["timestamp"]) * 1e-6
        tolerance = config.future_timestamp_tolerance_s
        if abs(elapsed - config.dt * step) >= tolerance or abs(interval - config.dt) >= tolerance:
            break
        result.append(next_frame)
        frame = next_frame
    return result


def _relative_pose(current_inverse, future):
    relative = current_inverse @ np.asarray(future["ego2global"], dtype=np.float64)
    heading = np.arctan2(relative[1, 0], relative[0, 0])
    return relative, (relative[0, 3], relative[1, 3], heading)


def _vehicle_boxes(frame):
    annotations = frame["anns"]
    vehicle = np.asarray(annotations["gt_names"]) == "vehicle"
    boxes = np.asarray(annotations["gt_boxes"])[vehicle]
    tokens = np.asarray(annotations["track_tokens"])[vehicle]
    return boxes, tokens


def _inside(xy, bounds):
    xmin, ymin, xmax, ymax = bounds
    return ((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax))


def _closest_indices(xy, capacity):
    return np.argsort(np.hypot(xy[:, 0], xy[:, 1]), kind="stable")[:capacity]


def _current_vehicle_indices(boxes, names, bounds, capacity):
    indices = np.flatnonzero((np.asarray(names) == "vehicle") & _inside(boxes[:, :2], bounds))
    if len(indices) > capacity:
        indices = indices[_closest_indices(boxes[indices, :2], capacity)]
    return indices


def has_camera_files(frame, sensor_path, camera_names):
    cameras = frame["cams"]
    for name in camera_names:
        camera = cameras.get(name.upper())
        data_path = camera.get("data_path") if camera else None
        if not data_path or not (sensor_path / data_path).is_file():
            return False
    return True


def future_targets(frame, future, config, current_slots):
    """Project future vehicle boxes to current ego and preserve current visible-GT slot order."""
    horizon = config.horizon_steps
    current_inverse = np.linalg.inv(np.asarray(frame["ego2global"], dtype=np.float64))
    annotations = frame["anns"]
    current_indices = _current_vehicle_indices(
        np.asarray(annotations["gt_boxes"]), annotations["gt_names"], config.bev_bounds, current_slots,
    )
    current_tokens = np.asarray(annotations["track_tokens"])[current_indices]

    trajectory = np.zeros((horizon, 3), dtype=np.float32)
    agent_boxes = np.zeros((horizon, config.max_future_agents, 5), dtype=np.float32)
    agent_valid = np.zeros(agent_boxes.shape[:-1], dtype=bool)
    matched_xy = np.zeros((current_slots, horizon, 2), dtype=np.float32)
    matched = np.zeros(matched_xy.shape[:-1], dtype=bool)
    for step, other in enumerate(future):
        relative, trajectory[step] = _relative_pose(current_inverse, other)
        boxes, tokens = _vehicle_boxes(other)
        xyz = boxes[:, :3] @ relative[:3, :3].T + relative[:3, 3]
        heading_vector = np.stack((np.cos(boxes[:, Box.HEADING]), np.sin(boxes[:, Box.HEADING]),
                                   np.zeros(len(boxes))), axis=-1) @ relative[:3, :3].T
        yaw = np.arctan2(heading_vector[:, 1], heading_vector[:, 0])
        states = np.column_stack((xyz[:, :2], yaw, boxes[:, Box.LENGTH], boxes[:, Box.WIDTH]))
        inside = _inside(states[:, :2], config.bev_bounds)
        in_grid = states[inside]
        if len(in_grid) > config.max_future_agents:
            in_grid = in_grid[_closest_indices(in_grid[:, :2], config.max_future_agents)]
        agent_boxes[step, :len(in_grid)] = in_grid
        agent_valid[step, :len(in_grid)] = True

        track_index = {token: index for index, token in enumerate(tokens) if token}
        for slot, token in enumerate(current_tokens):
            if token in track_index:
                matched_xy[slot, step] = states[track_index[token], :2]
                matched[slot, step] = True

    return {
        "gt_trajectory": torch.from_numpy(trajectory),
        "gt_trajectory_mask": torch.arange(horizon) < len(future),
        "future_agent_boxes": torch.from_numpy(agent_boxes),
        "future_agent_valid": torch.from_numpy(agent_valid),
        "matched_gt_future_xy": torch.from_numpy(matched_xy),
        "matched_gt_future_mask": torch.from_numpy(matched),
    }


class GaussianRiskDataset(Dataset):
    def __init__(self, log_paths, sensor_path, perception_config, config, *, limit=None, stride=1,
                 readable_only=False):
        if stride < 1 or (limit is not None and limit < 1):
            raise ValueError("Frame stride and limit must be positive")
        self.sensor_path = Path(sensor_path)
        self.features = SurroundFeatureBuilder(perception_config)
        self.targets = SurroundTargetBuilder(perception_config)
        self.config = config
        self.frames = []
        self.futures = []
        self.skipped_missing = 0
        self.skipped_incomplete = 0
        self.full_horizon_count = 0
        future_keys = ("anns", "ego2global", "token", "timestamp", "sample_next", "log_name")
        current_keys = ("cams", "lidar2ego", "ego2global_translation", "ego2global_rotation",
                        "ego_dynamic_state", "driving_command", "map_location")
        for path in log_paths:
            with Path(path).open("rb") as stream:
                frames = pickle.load(stream)
            by_token = {frame["token"]: {key: frame[key] for key in future_keys} for frame in frames}
            for raw_frame in frames[::stride]:
                frame = by_token[raw_frame["token"]]
                future = linked_future(frame, by_token, config)
                full_horizon = len(future) == config.horizon_steps
                if config.require_full_horizon and not full_horizon:
                    self.skipped_incomplete += 1
                    continue
                if readable_only and not has_camera_files(raw_frame, self.sensor_path, perception_config.camera_names):
                    self.skipped_missing += 1
                    continue
                current = {**frame, **{key: raw_frame[key] for key in current_keys}}
                self.frames.append(current)
                self.futures.append(future)
                self.full_horizon_count += int(full_horizon)
                if limit is not None and len(self.frames) >= limit:
                    break
            if limit is not None and len(self.frames) >= limit:
                break
        if not self.frames:
            raise ValueError("No risk frames. Check log paths, sensors and require_full_horizon.")

    def __len__(self):
        return len(self.frames)

    def _current_targets(self, annotations, ego_pose, map_api, features):
        config = self.targets.config
        batched = {name: value.unsqueeze(0) for name, value in features.items()}
        boxes = np.asarray(annotations.boxes)
        indices = _current_vehicle_indices(boxes, annotations.names, config.bev_bounds, config.num_bounding_boxes)
        boxes = torch.as_tensor(boxes[indices], dtype=torch.float32)
        states = boxes[:, [Box.X, Box.Y, Box.HEADING, Box.LENGTH, Box.WIDTH]]
        od_visible = visible(boxes[None, :, :3], batched)[0]
        states, od_visible, od_valid = self.targets._pad(states, od_visible, config.num_bounding_boxes, "OD")
        pose = StateSE2(*ego_pose)
        drivable = self.targets.bev._drivable_area(map_api, pose)
        road_mask = self.targets.bev.drivable_mask(drivable, pose)
        semantic = self.targets.bev._compute_bev_semantic_map(
            annotations, map_api, pose, road_mask=road_mask,
        ).to(torch.uint8)
        return {
            "agent_states": states,
            "agent_labels": od_valid,
            "agent_visible_mask": od_visible,
            "bev_semantic_map": semantic,
            "gt_drivable_mask": torch.from_numpy(road_mask),
        }

    def __getitem__(self, index):
        frame = self.frames[index]
        perception_config = self.features.config
        cameras = Cameras.from_camera_dict(self.sensor_path, frame["cams"], list(perception_config.camera_names))
        features = self.features.from_cameras(cameras, np.asarray(frame["lidar2ego"], dtype=np.float64))
        status = Scene._build_ego_status(frame)
        features["ego_status"] = torch.as_tensor(
            np.concatenate((status.driving_command, status.ego_velocity, status.ego_acceleration)),
            dtype=torch.float32,
        )
        map_api = map_for_location(frame["map_location"])
        targets = self._current_targets(Scene._build_annotations(frame), status.ego_pose, map_api, features)
        targets.update(future_targets(frame, self.futures[index], self.config, perception_config.num_bounding_boxes))
        targets["matched_gt_future_mask"] &= targets["agent_visible_mask"][:, None]
        return features, targets
