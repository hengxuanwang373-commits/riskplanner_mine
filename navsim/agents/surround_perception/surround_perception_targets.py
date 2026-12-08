import numpy as np
from shapely import contains_xy, prepare
import torch

from nuplan.common.actor_state.state_representation import StateSE2
from navsim.agents.meanfuser.meanfuser_features import MFTargetBuilder
from navsim.common.enums import BoundingBoxIndex as Box
from navsim.planning.training.abstract_feature_target_builder import AbstractTargetBuilder

from .camera_geometry import visible, xy_at_height
from .surround_perception_features import SurroundFeatureBuilder


class SurroundBEVTargets(MFTargetBuilder):
    """Rasterize on the same ego x/y axes and full extent as the surround backbone."""

    _semantic_raster_shift = 8

    def __init__(self, config):
        super().__init__(config)
        xmin, ymin, xmax, ymax = config.bev_bounds
        self._origin = np.array([xmin, ymin])
        self._cell_size = (np.array([xmax, ymax]) - self._origin) / config.bev_semantic_frame
        height, width = config.bev_semantic_frame
        self._grid_x = xmin + (np.arange(height)[:, None] + .5) * self._cell_size[0]
        self._grid_y = ymin + (np.arange(width)[None, :] + .5) * self._cell_size[1]

    def _coords_to_pixel(self, coords):
        # OpenCV uses x/y drawing coordinates on a [y,x] canvas. The result is transposed to [x,y].
        centers = (coords - self._origin) / self._cell_size - .5
        return np.rint(centers * (1 << self._semantic_raster_shift)).astype(np.int32)

    def drivable_mask(self, drivable, ego_pose):
        local = self._geometry_local_coords(drivable, ego_pose)
        prepare(local)
        return contains_xy(local, self._grid_x, self._grid_y)


class SurroundTargetBuilder(AbstractTargetBuilder):
    def __init__(self, config):
        self.config = config
        self.bev = SurroundBEVTargets(config)
        self.features = SurroundFeatureBuilder(config)

    def get_unique_name(self):
        config = self.config
        semantic = f"_semantic_full_{config.bev_semantic_frame}" if config.use_bev_semantic else ""
        return (f"{self.features.get_unique_name()}_target_{config.bev_bounds}_"
                f"{config.num_bounding_boxes}_{config.road_boundary_max_instances}_"
                f"{config.road_boundary_num_points}_{config.road_boundary_query_margin}{semantic}")

    def compute_targets(self, scene, lidar_to_ego=None):
        frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
        return self.from_frame(frame.annotations, frame.ego_status.ego_pose, scene.map_api,
                               self.features.from_cameras(frame.cameras, lidar_to_ego))

    def from_frame(self, annotations, ego_pose, map_api, features, enforce_capacity=True):
        config = self.config
        features = {name: value.unsqueeze(0) for name, value in features.items()}
        boxes = torch.as_tensor(annotations.boxes, dtype=torch.float32)
        xmin, ymin, xmax, ymax = config.bev_bounds
        vehicles = torch.from_numpy(np.asarray(annotations.names) == "vehicle")
        inside = ((boxes[:, Box.X] >= xmin) & (boxes[:, Box.X] <= xmax)
                  & (boxes[:, Box.Y] >= ymin) & (boxes[:, Box.Y] <= ymax))
        boxes = boxes[vehicles & inside]
        states = boxes[:, [Box.X, Box.Y, Box.HEADING, Box.LENGTH, Box.WIDTH]]
        od_visible = visible(boxes[None, :, :3], features)[0]

        ego_pose = StateSE2(*ego_pose)
        drivable = self.bev._drivable_area(map_api, ego_pose)
        lines = self.bev._road_boundary_polylines(map_api, ego_pose, drivable=drivable)
        points = torch.tensor([
            [line.interpolate(distance).coords[0][:2]
             for distance in np.linspace(0., line.length, config.road_boundary_num_points)]
            for line in lines
        ], dtype=torch.float32).reshape(-1, config.road_boundary_num_points, 2)
        map_visible = visible(xy_at_height(points.reshape(1, -1, 2), 0.), features)[0]
        map_visible = map_visible.reshape(points.shape[:2])
        counts = torch.tensor([len(states), int(od_visible.sum()), len(points),
                               int(map_visible.any(dim=-1).sum())])
        if enforce_capacity:
            if len(states) > config.num_bounding_boxes:
                distance = torch.hypot(states[:, 0], states[:, 1])
                keep = torch.argsort(distance, stable=True)[:config.num_bounding_boxes]
                states, od_visible = states[keep], od_visible[keep]
            if len(points) > config.road_boundary_max_instances:
                distance = points.norm(dim=-1).amin(dim=-1)
                keep = torch.argsort(distance, stable=True)[:config.road_boundary_max_instances]
                points, map_visible = points[keep], map_visible[keep]
            states, od_visible, od_valid = self._pad(states, od_visible, config.num_bounding_boxes, "OD")
            points, map_visible, map_valid = self._pad(
                points, map_visible, config.road_boundary_max_instances, "Map"
            )
        else:
            od_valid = torch.ones(len(states), dtype=torch.bool)
            map_valid = torch.ones(len(points), dtype=torch.bool)
        targets = {
            "agent_states": states, "agent_labels": od_valid, "agent_visible_mask": od_visible,
            "road_boundary_points": points, "road_boundary_valid_mask": map_valid,
            "road_boundary_point_visible_mask": map_visible, "target_counts": counts,
        }
        if config.use_bev_semantic:
            targets["bev_semantic_map"] = self.bev._compute_bev_semantic_map(
                annotations, map_api, ego_pose, road_mask=self.bev.drivable_mask(drivable, ego_pose)
            ).to(torch.uint8)
        return targets

    @staticmethod
    def _pad(values, visible_mask, capacity, name):
        count = len(values)
        if count > capacity:
            raise ValueError(f"{name} has {count} full-BEV instances, exceeding {capacity} slots. "
                             "Increase target and query capacity.")
        padded = values.new_zeros((capacity, *values.shape[1:]))
        mask = visible_mask.new_zeros((capacity, *visible_mask.shape[1:]))
        padded[:count] = values
        mask[:count] = visible_mask
        return padded, mask, torch.arange(capacity) < count
