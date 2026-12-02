import cv2
import numpy as np
import numpy.typing as npt
import torch
from shapely import affinity
from shapely.geometry import Polygon, LineString, box
from shapely.ops import linemerge, substring, unary_union
from torchvision import transforms
from enum import IntEnum
from typing import Any, Dict, List, Tuple

from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, TimePoint, StateVector2D
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import AbstractMap, SemanticMapLayer, MapObject
from navsim.common.dataclasses import AgentInput, Scene, Annotations
from navsim.common.enums import BoundingBoxIndex, LidarIndex
from navsim.planning.scenario_builder.navsim_scenario_utils import tracked_object_types
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import BoundingBox2DIndex
from navsim.agents.meanfuser.od_camera_fov import CAMERA_CROPS, crop_image


class MFFeatureBuilder(AbstractFeatureBuilder):
    def __init__(self, config: MeanfuserConfig):
        self._config = config

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        return "transfuser_feature"

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        features = {}
        features["lidar_feature"] = self._get_lidar_feature(agent_input)
        features["camera_feature"] = self._get_camera_feature(agent_input)

        ego_status_list = []
        for i in range(self._config.num_ego_status):
            idx = -(i + 1)
            ego_status = torch.concatenate(
                [
                    torch.tensor(agent_input.ego_statuses[idx].driving_command, dtype=torch.float32),
                    torch.tensor(agent_input.ego_statuses[idx].ego_velocity, dtype=torch.float32),
                    torch.tensor(agent_input.ego_statuses[idx].ego_acceleration, dtype=torch.float32)
                ],
            )
            ego_status_list.append(ego_status)

        features["status_feature"] = ego_status_list
        return features

    def _get_camera_feature(self, agent_input: AgentInput) -> torch.Tensor:
        """
        Extract stitched camera from AgentInput
        :param agent_input: input dataclass
        :return: stitched front view image as torch tensor
        """
        seq_len = self._config.seq_len
        cameras = agent_input.cameras[-seq_len:]
        assert (len(cameras) == seq_len)
        image_list = []
        for camera in cameras:
            image = camera.cam_l0.image
            if image is not None and image.size > 0 and np.any(image):
                cropped = [crop_image(getattr(camera, name).image, margin) for name, margin in CAMERA_CROPS]
                stitched_image = np.concatenate(cropped, axis=1)
                resized_image = cv2.resize(stitched_image, (self._config.camera_width, self._config.camera_height))
                tensor_image = transforms.ToTensor()(resized_image)
                image_list.append(tensor_image)
            else:
                image_list.append(None)

        return image_list

    def _get_lidar_feature(self, agent_input: AgentInput) -> torch.Tensor:
        """
        Compute LiDAR feature as 2D histogram, according to Transfuser
        :param agent_input: input dataclass
        :return: LiDAR histogram as torch tensors
        """

        # only consider (x,y,z) & swap axes for (N,3) numpy array
        lidar_pc = agent_input.lidars[-1].lidar_pc[LidarIndex.POSITION].T

        # NOTE: Code from
        # https://github.com/autonomousvision/carla_garage/blob/main/team_code/data.py#L873
        def splat_points(point_cloud):
            # 256 x 256 grid
            xbins = np.linspace(
                self._config.lidar_min_x,
                self._config.lidar_max_x,
                (self._config.lidar_max_x - self._config.lidar_min_x) * int(self._config.pixels_per_meter) + 1,
            )
            ybins = np.linspace(
                self._config.lidar_min_y,
                self._config.lidar_max_y,
                (self._config.lidar_max_y - self._config.lidar_min_y) * int(self._config.pixels_per_meter) + 1,
            )
            hist = np.histogramdd(point_cloud[:, :2], bins=(xbins, ybins))[0]
            hist[hist > self._config.hist_max_per_pixel] = self._config.hist_max_per_pixel
            overhead_splat = hist / self._config.hist_max_per_pixel
            return overhead_splat

        # Remove points above the vehicle
        lidar_pc = lidar_pc[lidar_pc[..., 2] < self._config.max_height_lidar]
        below = lidar_pc[lidar_pc[..., 2] <= self._config.lidar_split_height]
        above = lidar_pc[lidar_pc[..., 2] > self._config.lidar_split_height]
        above_features = splat_points(above)
        if self._config.use_ground_plane:
            below_features = splat_points(below)
            features = np.stack([below_features, above_features], axis=-1)
        else:
            features = np.stack([above_features], axis=-1)
        features = np.transpose(features, (2, 0, 1)).astype(np.float32)

        return torch.tensor(features)

class MFTargetBuilder(AbstractTargetBuilder):
    _semantic_raster_shift = 0

    def __init__(self, config: MeanfuserConfig):
        self._config = config

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        if self._config.use_road_boundary:
            config = self._config
            bounds = "_".join(map(str, config.road_boundary_bounds))
            return (
                f"transfuser_target_road_boundary_v1_p{config.road_boundary_num_points}"
                f"_m{config.road_boundary_max_instances}_bounds{bounds}"
                f"_margin{config.road_boundary_query_margin}"
            )
        return "transfuser_target"

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        future_traj = scene.get_future_trajectory(
            num_trajectory_frames=int(4 // 0.5)
        )
        trajectory = torch.tensor(future_traj.poses, dtype=torch.float32)
        frame_idx = scene.scene_metadata.num_history_frames - 1
        annotations = scene.frames[frame_idx].annotations
        ego_pose = StateSE2(*scene.frames[frame_idx].ego_status.ego_pose)

        agent_states, agent_labels = self._compute_agent_targets(annotations)
        bev_semantic_map = self._compute_bev_semantic_map(annotations, scene.map_api, ego_pose)

        targets = {
            "trajectory": trajectory,
            "agent_states": agent_states,
            "agent_labels": agent_labels,
            "bev_semantic_map": bev_semantic_map,
        }
        if self._config.use_road_boundary:
            points, valid_mask = self._compute_road_boundary_targets(scene.map_api, ego_pose)
            targets["road_boundary_points"] = points
            targets["road_boundary_valid_mask"] = valid_mask
        return targets

    def _compute_road_boundary_targets(
            self, map_api: AbstractMap, ego_pose: StateSE2
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample the boundaries of the union of local drivable surfaces."""
        config = self._config
        polylines = self._road_boundary_polylines(map_api, ego_pose)
        shape = (config.road_boundary_max_instances, config.road_boundary_num_points, 2)
        points = torch.zeros(shape, dtype=torch.float32)
        valid_mask = torch.zeros(config.road_boundary_max_instances, dtype=torch.bool)
        for index, line in enumerate(polylines[:config.road_boundary_max_instances]):
            distances = np.linspace(0.0, line.length, config.road_boundary_num_points)
            samples = [line.interpolate(distance).coords[0][:2] for distance in distances]
            points[index] = torch.tensor(samples, dtype=points.dtype)
            valid_mask[index] = True
        return points, valid_mask

    def _drivable_area(self, map_api, ego_pose):
        config = self._config
        bounds = config.road_boundary_bounds
        min_x, min_y, max_x, max_y = bounds
        radius = np.hypot(max(abs(min_x), abs(max_x)), max(abs(min_y), abs(max_y)))
        # nuPlan v1 does not expose DRIVABLE_AREA as a proximal map object.
        layers = [
            SemanticMapLayer.ROADBLOCK,
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
            SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.CARPARK_AREA,
        ]
        objects = map_api.get_proximal_map_objects(
            ego_pose.point, radius + config.road_boundary_query_margin, layers
        )
        polygons = []
        for layer in layers:
            for obj in objects[layer]:
                polygon = obj.polygon
                polygons.append(polygon if polygon.is_valid else polygon.buffer(0))
        return unary_union(polygons)

    def _road_boundary_polylines(self, map_api, ego_pose, *, drivable=None):
        if drivable is None:
            drivable = self._drivable_area(map_api, ego_pose)
        bev = box(*self._config.road_boundary_bounds)
        segments = []
        for polygon in self._geometry_parts(drivable, "Polygon"):
            for ring in (polygon.exterior, *polygon.interiors):
                local = self._geometry_local_coords(LineString(ring.coords), ego_pose)
                clipped = list(self._geometry_parts(local.intersection(bev), "LineString"))
                if len(clipped) > 1:
                    # Rejoin pieces split at the original ring's start vertex.
                    clipped = self._geometry_parts(linemerge(clipped), "LineString")
                for line in clipped:
                    if line.length == 0:
                        continue
                    if line.is_closed:
                        segments.extend(self._split_boundary_ring(line))
                    else:
                        segments.append(line)

        # Keep the longest visible segments. Canonicalize endpoints to break ties.
        ordered = []
        for line in segments:
            coords = tuple(line.coords)
            ordered.append((-line.length, min(coords, coords[::-1])))
        ordered.sort()
        return [LineString(coords) for _, coords in ordered]

    @staticmethod
    def _geometry_parts(geometry, geom_type):
        if geometry.is_empty:
            return
        if geometry.geom_type == geom_type:
            yield geometry
        elif geometry.geom_type.startswith("Multi") or geometry.geom_type == "GeometryCollection":
            for part in geometry.geoms:
                yield from MFTargetBuilder._geometry_parts(part, geom_type)

    @staticmethod
    def _split_boundary_ring(line: LineString) -> Tuple[LineString, LineString]:
        """Start at the smallest (x, y) vertex and cut again halfway by arclength."""
        coords = list(line.coords)[:-1]
        start = min(range(len(coords)), key=coords.__getitem__)
        coords = coords[start:] + coords[:start]
        ring = LineString(coords + coords[:1])
        half = ring.length / 2
        return substring(ring, 0, half), substring(ring, half, ring.length)

    def _compute_agent_targets(self, annotations: Annotations) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts 2D agent bounding boxes in ego coordinates
        :param annotations: annotation dataclass
        :return: tuple of bounding box values and labels (binary)
        """

        max_agents = self._config.num_bounding_boxes
        min_x, min_y, max_x, max_y = self._config.bev_bounds
        agent_states_list: List[npt.NDArray[np.float32]] = []

        for box, name in zip(annotations.boxes, annotations.names):
            box_x, box_y, box_heading, box_length, box_width = (
                box[BoundingBoxIndex.X],
                box[BoundingBoxIndex.Y],
                box[BoundingBoxIndex.HEADING],
                box[BoundingBoxIndex.LENGTH],
                box[BoundingBoxIndex.WIDTH],
            )

            if name == "vehicle" and min_x <= box_x <= max_x and min_y <= box_y <= max_y:
                agent_states_list.append(
                    np.array([box_x, box_y, box_heading, box_length, box_width], dtype=np.float32)
                )

        agents_states_arr = np.array(agent_states_list)

        # filter num_instances nearest
        agent_states = np.zeros((max_agents, BoundingBox2DIndex.size()), dtype=np.float32)
        agent_labels = np.zeros(max_agents, dtype=bool)

        if len(agents_states_arr) > 0:
            distances = np.linalg.norm(agents_states_arr[..., BoundingBox2DIndex.POINT], axis=-1)
            argsort = np.argsort(distances)[:max_agents]

            # filter detections
            agents_states_arr = agents_states_arr[argsort]
            agent_states[: len(agents_states_arr)] = agents_states_arr
            agent_labels[: len(agents_states_arr)] = True

        return torch.tensor(agent_states), torch.tensor(agent_labels)

    def _compute_bev_semantic_map(
            self, annotations: Annotations, map_api: AbstractMap, ego_pose: StateSE2, *, road_mask=None
    ) -> torch.Tensor:
        """
        Creates sematic map in BEV
        :param annotations: annotation dataclass
        :param map_api: map interface of nuPlan
        :param ego_pose: ego pose in global frame
        :return: 2D torch tensor of semantic labels
        """

        bev_semantic_map = np.zeros(self._config.bev_semantic_frame, dtype=np.int64)
        for label, (entity_type, layers) in self._config.bev_semantic_classes.items():
            if label == 1 and road_mask is not None:
                entity_mask = road_mask
            elif entity_type == "polygon":
                entity_mask = self._compute_map_polygon_mask(map_api, ego_pose, layers)
            elif entity_type == "linestring":
                entity_mask = self._compute_map_linestring_mask(map_api, ego_pose, layers)
            else:
                entity_mask = self._compute_box_mask(annotations, layers)
            bev_semantic_map[entity_mask] = label

        return torch.Tensor(bev_semantic_map)

    def _geometry_local_coords(self, geometry: Any, origin: StateSE2) -> Any:
        """
        Transform shapely geometry in local coordinates of origin.
        :param geometry: shapely geometry
        :param origin: pose dataclass
        :return: shapely geometry
        """

        a = np.cos(origin.heading)
        b = np.sin(origin.heading)
        d = -np.sin(origin.heading)
        e = np.cos(origin.heading)
        xoff = -origin.x
        yoff = -origin.y

        translated_geometry = affinity.affine_transform(geometry, [1, 0, 0, 1, xoff, yoff])
        rotated_geometry = affinity.affine_transform(translated_geometry, [a, b, d, e, 0, 0])

        return rotated_geometry

    def _coords_to_pixel(self, coords):
        """
        Transform local coordinates in pixel indices of BEV map
        :param coords: _description_
        :return: _description_
        """

        # NOTE: remove half in backward direction
        pixel_center = np.array([[0, self._config.bev_pixel_width / 2.0]])
        coords_idcs = (coords / self._config.bev_pixel_size) + pixel_center

        return coords_idcs.astype(np.int32)

    def _compute_map_polygon_mask(
            self, map_api: AbstractMap, ego_pose: StateSE2, layers: List[SemanticMapLayer]
    ) -> npt.NDArray[np.bool_]:
        """
        Compute binary mask given a map layer class
        :param map_api: map interface of nuPlan
        :param ego_pose: ego pose in global frame
        :param layers: map layers
        :return: binary mask as numpy array
        """

        map_object_dict = map_api.get_proximal_map_objects(
            point=ego_pose.point, radius=self._config.bev_radius, layers=layers
        )
        map_polygon_mask = np.zeros(self._config.bev_semantic_frame[::-1], dtype=np.uint8)
        for layer in layers:
            for map_object in map_object_dict[layer]:
                polygon: Polygon = self._geometry_local_coords(map_object.polygon, ego_pose)
                exterior = np.array(polygon.exterior.coords).reshape((-1, 1, 2))
                exterior = self._coords_to_pixel(exterior)
                cv2.fillPoly(map_polygon_mask, [exterior], color=255, shift=self._semantic_raster_shift)
        # OpenCV has origin on top-left corner
        map_polygon_mask = np.rot90(map_polygon_mask)[::-1]
        return map_polygon_mask > 0

    def _compute_map_linestring_mask(
            self, map_api: AbstractMap, ego_pose: StateSE2, layers: List[SemanticMapLayer]
    ) -> npt.NDArray[np.bool_]:
        """
        Compute binary of linestring given a map layer class
        :param map_api: map interface of nuPlan
        :param ego_pose: ego pose in global frame
        :param layers: map layers
        :return: binary mask as numpy array
        """
        map_object_dict = map_api.get_proximal_map_objects(
            point=ego_pose.point, radius=self._config.bev_radius, layers=layers
        )
        map_linestring_mask = np.zeros(self._config.bev_semantic_frame[::-1], dtype=np.uint8)
        for layer in layers:
            for map_object in map_object_dict[layer]:
                linestring: LineString = self._geometry_local_coords(
                    map_object.baseline_path.linestring, ego_pose
                )
                points = np.array(linestring.coords).reshape((-1, 1, 2))
                points = self._coords_to_pixel(points)
                cv2.polylines(map_linestring_mask, [points], isClosed=False, color=255, thickness=2,
                              shift=self._semantic_raster_shift)
        # OpenCV has origin on top-left corner
        map_linestring_mask = np.rot90(map_linestring_mask)[::-1]
        return map_linestring_mask > 0

    def _compute_box_mask(
            self, annotations: Annotations, layers: TrackedObjectType
    ) -> npt.NDArray[np.bool_]:
        """
        Compute binary of bounding boxes in BEV space
        :param annotations: annotation dataclass
        :param layers: bounding box labels to include
        :return: binary mask as numpy array
        """
        box_polygon_mask = np.zeros(self._config.bev_semantic_frame[::-1], dtype=np.uint8)
        for name_value, box_value in zip(annotations.names, annotations.boxes):
            agent_type = tracked_object_types[name_value]
            if agent_type in layers:
                # box_value = (x, y, z, length, width, height, yaw)
                x, y, heading = box_value[0], box_value[1], box_value[-1]
                box_length, box_width, box_height = box_value[3], box_value[4], box_value[5]
                agent_box = OrientedBox(StateSE2(x, y, heading), box_length, box_width, box_height)
                exterior = np.array(agent_box.geometry.exterior.coords).reshape((-1, 1, 2))
                exterior = self._coords_to_pixel(exterior)
                cv2.fillPoly(box_polygon_mask, [exterior], color=255, shift=self._semantic_raster_shift)
        # OpenCV has origin on top-left corner
        box_polygon_mask = np.rot90(box_polygon_mask)[::-1]
        return box_polygon_mask > 0

    @staticmethod
    def _query_map_objects(
            self, map_api: AbstractMap, ego_pose: StateSE2, layers: List[SemanticMapLayer]
    ) -> List[MapObject]:
        """
        Queries map objects
        :param map_api: map interface of nuPlan
        :param ego_pose: ego pose in global frame
        :param layers: map layers
        :return: list of map objects
        """

        # query map api with interesting layers
        map_object_dict = map_api.get_proximal_map_objects(
            point=ego_pose.point, radius=self, layers=layers
        )
        map_objects: List[MapObject] = []
        for layer in layers:
            map_objects += map_object_dict[layer]
        return map_objects
