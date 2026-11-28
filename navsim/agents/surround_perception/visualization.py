"""Camera reprojection, coverage and ego-frame qualitative panels."""

from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .camera_geometry import project, xy_at_height
from .surround_perception_config import CAMERAS
from .surround_perception_features import SurroundFeatureBuilder


def camera_coverage(features, selected):
    """Measure horizontal (ego z=0) far-field azimuth and finite-range coverage."""
    angles = torch.arange(3600, dtype=torch.float32) / 10 - 180
    radians = angles.deg2rad()
    xy = torch.stack((radians.cos(), radians.sin()), dim=-1)
    directions = xy_at_height(xy, 0.)
    at_infinity = dict(features)
    at_infinity["camera_extrinsics"] = features["camera_extrinsics"].clone()
    at_infinity["camera_extrinsics"][..., :3, 3] = 0
    _, masks = project(100 * directions[None], at_infinity)
    indices = [CAMERAS.index(name) for name in selected]
    rotation = features["camera_extrinsics"][0, :, :3, :3]
    axes = rotation[:, 2, :]

    def intervals(valid):
        padded = np.r_[False, valid.numpy(), False]
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
        return [[round(float(angles[a]), 1), round(float(angles[b]), 1)] for a, b in zip(starts, ends)]

    cameras = {name: dict(yaw_degrees=float(torch.atan2(axes[i, 1], axes[i, 0]).rad2deg()),
                          horizontal_intervals_deg=intervals(masks[0, i]),
                          horizontal_width_deg=round(.1 * int(masks[0, i].sum()), 1))
               for i, name in enumerate(CAMERAS)}
    coverage = {}
    for label, subset in (("selected", indices), ("all_eight", list(range(len(CAMERAS))))):
        mask = masks[0, subset].any(0)
        coverage[label] = {"covered_degrees": round(.1 * int(mask.sum()), 1),
                           "uncovered_intervals_deg": intervals(~mask), "rings": {}}
        for z in (0., .5):
            coverage[label]["rings"][str(z)] = {}
            for radius in (2., 5., 10., 20., 32.):
                coords = xy_at_height(radius * xy, z)
                valid = project(coords[None], features)[1][0, subset].any(0)
                coverage[label]["rings"][str(z)][str(radius)] = round(.1 * int(valid.sum()), 1)
    return {"selected_cameras": list(selected), "resolution_degrees": .1,
            "cameras": cameras, "coverage": coverage}


def camera_panel(dataset, index, targets, path):
    frame = dataset.frames[index]
    all_views = replace(dataset.features.config, camera_names=CAMERAS, image_width=640, image_height=360)
    cameras = dataset.load_cameras(frame, CAMERAS)
    features = SurroundFeatureBuilder(all_views).from_cameras(cameras, np.asarray(frame["lidar2ego"]))
    batch = {name: value.unsqueeze(0) for name, value in features.items()}
    annotations = frame["anns"]
    boxes = torch.as_tensor(annotations["gt_boxes"], dtype=torch.float32)
    states = targets["agent_states"][targets["agent_labels"]]
    # Match on annotated XY to recover their measured center heights.
    centers = boxes[torch.cdist(states[:, :2], boxes[:, :2]).argmin(-1), :3] if len(states) else boxes[:0, :3]
    boundary = targets["road_boundary_points"][targets["road_boundary_valid_mask"]]
    points = torch.cat((centers, xy_at_height(boundary.flatten(0, 1), 0.)))
    pixels, valid = project(points.unsqueeze(0), batch)
    fig, axs = plt.subplots(2, 4, figsize=(15, 5.5), constrained_layout=True)
    max_delta = 0.
    for i, (name, ax) in enumerate(zip(CAMERAS, axs.flat)):
        use = valid[0, i]
        selected = name in dataset.features.config.camera_names
        ax.imshow(features["images"][i].permute(1, 2, 0))
        ax.set_title(f"{name}  {'selected' if selected else 'additional'}")
        ax.axis("off")
        if use.any():
            colors = np.array(["#ffb343"] * len(centers) + ["#4affbe"] * (len(points) - len(centers)))
            xy = pixels[0, i, use].numpy()
            ax.scatter(*xy.T, c=colors[use.numpy()], s=9)
            camera = getattr(cameras, name)
            camera_to_lidar = np.eye(4)
            camera_to_lidar[:3, :3] = camera.sensor2lidar_rotation
            camera_to_lidar[:3, 3] = camera.sensor2lidar_translation
            extrinsic = np.linalg.inv(np.asarray(frame["lidar2ego"]) @ camera_to_lidar)
            camera_xyz = points[use].numpy() @ extrinsic[:3, :3].T + extrinsic[:3, 3]
            expected, _ = cv2.projectPoints(camera_xyz, np.zeros(3), np.zeros(3),
                                             np.asarray(camera.intrinsics, dtype=np.float64),
                                             np.asarray(camera.distortion, dtype=np.float64))
            raw_height, raw_width = camera.image.shape[:2]
            resize = np.array([all_views.image_width / raw_width, all_views.image_height / raw_height])
            expected_resized = (expected[:, 0] + .5) * resize - .5
            max_delta = max(max_delta, float(np.abs(expected_resized - xy).max()))
    fig.suptitle(f"{frame['token']}   |   vehicle centers (amber), sampled road edges (green)")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    result = camera_coverage(batch, dataset.features.config.camera_names)
    result["max_cv2_reprojection_error_pixels"] = max_delta
    result["token"] = frame["token"]
    return result


def bev_panel(features, targets, predictions, bounds, path, threshold=.5):
    xmin, ymin, xmax, ymax = bounds
    grid_x, grid_y = torch.meshgrid(torch.linspace(xmin + (xmax - xmin)/128, xmax - (xmax - xmin)/128, 64),
                                    torch.linspace(ymin + (ymax - ymin)/128, ymax - (ymax - ymin)/128, 64),
                                    indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2)
    coverage = project(xy_at_height(grid, 0.), features)[1].sum(1).reshape(64, 64)
    extent = (ymax, ymin, xmin, xmax)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    coverage_image = axes[0].imshow(coverage.flip(1), origin="lower", extent=extent, cmap="viridis", vmin=0)
    figure.colorbar(coverage_image, ax=axes[0], shrink=.75)
    axes[0].set_title("Ground coverage, number of cameras")
    feature = predictions["bev_feature"][0].float().cpu()
    axes[1].imshow(feature.square().mean(0).sqrt().flip(1), origin="lower", extent=extent, cmap="magma")
    axes[1].set_title("BEV feature RMS")
    ax = axes[2]
    ax.set_title("Ground truth and predictions")
    states = targets["agent_states"][targets["agent_labels"]]
    ax.scatter(states[:, 1], states[:, 0], marker="x", color="darkorange", label="GT vehicle")
    for index, line in enumerate(targets["road_boundary_points"][targets["road_boundary_valid_mask"]]):
        ax.plot(line[:, 1], line[:, 0], color=".65", linewidth=2,
                label="GT boundaries" if index == 0 else None)
    if "od_boxes" in predictions:
        keep = predictions["od_exist_logits"][0].sigmoid() >= threshold
        for index, (box, scale) in enumerate(zip(predictions["od_boxes"][0, keep],
                                                 predictions["od_center_scale"][0, keep])):
            x, y, heading, length, width = box.tolist()
            left, forward = scale.flip(0).tolist()
            ax.errorbar(y, x, xerr=left, yerr=forward, fmt="o", color="tab:blue", alpha=.6, markersize=3,
                        label="OD center ± scale" if index == 0 else None)
            ax.plot([y, y + length / 2 * np.sin(heading)], [x, x + length / 2 * np.cos(heading)],
                    color="tab:blue")
    if "road_boundary_mu" in predictions:
        keep = predictions["road_boundary_exist_logits"][0].sigmoid() >= threshold
        for index, (line, scale) in enumerate(zip(predictions["road_boundary_mu"][0, keep],
                                                  predictions["road_boundary_scale"][0, keep])):
            ax.plot(line[:, 1], line[:, 0], color="tab:green", alpha=.8,
                    label="Map points ± scale" if index == 0 else None)
            ax.errorbar(line[::4, 1], line[::4, 0], xerr=scale[::4, 1], yerr=scale[::4, 0],
                        fmt=".", color="tab:green", alpha=.4)
    ax.legend(loc="lower left")
    for ax in axes:
        ax.set(xlim=(ymax, ymin), ylim=(xmin, xmax), xlabel="y left (m)", ylabel="x forward (m)")
        ax.set_aspect("equal")
        ax.scatter(0, 0, color="white" if ax != axes[2] else "black", s=10)
    figure.savefig(path, dpi=145)
    plt.close(figure)
