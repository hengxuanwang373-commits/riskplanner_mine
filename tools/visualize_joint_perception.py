"""Render real NAVSIM surround cameras alongside joint Map and OD predictions."""

import argparse
import json
import math
import os
from pathlib import Path

from hydra.utils import instantiate
import matplotlib
from omegaconf import OmegaConf
import torch
from torch.utils.data import default_collate

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

from navsim.agents.meanfuser.eval_config import load_meanfuser_config
from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder, MFTargetBuilder
from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel
from navsim.agents.meanfuser.od_head import box_keypoints, match_od_boxes
from navsim.agents.meanfuser.vector_map_head import match_road_boundaries
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.visualization.camera import add_camera_ax


CAMERAS = (
    ("cam_l0", "Front left"), ("cam_f0", "Front"), ("cam_r0", "Front right"),
    ("cam_l1", "Left"),       (None, ""),          ("cam_r1", "Right"),
    ("cam_l2", "Rear left"),  ("cam_b0", "Rear"),   ("cam_r2", "Rear right"),
)
INPUT_CAMERAS = ("cam_l0", "cam_f0", "cam_r0")
MAP_COLOR = "#843468"
OD_COLOR = "#235aaa"
GT_COLOR = "#188065"
ELLIPSE_ALPHA = 0.2


def add_uncertainty(ax, points, scales, color):
    half_width = math.log(10) * scales
    ellipses = [
        Ellipse((y, x), width=2 * dy, height=2 * dx)
        for (x, y), (dx, dy) in zip(points.reshape(-1, 2).tolist(), half_width.reshape(-1, 2).tolist())
    ]
    if ellipses:
        ax.add_collection(PatchCollection(
            ellipses, facecolor=color, edgecolor="none", alpha=ELLIPSE_ALPHA, zorder=1,
        ))


def add_boundaries(ax, boundaries, color, *, linestyle="-", markers=False):
    for points in boundaries:
        ax.plot(points[:, 1], points[:, 0], color=color, linestyle=linestyle,
                linewidth=1.45, marker="." if markers else None, markersize=2.4, zorder=3)


def add_vehicle_boxes(ax, keypoints, color, *, linestyle="-", markers=False):
    for points in keypoints:
        outline = points[[1, 2, 3, 4, 1]]
        ax.plot(outline[:, 1], outline[:, 0], color=color, linestyle=linestyle, linewidth=1.2, zorder=3)
        center, front = points[0], points[1:3].mean(dim=0)
        ax.annotate("", xy=(front[1], front[0]), xytext=(center[1], center[0]),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8}, zorder=3)
        if markers:
            ax.scatter(points[:, 1], points[:, 0], color=color, s=5, zorder=4)


def plot_bev(ax, title, bounds, boundaries, vehicles, *, gt=None):
    map_mu, map_scale = boundaries
    od_mu, od_scale = vehicles
    add_uncertainty(ax, map_mu, map_scale, MAP_COLOR)
    add_uncertainty(ax, od_mu[:, 0], od_scale, OD_COLOR)
    if gt is not None:
        add_boundaries(ax, gt[0], GT_COLOR, linestyle="--")
        add_vehicle_boxes(ax, gt[1], GT_COLOR, linestyle="--")
    add_boundaries(ax, map_mu, MAP_COLOR, markers=True)
    add_vehicle_boxes(ax, od_mu, OD_COLOR, markers=True)
    ax.scatter(0, 0, color="#20252c", marker="^", s=30, zorder=5)
    min_x, min_y, max_x, max_y = bounds
    ax.set(xlim=(max_y, min_y), ylim=(min_x, max_x), aspect="equal",
           xlabel="Ego y (m, left +)", ylabel="Ego x (m, forward +)")
    ax.set_title(title, fontsize=11, pad=10)
    ax.tick_params(labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(color="#e5e8ec", linewidth=0.6)


def render(path, token, cameras, bounds, mapped, detected, matches, targets, threshold, epoch):
    fig = plt.figure(figsize=(21, 8.25), facecolor="white")
    grid = fig.add_gridspec(1, 3, width_ratios=(2.15, 1, 1), left=0.025, right=0.985,
                           top=0.87, bottom=0.16, wspace=0.18)
    camera_grid = grid[0].subgridspec(3, 3, wspace=0.045, hspace=0.16)
    for index, (name, label) in enumerate(CAMERAS):
        ax = fig.add_subplot(camera_grid[index // 3, index % 3])
        ax.set_axis_off()
        if name is None:
            ax.text(0.5, 0.59, "8 recorded camera views", ha="center", va="center",
                    fontsize=12, weight="semibold", color="#253145")
            ax.text(0.5, 0.42, "* Model input cameras", ha="center", va="center",
                    fontsize=10, color="#4c586b")
            continue
        add_camera_ax(ax, getattr(cameras, name))
        marker = "*" if name in INPUT_CAMERAS else ""
        ax.set_title(f"{label} · {name.upper()}{marker}", fontsize=9, pad=4)

    pred_title = f"Prediction BEV · score ≥ {threshold:g}\n{len(mapped[0])} boundaries · {len(detected[0])} vehicles"
    map_match, od_match = matches
    match_title = f"GT + matched predictions\n{len(map_match)} boundaries · {len(od_match)} vehicles matched"
    plot_bev(fig.add_subplot(grid[1]), pred_title, bounds, mapped, detected)
    plot_bev(fig.add_subplot(grid[2]), match_title, bounds,
             (mapped[0][map_match], mapped[1][map_match]),
             (detected[0][od_match], detected[1][od_match]), gt=targets)

    fig.suptitle(f"MeanFuser joint perception  ·  NAVSIM {token}  ·  Epoch {epoch}",
                 fontsize=17, weight="semibold", y=0.97)
    fig.legend(handles=[
        Line2D([], [], color=MAP_COLOR, label="Predicted road boundary"),
        Line2D([], [], color=OD_COLOR, label="Predicted vehicle"),
        Line2D([], [], color=GT_COLOR, linestyle="--", label="GT"),
        Line2D([], [], color="#20252c", marker="^", linestyle="none", label="Ego"),
        Patch(facecolor=OD_COLOR, alpha=ELLIPSE_ALPHA, label="Ellipse semiaxes: 90% marginal intervals"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.045), frameon=False, ncol=5, fontsize=10)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def select_predictions(outputs, threshold):
    road_keep = outputs["road_boundary_exist_logits"][0].sigmoid() >= threshold
    od_keep = outputs["od_exist_logits"][0].sigmoid() >= threshold
    road = tuple(outputs[f"road_boundary_{key}"][0, road_keep].cpu() for key in ("mu", "scale"))
    vehicles = (box_keypoints(outputs["od_boxes"][0, od_keep].cpu()),
                outputs["od_center_scale"][0, od_keep].cpu())
    return road, vehicles, od_keep


@torch.inference_mode()
def evaluate(args, root):
    config = load_meanfuser_config(args.agent_config)
    config.image_pretrained = False
    config.train_road_boundary_only = config.train_od_only = False
    config.train_perception_only = config.use_road_boundary = config.use_od = config.use_od_center_laplace = True
    model = MeanfuserModel(config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    prefix = "agent.meanfuser_model."
    model.load_state_dict({key[len(prefix):]: value for key, value in checkpoint["state_dict"].items()
                           if key.startswith(prefix)})
    epoch = checkpoint["epoch"] + 1
    step = checkpoint["global_step"]
    del checkpoint
    model.to(args.device).eval()

    filter_root = root / "navsim/planning/script/config/common/train_test_split/scene_filter"
    scene_filter = instantiate(OmegaConf.load(filter_root / "navtest.yaml"))
    scene_filter.log_names = sorted({log for log, _ in args.scene})
    scene_filter.tokens = [token for _, token in args.scene]
    current = scene_filter.num_history_frames - 1
    sensors = SensorConfig(**{name: [current] for name, _ in CAMERAS if name}, lidar_pc=[current])
    loader = SceneLoader(args.dataset / "navsim_logs/test", args.dataset / "sensor_blobs/test",
                         scene_filter, sensors)
    features_builder = MFFeatureBuilder(config)
    targets_builder = MFTargetBuilder(config)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": str(args.checkpoint), "epoch": epoch, "global_step": step, "split": "navtest",
              "threshold": args.threshold, "bev_bounds_m": config.bev_bounds,
              "scale_reinitialized_from_legacy": {
                  "od": model._od_head.center_scale.reinitialized_from_legacy,
                  "map": model._vector_map_head.scale.reinitialized_from_legacy,
              }, "scenes": {}}
    for log, token in args.scene:
        scene = loader.get_scene_from_token(token)
        if scene.scene_metadata.log_name != log:
            raise ValueError(f"Scene {token} is not from log {log}")
        features = default_collate([features_builder.compute_features(scene.get_agent_input())])
        camera = features["camera_feature"][-1].to(args.device)
        model_input = {"camera_feature": camera}
        if not config.latent:
            model_input["lidar_feature"] = features["lidar_feature"].to(args.device)
        predictions = model(model_input)
        road, vehicles, od_keep = select_predictions(predictions, args.threshold)
        targets = targets_builder.compute_targets(scene)
        road_gt = targets["road_boundary_points"][targets["road_boundary_valid_mask"]]
        od_gt = targets["agent_states"][targets["agent_labels"]]
        road_query, _, _ = match_road_boundaries(road[0], road_gt)
        od_query, _ = match_od_boxes(predictions["od_exist_logits"][0, od_keep].cpu(),
                                     predictions["od_boxes"][0, od_keep].cpu(), od_gt)
        png_name = f"joint_epoch{epoch:02d}_surround_bev_{token}.png"
        render(args.out / png_name, token, scene.frames[current].cameras, config.bev_bounds, road, vehicles,
               (road_query, od_query), (road_gt, box_keypoints(od_gt)), args.threshold, epoch)
        report["scenes"][token] = {
            "log": log, "png": png_name, "camera_views": [name for name, _ in CAMERAS if name],
            "map": {"predictions": len(road[0]), "gt": len(road_gt), "matched": len(road_query)},
            "od": {"predictions": len(vehicles[0]), "gt": len(od_gt), "matched": len(od_query),
                   "rear_gt": int((od_gt[:, 0] < 0).sum())},
        }
        print(f"Saved {args.out / png_name}", flush=True)
    (args.out / "visualization.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path, required=True, help="Joint training Hydra config.yaml")
    parser.add_argument("--scene", nargs=2, metavar=("LOG", "TOKEN"), action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be within [0, 1]")
    for name in ("dataset", "checkpoint", "agent_config", "out"):
        setattr(args, name, getattr(args, name).resolve())
    os.chdir(root)
    evaluate(args, root)


if __name__ == "__main__":
    main()
