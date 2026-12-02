"""Plot road boundary GT and evaluate a trained checkpoint on fixed NAVSIM scenes."""

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse, Patch
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import default_collate

from navsim.agents.meanfuser.eval_config import load_meanfuser_config
from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder, MFTargetBuilder
from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel
from navsim.agents.meanfuser.vector_map_head import match_road_boundaries
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map import SemanticMapLayer


COVERAGES = (0.5, 0.8, 0.9, 0.95)


def summarize(errors, scales):
    if not errors.numel():
        return {"matched_points": 0, "mean_point_error_m": None, "coverage": None}
    return {
        "matched_points": len(errors),
        "mean_point_error_m": errors.norm(dim=-1).mean().item(),
        "axis_mae_m": errors.mean(dim=0).tolist(),
        "coverage": {
            str(level): (errors <= -math.log1p(-level) * scales).float().mean(dim=0).tolist()
            for level in COVERAGES
        },
    }


def plot_scene(path, scene, builder, gt, mu, scales, bounds, *, show_map_edges=True):
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
    ego = StateSE2(*frame.ego_status.ego_pose)
    layers = [SemanticMapLayer.INTERSECTION, SemanticMapLayer.LANE]
    min_x, min_y, max_x, max_y = bounds
    radius = math.hypot(max(abs(min_x), abs(max_x)), max(abs(min_y), abs(max_y)))
    nearby = scene.map_api.get_proximal_map_objects(ego.point, radius, layers)
    for layer, color in zip(layers, ("#efe5ca", "#dbe2ea")):
        for obj in nearby[layer]:
            polygon = builder._geometry_local_coords(obj.polygon, ego)
            coords = np.asarray(polygon.exterior.coords)
            ax.fill(coords[:, 1], coords[:, 0], facecolor=color,
                    edgecolor="#9aa6b2" if show_map_edges else "none",
                    antialiased=show_map_edges, linewidth=0.6)

    for index, points in enumerate(gt.numpy()):
        ax.plot(points[:, 1], points[:, 0], color="#16754d", linewidth=2, marker=".", markersize=3,
                label=f"Boundary GT ({len(gt)})" if index == 0 else None)
    ellipses = []
    for index, points in enumerate(mu.numpy()):
        scale = scales[index].numpy()
        ax.plot(points[:, 1], points[:, 0], color="#913365", linewidth=1.2,
                label=f"Predicted boundaries ({len(mu)})" if index == 0 else None)
        half_width = -math.log1p(-0.9) * scale
        for (x, y), (dx, dy) in zip(points, half_width):
            ellipses.append(Ellipse((y, x), width=2 * dy, height=2 * dx))
    if len(mu):
        ax.add_collection(PatchCollection(ellipses, facecolor="#913365", edgecolor="none",
                                          alpha=0.2, zorder=1))
        mean_scale = scales.mean(dim=-1).numpy()
        markers = ax.scatter(mu[..., 1], mu[..., 0], c=mean_scale, cmap="magma", s=12, zorder=4)
        fig.colorbar(markers, ax=ax, label="Mean Laplace b per point (m)")
    ax.set(xlim=(max_y, min_y), ylim=(min_x, max_x), aspect="equal",
           xlabel="Ego y (m, left positive)", ylabel="Ego x (m, forward)",
           title=scene.scene_metadata.initial_token)
    if len(gt) or len(mu):
        handles, labels = ax.get_legend_handles_labels()
        if ellipses:
            handles.append(Patch(facecolor="#913365", alpha=0.2))
            labels.append("90% marginal intervals")
        ax.legend(handles, labels, loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("navtest", "navtrain"), default="navtest")
    parser.add_argument("--scene", nargs=2, metavar=("LOG", "TOKEN"), required=True, action="append")
    parser.add_argument("--checkpoint", type=Path, help="Trained Lightning checkpoint. Omit for GT plots.")
    parser.add_argument("--agent-config", type=Path, help="MeanFuser agent YAML or Hydra training config.yaml.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--plot-matched-only", action="store_true", help="Plot only predictions assigned to GT.")
    parser.add_argument("--front-only", action="store_true", help="Use the range of legacy road-boundary checkpoints.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be within [0, 1]")

    dataset = args.dataset.resolve()
    output = args.out.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    root = Path(__file__).resolve().parents[1]
    config_root = root / "navsim/planning/script/config/common"
    agent_yaml = args.agent_config or config_root / "agent/meanfuser_agent.yaml"
    config = load_meanfuser_config(agent_yaml)
    config.use_road_boundary = True
    config.use_od = config.train_od_only = config.train_perception_only = False
    if args.front_only:
        config.road_boundary_front_only = True
    config.train_road_boundary_only = False
    config.image_pretrained = False
    os.chdir(root)
    output.mkdir(parents=True, exist_ok=True)

    scene_filter = instantiate(OmegaConf.load(config_root / f"train_test_split/scene_filter/{args.split}.yaml"))
    scene_filter.log_names = sorted({log for log, _ in args.scene})
    scene_filter.tokens = [token for _, token in args.scene]
    sensors = SensorConfig.build_no_sensors()
    model = None
    if checkpoint:
        sensors.cam_l0 = sensors.cam_f0 = sensors.cam_r0 = sensors.lidar_pc = [3]
        prefix = "agent.meanfuser_model."
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        model = MeanfuserModel(config)
        model.load_state_dict({
            key[len(prefix):]: value for key, value in state.items()
            if key.startswith(prefix) and not key.startswith(f"{prefix}_od_head.")
        })
        del state
        model.to(args.device).eval()

    data_split = "test" if args.split == "navtest" else "trainval"
    loader = SceneLoader(data_path=dataset / "navsim_logs" / data_split,
                         sensor_blobs_path=dataset / "sensor_blobs" / data_split,
                         scene_filter=scene_filter, sensor_config=sensors)
    feature_builder, target_builder = MFFeatureBuilder(config), MFTargetBuilder(config)
    report = {
        "split": args.split,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "threshold": args.threshold,
        "road_boundary_bounds_m": config.road_boundary_bounds,
        "coverage_axes": ["x", "y"],
        "scale_reinitialized_from_legacy": (
            model._vector_map_head.scale.reinitialized_from_legacy if model is not None else None
        ),
        "scenes": {},
    }
    all_errors, all_scales = [], []
    exported_predictions = {}
    for log, token in args.scene:
        if token not in loader.scene_frames_dicts:
            raise ValueError(f"Scene {token} could not be found in {log}")
        scene = loader.get_scene_from_token(token)
        if scene.scene_metadata.log_name != log:
            raise ValueError(f"Scene {token} is not from log {log}")
        targets = target_builder.compute_targets(scene)
        gt = targets["road_boundary_points"][targets["road_boundary_valid_mask"]]
        mu = scales = gt[:0]
        metrics = {"log": log, "gt_boundaries": len(gt)}
        if model is not None:
            features = default_collate([feature_builder.compute_features(scene.get_agent_input())])
            batch = {key: [item.to(args.device) for item in value] if isinstance(value, list)
                     else value.to(args.device) for key, value in features.items()}
            with torch.inference_mode():
                predictions = model._vector_map_head(model._encode_bev(batch)[0])
                scores = predictions["road_boundary_exist_logits"][0].sigmoid()
                keep = scores >= args.threshold
                query_ids = keep.nonzero(as_tuple=True)[0].cpu().tolist()
                kept_scores = scores[keep].cpu().tolist()
                mu = predictions["road_boundary_mu"][0, keep].cpu()
                scales = predictions["road_boundary_scale"][0, keep].cpu()
            exported_predictions[token] = {
                "log": log,
                "boundaries": [
                    {"query": index, "existence_score": score, "mu_m": points, "scale_m": scale}
                    for index, score, points, scale in zip(query_ids, kept_scores, mu.tolist(), scales.tolist())
                ],
            }
            query, _, ordered_gt = match_road_boundaries(mu, gt)
            errors = (mu[query] - ordered_gt).abs().reshape(-1, 2)
            matched_scales = scales[query].reshape(-1, 2)
            all_errors.append(errors)
            all_scales.append(matched_scales)
            metrics.update(predicted_boundaries=len(mu), matched_boundaries=len(query))
            metrics.update(summarize(errors, matched_scales))
            if args.plot_matched_only:
                mu, scales = mu[query], scales[query]
        report["scenes"][token] = metrics
        plot_scene(output / f"{token}.png", scene, target_builder, gt, mu, scales, config.road_boundary_bounds,
                   show_map_edges=not args.plot_matched_only)

    if all_errors:
        report["matched_point_metrics"] = summarize(torch.cat(all_errors), torch.cat(all_scales))
    summary = json.dumps(report, indent=2)
    (output / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    if model is not None:
        export = {
            "checkpoint": str(checkpoint),
            "split": args.split,
            "threshold": args.threshold,
            "road_boundary_bounds_m": config.road_boundary_bounds,
            "ego_frame_axes": ["x_forward", "y_left"],
            "scenes": exported_predictions,
        }
        (output / "predictions.json").write_text(json.dumps(export, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
