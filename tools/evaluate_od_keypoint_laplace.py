"""Evaluate five-point vehicle Laplace predictions on fixed NAVSIM cache frames."""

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
from matplotlib.patches import Ellipse, Patch

from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel
from navsim.agents.meanfuser.od_head import box_keypoints, match_od_boxes
from navsim.planning.training.dataset import load_feature_target_from_pickle


def summarize(mu, scale, target):
    if len(mu) == 0:
        return {"matched_points": 0}
    error = (mu - target).abs()
    half_width = math.log(10) * scale
    return {
        "matched_points": mu.numel() // 2,
        "mean_distance_m": error.norm(dim=-1).mean().item(),
        "nll_per_coordinate": -torch.distributions.Laplace(mu, scale).log_prob(target).mean().item(),
        "mean_width_90_xy_m": (2 * half_width).mean(dim=(0, 1)).tolist(),
        "coverage_90_xy": (error <= half_width).float().mean(dim=(0, 1)).tolist(),
    }


def plot_frame(path, token, gt, mu, scale, bounds):
    fig, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    ellipse_color = "#2863a4"
    ellipse_alpha = 0.2
    half_widths = math.log(10) * scale
    # In the plot, the horizontal axis is ego y and the vertical axis is ego x.
    ellipses = [
        Ellipse((y, x), width=2 * dy, height=2 * dx)
        for (x, y), (dx, dy) in zip(mu.reshape(-1, 2).tolist(), half_widths.reshape(-1, 2).tolist())
    ]
    if ellipses:
        ax.add_collection(PatchCollection(ellipses, facecolor=ellipse_color, edgecolor="none",
                                          alpha=ellipse_alpha))
    for points, color, label in ((gt, "#15704b", "GT"), (mu, "#922e62", "GT-matched predictions")):
        for index, box in enumerate(points):
            outline = box[[1, 2, 3, 4, 1]]
            ax.plot(outline[:, 1], outline[:, 0], color=color, label=label if index == 0 else None)
            ax.scatter(box[:, 1], box[:, 0], s=10, color=color, zorder=3)
    ax.scatter(0, 0, color="#252525", marker="^", label="Ego", zorder=3)
    min_x, min_y, max_x, max_y = bounds
    ax.set(aspect="equal", xlim=(max_y, min_y), ylim=(min_x, max_x),
           xlabel="Ego y (m, left positive)", ylabel="Ego x (m, forward positive)",
           title=f"Vehicle OD · {token}")
    handles, labels = ax.get_legend_handles_labels()
    if ellipses:
        handles.append(Patch(facecolor=ellipse_color, edgecolor="none", alpha=ellipse_alpha))
        labels.append("Ellipse semiaxes from 90% marginal intervals")
    ax.legend(handles, labels)
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def evaluate(args):
    agent_yaml = OmegaConf.load(args.agent_config)
    config = instantiate(agent_yaml.get("agent", agent_yaml).config)
    config.image_pretrained = False
    config.use_road_boundary = config.train_road_boundary_only = False
    config.train_perception_only = False
    config.use_od = config.train_od_only = config.use_od_keypoint_laplace = True
    model = MeanfuserModel(config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    prefix = "agent.meanfuser_model."
    model.load_state_dict({
        key[len(prefix):]: value for key, value in checkpoint["state_dict"].items()
        if key.startswith(prefix) and not key.startswith(f"{prefix}_vector_map_head.")
    })
    steps = checkpoint.get("global_step")
    del checkpoint
    model.to(args.device).eval()
    args.out.mkdir(parents=True, exist_ok=True)

    scenes, all_mu, all_scale, all_target = {}, [], [], []
    for frame in args.frame:
        token = frame.name
        features = default_collate([load_feature_target_from_pickle(frame / "transfuser_feature.gz")])
        features = {
            key: [tensor.to(args.device) for tensor in value] if isinstance(value, list) else value.to(args.device)
            for key, value in features.items()
        }
        targets = load_feature_target_from_pickle(frame / f"{args.target_cache_name}.gz")
        gt = targets["agent_states"][targets["agent_labels"].bool()].float()
        output = model(features)
        query, matched = match_od_boxes(output["od_exist_logits"][0], output["od_boxes"][0], gt.to(args.device))
        mu = output["od_keypoint_mu"][0, query].cpu()
        scale = output["od_keypoint_scale"][0, query].cpu()
        gt_points = box_keypoints(gt)
        target = gt_points[matched.cpu()]
        file_name = f"od_keypoint_laplace_ellipse_{token}.png"
        plot_frame(args.out / file_name, token, gt_points, mu, scale, config.bev_bounds)
        scenes[token] = {
            "gt_vehicles": len(gt),
            "matched_vehicles": len(query),
            "matched_rear_vehicles": int((target[:, 0, 0] < 0).sum()),
            "center": summarize(mu[:, :1], scale[:, :1], target[:, :1]),
            "corners": summarize(mu[:, 1:], scale[:, 1:], target[:, 1:]),
            "plot": file_name,
        }
        all_mu.append(mu)
        all_scale.append(scale)
        all_target.append(target)

    mu, scale, target = map(torch.cat, (all_mu, all_scale, all_target))
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_step": steps,
        "split": args.split,
        "selection": "Hungarian GT matches, no score threshold",
        "matched_vehicles": len(mu),
        "matched_rear_vehicles": sum(scene["matched_rear_vehicles"] for scene in scenes.values()),
        "center": summarize(mu[:, :1], scale[:, :1], target[:, :1]),
        "corners": summarize(mu[:, 1:], scale[:, 1:], target[:, 1:]),
        "scenes": scenes,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path,
                        default=root / "navsim/planning/script/config/common/agent/meanfuser_agent.yaml")
    parser.add_argument("--frame", type=Path, action="append", required=True,
                        help="Cache directory for one frame. Repeat for additional frames.")
    parser.add_argument("--target-cache-name", default="transfuser_target")
    parser.add_argument("--split", default="navtest", help="Split name recorded in the report.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    args.agent_config = args.agent_config.resolve()
    args.frame = [path.resolve() for path in args.frame]
    args.out = args.out.resolve()
    os.chdir(root)
    evaluate(args)


if __name__ == "__main__":
    main()
