"""Draw the shared camera crop and distance-gated OD diagnostics on fixed NAVSIM frames."""

import argparse
import json
from pathlib import Path
import pickle

import matplotlib
import numpy as np
from PIL import Image
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from navsim.agents.meanfuser.meanfuser_agent import MeanfuserAgent
from navsim.agents.meanfuser.od_camera_fov import CAMERA_CROPS, CENTER_PLANE_Z_M, centers_in_view, project_centers
from navsim.agents.meanfuser.od_fov_metrics import center_distances, gated_assignment
from navsim.agents.meanfuser.od_head import box_keypoints
from navsim.planning.training.dataset import load_feature_target_from_pickle
from prepare_od_fov_index import CALIBRATION, CONFIG
from run_od_fov_experiment import camera_to_bev, config_for_od, predict, read_index


IN_VIEW = "#007d72"
OUTSIDE = "#778396"
TP = "#1768aa"
FP = "#c33b3b"
FN = "#ca6a05"
FIXED_TOKENS = (("straight", "76dd2e9ad6f753b8"), ("junction", "f5a6d648a71e5d47"))


def nominal_xyz(boxes):
    xy = boxes[..., :2]
    return np.concatenate((xy, np.full_like(xy[..., :1], CENTER_PLANE_Z_M)), axis=-1)


def choose_examples(index):
    tokens = index["tokens"]
    rows = [(label, int(np.flatnonzero(tokens == token)[0])) for label, token in FIXED_TOKENS]
    calibration = tuple(index[key] for key in CALIBRATION)
    pixels, in_camera = project_centers(nominal_xyz(index["boxes"]), calibration)
    crop = index["rectangles"]
    # Find a center near a real left/right camera crop edge, at moderate range.
    side = (0, 2)
    side_pixels = pixels[:, side]
    u, v = side_pixels[..., 0], side_pixels[..., 1]
    limits = crop[:, side, None, :]
    margin = np.minimum(abs(u - limits[..., 0]), abs(u - limits[..., 2]))
    dist = np.linalg.norm(index["boxes"][..., :2], axis=-1)
    keep = ((v >= limits[..., 1]) & (v < limits[..., 3]) & np.isfinite(u)
            & ((dist >= 5) & (dist < 25) & index["valid"])[:, None, :])
    # Favor a GT excluded by the shared rule just outside a lateral crop.
    excluded = ~in_camera.any(axis=1)
    keep &= excluded[:, None]
    visible_count = index["in_view"].sum(axis=-1)
    keep &= ((visible_count >= 2) & (index["valid"].sum(axis=-1) <= 12))[:, None, None]
    chosen = np.unravel_index(np.argmin(np.where(keep, margin, np.inf)), margin.shape)
    if not keep[chosen]:
        raise RuntimeError("No side-edge example found")
    rows.append(("side_edge", int(chosen[0])))
    return rows


def draw_camera(ax, image, rectangle, pixels, inside, camera_mask, name):
    width, height = image.size
    x1, y1, x2, y2 = rectangle
    ax.imshow(image, extent=(0, width, height, 0))
    shade = [(0, 0, width, y1), (0, y2, width, height - y2),
             (0, y1, x1, y2 - y1), (x2, y1, width - x2, y2 - y1)]
    for x, y, w, h in shade:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="#182025", alpha=0.48, edgecolor="none"))
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#f4cf64", linewidth=1))
    for i, (u, v) in enumerate(pixels):
        if not (0 <= u < width and 0 <= v < height):
            continue
        color = IN_VIEW if inside[i] else OUTSIDE
        if camera_mask[i]:
            ax.scatter(u, v, color=color, s=25, edgecolor="white", linewidth=0.6)
        else:
            ax.scatter(u, v, color=color, s=25, marker="x", linewidth=0.8)
        ax.annotate(str(i + 1), (u, v), xytext=(4, 5), textcoords="offset points", color="white",
                    fontsize=6, bbox={"fc": color, "ec": "none", "pad": 0.7})
    ax.set_title(name, fontsize=10)
    ax.set_axis_off()


def draw_outline(ax, points, color, *, linestyle="-", label=None):
    outline = points[[1, 2, 3, 4, 1]]
    ax.plot(outline[:, 1], outline[:, 0], color=color, linewidth=1.3,
            linestyle=linestyle, zorder=3)
    if label:
        ax.annotate(label, (points[0, 1], points[0, 0]), xytext=(4, 4),
                    textcoords="offset points", fontsize=6, color=color,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.35}, zorder=5)


def box_points(boxes):
    return box_keypoints(torch.as_tensor(boxes, dtype=torch.float32)).numpy()


def setup_bev(ax, footprint):
    min_x, min_y, max_x, max_y = CONFIG.bev_bounds
    ax.contourf(footprint[0], footprint[1], footprint[2], levels=[0.5, 1.5],
                colors=["#e0f3ee"], zorder=0)
    ax.scatter(0, 0, marker="^", color="#172536", s=26, zorder=4)
    ax.set(xlim=(max_y, min_y), ylim=(min_x, max_x), aspect="equal",
           xlabel="Ego y (m, left +)", ylabel="Ego x (m, forward +)")
    ax.tick_params(labelsize=7)
    ax.grid(color="#e3e7ec", linewidth=0.55)
    ax.set_axisbelow(True)


def plot_detections(ax, label, boxes, scores, gt, calibration, threshold, gate, footprint):
    keep = centers_in_view(boxes[None, :, :2], calibration, CONFIG.bev_bounds)[0] & (scores >= threshold)
    boxes = boxes[keep]
    distances = center_distances(boxes, gt)
    pred_match, gt_match = gated_assignment(distances, gate)
    pred_points, gt_points = box_points(boxes), box_points(gt)
    paired_pred, paired_gt = set(pred_match.tolist()), set(gt_match.tolist())
    setup_bev(ax, footprint)
    for j, points in enumerate(gt_points):
        draw_outline(ax, points, IN_VIEW if j in paired_gt else FN, linestyle="--")
    for j, points in enumerate(pred_points):
        draw_outline(ax, points, TP if j in paired_pred else FP)
    for p, g in zip(pred_match, gt_match):
        p_xy, g_xy = boxes[p, :2], gt[g, :2]
        ax.plot([p_xy[1], g_xy[1]], [p_xy[0], g_xy[0]], color=TP, linewidth=0.8, zorder=4)
        ax.annotate(f"{distances[p, g]:.2f} m", (p_xy[1], p_xy[0]), xytext=(5, 4), textcoords="offset points",
                    fontsize=6.5, color=TP, zorder=6, bbox={"fc": "white", "ec": "none", "pad": 0.55})
    counts = {"tp": len(pred_match), "fp": len(boxes) - len(pred_match), "fn": len(gt) - len(gt_match)}
    ax.set_title(f"{label}  ·  TP {counts['tp']} / FP {counts['fp']} / FN {counts['fn']}", fontsize=10)
    return counts


def scene_frame(dataset, log, token):
    with (dataset / "navsim_logs/test" / f"{log}.pkl").open("rb") as stream:
        return next(frame for frame in pickle.load(stream) if frame["token"] == token)


def draw_scene(path, label, index, row, dataset, models, threshold, gate, device):
    token, log = str(index["tokens"][row]), str(index["logs"][row])
    frame = scene_frame(dataset, log, token)
    keep = index["valid"][row]
    gt = index["boxes"][row, keep]
    in_view = index["in_view"][row, keep]
    calibration = tuple(index[key][row:row + 1] for key in CALIBRATION)
    pixels, in_camera = project_centers(nominal_xyz(gt)[None], calibration)
    side = np.linspace(-32, 32, 257)
    ys, xs = np.meshgrid(side, side)
    xy = np.stack((xs, ys), axis=-1).reshape(1, -1, 2)
    footprint = (ys, xs, centers_in_view(xy, calibration, CONFIG.bev_bounds).reshape(xs.shape))

    fig = plt.figure(figsize=(15, 10), facecolor="white")
    grid = fig.add_gridspec(2, 3, left=0.045, right=0.98, bottom=0.13, top=0.88,
                           height_ratios=(0.8, 1.4), wspace=0.27, hspace=0.28)
    for camera, (name, _) in enumerate(CAMERA_CROPS):
        meta = frame["cams"][name.upper()]
        with Image.open(dataset / "sensor_blobs/test" / meta["data_path"]) as image:
            draw_camera(fig.add_subplot(grid[0, camera]), image, calibration[4][0, camera],
                        pixels[0, camera], in_view, in_camera[0, camera], name.upper())
    ax = fig.add_subplot(grid[1, 0])
    setup_bev(ax, footprint)
    for i, (points, inside) in enumerate(zip(box_points(gt), in_view)):
        draw_outline(ax, points, IN_VIEW if inside else OUTSIDE, linestyle="-" if inside else "--",
                     label=str(i + 1))
    ax.set_title(f"GT by view  ·  {in_view.sum()} in / {len(gt) - in_view.sum()} out", fontsize=10)

    results = {}
    if models:
        camera = load_feature_target_from_pickle(Path(index["features"][row]))["camera_feature"][-1][None]
        bev = camera_to_bev(models[0][1], camera, device).cpu().numpy()
        for column, (name, model) in enumerate(models, 1):
            boxes, scores = predict(model._od_head, bev, device, 1)
            results[name] = plot_detections(fig.add_subplot(grid[1, column]), name, boxes[0], scores[0],
                                            gt[in_view], calibration, threshold, gate, footprint)
        title = f"{label} · {token} · score ≥ {threshold:g} · center gate {gate:g} m"
    else:
        title = f"{label} · {token} · geometric in-view labels"
    handles = [
        Line2D([], [], color=IN_VIEW, label="In-view GT"),
        Line2D([], [], color=OUTSIDE, linestyle="--", label="Excluded GT"),
    ]
    if models:
        handles += [
            Line2D([], [], color=TP, label="TP / center distance"),
            Line2D([], [], color=FP, label="FP"),
            Line2D([], [], color=FN, linestyle="--", label="FN GT"),
        ]
    fig.suptitle(title, fontsize=16, weight="semibold", y=0.96)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.067), ncol=len(handles), frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"token": token, "gt_total": int(len(gt)), "gt_in_view": int(in_view.sum()), "detections": results}


def main(args):
    index = read_index(args.run / "index/navtest.npz")
    examples = choose_examples(index)
    models = []
    if args.show_old or args.best:
        checkpoints = [("Joint Laplace", True, args.old)]
        if args.best:
            checkpoints.append(("Deterministic OD-only", False, args.best))
        for label, laplace, checkpoint in checkpoints:
            agent = MeanfuserAgent(config_for_od(laplace, False), lr=1e-3,
                                  checkpoint_path=str(checkpoint)).to(args.device).eval()
            models.append((label, agent.meanfuser_model))
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for label, row in examples:
        token = index["tokens"][row]
        png = args.out / f"{label}_{token}.png"
        report[label] = draw_scene(png, label, index, row, args.dataset, models, args.threshold, args.gate, args.device)
        report[label]["figure"] = png.name
        print(png, flush=True)
    (args.out / "scenes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--old", type=Path, default=Path("test/road_od_joint20.Zs70Tv/training/last.ckpt"))
    parser.add_argument("--show-old", action="store_true", help="Include the joint checkpoint before the new run ends")
    parser.add_argument("--best", type=Path, help="Omit to inspect GT and camera crops only")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gate", type=float, default=2.0, choices=(1.0, 2.0))
    args = parser.parse_args()
    main(args)
