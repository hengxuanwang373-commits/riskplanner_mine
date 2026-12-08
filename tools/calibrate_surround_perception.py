"""Fit and evaluate existence and Laplace scale calibration for a frozen checkpoint."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


REPO = Path(__file__).resolve().parents[1]
INVERSE_TEMPERATURE_BOUNDS = (1e-3, 1e3)
PLATT_BOUNDS = (INVERSE_TEMPERATURE_BOUNDS, (-30., 30.))
DISTANCE_SPLIT_M = 15.
MATCH_RADIUS_M = 2.


def local_runtime(dataset_root):
    """Set cache and temp paths before importing PyTorch, SciPy or NAVSIM."""
    sys.dont_write_bytecode = True
    day_root = REPO / "logs" / os.environ.get("RISKPLANNER_LOG_DATE", datetime.now().strftime("%m%d"))
    short_tmp = day_root / "tmp"
    if len(str(short_tmp)) >= 60 or REPO / "logs" not in short_tmp.resolve().parents:
        raise ValueError("TMPDIR must be inside the repository logs and shorter than 60 characters")
    runtime = day_root / "rt" / "calibration"
    paths = {key: runtime / directory for key, directory in {
        "XDG_CACHE_HOME": "cache",
        "XDG_CONFIG_HOME": "config", "XDG_STATE_HOME": "state", "XDG_DATA_HOME": "data",
        "XDG_RUNTIME_DIR": "xdg-runtime",
        "TORCH_HOME": "cache/torch", "CUDA_CACHE_PATH": "cache/cuda", "HF_HOME": "cache/huggingface",
        "MPLCONFIGDIR": "matplotlib", "TRITON_CACHE_DIR": "cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "NUMBA_CACHE_DIR": "cache/numba",
        "PYTHONPYCACHEPREFIX": "pycache",
    }.items()}
    paths.update(TMPDIR=short_tmp, TEMP=short_tmp, TMP=short_tmp)
    for key, directory in paths.items():
        if directory.resolve() != directory:
            raise ValueError(f"Runtime path must resolve to {directory}")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    tempfile.tempdir = str(short_tmp)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["OPENSCENE_DATA_ROOT"] = str(dataset_root)
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    os.environ["GDAL_PAM_ENABLED"] = "NO"
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))

    from navsim.agents.riskplanner.cache_builder import _configure_maps

    _configure_maps(dataset_root)


def fit_temperature(logits, labels):
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import expit

    if not len(logits):
        return None
    signed_error = np.where(labels, -logits, logits)

    def derivative(inverse_temperature):
        return np.mean(signed_error * expit(signed_error * inverse_temperature))

    low, high = INVERSE_TEMPERATURE_BOUNDS
    if derivative(low) >= 0:
        optimum = low
    elif derivative(high) <= 0:
        optimum = high
    else:
        optimum = brentq(derivative, low, high)
    return 1. / optimum


def fit_platt(logits, labels, temperature):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    if not len(logits):
        return None, None
    sign = np.where(labels, 1., -1.)

    def objective(parameters):
        a, b = parameters
        negative_margin = -sign * (a * logits + b)
        nll = np.logaddexp(0., negative_margin).mean()
        derivative = -sign * expit(negative_margin)
        return nll, np.array([(derivative * logits).mean(), derivative.mean()])

    best = (1. / temperature, 0.)
    best_nll, _ = objective(best)
    for initial in (best, (1., 0.)):
        initial_nll, _ = objective(initial)
        if initial_nll < best_nll:
            best, best_nll = initial, initial_nll
        result = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=PLATT_BOUNDS)
        if np.isfinite(result.fun) and result.fun < best_nll:
            best, best_nll = result.x, result.fun
    return float(best[0]), float(best[1])


def existence_metrics(logits, labels, bins):
    import numpy as np
    from scipy.special import expit

    if not len(logits):
        return dict.fromkeys(("nll", "ece", "brier", "mean_pred_prob", "empirical_pos_rate"))
    probability = expit(logits)
    index = np.minimum((probability * bins).astype(int), bins - 1)
    confidence = np.bincount(index, weights=probability, minlength=bins)
    hits = np.bincount(index, weights=labels, minlength=bins)
    return {
        "nll": float(np.logaddexp(0., np.where(labels, -logits, logits)).mean()),
        "ece": float(np.abs(confidence - hits).sum() / len(labels)),
        "brier": float(np.square(probability - labels).mean()),
        "mean_pred_prob": float(probability.mean()),
        "empirical_pos_rate": float(labels.mean()),
    }


def fit_laplace_alpha(residual, scale):
    return float((residual / scale).mean()) if residual.size else None


def laplace_metrics(residual, scale):
    import numpy as np

    if not residual.size:
        return {"coordinate_count": 0, **dict.fromkeys(
            ("nll", "coverage_90", "mean_calibrated_scale", "mean_gaussian_std")
        )}
    nll = (np.log(2. * scale) + residual / scale).mean() if (scale > 0).all() else None
    mean_scale = float(scale.mean())
    return {
        "coordinate_count": int(residual.size),
        "nll": float(nll) if nll is not None else None,
        "coverage_90": float((residual <= math.log(10.) * scale).mean()),
        "mean_calibrated_scale": mean_scale,
        "mean_gaussian_std": math.sqrt(2.) * mean_scale,
    }


def laplace_metrics_by_distance(residual, scale, near, scale_bounds):
    def metrics(error, candidate_scale):
        return {
            "unclipped": laplace_metrics(error, candidate_scale),
            "clamped": laplace_metrics(error, candidate_scale.clip(*scale_bounds)),
        }

    return {
        **metrics(residual, scale),
        "distance_bins": {
            "le_15m": metrics(residual[near], scale[near]),
            "gt_15m": metrics(residual[~near], scale[~near]),
        },
    }


@dataclass(frozen=True)
class FrameMetadata:
    log_name: str
    scene_name: str

    @classmethod
    def from_frame(cls, frame):
        log_name = frame["log_name"]
        return cls(log_name, frame.get("scene_name") or log_name)


def split_groups(metadata, group_by):
    """Return the sorted even-indexed and odd-indexed group names."""
    groups = sorted({getattr(frame, group_by) for frame in metadata})
    return groups[::2], groups[1::2]


class Samples:
    def __init__(self):
        self.metadata = []
        self.logits, self.labels = [], []
        self.residual, self.scale, self.distance = [], [], []

    def add(self, metadata, logits, matched, prediction, truth, scale):
        import torch

        labels = torch.zeros_like(logits, dtype=torch.bool)
        labels[matched] = True
        self.metadata.append(metadata)
        self.logits.append(logits.numpy())
        self.labels.append(labels.numpy())
        self.residual.append((prediction - truth).abs().numpy())
        self.scale.append(scale.numpy())
        self.distance.append(prediction.norm(dim=-1).numpy())

    def arrays(self, group_by=None, groups=()):
        import numpy as np

        groups = set(groups)
        indices = [index for index, frame in enumerate(self.metadata)
                   if group_by is None or getattr(frame, group_by) in groups]
        logits, labels, residual, scale, distance = (
            np.concatenate([column[index] for index in indices]).astype(dtype, copy=False)
            for column, dtype in ((self.logits, np.float64), (self.labels, bool),
                                  (self.residual, np.float64), (self.scale, np.float64),
                                  (self.distance, np.float64))
        )
        if not all(np.isfinite(values).all() for values in (logits, residual, scale, distance)) or (scale <= 0).any():
            raise ValueError("Checkpoint yielded invalid calibration observations")
        return logits, labels, residual, scale, distance


def fit_calibration(observations, nms_radius):
    logits, labels, residual, scale, distance = observations
    temperature = fit_temperature(logits, labels)
    a, b = fit_platt(logits, labels, temperature)
    near = distance <= DISTANCE_SPLIT_M
    return {
        "platt_a": a,
        "platt_b": b,
        "temperature": temperature,
        "laplace_alpha": fit_laplace_alpha(residual, scale),
        "laplace_alpha_le_15m": fit_laplace_alpha(residual[near], scale[near]),
        "laplace_alpha_gt_15m": fit_laplace_alpha(residual[~near], scale[~near]),
        "nms_radius_m": nms_radius,
    }


def evaluate_calibration(observations, parameters, bins, scale_bounds):
    import numpy as np

    logits, labels, residual, scale, distance = observations
    temperature = parameters["temperature"]
    a, b = parameters["platt_a"], parameters["platt_b"]
    near = distance <= DISTANCE_SPLIT_M
    alpha = parameters["laplace_alpha"]
    near_alpha, far_alpha = parameters["laplace_alpha_le_15m"], parameters["laplace_alpha_gt_15m"]
    scale_global = None if alpha is None else scale * alpha
    scale_binned = scale_global
    if near_alpha is not None and far_alpha is not None:
        scale_binned = scale * np.where(near, near_alpha, far_alpha)[:, None]

    temperature_metrics = None if temperature is None else existence_metrics(logits / temperature, labels, bins)
    global_metrics = None if scale_global is None else laplace_metrics_by_distance(
        residual, scale_global, near, scale_bounds,
    )
    binned_metrics = global_metrics if scale_binned is scale_global else laplace_metrics_by_distance(
        residual, scale_binned, near, scale_bounds,
    )
    return {
        "count": len(logits),
        "positives": int(labels.sum()),
        "metrics_before": existence_metrics(logits, labels, bins),
        "metrics_after_temperature": temperature_metrics,
        "metrics_after_platt": None if a is None else existence_metrics(a * logits + b, labels, bins),
        "laplace_metrics_before": laplace_metrics_by_distance(residual, scale, near, scale_bounds),
        "laplace_metrics_after_global": global_metrics,
        "laplace_metrics_after_distance_bins": binned_metrics,
    }


def heldout_report(samples, group_by, nms_radius, bins, scale_bounds):
    fit_groups, eval_groups = split_groups(samples.metadata, group_by)
    report = {"group_by": group_by, "fit_groups": fit_groups, "eval_groups": eval_groups}
    if not eval_groups:
        return {**report, "status": "skipped", "reason": f"Only one unique {group_by} was collected."}
    fit = samples.arrays(group_by, fit_groups)
    parameters = fit_calibration(fit, nms_radius)
    fit_metrics = evaluate_calibration(fit, parameters, bins, scale_bounds)
    del fit
    evaluation = samples.arrays(group_by, eval_groups)
    fitting_groups = set(fit_groups)
    fit_frames = sum(getattr(frame, group_by) in fitting_groups for frame in samples.metadata)
    return {
        **report,
        "status": "evaluated",
        "parameters": parameters,
        "fit_frames": fit_frames,
        "eval_frames": len(samples.metadata) - fit_frames,
        "fit": fit_metrics,
        "eval": evaluate_calibration(evaluation, parameters, bins, scale_bounds),
    }


def legacy_summaries(full_fit):
    """Keep the original existence and Laplace summary fields available."""
    temperature = full_fit["temperature"]
    existence = {
        "count": full_fit["count"],
        "positives": full_fit["positives"],
        "temperature": temperature,
        "temperature_at_search_bound": temperature in (1. / bound for bound in INVERSE_TEMPERATURE_BOUNDS),
        "before": full_fit["metrics_before"],
        "after": full_fit["metrics_after_temperature"],
    }
    before = full_fit["laplace_metrics_before"]
    global_after = full_fit["laplace_metrics_after_global"]
    binned_after = full_fit["laplace_metrics_after_distance_bins"]

    def scale_summary(raw, calibrated, alpha):
        return {
            "coordinate_count": raw["unclipped"]["coordinate_count"],
            "alpha": alpha,
            "before": raw["unclipped"],
            "after": None if calibrated is None else calibrated["unclipped"],
        }

    return {
        "existence": existence,
        "laplace": {
            "global": scale_summary(before, global_after, full_fit["laplace_alpha"]),
            "distance_bins": {
                name: scale_summary(raw, binned_after["distance_bins"][name] if binned_after else None,
                                    full_fit[f"laplace_alpha_{name}"])
                for name, raw in before["distance_bins"].items()
            },
        },
    }


def calibration_report(samples, bins, nms_radius, scale_bounds):
    if not samples.metadata:
        return None
    observations = samples.arrays()
    parameters = fit_calibration(observations, nms_radius)
    full_fit = {**parameters, **evaluate_calibration(observations, parameters, bins, scale_bounds)}
    del observations
    return {
        "full_fit": full_fit,
        "heldout_scene_split": heldout_report(samples, "scene_name", nms_radius, bins, scale_bounds),
        "heldout_log_split": heldout_report(samples, "log_name", nms_radius, bins, scale_bounds),
        **legacy_summaries(full_fit),
    }


@dataclass(frozen=True)
class ODFrame:
    boxes: "torch.Tensor"
    logits: "torch.Tensor"
    visible_gt_boxes: "torch.Tensor"
    drivable: "torch.Tensor"


def collect_od(samples, frames, metadata, outputs, targets, config):
    import torch
    from navsim.agents.surround_perception.heatmap_od import drivable_at
    from navsim.agents.surround_perception.metrics import assignments

    boxes = outputs["od_boxes"]
    centers = boxes[..., :2]
    drivable = drivable_at(targets["bev_semantic_map"], centers, config.bev_bounds)
    for i, frame in enumerate(metadata):
        gt_boxes = targets["agent_states"][i, targets["agent_visible_mask"][i]]
        gt = gt_boxes[:, :2]
        query, target = assignments(torch.cdist(centers[i], gt), MATCH_RADIUS_M)
        logits = outputs["od_exist_logits"][i]
        samples.add(frame, logits, query, centers[i, query], gt[target], outputs["od_center_scale"][i, query])
        frames.append(ODFrame(boxes[i], logits, gt_boxes, drivable[i]))


def collect_map(samples, metadata, outputs, targets, observable):
    import torch
    from navsim.agents.surround_perception.metrics import assignments

    for i, points in enumerate(outputs["road_boundary_mu"]):
        valid = targets["road_boundary_point_visible_mask"][i].any(dim=1)
        gt = targets["road_boundary_points"][i, valid]
        mask = targets["road_boundary_point_visible_mask"][i, valid]
        candidate = points[observable[i]]
        forward = ((candidate[:, None] - gt).norm(dim=-1) * mask).sum(-1) / mask.sum(-1)
        backward = ((candidate[:, None] - gt.flip(1)).norm(dim=-1) * mask.flip(1)).sum(-1) / mask.sum(-1)
        query, target = assignments(torch.minimum(forward, backward), MATCH_RADIUS_M)
        reverse = backward[query, target] < forward[query, target]
        paired = torch.where(reverse[:, None, None], gt[target].flip(1), gt[target])
        point_mask = torch.where(reverse[:, None], mask[target].flip(1), mask[target])
        samples.add(metadata[i], outputs["road_boundary_exist_logits"][i, observable[i]], query,
                    candidate[query][point_mask], paired[point_mask],
                    outputs["road_boundary_scale"][i, observable[i]][query][point_mask])


@dataclass
class DetectionCounts:
    predictions: int = 0
    targets: int = 0
    matches: int = 0
    corridor_predictions: int = 0
    corridor_targets: int = 0
    corridor_matches: int = 0
    drivable_false_positives: int = 0

    def update(self, centers, gt, corridor_centers, corridor_gt, drivable):
        import torch
        from navsim.agents.surround_perception.metrics import assignments

        matched, _ = assignments(torch.cdist(centers, gt), MATCH_RADIUS_M)
        corridor_matched, _ = assignments(torch.cdist(corridor_centers, corridor_gt), MATCH_RADIUS_M)
        drivable[matched] = False
        self.predictions += len(centers)
        self.targets += len(gt)
        self.matches += len(matched)
        self.corridor_predictions += len(corridor_centers)
        self.corridor_targets += len(corridor_gt)
        self.corridor_matches += len(corridor_matched)
        self.drivable_false_positives += int(drivable.sum())

    def report(self, frames):
        return {
            "global_precision": self.matches / max(self.predictions, 1),
            "global_recall": self.matches / max(self.targets, 1),
            "global_f1": 2 * self.matches / max(self.predictions + self.targets, 1),
            "corridor_f1": 2 * self.corridor_matches / max(self.corridor_predictions + self.corridor_targets, 1),
            "drivable_fp_per_frame": self.drivable_false_positives / frames,
            "mean_predictions_per_frame": self.predictions / frames,
        }


def nms_ablation(frames, parameters, nms_radius, config):
    import torch
    from navsim.agents.surround_perception.heatmap_od import in_corridor
    from navsim.agents.surround_perception.od_postprocess import bev_center_nms_mask, platt_probability

    counts = {}
    batch_size = 128
    for start in range(0, len(frames), batch_size):
        batch = frames[start:start + batch_size]
        boxes = torch.stack([frame.boxes for frame in batch])
        logits = torch.stack([frame.logits for frame in batch])
        raw = platt_probability(logits)
        platt = platt_probability(logits, parameters["platt_a"], parameters["platt_b"])
        raw_nms = bev_center_nms_mask(boxes, raw, radius=nms_radius, score_threshold=.50)
        # Lower-scored queries cannot suppress a detection at a higher threshold.
        platt_nms = bev_center_nms_mask(boxes, platt, radius=nms_radius, score_threshold=.40)
        masks = {
            "raw_no_nms_050": raw >= .50,
            "raw_nms_050": raw_nms,
            "platt_no_nms_040": platt >= .40,
            "platt_nms_040": platt_nms,
            "platt_no_nms_050": platt >= .50,
            "platt_nms_050": platt_nms & (platt >= .50),
        }
        for i, frame in enumerate(batch):
            centers, gt = boxes[i, :, :2], frame.visible_gt_boxes[:, :2]
            in_corridor_mask = in_corridor(centers, config.od_corridor)
            corridor_gt = gt[in_corridor(gt, config.od_corridor)]
            for name, keep in masks.items():
                selected = keep[i]
                counts.setdefault(name, DetectionCounts()).update(
                    centers[selected], gt, centers[selected & in_corridor_mask], corridor_gt, frame.drivable[selected],
                )
    return {name: count.report(len(frames)) for name, count in counts.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OPENSCENE_DATA_ROOT",
                                                                              REPO.parent / "dataset")))
    parser.add_argument("--split", choices=("mini", "full_trainval", "trainval"), default="mini")
    parser.add_argument("--val-log", action="append", help="Explicit validation log name, repeatable")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "float32"), default="bf16")
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--nms-radius", type=float, default=1.5, help="BEV NMS radius in meters (<= 0 disables NMS)")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if REPO / "logs" not in output_path.parents:
        parser.error("--output must be inside the repository logs directory")
    if min(args.batch_size, args.ece_bins, args.limit or 1) <= 0 or args.limit == 0:
        parser.error("Batch size, limit and number of ECE bins must be positive")
    if args.num_workers < 0 or not math.isfinite(args.nms_radius):
        parser.error("Worker count must be nonnegative and NMS radius must be finite")
    local_runtime(args.dataset_root.resolve())

    import torch
    from torch.utils.data import DataLoader

    from navsim.agents.surround_perception.camera_geometry import visible, xy_at_height
    from navsim.agents.surround_perception.dataset import SurroundDataset
    from navsim.agents.surround_perception.surround_perception_agent import (
        SurroundPerceptionAgent, read_perception_checkpoint,
    )
    from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    state, saved = read_perception_checkpoint(args.checkpoint, mmap=True)
    if saved is None:
        parser.error("Checkpoint needs saved model config or the run's model_config.json")
    config = replace(SurroundPerceptionConfig(), **saved)
    model = SurroundPerceptionAgent(config, initialize_image=False)
    model.model.load_state_dict(state, strict=True)
    del state
    device = torch.device(args.device)
    model.to(device).eval().requires_grad_(False)
    readable_only = args.split in ("full_trainval", "trainval")
    data_subset = "trainval" if readable_only else args.split
    log_root = args.dataset_root / "navsim_logs" / data_subset
    if args.val_log:
        paths = [log_root / f"{name.removesuffix('.pkl')}.pkl" for name in args.val_log]
    elif readable_only:
        from navsim.agents.riskplanner.cache_builder import full_trainval_log_splits

        _, paths = full_trainval_log_splits(args.dataset_root)
    else:
        from navsim.planning.script.run_surround_perception import log_splits

        _, paths = log_splits(log_root, None, None)
    target_config = config if config.use_bev_semantic else replace(config, use_bev_semantic=True)
    dataset = SurroundDataset(paths, args.dataset_root / "sensor_blobs" / data_subset, target_config,
                              limit=args.limit, readable_only=readable_only)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    metadata = [FrameMetadata.from_frame(frame) for frame in dataset.frames]
    od, road = Samples(), Samples()
    od_frames = []
    offset = 0
    with torch.inference_mode():
        for features, targets in loader:
            inputs = {key: value.to(device) for key, value in features.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                prediction = model(inputs, calibrate_od=False, predict_bev_semantic=False)
            prediction = {key: tensor.float().cpu() for key, tensor in prediction.items()
                          if key.startswith(("od_boxes", "od_exist", "od_center", "road_boundary_"))}
            batch_end = offset + len(features["images"])
            batch_metadata = metadata[offset:batch_end]
            offset = batch_end
            if "od_boxes" in prediction:
                collect_od(od, od_frames, batch_metadata, prediction, targets, config)
            if "road_boundary_mu" in prediction:
                lines = prediction["road_boundary_mu"]
                observable = visible(xy_at_height(lines.flatten(1, 2), 0.), features).reshape(lines.shape[:3]).any(-1)
                collect_map(road, batch_metadata, prediction, targets, observable)

    scale_bounds = (config.min_scale, config.max_scale)
    od_report = calibration_report(od, args.ece_bins, args.nms_radius, scale_bounds)
    if od_report is not None:
        od_report["nms_ablation"] = nms_ablation(od_frames, od_report["full_fit"], args.nms_radius, config)
    report = {
        "checkpoint": str(args.checkpoint.resolve()), "strict_load": True,
        "frames": len(dataset), "split": args.split, "precision": args.precision,
        "source_logs": sorted({frame.log_name for frame in metadata}),
        "source_scenes": sorted({frame.scene_name for frame in metadata}),
        "evaluation": "Deployment fits use all frames. Held-out fits use sorted even-indexed groups only.",
        "existence_labels": "Score-independent 2 m Hungarian geometry matches. All OD queries and camera-observable "
                            "Map queries are eligible. Map matches use visible GT points and the better point order.",
        "ece_bins": args.ece_bins, "ece_definition": "Equal-width bins of existence probability.",
        "temperature_search_bounds": list(INVERSE_TEMPERATURE_BOUNDS),
        "platt_search_bounds": PLATT_BOUNDS,
        "scale_distance": "Euclidean distance of the predicted OD center or predicted Map point from ego.",
        "scale_application": "Fit on unclipped scales. Evaluate unclipped and clamped scales with a 90% marginal "
                             "interval of b * log(10). Distance binning uses the global factor if either bin is empty.",
        "scale_bounds": scale_bounds,
        "nms_ablation_evaluation": "Full validation set with full-fit Platt parameters and 2 m Hungarian matches.",
        "od": od_report, "map": calibration_report(road, args.ece_bins, args.nms_radius, scale_bounds),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(output_path.suffix + ".partial")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(output_path)
    print(f"Calibrated on {len(dataset)} {args.split} validation frames: {output_path}")


if __name__ == "__main__":
    main()
