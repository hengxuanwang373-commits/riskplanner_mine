"""Fit existence temperatures and Laplace scale factors without updating a model."""

from argparse import ArgumentParser
from dataclasses import replace
import json
import os
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[1]


def local_runtime(dataset_root):
    """Set cache and temp paths before importing PyTorch, SciPy or NAVSIM."""
    sys.dont_write_bytecode = True
    path = REPO / "logs" / "heatmap_od" / "runtime"
    for directory in ("tmp", "cache", "config", "state", "data", "matplotlib"):
        (path / directory).mkdir(parents=True, exist_ok=True)
    for key, directory in {
        "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp", "XDG_CACHE_HOME": "cache",
        "XDG_CONFIG_HOME": "config", "XDG_STATE_HOME": "state", "XDG_DATA_HOME": "data",
        "TORCH_HOME": "cache/torch", "CUDA_CACHE_PATH": "cache/cuda", "HF_HOME": "cache/huggingface",
        "MPLCONFIGDIR": "matplotlib", "TRITON_CACHE_DIR": "cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "NUMBA_CACHE_DIR": "cache/numba",
    }.items():
        os.environ[key] = str(path / directory)
    os.environ["OPENSCENE_DATA_ROOT"] = str(dataset_root)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(dataset_root / "maps"))
    os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    os.environ["GDAL_PAM_ENABLED"] = "NO"


def temperature_report(logits, labels, bins):
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import expit

    if not len(logits):
        return {"count": 0, "temperature": None}
    signed_error = np.where(labels, -logits, logits)

    def slope(inverse_temperature):
        return np.mean(signed_error * expit(signed_error * inverse_temperature))

    def metrics(inverse_temperature):
        probability = expit(logits * inverse_temperature)
        index = np.minimum((probability * bins).astype(int), bins - 1)
        n = np.bincount(index, minlength=bins)
        confidence = np.bincount(index, weights=probability, minlength=bins)
        hits = np.bincount(index, weights=labels, minlength=bins)
        return {"nll": float(np.logaddexp(0, signed_error * inverse_temperature).mean()),
                "ece": float(np.abs(confidence - hits).sum() / n.sum())}

    low, high = 1e-3, 1e3
    if slope(low) >= 0:
        optimum = low
    elif slope(high) <= 0:
        optimum = high
    else:
        optimum = brentq(slope, low, high)
    return {"count": len(logits), "positives": int(labels.sum()), "temperature": 1. / optimum,
            "temperature_at_search_bound": bool(optimum in (low, high)),
            "before": metrics(1.), "after": metrics(optimum)}


def scale_report(residual, scale, distance):
    import numpy as np

    def metrics(error, b):
        return {"nll": float((np.log(2 * b) + error / b).mean()),
                "coverage_90": float((error <= np.log(10.) * b).mean())}

    def fit(mask):
        error, b = residual[mask], scale[mask]
        if not error.size:
            return {"coordinate_count": 0, "alpha": None}
        optimum = float((error / b).mean())
        return {"coordinate_count": error.size, "alpha": optimum, "before": metrics(error, b),
                # With all-zero residuals the infimum is at b=0, not a finite Laplace scale.
                "after": metrics(error, optimum * b) if optimum > 0. else None}

    return {"global": fit(np.ones(len(distance), dtype=bool)),
            "distance_bins": {"le_15m": fit(distance <= 15.), "gt_15m": fit(distance > 15.)}}


class Samples:
    def __init__(self):
        self.logits, self.labels = [], []
        self.residual, self.scale, self.distance = [], [], []

    def add(self, logits, matched, prediction, truth, scale):
        import torch

        label = torch.zeros(len(logits), dtype=torch.bool)
        label[matched] = True
        self.logits.append(logits.numpy())
        self.labels.append(label.numpy())
        self.residual.append((prediction - truth).abs().numpy())
        self.scale.append(scale.numpy())
        self.distance.append(truth.norm(dim=-1).numpy())

    def report(self, bins):
        import numpy as np

        if not self.logits:
            return None
        logits, labels, residual, scale, distance = (
            np.concatenate(values).astype(np.float64)
            for values in (self.logits, self.labels, self.residual, self.scale, self.distance)
        )
        if not all(np.isfinite(values).all() for values in (logits, residual, scale, distance)) or (scale <= 0).any():
            raise ValueError("Checkpoint yielded invalid calibration observations")
        return {"existence": temperature_report(logits, labels, bins),
                "laplace": scale_report(residual, scale, distance)}


def collect_od(samples, outputs, targets):
    import torch
    from navsim.agents.surround_perception.metrics import assignments

    boxes = outputs["od_boxes"][..., :2]
    for i, centers in enumerate(boxes):
        gt = targets["agent_states"][i, targets["agent_visible_mask"][i], :2]
        query, target = assignments(torch.cdist(centers, gt), 2.)
        samples.add(outputs["od_exist_logits"][i], query, centers[query],
                    gt[target], outputs["od_center_scale"][i, query])


def collect_map(samples, outputs, targets, observable):
    import torch
    from navsim.agents.surround_perception.metrics import assignments

    for i, points in enumerate(outputs["road_boundary_mu"]):
        valid = targets["road_boundary_point_visible_mask"][i].any(dim=1)
        gt = targets["road_boundary_points"][i, valid]
        mask = targets["road_boundary_point_visible_mask"][i, valid]
        candidate = points[observable[i]]
        forward = ((candidate[:, None] - gt).norm(dim=-1) * mask).sum(-1) / mask.sum(-1)
        backward = ((candidate[:, None] - gt.flip(1)).norm(dim=-1) * mask.flip(1)).sum(-1) / mask.sum(-1)
        query, target = assignments(torch.minimum(forward, backward), 2.)
        reverse = backward[query, target] < forward[query, target]
        paired = torch.where(reverse[:, None, None], gt[target].flip(1), gt[target])
        point_mask = torch.where(reverse[:, None], mask[target].flip(1), mask[target])
        samples.add(outputs["road_boundary_exist_logits"][i, observable[i]], query,
                    candidate[query][point_mask], paired[point_mask],
                    outputs["road_boundary_scale"][i, observable[i]][query][point_mask])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OPENSCENE_DATA_ROOT",
                                                                              REPO.parent / "dataset")))
    parser.add_argument("--split", default="mini")
    parser.add_argument("--val-log", action="append", help="Explicit validation log name, repeatable")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "float32"), default="bf16")
    parser.add_argument("--ece-bins", type=int, default=15)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if REPO not in output_path.parents:
        parser.error("--output must be inside the Riskplanner repository")
    if min(args.batch_size, args.ece_bins, args.limit or 1) <= 0 or args.limit == 0:
        parser.error("Batch size, limit and number of ECE bins must be positive")
    local_runtime(args.dataset_root.resolve())

    import torch
    from torch.utils.data import DataLoader

    from navsim.agents.surround_perception.camera_geometry import visible, xy_at_height
    from navsim.agents.surround_perception.dataset import SurroundDataset
    from navsim.agents.surround_perception.surround_perception_agent import (
        SurroundPerceptionAgent, read_perception_checkpoint,
    )
    from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig
    from navsim.planning.script.run_surround_perception import log_splits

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
    log_root = args.dataset_root / "navsim_logs" / args.split
    if args.val_log:
        paths = [log_root / f"{name.removesuffix('.pkl')}.pkl" for name in args.val_log]
    else:
        _, paths = log_splits(log_root, None, None)
    dataset = SurroundDataset(paths, args.dataset_root / "sensor_blobs" / args.split, config, limit=args.limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    od, road = Samples(), Samples()
    with torch.inference_mode():
        for features, targets in loader:
            inputs = {key: value.to(device) for key, value in features.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                prediction = model(inputs, calibrate_od=False, predict_bev_semantic=False)
            prediction = {key: tensor.float().cpu() for key, tensor in prediction.items()
                          if key.startswith(("od_boxes", "od_exist", "od_center", "road_boundary_"))}
            if "od_boxes" in prediction:
                collect_od(od, prediction, targets)
            if "road_boundary_mu" in prediction:
                lines = prediction["road_boundary_mu"]
                observable = visible(xy_at_height(lines.flatten(1, 2), 0.), features).reshape(lines.shape[:3]).any(-1)
                collect_map(road, prediction, targets, observable)

    report = {
        "checkpoint": str(args.checkpoint.resolve()), "strict_load": True,
        "frames": len(dataset), "split": args.split, "precision": args.precision,
        "source_logs": sorted({row["log_name"] for row in dataset.frames}),
        "evaluation": "Fit and measured on the same validation frames.",
        "existence_labels": "Score-independent 2 m Hungarian geometry matches. All OD queries and camera-observable "
                            "Map queries are eligible; the latter use visible GT points and the better point order.",
        "ece_bins": args.ece_bins, "ece_definition": "Equal-width bins of existence probability.",
        "temperature_search_bounds": [1e-3, 1e3],
        "scale_distance": "Euclidean distance of the GT OD center or GT Map point from ego.",
        "scale_application": "Unclipped alpha times raw checkpoint scale; 90% marginal interval uses b * log(10).",
        "od": od.report(args.ece_bins), "map": road.report(args.ece_bins),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(output_path.suffix + ".partial")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(output_path)
    print(f"Calibrated on {len(dataset)} {args.split} validation frames: {output_path}")


if __name__ == "__main__":
    main()
