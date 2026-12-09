"""Evaluate the two val-locked READ recipes on the official navtest cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass, fields
import errno
import fcntl
import gzip
import json
import lzma
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
from time import perf_counter

from .runtime import configure, output_path, sha256, verify_frozen, write_json

if __name__ == "__main__":
    configure()

import numpy as np
import torch

from tools import evaluate_meanfuser_risk_pdms as official

from .aux_cache import DYNAMIC, read_shard, save_shard
from .config import CALIBRATION, DATASET, DAY, FOV, FRAMES, GRID, LOGS, LOSS_WEIGHTS
from .config import OUTPUT, REPO, STEPS, VELOCITY, RefinerConfig
from .dataset import READCacheDataset
from .gaussian_field import GaussianRiskField, Primitives, query_points
from .refiner import TrajectoryRefiner, mean_risk, waypoint_risk
from .stage2_baseline import atomic_csv, official_model, seed_batch
from .stage2_training import forward
from .stage3_val_tuning import CHECKPOINTS, Fields, candidate_pool, changed_indices
from .stage3_val_tuning import incremental_scores, metric_means, refine, verify_parity
from .uncertainty_priors import Calibration

SPLIT = "navtest_12146"
CACHE_SPLIT = "navtest_pdms"
METRIC_CACHE = official.CACHE_ROOT / "metric_cache"
ARCHIVE = official.OUTPUT / SPLIT
ARCHIVED_CSV = official.OUTPUT / f"{SPLIT}_comparison.csv"
OFFICIAL_PDMS = 0.8902437226624709
LOCK = OUTPUT / "locked_refinement_recipes.json"
LOCK_SHA256 = "c24194ac454c8b33108331f0969377c551aea37e796144b26f5ebe2aabbf53eb"
LOCK_CHECKSUM_SHA256 = "61e51083e1454b10f34e9779c62f7d8cb23b28f947465fc02eaf9ca5ec606729"
EVAL = OUTPUT / "navtest_eval"
VIS = OUTPUT / "vis_diagnostics"
SMOKE_VIS = DAY / "rt/smoke_vis"
REPORT = OUTPUT / "final_report.md"
METRICS = {("PDMS" if name == "score" else name): attr for name, attr in official.METRICS.items()}
NAMES = tuple(METRICS)
PDMS = NAMES.index("PDMS")
RESAMPLES = 10_000
BOOTSTRAP_SEED = 1209
VIS_SEED = 12146
OD_THRESHOLD = 0.5  # Display only. The READ field uses the locked soft priors.
SINGLE = "single"
MULTI = "candidate_plus_refine"
BASELINE = "baseline"
VARIANTS = {BASELINE: "官方冻结 3cam MeanFuser", "B_single": "Model B · 单轨迹",
            "A_single": "Model A · 单轨迹（主方案）", "B_candidate_plus_refine": "Model B · 多候选",
            "A_candidate_plus_refine": "Model A · 多候选"}


@dataclass
class Cohort:
    rows: list
    batches: list
    probe_batches: set
    archived_trajectories: dict
    archived_scores: np.ndarray


def verify_lock():
    paths = {LOCK: LOCK_SHA256, LOCK.with_suffix(".json.sha256"): LOCK_CHECKSUM_SHA256}
    for path, expected in paths.items():
        if sha256(path) != expected:
            raise RuntimeError(f"Locked recipe asset SHA-256 mismatch: {path}")
    if LOCK.with_suffix(".json.sha256").read_text().split() != [LOCK_SHA256, LOCK.name]:
        raise RuntimeError("Locked recipe checksum sidecar does not identify the expected recipe")
    return {str(path.relative_to(REPO)): digest for path, digest in paths.items()}


def verify_assets(lock):
    actual = verify_frozen()
    actual.update(verify_lock())
    for model, (path, calibrated) in CHECKPOINTS.items():
        relative = str(path.relative_to(REPO))
        entry = lock["model_checkpoints"][model]
        digest = sha256(path)
        if (entry["path"], entry["calibrated"], entry["sha256"]) != (relative, calibrated, digest):
            raise RuntimeError(f"READ checkpoint {model} differs from the locked Stage 3 checkpoint")
        actual[relative] = digest
    return actual


def load_configs(lock):
    single = lock["recipes"]["conservative"]["config"]
    multi = lock["mode_comparison"][1]["best_eligible"]["config"]
    configs = {}
    for mode, values in ((SINGLE, single), (MULTI, multi)):
        if set(values) != {field.name for field in fields(RefinerConfig)}:
            raise RuntimeError(f"Locked {mode} config does not fully specify RefinerConfig")
        config = RefinerConfig(**values)
        if config.mode != mode or not config.enabled:
            raise RuntimeError(f"Unexpected locked recipe for {mode}")
        configs[mode] = config
    return configs


def archived_batches(rows, plan):
    if (plan["split"] != SPLIT or plan["batch_size"] != 12
            or plan["shards"] != official.assign_shards(rows, 4)):
        raise RuntimeError("Archive batch plan differs from the official navtest partition")
    size = plan["batch_size"]
    batches, probe = [], set()
    for shard in plan["shards"]:
        groups = [shard[start:start + size] for start in range(0, len(shard), size)]
        probe.add(len(batches) + (len(groups) - 1) // 2)
        batches.extend(groups)
    return batches, probe


def load_cohort(smoke):
    rows = official.cache_rows(METRIC_CACHE)
    expected = FRAMES[CACHE_SPLIT]
    if len(rows) != expected or len({log for _, log, _ in rows}) != LOGS[CACHE_SPLIT]:
        raise RuntimeError("Official metric cache must identify exactly 12,146 scenes from 136 logs")
    for token, log, path in rows:
        path = Path(path)
        if path.parent.name != token or path.parents[2].name != log or path.parents[3] != METRIC_CACHE:
            raise RuntimeError(f"Metric cache path does not match its token and log: {path}")
    batches, probe = archived_batches(rows, official.read_pickle(ARCHIVE / "plan.pkl"))
    with ARCHIVED_CSV.open(newline="") as stream:
        archive_rows = list(csv.DictReader(stream))
    if ([(row["token"], row["log_name"]) for row in archive_rows] != [(t, log) for t, log, _ in rows]
            or any(row["feature_cache_hit"] != "True" for row in archive_rows)):
        raise RuntimeError("Archived baseline CSV differs from the official metric-cache rows or feature provenance")
    scores = np.array([[float(row[f"baseline_{'score' if name == 'PDMS' else name}"]) for name in METRICS]
                       for row in archive_rows], dtype=np.float64)
    if not np.isfinite(scores).all() or metric_means(scores)[PDMS] != OFFICIAL_PDMS:
        raise RuntimeError("Archived baseline CSV does not reproduce the exact 89.024372266% baseline")

    archived = official.read_pickle(ARCHIVE / "trajectories.pkl")
    if set(archived) != {token for token, _, _ in rows}:
        raise RuntimeError("Archived trajectories differ from official metric-cache token coverage")

    if smoke:
        batches = [batches[index] for index in sorted(probe)]
        if sum(map(len, batches)) != 48:
            raise RuntimeError("Smoke must contain 48 complete archived-batch scenes")
        probe = set(range(len(batches)))
        chosen = {token for batch in batches for token, _, _ in batch}
        mask = np.array([token in chosen for token, _, _ in rows])
        rows = [row for row, keep in zip(rows, mask) if keep]
        scores = scores[mask]
    return Cohort(rows, batches, probe, archived, scores)


def feature_batch(rows, feature_name, pool):
    from torch.utils.data import default_collate

    def read(row):
        token, log, _ = row
        path = official.FEATURES / log / token / feature_name
        with gzip.open(path, "rb") as stream:
            return pickle.load(stream)

    return default_collate(list(pool.map(read, rows)))


def bit_equal_trajectory(actual, expected):
    return actual.shape == expected.shape and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()


def capture_proposals(model, inputs, tokens, device, check_reference):
    """Capture the output of the existing sample call, with no added random draws."""
    seed_batch(tokens, device)
    encoder = model.encoder(inputs, None)
    sample = model._meanflow_head.sample(encoder)
    gpu_rng = torch.cuda.get_rng_state(device)
    cpu_rng = torch.get_rng_state()
    proposals = sample["pred_trajectorys"].detach().clone()
    if not torch.equal(torch.cuda.get_rng_state(device), gpu_rng) or not torch.equal(torch.get_rng_state(), cpu_rng):
        raise RuntimeError(f"Capturing MeanFlow proposals changed RNG for batch {tokens[0]}")
    tau = model._arm_model_head(sample, encoder)["trajectory"]
    if check_reference:
        after_arm = torch.cuda.get_rng_state(device)
        after_cpu = torch.get_rng_state()
        seed_batch(tokens, device)
        reference = model(inputs)
        if (not torch.equal(torch.cuda.get_rng_state(device), after_arm)
                or not torch.equal(torch.get_rng_state(), after_cpu)):
            raise RuntimeError(f"Native MeanFuser forward RNG differs for batch {tokens[0]}")
        for actual, expected in ((tau, reference["trajectory"]), (proposals, reference["pred_trajectorys"])):
            if not bit_equal_trajectory(actual.cpu().numpy(), expected.cpu().numpy()):
                raise RuntimeError(f"Native MeanFuser forward differs for batch {tokens[0]}")
    return tau, proposals


@torch.no_grad()
def predictions(cohort, device):
    from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder

    # Match the archived worker's allocator limit and FP32 evaluation settings.
    limit = int(2.5 * 1024 ** 3)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(limit / total, device)
    tokens = [token for token, _, _ in cohort.rows]
    row_index = {token: idx for idx, token in enumerate(tokens)}
    baseline = np.empty((len(tokens), STEPS, 3), dtype=np.float32)
    proposals = np.empty((len(tokens), 8, STEPS, 3), dtype=np.float32)
    try:
        model = official_model(device)
        feature_name = MFFeatureBuilder(model._config).get_unique_name() + ".gz"
        with ThreadPoolExecutor(max_workers=8) as io, ThreadPoolExecutor(max_workers=1) as prefetch:
            pending = prefetch.submit(feature_batch, cohort.batches[0], feature_name, io)
            for index, rows in enumerate(cohort.batches):
                batch_tokens = [token for token, _, _ in rows]
                inputs = {key: ([item.to(device) for item in value] if isinstance(value, list) else value.to(device))
                          for key, value in pending.result().items()}
                if index + 1 < len(cohort.batches):
                    pending = prefetch.submit(feature_batch, cohort.batches[index + 1], feature_name, io)
                tau, sampled = capture_proposals(model, inputs, batch_tokens, device, index in cohort.probe_batches)
                tau, sampled = tau.cpu().numpy(), sampled.cpu().numpy()
                dst = [row_index[token] for token in batch_tokens]
                if (tau.shape != baseline[dst].shape or sampled.shape != proposals[dst].shape
                        or tau.dtype != np.float32 or sampled.dtype != np.float32
                        or not np.isfinite(tau).all() or not np.isfinite(sampled).all()):
                    raise RuntimeError(f"Invalid MeanFuser trajectories or proposals for {batch_tokens[0]}")
                for token, actual in zip(batch_tokens, tau):
                    expected = cohort.archived_trajectories[token]["conservative"]["paths"][0]
                    if not bit_equal_trajectory(actual, expected):
                        diff = np.abs(actual - expected).max()
                        raise RuntimeError(f"Archived MeanFuser trajectory differs for {token}: max difference {diff}")
                baseline[dst], proposals[dst] = tau, sampled
                if (index + 1) % 100 == 0 or index + 1 == len(cohort.batches):
                    print(f"MeanFuser archived-batch parity: {index + 1}/{len(cohort.batches)}", flush=True)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, device)
    return torch.from_numpy(baseline), torch.from_numpy(proposals)


def score_task(task):
    path, trajectories = task
    with lzma.open(path, "rb") as stream:
        cache = pickle.load(stream)
    result = []
    for poses in trajectories:
        score = official._score(cache, official._trajectory(poses), official._sample, official._simulator,
                                official._scorer)
        result.append([getattr(score, attr) for attr in METRICS.values()])
    return result


def score_variants(pool, workers, cohort, trajectories, indices, label):
    if not len(indices):
        return np.empty((len(trajectories), 0, len(METRICS)), dtype=np.float64)
    jobs = ((cohort.rows[i][2], [poses[i] for poses in trajectories]) for i in indices)
    chunksize = max(1, min(8, len(indices) // (4 * workers)))
    scores = np.empty((len(indices), len(trajectories), len(METRICS)), dtype=np.float64)
    for number, result in enumerate(pool.map(score_task, jobs, chunksize=chunksize), start=1):
        scores[number - 1] = result
        if number % 1000 == 0 or number == len(indices):
            print(f"{label}: {number}/{len(indices)} scenes", flush=True)
    if not np.isfinite(scores).all():
        raise RuntimeError(f"Nonfinite official PDMS scores for {label}")
    return scores.transpose(1, 0, 2)


@torch.no_grad()
def extract_fields(dataset, dataset_indices, baseline, proposals, model_name, lock, device):
    start = perf_counter()
    path, calibrated = CHECKPOINTS[model_name]
    saved = read_shard(path)
    epoch = int(saved["epoch"])
    if (saved["calibrated"] != calibrated or saved["loss_weights"] != LOSS_WEIGHTS
            or epoch != lock["model_checkpoints"][model_name]["epoch"]):
        raise RuntimeError(f"Unexpected Stage 3 checkpoint metadata for Model {model_name}")
    model = GaussianRiskField().to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(saved["model"], strict=True)
    calibration = Calibration.load(calibrated)
    baseline = baseline.to(device)
    candidates, affinity = candidate_pool(baseline, proposals.to(device))
    velocity = torch.empty((len(baseline), 2), device=device)
    risk = torch.empty(len(baseline), device=device)
    primitives = Primitives(*(torch.empty((len(baseline), STEPS, GRID, GRID), device=device) for _ in range(3)))

    # Match Stage 3's per-shard batch grouping and precision.
    offset = 0
    batch_size = 64
    for name, tokens in dataset.groups.items():
        indices = dataset_indices[offset:offset + len(tokens)]
        offset += len(tokens)
        selected = np.flatnonzero(indices >= 0)
        if not len(selected):
            continue
        shard = dataset._feature_shard(name)
        for block in np.array_split(selected, (len(selected) + batch_size - 1) // batch_size):
            dst = torch.as_tensor(indices[block], device=device)
            batch = {key: value[block].to(device) for key, value in shard.items()}
            field = forward(model, batch, calibration)
            for store, values in zip(primitives, field):
                store.index_copy_(0, dst, values.contiguous())
            velocity[dst] = batch["ego_status"][:, VELOCITY]
            risk[dst] = mean_risk(field, baseline[dst])
    if offset != len(dataset) or not torch.isfinite(risk).all():
        raise RuntimeError(f"Incomplete or nonfinite Model {model_name} field extraction")
    print(f"Model {model_name}, epoch {epoch}: extracted {len(baseline)} Gaussian fields", flush=True)
    return Fields(primitives, baseline, velocity, risk, candidates, affinity, epoch, perf_counter() - start)


def disabled_baseline(baseline):
    original = baseline.numpy()
    disabled = TrajectoryRefiner(RefinerConfig(enabled=False))(None, baseline, None).numpy()
    modified = len(changed_indices(original, disabled))
    max_diff = float(np.abs(original - disabled).max())
    if modified or not bit_equal_trajectory(disabled, original):
        raise RuntimeError("Disabled READ changed the official MeanFuser baseline")
    return disabled, {"disabled_max_trajectory_diff": max_diff, "disabled_modified_scenes": modified}


def safety_events(baseline, refined):
    before, after = {key: baseline[:, NAMES.index(key)] for key in ("NC", "DAC", "TTC")}, {
        key: refined[:, NAMES.index(key)] for key in ("NC", "DAC", "TTC")}
    return {
        "NC": {"rescued": (before["NC"] < 1) & (after["NC"] > before["NC"]),
               "full_rescue": (before["NC"] < 1) & (after["NC"] == 1),
               "degraded": after["NC"] < before["NC"]},
        **{key: {"rescued": (before[key] == 0) & (after[key] == 1),
                 "degraded": (before[key] == 1) & (after[key] == 0)} for key in ("DAC", "TTC")},
    }


class PairedBootstrap:
    """One fixed set of log-cluster draws for all paired scene-weighted comparisons."""

    def __init__(self, logs):
        _, self.log_index = np.unique(logs, return_inverse=True)
        sizes = np.bincount(self.log_index)
        clusters = len(sizes)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        self.counts = rng.multinomial(clusters, np.full(clusters, 1.0 / clusters), size=RESAMPLES)
        self.scene_counts = self.counts @ sizes

    def compare(self, left, right):
        delta = left[:, PDMS] - right[:, PDMS]
        totals = np.bincount(self.log_index, weights=delta)
        samples = self.counts @ totals / self.scene_counts * 100.0
        return {"delta_pp": float(delta.mean() * 100.0),
                "ci95_pp": np.quantile(samples, [0.025, 0.975]).tolist()}


def summarize_variant(scores, baseline, triggered, modified, bootstrap):
    counts = {name: {key: int(np.count_nonzero(mask)) for key, mask in flags.items()}
              for name, flags in safety_events(baseline, scores).items()}
    means = metric_means(scores) * 100.0
    delta = (metric_means(scores) - metric_means(baseline)) * 100.0
    return {
        "mean_percent": dict(zip(NAMES, np.round(means, 5).tolist())),
        "mean_percent_full_precision": dict(zip(NAMES, means.tolist())),
        "delta_pp": dict(zip(NAMES, delta.tolist())),
        "paired_pdms_vs_baseline": bootstrap.compare(scores, baseline),
        "triggered": int(np.count_nonzero(triggered)),
        "modified": int(np.count_nonzero(modified)),
        "trigger_percent": float(triggered.mean() * 100.0),
        "safety_scene_pairs": counts,
    }


def choose_diagnostics(baseline, refined, modified, *, count=5, seed=VIS_SEED):
    events = safety_events(baseline, refined)
    improved = np.logical_or.reduce([flags["rescued"] for flags in events.values()])
    degraded = np.logical_or.reduce([flags["degraded"] for flags in events.values()])
    delta = refined[:, PDMS] - baseline[:, PDMS]
    pools = {
        "net_safety_rescue": modified & improved & ~degraded & (delta > 0),
        "safety_degradation": modified & degraded,
        "positive_pdms_modified": modified & (delta > 0),
        "negative_pdms_modified": modified & (delta < 0),
    }
    rng = np.random.default_rng(seed)
    choices = {}
    for group, (first, fallback) in {
        "rescued": ("net_safety_rescue", "positive_pdms_modified"),
        "degraded": ("safety_degradation", "negative_pdms_modified"),
    }.items():
        primary = np.flatnonzero(pools[first])
        extra = np.flatnonzero(pools[fallback] & ~pools[first])
        chosen = rng.permutation(primary)[:count]
        supplements = rng.permutation(extra)[:count - len(chosen)]
        choices[group] = [(int(idx), first) for idx in chosen] + [(int(idx), fallback) for idx in supplements]
    return choices, {key: int(mask.sum()) for key, mask in pools.items()}


def load_scene_overlay(log_name, token):
    from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig
    from navsim.agents.gaussian_risk_field.risk_dataset import _relative_pose, linked_future
    from navsim.common.enums import BoundingBoxIndex as Box

    frames = official.read_pickle(DATASET / "navsim_logs/test" / f"{log_name}.pkl")
    by_token = {frame["token"]: frame for frame in frames}
    current = by_token[token]
    future = linked_future(current, by_token, GaussianRiskFieldConfig())
    if len(future) != STEPS:
        raise RuntimeError(f"Expected eight linked expert frames for {log_name}/{token}")
    inverse = np.linalg.inv(np.asarray(current["ego2global"], dtype=np.float64))
    expert = np.array([_relative_pose(inverse, frame)[1] for frame in future])
    ann = current["anns"]
    names = np.asarray(ann["gt_names"])
    dynamic = np.isin(names, DYNAMIC)
    boxes = np.asarray(ann["gt_boxes"])[dynamic]
    boxes = boxes[:, [Box.X, Box.Y, Box.HEADING, Box.LENGTH, Box.WIDTH]]
    return expert, boxes, names[dynamic]


@torch.no_grad()
def render_scene(path, row, field, feature, baseline, refined, before, after, selection):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import patheffects, pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon, Rectangle
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from navsim.agents.surround_perception.od_postprocess import postprocess_od_predictions

    token, log_name, _ = row
    expert, gt_boxes, gt_names = load_scene_overlay(log_name, token)
    calibration = json.loads(CALIBRATION.read_text())
    od = postprocess_od_predictions(feature, calibration, nms_radius=Calibration.load().nms_radius,
                                    score_threshold=OD_THRESHOLD, use_distance_bins=True)
    pred_boxes = od["od_boxes"][od["od_nms_keep_mask"]].numpy()

    device = field.weight.device
    poses = torch.as_tensor(np.stack((baseline, refined)), device=device)
    paired_field = Primitives(*(part.expand(2, -1, -1, -1) for part in field))
    risks = mean_risk(paired_field, poses).cpu().tolist()
    # Sample the continuous Gaussian sum at 0.5 m resolution for display.
    axis = torch.arange(-31.75, 32.0, 0.5, device=device)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
    visible = (xy.abs() <= FOV).all(dim=-1)
    values = torch.zeros(len(xy), device=device)
    values[visible] = query_points(field, xy[visible].expand(1, STEPS, -1, -1)).amax(dim=1)[0]
    heat = values.reshape(len(axis), len(axis)).cpu().numpy().T

    fig, ax = plt.subplots(figsize=(8.7, 8.3), layout="constrained")
    try:
        raster = ax.imshow(heat, extent=(-32, 32, -32, 32), origin="lower", cmap="magma",
                           interpolation="bilinear", vmin=0)
        fig.colorbar(raster, ax=ax, fraction=0.045, pad=0.025, label=r"$\max_{t=1,\ldots,8}\;\mathcal{R}(x,y,t)$")
        ax.add_patch(Rectangle((-FOV, -FOV), 2 * FOV, 2 * FOV, facecolor="none", edgecolor="#c9d4df",
                               linewidth=1.15, linestyle="--", zorder=3))

        def draw_box(box, color, style="-", face="none"):
            x, y, yaw, length, width = box
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [length / 2, width / 2]
            c, s = np.cos(yaw), np.sin(yaw)
            polygon = corners @ np.array([[c, s], [-s, c]]) + [x, y]
            ax.add_patch(Polygon(polygon, closed=True, edgecolor=color, facecolor=face, lw=1.1,
                                 linestyle=style, zorder=4))

        for box, name in zip(gt_boxes, gt_names):
            draw_box(box, "#f4f7fa" if name == "vehicle" else "#ffd552")
        for box in pred_boxes:
            draw_box(box, "#fa8cf0", ":")
        vehicle = get_pacifica_parameters()
        draw_box((0, 0, 0, vehicle.length, vehicle.width), "#fafafa", face="#79889b")

        trajectories = ((baseline, "#65d9ff", "--", "MeanFuser"),
                        (refined, "#77f49b", "-", "Refined"),
                        (expert, "#ffb266", "-.", "Expert"))
        for path_poses, color, style, _ in trajectories:
            xs, ys = np.vstack((np.zeros((1, 2)), path_poses[:, :2])).T
            ax.plot(xs, ys, color=color, ls=style, lw=2.0, marker="o", ms=2.4, zorder=5,
                    path_effects=[patheffects.Stroke(linewidth=3.1, foreground="#202030"), patheffects.Normal()])

        handles = [Line2D([0], [0], color=color, ls=style, lw=2, label=label)
                   for _, color, style, label in trajectories]
        handles.extend([Patch(edgecolor=color, facecolor=face, linestyle=style, label=label)
                        for color, face, style, label in (
                            ("#f4f7fa", "none", "-", "GT vehicle"), ("#ffd552", "none", "-", "GT VRU"),
                            ("#fa8cf0", "none", ":", "6cam OD (calibrated p ≥ 0.5)"),
                            ("#fafafa", "#79889b", "-", "Ego"), ("#c9d4df", "none", "--", "READ FOV"))])
        legend = ax.legend(handles=handles, loc="lower left", fontsize=8, ncol=2, facecolor="#20202c",
                           labelcolor="white", edgecolor="#7d8295", framealpha=0.95)
        legend.set_zorder(6)
        stats = "  |  ".join(f"{name} {before[NAMES.index(name)] * 100:.2f}→{after[NAMES.index(name)] * 100:.2f}"
                            for name in ("NC", "DAC", "TTC", "EP", "PDMS"))
        ax.set(xlim=(-32, 32), ylim=(-32, 32), aspect="equal",
               xlabel="Ego x (m), forward", ylabel="Ego y (m), left")
        ax.set_title(f"{selection.replace('_', ' ')}  ·  {token}\n{log_name}\n"
                     rf"$\bar{{r}}$ {risks[0]:.5f} → {risks[1]:.5f}  ·  scores (%)" + "\n" + stats,
                     fontsize=10, loc="left", linespacing=1.5)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, facecolor="white")
    finally:
        plt.close(fig)

    return {"risk_before": risks[0], "risk_after": risks[1], "gt_vehicle_boxes": int((gt_names == "vehicle").sum()),
            "gt_vru_boxes": int((gt_names != "vehicle").sum()), "calibrated_od_boxes_drawn": len(pred_boxes),
            "max_xy_shift_m": float(np.linalg.norm(refined[:, :2] - baseline[:, :2], axis=1).max()),
            "waypoints_outside_fov": int(np.count_nonzero((np.abs(refined[:, :2]) > FOV).any(axis=1)))}


def render_diagnostics(cohort, dataset, dataset_index, data, baseline, refined, before, after, modified, smoke):
    if smoke:
        index = int(np.flatnonzero(modified)[0]) if modified.any() else 0
        groups, pools, destination = {"smoke": [(index, "smoke_sample")]}, {}, SMOKE_VIS
    else:
        groups, pools = choose_diagnostics(before, after, modified)
        destination = VIS
    manifest = {"seed": VIS_SEED, "candidate_pool_sizes": pools, "od_display_threshold": OD_THRESHOLD,
                "groups": {}}
    for group, rows in groups.items():
        entries = []
        for number, (i, selection) in enumerate(rows, start=1):
            token, log_name, _ = cohort.rows[i]
            filename = f"{group}_{number:02d}_{token}.png"
            feature = dataset[dataset_index[token]]
            field = Primitives(*(part[i:i + 1] for part in data.field))
            details = render_scene(output_path(destination / filename, root=DAY), cohort.rows[i], field, feature,
                                   baseline[i], refined[i], before[i], after[i], selection)
            entries.append({"file": filename, "token": token, "log_name": log_name, "selection_pool": selection,
                            "baseline": dict(zip(NAMES, before[i].tolist())),
                            "refined": dict(zip(NAMES, after[i].tolist())), **details})
        manifest["groups"][group] = entries
    return manifest


def numerical_proofs(half_width):
    gen = torch.Generator().manual_seed(16)
    shape = (1, STEPS, GRID, GRID)
    field = Primitives(torch.rand(shape, generator=gen) * 0.04,
                       0.5 + torch.rand(shape, generator=gen) * 2.6,
                       0.5 + torch.rand(shape, generator=gen) * 2.6)
    poses = torch.tensor([3.27, -1.18, 0.37]).repeat(1, STEPS, 1)
    poses[0, 0, 0] = 35.0
    poses.requires_grad_()

    def risk(points):
        return waypoint_risk(field, points, half_width)

    values = risk(poses)
    analytical, = torch.autograd.grad(values.sum(), poses)
    step = 0.004
    with torch.no_grad():
        numerical = torch.stack([(risk(poses + axis) - risk(poses - axis)) / (2 * step)
                                 for axis in torch.eye(3) * step], dim=-1)
    oob_risk = values[0, 0].item()
    oob_gradient = analytical[0, 0].abs().max().item()
    error = (numerical - analytical).abs().max().item()
    if oob_risk != 0.0 or oob_gradient != 0.0 or error >= 1e-4:
        raise RuntimeError("Stage 4 field FOV/gradient numerical proof failed")
    return {"oob_x_m": 35.0, "oob_risk": oob_risk, "oob_gradient_max_abs": oob_gradient,
            "central_finite_difference_max_abs_error": error, "footprint_half_width_m": half_width}


def verify_write_boundary():
    abi = int(os.environ["READ_LANDLOCK_ABI"])
    if abi < 3 or Path(os.environ["TMPDIR"]).resolve() != DAY / "tmp":
        raise RuntimeError("Stage 4 requires its repo-local TMPDIR and Landlock write confinement")
    for root in (Path("/tmp"), Path("/root")):
        # Open an existing regular file without creating, writing or truncating it.
        sample = next(path for path in sorted(root.iterdir()) if path.is_file() and not path.is_symlink())
        try:
            fd = os.open(sample, os.O_WRONLY | os.O_NOFOLLOW)
        except OSError as error:
            if error.errno != errno.EACCES:
                raise
        else:
            os.close(fd)
            raise RuntimeError(f"Landlock did not deny write access under {root}")
    return {"landlock_abi": abi, "tmpdir": os.environ["TMPDIR"],
            "project_writes_tmp": 0, "project_writes_root": 0,
            "write_open_denied": ["/tmp", "/root"]}


def run_evaluation(cohort, lock, configs, device, workers, smoke):
    official.initialize_scorer()
    n = len(cohort.rows)
    all_rows = np.arange(n)
    paths, scores = {}, {}
    triggered = {BASELINE: np.zeros(n, dtype=bool)}
    modified = {BASELINE: np.zeros(n, dtype=bool)}

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        # Start worker processes before initializing CUDA in the parent.
        pool.submit(os.getpid).result()
        if not torch.cuda.is_available():
            raise RuntimeError("Official MeanFuser parity requires CUDA")
        torch.cuda.set_device(device)
        baseline, proposals = predictions(cohort, device)
        paths[BASELINE], parity = disabled_baseline(baseline)
        scores[BASELINE], = score_variants(pool, workers, cohort, [paths[BASELINE]], all_rows, "Disabled baseline")
        archived_mean = metric_means(cohort.archived_scores)[PDMS]
        baseline_mean = metric_means(scores[BASELINE])[PDMS]
        parity.update({
            "archived_scores_max_abs_diff": verify_parity(cohort.archived_scores, scores[BASELINE]),
            "archived_trajectory_max_abs_diff": 0.0,
            "baseline_archived_pdms_diff_pp": float((baseline_mean - archived_mean) * 100),
            "archived_subset_pdms_percent": float(archived_mean * 100),
            "official_full_pdms_percent": OFFICIAL_PDMS * 100,
            "baseline_scored_scenes": n,
            "official_batches": len(cohort.batches),
            "tau_0_shape": list(baseline.shape), "proposals_shape": list(proposals.shape),
            "proposal_capture_rng_preserved_batches": len(cohort.batches),
            "native_forward_parity_scenes": sum(len(cohort.batches[i]) for i in cohort.probe_batches),
            "native_forward_tau_max_abs_diff": 0.0,
        })
        print(f"Disabled MeanFuser: {baseline_mean * 100:.11f}%, all baseline parity differences 0.0", flush=True)

        dataset = READCacheDataset(CACHE_SPLIT, supervision=False)
        dataset_index = {token: index for index, token in enumerate(dataset.manifest["tokens"])}
        if not {token for token, _, _ in cohort.rows} <= dataset_index.keys() or len(dataset_index) != len(dataset):
            raise RuntimeError("Frozen READ cache differs from the official navtest cohort")
        dataset_indices = np.full(len(dataset), -1, dtype=np.int64)
        dataset_indices[[dataset_index[token] for token, _, _ in cohort.rows]] = all_rows
        for model in ("B", "A"):
            data = extract_fields(dataset, dataset_indices, baseline, proposals, model, lock, device)
            for mode, config in configs.items():
                name = f"{model}_{mode}"
                triggered[name] = (data.risk > config.rho).cpu().numpy()
                paths[name] = refine(data, config, batch_size=48)
                if not np.isfinite(paths[name]).all():
                    raise RuntimeError(f"{name} returned nonfinite refined trajectories")
                changed = changed_indices(paths[BASELINE], paths[name])
                modified[name] = np.zeros(n, dtype=bool)
                modified[name][changed] = True
                if np.any(modified[name] & ~triggered[name]):
                    raise RuntimeError(f"{name} changed a scene outside the locked trigger")
                subset, = score_variants(pool, workers, cohort, [paths[name]], changed, name)
                scores[name] = incremental_scores(scores[BASELINE], changed, subset)
                print(f"{name}: {triggered[name].sum()} triggered, {len(changed)} modified", flush=True)
            if model == "B":
                del data

        primary = ("B_single", "A_single")
        full = score_variants(pool, workers, cohort, [paths[name] for name in primary], all_rows,
                              "Independent primary verification (A and B)")
        parity["independent_primary_scores"] = {
            name: {"scenes": n, "bitwise_equal": True, "max_abs_diff": verify_parity(scores[name], complete)}
            for name, complete in zip(primary, full)}
    print("Primary incremental scores match independent official scoring bit for bit", flush=True)

    bootstrap = PairedBootstrap([log for _, log, _ in cohort.rows])
    summary = {
        "split": SPLIT, "smoke": smoke, "scenes": n, "logs": len({log for _, log, _ in cohort.rows}),
        "recipe_sha256": LOCK_SHA256, "configs": {mode: asdict(config) for mode, config in configs.items()},
        "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED, "cluster": "log_name",
                      "interval": "paired scene-weighted percentile 95%"},
        "variants": {
            name: {"label": VARIANTS[name], **summarize_variant(scores[name], scores[BASELINE], triggered[name],
                                                              modified[name], bootstrap)}
            for name in VARIANTS
        },
        "paired_a_minus_b": {mode: bootstrap.compare(scores[f"A_{mode}"], scores[f"B_{mode}"])
                             for mode in configs},
        "parity": parity,
        "numerical_proofs": numerical_proofs(configs[SINGLE].footprint_half_width_m),
    }
    diagnostics = render_diagnostics(cohort, dataset, dataset_index, data, paths[BASELINE], paths["A_single"],
                                     scores[BASELINE], scores["A_single"], modified["A_single"], smoke)
    if not smoke:
        for name, trajectory in paths.items():
            target = output_path(EVAL / f"{name}.csv")
            rows = (
                {"token": token, "log_name": log, "triggered": bool(triggered[name][i]),
                 "modified": bool(modified[name][i]),
                 "max_abs_trajectory_diff": float(np.abs(trajectory[i] - paths[BASELINE][i]).max()),
                 "delta_PDMS_pp": float((scores[name][i, PDMS] - scores[BASELINE][i, PDMS]) * 100),
                 **dict(zip(NAMES, scores[name][i].tolist()))}
                for i, (token, log, _) in enumerate(cohort.rows)
            )
            atomic_csv(target, ("token", "log_name", "triggered", "modified", "max_abs_trajectory_diff",
                                "delta_PDMS_pp", *NAMES), rows)
        save_shard(output_path(EVAL / "trajectories.pt"),
                   {"tokens": [token for token, _, _ in cohort.rows], "tau_0": baseline, "proposals": proposals,
                    "refined": {name: torch.from_numpy(path) for name, path in paths.items() if name != BASELINE}})
        write_json(VIS / "vis_manifest.json", diagnostics)
    return summary, diagnostics


def comparison_text(result):
    lo, hi = result["ci95_pp"]
    return f'{result["delta_pp"]:+.5f} [{lo:+.5f}, {hi:+.5f}]'


def generate_report(summary, diagnostics, lock):
    parity = summary["parity"]
    proofs = summary["numerical_proofs"]
    single, multi = (summary["configs"][mode] for mode in (SINGLE, MULTI))
    active = {row["mode"]: row["best_pdms"]["delta_pp"]["PDMS"]
              for row in lock["mode_comparison"] if row["regime"] == "active"}
    a = summary["variants"]["A_single"]
    primary_ci = a["paired_pdms_vs_baseline"]["ci95_pp"]
    conclusion = ("95% 区间包含 0，数据仍允许总体 PDMS 持平。"
                  if primary_ci[0] <= 0 <= primary_ci[1]
                  else "95% 区间整体高于 0。" if primary_ci[0] > 0 else "95% 区间整体低于 0。")
    lines = [
        "# 四、冻结 READ 配方的 navtest 闭环评估", "",
        f'在 {summary["scenes"]:,} 个场景、{summary["logs"]} 条日志上，Model A 单轨迹主方案的 '
        f'PDMS 为 **{a["mean_percent"]["PDMS"]:.5f}%**，相对官方基线的场景配对变化及 '
        f'95% 区间为 **{comparison_text(a["paired_pdms_vs_baseline"])} pp**。{conclusion}', "",
        "## 四.1 官方基线与一致性验证", "",
        f'关闭 READ（`enabled=False`）后，逐元素轨迹最大误差为 '
        f'`{parity["disabled_max_trajectory_diff"]:.1f}`，修改场景为 '
        f'`{parity["disabled_modified_scenes"]}`。本次重新模拟全部场景得到官方 PDMS '
        f'**{summary["variants"][BASELINE]["mean_percent_full_precision"]["PDMS"]:.9f}%**，'
        f'对归档基线的差为 `{parity["baseline_archived_pdms_diff_pp"]:.1f} pp`。'
        f'七项逐场景得分均按位一致，最大误差为 `{parity["archived_scores_max_abs_diff"]:.1f}`。', "",
        "使用冻结 3cam MeanFuser、官方 3cam 特征缓存和官方闭环 metric cache。沿用归档四分片、"
        "每批最多 12 帧以及按有序 token 哈希设置 CUDA seed 的规则。", "",
        f'导出 `τ₀ {parity["tau_0_shape"]}` 与 MeanFlow 候选 '
        f'`{parity["proposals_shape"]}`。全部 {parity["official_batches"]} 批的候选捕获均保持 CPU/CUDA RNG，'
        f'原生前向在 {parity["native_forward_parity_scenes"]} 帧上复核了候选、RNG 和轨迹。'
        f'全部 τ₀ 与归档按位相等，最大误差为 `{parity["archived_trajectory_max_abs_diff"]:.1f}`。'
        " [轨迹与候选](navtest_eval/trajectories.pt)", "",
        "## 四.2 单次锁定评估与配对统计", "",
        f'两个配方均在 8,399 个 val 场景上锁定，P98 的阈值为 `ρ={single["rho"]}`。'
        f'单轨迹主方案的足迹半宽为 `{single["footprint_half_width_m"]} m`，'
        f'向前修正上限为 `{single["max_lon_accel_m"]} m`。多候选配方的足迹半宽为 '
        f'`{multi["footprint_half_width_m"]} m`，向前修正上限为 `{multi["max_lon_accel_m"]} m`。'
        "Model A 使用校准的 6cam OD 和地图先验，Model B 使用未校准先验。"
        " 两个模型按同一组配置各评估一次，navtest 参数搜索次数为 0。", "",
        f'val 单轨迹模型 A 与 B 的 PDMS 变化分别为 '
        f'`{lock["recipes"]["conservative"]["val"]["A"]["delta_pp"]["PDMS"]:+.5f} pp` 和 '
        f'`{lock["recipes"]["conservative"]["val"]["B"]["delta_pp"]["PDMS"]:+.5f} pp`，'
        f'两者的 TTC 变化分别为 `{lock["recipes"]["conservative"]["val"]["A"]["delta_pp"]["TTC"]:+.5f} pp` 和 '
        f'`{lock["recipes"]["conservative"]["val"]["B"]["delta_pp"]["TTC"]:+.5f} pp`。'
        f'val 多候选模型 A 的 PDMS 变化为 '
        f'`{lock["mode_comparison"][1]["best_eligible"]["delta_pp"]["PDMS"]:+.5f} pp`。'
        f'val 活跃触发区间为 5%–10%，单轨迹与多候选最佳变化分别为 '
        f'`{active[SINGLE]:+.5f} pp` 和 `{active[MULTI]:+.5f} pp`，两者均在 val 淘汰。'
        " [冻结配方](locked_refinement_recipes.json)", "",
        "表中七项均为场景均值（%）。触发指基线三圆盘平均风险超过固定阈值，"
        "修改指任意轨迹分量出现非零差异。区间以日志为抽样簇，同步重抽配对场景，"
        f'将各重抽样内的场景等权聚合。使用 {RESAMPLES:,} 次百分位 bootstrap，固定种子为 {BOOTSTRAP_SEED}。', "",
        "| 方案 | NC | DAC | DDC | TTC | Comfort | EP | PDMS | ΔPDMS [95% CI]（pp） | 触发 | 修改 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary["variants"].items():
        metrics = " | ".join(f'{row["mean_percent"][metric]:.5f}' for metric in NAMES)
        lines.append(f'| [{row["label"]}](navtest_eval/{name}.csv) | {metrics} | '
                     f'{comparison_text(row["paired_pdms_vs_baseline"])} | {row["triggered"]} | {row["modified"]} |')
    lines.extend([
        "", "| 同配方 A − B | ΔPDMS [95% CI]（pp） |", "|---|---:|",
        *[f"| `{mode}` | {comparison_text(result)} |" for mode, result in summary["paired_a_minus_b"].items()], "",
        "变体先仅对修改场景调用官方模拟器，再将结果合并回基线表。随后逐场景重新调用官方模拟器，"
        "独立复核主方案的两张全量表。", "",
        "| 主方案 | 独立复核场景 | 七项得分合并最大误差 |", "|---|---:|---:|",
        *[f'| {VARIANTS[name]} | {row["scenes"]:,} | {row["max_abs_diff"]:.1f}（按位一致） |'
          for name, row in parity["independent_primary_scores"].items()], "",
        "NC 救援包括部分恢复（基线 NC < 1 且 NC 上升），完全救援另计（NC 恢复至 1）。"
        "NC 下降记为退化。DAC、TTC 按 0→1 和 1→0 分别记为救援与退化。", "",
        "| 方案 | NC 救援 | NC 完全救援 | NC 退化 | DAC 救援 | DAC 退化 | TTC 救援 | TTC 退化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["variants"].values():
        cells = [str(row["safety_scene_pairs"][name][kind]) for name, kinds in
                 (("NC", ("rescued", "full_rescue", "degraded")), ("DAC", ("rescued", "degraded")),
                  ("TTC", ("rescued", "degraded"))) for kind in kinds]
        lines.append(f'| {row["label"]} | ' + " | ".join(cells) + " |")
    lines.extend([
        "", "## 四.3 BEV 风险场与失败模式", "",
        "图中热力图为连续高斯风险场在八个未来时刻的逐点最大值，"
        "采样间距为 0.5 m。灰色虚线表示 ±30 m FOV，显示范围为 ±32 m。"
        "图中的专家轨迹来自同一日志的八帧未来链；OD 方框按校准后存在概率 ≥ 0.5 和中心 NMS 可视化。"
        "标题中的平均风险按各自轨迹的 FOV 内三圆盘计算。 [抽样清单](vis_diagnostics/vis_manifest.json)", "",
        "| 抽样池 | 场景数 |", "|---|---:|",
    ])
    pool_labels = {
        "net_safety_rescue": "净安全救援（至少一项改善，无安全退化且 ΔPDMS > 0）",
        "safety_degradation": "安全退化（至少一项安全指标下降）",
        "positive_pdms_modified": "PDMS 正变化的修改场景",
        "negative_pdms_modified": "PDMS 负变化的修改场景",
    }
    for pool, count in diagnostics["candidate_pool_sizes"].items():
        lines.append(f"| {pool_labels[pool]} | {count} |")
    lines.extend([
        "", f"每组优先从严格安全池抽取最多 5 张。严格池不足时，纳入全部严格场景，再从同方向的 "
        f"PDMS 变化池补足。固定抽样种子为 {VIS_SEED}。热力图的时间最大值用于观察空间风险分布。", "",
    ])
    for group, entries in diagnostics["groups"].items():
        title = "救援" if group == "rescued" else "退化"
        lines.extend([f"### {title}场景（{len(entries)} 张）", ""])
        if len(entries) < 5:
            lines.extend(["该组可用场景数不足 5 张。", ""])
        for row in entries:
            before, after = row["baseline"], row["refined"]
            changes = "，".join(f"{name} {before[name]*100:.3f}% → {after[name]*100:.3f}%"
                               for name in ("NC", "DAC", "TTC", "EP", "PDMS") if before[name] != after[name])
            lines.extend([
                f'**{row["token"]}**，{row["log_name"]}。抽样池为'
                f'「{pool_labels[row["selection_pool"]]}」。{changes}。',
                f'平均风险 {row["risk_before"]:.5f} → {row["risk_after"]:.5f}，'
                f'最大平面偏移 {row["max_xy_shift_m"]:.3f} m，'
                f'FOV 外路点 {row["waypoints_outside_fov"]} 个。',
                f'![{title} {row["token"]}](vis_diagnostics/{row["file"]})', "",
            ])
    degradation = diagnostics["groups"]["degraded"]
    less_risk = sum(row["risk_after"] < row["risk_before"] for row in degradation)
    progress_loss = sum(row["refined"]["EP"] < row["baseline"]["EP"] for row in degradation)
    failures = {name: sum(row["refined"][name] < row["baseline"][name] for row in degradation)
                for name in ("NC", "DAC", "TTC", "Comfort")}
    lines.extend([
        f'在 {len(degradation)} 张退化图中，{less_risk} 张的三圆盘平均风险下降，'
        f'{progress_loss} 张出现 EP 损失。NC、DAC、TTC、Comfort 分别有 '
        f'{failures["NC"]}、{failures["DAC"]}、{failures["TTC"]}、{failures["Comfort"]} 张下降。'
        " EP 下降对应官方模拟的进度损失。NC、DAC 或 TTC 下降分别对应碰撞、可行驶区域或碰撞时间指标损失。"
        " 当平均风险下降与官方指标退化同时发生时，说明 READ 的风险目标与对应闭环指标在该场景存在差异。"
        " 当前时刻的检测方框和跨时刻最大风险图只支持描述性诊断，碰撞归因需要复核模拟时间序列。", "",
        "## 四.4 数值与资产完整性", "",
        f'- 足迹半宽 `{proofs["footprint_half_width_m"]} m` 时，`x = {proofs["oob_x_m"]:.1f} m` '
        f'的风险为 `{proofs["oob_risk"]:.1f}`，梯度最大绝对值为 `{proofs["oob_gradient_max_abs"]:.1f}`。',
        f'- 中心有限差分的最大绝对误差为 `{proofs["central_finite_difference_max_abs_error"]:.8g}`，低于 `1e-4`。',
        f'- Landlock ABI {summary["write_boundary"]["landlock_abi"]} 在评估前后验证了写保护。'
        "本进程及子进程对 `/tmp` 和 `/root` 的项目写入均为 0。",
        "- 运行前后的 SHA-256 一致。下表含三项冻结资产、配方与校验侧车及两个 READ 检查点。", "",
        "| 文件 | SHA-256 |", "|---|---|",
        *[f"| `{path}` | `{digest}` |" for path, digest in summary["asset_sha256_after"].items()], "",
        "[完整汇总与一致性记录](navtest_eval/summary.json)", "",
    ])
    target = output_path(REPORT)
    pending = target.with_suffix(".md.pending")
    try:
        pending.write_text("\n".join(lines), encoding="utf-8")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Evaluate 48 archived-batch scenes and render one PNG")
    parser.add_argument("--workers", type=int, help="CPU scoring workers (default: 8 smoke, 26 full)")
    args = parser.parse_args()
    workers = args.workers if args.workers is not None else 8 if args.smoke else 26
    if workers < 1:
        parser.error("--workers must be positive")

    configure()
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    run_dir = output_path(SMOKE_VIS if args.smoke else OUTPUT, root=DAY)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.smoke and REPORT.exists():
            raise RuntimeError(f"Stage 4 already completed: {REPORT}")
        verify_lock()
        lock = json.loads(LOCK.read_text())
        before = verify_assets(lock)
        boundary = verify_write_boundary()
        try:
            cohort = load_cohort(args.smoke)
            configs = load_configs(lock)
            summary, diagnostics = run_evaluation(cohort, lock, configs, device, workers, args.smoke)
        finally:
            after = verify_assets(lock)
            if before != after or boundary != verify_write_boundary():
                raise RuntimeError("Stage 4 asset or write-boundary verification changed during the run")
            print(f"Frozen assets and recipe verified after run: {LOCK_SHA256}", flush=True)
        summary.update(asset_sha256_before=before, asset_sha256_after=after, write_boundary=boundary)
        if args.smoke:
            print(json.dumps({"parity": summary["parity"], "numerical_proofs": summary["numerical_proofs"],
                              "diagnostics": diagnostics, "write_boundary": boundary}, ensure_ascii=False), flush=True)
            print(f"Smoke complete. Figure: {SMOKE_VIS / diagnostics['groups']['smoke'][0]['file']}", flush=True)
            return
        # Publish the report after score tables, checks and diagnostic artifacts.
        summary["diagnostic_counts"] = {group: len(rows) for group, rows in diagnostics["groups"].items()}
        write_json(EVAL / "summary.json", summary)
        generate_report(summary, diagnostics, lock)
        if summary["diagnostic_counts"] != {"rescued": 5, "degraded": 5}:
            raise RuntimeError(f"Diagnostic pools exhausted: {summary['diagnostic_counts']}. See {REPORT}")
        print(f"Stage 4 complete. Report: {REPORT}", flush=True)
    finally:
        os.close(lock_fd)


if __name__ == "__main__":
    main()
