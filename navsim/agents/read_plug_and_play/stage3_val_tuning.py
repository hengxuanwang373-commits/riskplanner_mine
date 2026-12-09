"""Tune and verify READ refinement against the official closed-loop validation cohort."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
import json
import lzma
from multiprocessing import get_context
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import torch

from .aux_cache import read_shard
from .config import AUX, CALIBRATION, FRAMES, FROZEN_CACHE, GRID, LOGS, LOSS_WEIGHTS
from .config import OUTPUT, REPO, STEPS, VELOCITY, RefinerConfig
from .dataset import READCacheDataset
from .gaussian_field import GaussianRiskField, Primitives
from .refiner import TrajectoryRefiner, mean_risk
from .runtime import configure, sha256, write_json
from .stage2_baseline import FILTER, METRICS, METRIC_CACHE, PREDICTIONS, atomic_csv
from .stage2_training import forward
from .uncertainty_priors import Calibration

SCENES = 8399
BASELINE_PDMS = 0.8944211388724616
VAL_FEATURES = FROZEN_CACHE / "val"
VAL_MAPS = AUX / "map_preds" / "val"
CHECKPOINTS = {
    "A": (OUTPUT / "checkpoints/read_field_calibrated/best.pt", True),
    "B": (OUTPUT / "checkpoints/read_field_uncalibrated/best.pt", False),
}
SCORING_YAML = REPO / "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml"
INPUT_ROOTS = (VAL_FEATURES, VAL_MAPS, PREDICTIONS, METRIC_CACHE)
MODEL_INPUTS = (CALIBRATION, SCORING_YAML, *(path for path, _ in CHECKPOINTS.values()))
STAGE3 = OUTPUT / "stage3_val_tuning"
MODES = ("single", "candidate_plus_refine")
PERCENTILES = {"conservative": (99, 98.5, 98, 97), "active": (95, 93, 90)}
TRIGGER_BANDS = {"conservative": (1.0, 3.0), "active": (5.0, 10.0)}
COMFORT_TOLERANCE_PP = 0.02

# Matched width and forward-cap comparisons, with stronger regularization at wider lateral bounds.
# risk, anchor, smooth, prog, step, steps, lat, brake, forward, half-width, temporal sigma, ARM, candidate anchor
SETTINGS = (
    (2.0, .25, .0010, .2, .15, 15, .18, 1.0, .00, .00, 1.25, .50, .100),
    (2.0, .25, .0010, .2, .15, 15, .18, 1.0, .00, .85, 1.25, .50, .100),
    (2.0, .10, .0005, .5, .25, 15, .45, 1.0, .00, .85, 1.25, .05, .010),
    (2.0, .10, .0005, .5, .25, 15, .45, 1.0, .00, .95, 1.25, .05, .010),
    (2.0, .10, .0005, .5, .25, 15, .45, 1.0, .03, .85, 1.25, .05, .010),
    (2.0, .10, .0005, .5, .25, 15, .45, 1.0, .03, .95, 1.25, .05, .010),
    (4.0, .25, .0020, .5, .20, 20, .65, 1.6, .00, .00, 1.75, .10, .025),
    (4.0, .25, .0020, .5, .20, 20, .65, 1.6, .00, .95, 1.75, .10, .025),
    (4.0, .25, .0020, .5, .20, 20, .65, 1.6, .00, .85, 1.75, .10, .025),
    (4.0, .25, .0020, .5, .20, 20, .65, 1.6, .03, .95, 1.75, .10, .025),
    (1.0, .25, .0010, .5, .12, 12, .30,  .5, .00, .85, 0.75, .25, .050),
    (1.0, .25, .0010, .5, .12, 12, .30,  .5, .03, .95, 0.75, .25, .050),
    (2.0, .50, .0050, 1., .08,  8, .30,  .5, .00, .95, 1.25, .25, .050),
    (2.0, .25, .0010, .2, .15, 15, .30, 1.0, .03, .85, 0.00, .25, .050),
    (4.0, .10, .0010, .2, .25, 25, .18, 1.6, .00, .95, 1.75, .25, .050),
    (4.0, .25, .0020, .2, .20, 20, .30, 1.6, .03, .85, 1.25, .10, .025),
)


def checked_input(path, root=None):
    """Validate explicit val roots and fixed model inputs before any data open."""
    path = Path(path)
    if root is None:
        allowed = path in MODEL_INPUTS
    else:
        allowed = root in INPUT_ROOTS and path.is_relative_to(root) and path != root
    if (not allowed or ".." in path.parts or any("navtest" in part.lower() for part in path.parts)
            or path.resolve() != path):
        raise ValueError(f"Stage 3 input outside the fixed val paths: {path}")
    return path


@dataclass
class ValCohort:
    dataset: READCacheDataset
    dataset_to_score: np.ndarray
    baseline: torch.Tensor
    proposals: torch.Tensor
    metric_paths: list
    baseline_scores: np.ndarray
    logs: dict


def load_val():
    frozen = json.loads(checked_input(VAL_FEATURES / "manifest.json", VAL_FEATURES).read_text())
    checked_input(VAL_MAPS / "manifest.json", VAL_MAPS)
    for shard in frozen["shard_sizes"]:
        checked_input(VAL_FEATURES / shard, VAL_FEATURES)
        checked_input(VAL_MAPS / shard, VAL_MAPS)
    dataset = READCacheDataset("val", supervision=False)
    if dataset.manifest != frozen or frozen["val_logs_count"] != LOGS["val"]:
        raise ValueError("Frozen feature manifest changed or does not identify the 60 val logs")
    tokens = frozen["tokens"]

    predictions = read_shard(checked_input(PREDICTIONS / "predictions.pt", PREDICTIONS))
    if predictions["tokens"] != tokens or len(tokens) != FRAMES["val"]:
        raise ValueError("MeanFuser predictions differ from the frozen val token order")
    baseline = predictions["tau_0"] if "tau_0" in predictions else predictions["trajectory"]
    proposals = predictions["proposals"]
    for tensor, shape in ((baseline, (len(tokens), STEPS, 3)), (proposals, (len(tokens), 8, STEPS, 3))):
        if tensor.shape != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(f"Expected finite official FP32 predictions of shape {shape}")

    manifest = json.loads(checked_input(METRIC_CACHE / "manifest.json", METRIC_CACHE).read_text())
    rows = manifest["rows"]
    token_to_metric = {row["token"]: row for row in rows}
    logs = Counter(row["log_name"] for row in rows)
    if (len(rows) != SCENES or len(token_to_metric) != SCENES or len(logs) != LOGS["val"]
            or manifest["val_frames"] != len(tokens) or manifest["num_scenes"] != SCENES
            or manifest["num_logs"] != LOGS["val"] or logs != manifest["scenes_by_log"]
            or manifest["scene_filter"] != FILTER
            or not token_to_metric.keys() <= set(tokens)):
        raise ValueError("Metric cache does not identify the official 8,399-scene, 60-log val cohort")

    with checked_input(PREDICTIONS / "val_baseline_pdms.csv", PREDICTIONS).open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    if (len(scores) != SCENES or len({row["token"] for row in scores}) != SCENES
            or {row["token"]: row["log_name"] for row in scores}
            != {token: row["log_name"] for token, row in token_to_metric.items()}):
        raise ValueError("Baseline CSV differs from the official val metric cohort")
    baseline_scores = np.array([[float(row[column]) for column in METRICS.values()] for row in scores])
    if not np.isfinite(baseline_scores).all() or baseline_scores[:, -1].mean() != BASELINE_PDMS:
        raise ValueError("Unexpected baseline PDMS. Read the original Stage 2 CSV with round-trip floats.")

    metric_paths = []
    for row in scores:
        path = Path(token_to_metric[row["token"]]["file_name"])
        parts = path.relative_to(METRIC_CACHE).parts
        if (len(parts) != 4 or parts[0] != row["log_name"] or parts[2:] != (row["token"], "metric_cache.pkl")
                or any(part == ".." or "navtest" in part.lower() for part in parts)):
            raise ValueError(f"Metric cache log/token mismatch: {path}")
        # Resolve and assert the path in the worker immediately before opening it.
        metric_paths.append(path)

    # Keep the CSV order for scoring and all aggregate reductions.
    frame_index = {token: i for i, token in enumerate(tokens)}
    in_score_order = np.array([frame_index[row["token"]] for row in scores])
    dataset_to_score = np.full(len(tokens), -1, dtype=np.int64)
    dataset_to_score[in_score_order] = np.arange(SCENES)
    return ValCohort(dataset, dataset_to_score, baseline[in_score_order], proposals[in_score_order],
                     metric_paths, baseline_scores, dict(logs))


def candidate_pool(baseline, proposals):
    candidates = torch.cat((baseline[:, None], proposals), dim=1)
    affinity = -(proposals[..., :2] - baseline[:, None, :, :2]).square().sum(dim=(-1, -2)) / STEPS
    return candidates, torch.cat((torch.zeros_like(affinity[:, :1]), affinity), dim=1)


@dataclass
class Fields:
    field: Primitives
    baseline: torch.Tensor
    velocity: torch.Tensor
    risk: torch.Tensor
    candidates: torch.Tensor
    affinity: torch.Tensor
    epoch: int
    extraction_seconds: float


@torch.no_grad()
def extract_fields(cohort, model_name, device, batch_size):
    start = perf_counter()
    path, calibrated = CHECKPOINTS[model_name]
    saved = read_shard(checked_input(path))
    if saved["calibrated"] != calibrated or saved["loss_weights"] != LOSS_WEIGHTS:
        raise ValueError(f"Model {model_name} checkpoint does not match the Stage 2 objective")
    model = GaussianRiskField().to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(saved["model"], strict=True)
    calibration = Calibration.load(calibrated, path=checked_input(CALIBRATION))
    baseline = cohort.baseline.to(device)
    candidates, affinity = candidate_pool(baseline, cohort.proposals.to(device))
    velocity = torch.empty((len(baseline), 2), device=device)
    risk = torch.empty(len(baseline), device=device)
    field = Primitives(*(torch.empty((len(baseline), STEPS, GRID, GRID), device=device)
                         for _ in range(3)))
    offset = 0
    for name, tokens in cohort.dataset.groups.items():
        size = len(tokens)
        indices = cohort.dataset_to_score[offset:offset + size]
        offsets = np.flatnonzero(indices >= 0)
        if len(offsets):
            shard = cohort.dataset._feature_shard(name)
            for block in np.array_split(offsets, (len(offsets) + batch_size - 1) // batch_size):
                dst = torch.as_tensor(indices[block], device=device)
                batch = {key: value[block].to(device) for key, value in shard.items()}
                primitives = forward(model, batch, calibration)
                for store, values in zip(field, primitives):
                    store.index_copy_(0, dst, values.contiguous())
                velocity[dst] = batch["ego_status"][:, VELOCITY]
                risk[dst] = mean_risk(primitives, baseline[dst])
        offset += size
    if offset != len(cohort.dataset) or not torch.isfinite(risk).all():
        raise RuntimeError("Incomplete or nonfinite val field extraction")
    elapsed = perf_counter() - start
    print(f"Model {model_name} epoch {saved['epoch']}: {len(baseline)} val fields cached in {elapsed:.1f}s", flush=True)
    return Fields(field, baseline, velocity, risk, candidates, affinity, int(saved["epoch"]), elapsed)


class OfficialScorer:
    def __init__(self):
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import pdm_score

        settings = OmegaConf.load(checked_input(SCORING_YAML))
        self.simulator, self.scorer = instantiate(settings.simulator), instantiate(settings.scorer)
        self.trajectory, self.pdm_score = Trajectory, pdm_score

    def __call__(self, task):
        path, trajectories = task
        with lzma.open(checked_input(path, METRIC_CACHE), "rb") as stream:
            metric = pickle.load(stream)
        results = []
        for poses in trajectories:
            pdm = asdict(self.pdm_score(metric, self.trajectory(poses), self.simulator.proposal_sampling,
                                       self.simulator, self.scorer))
            pdm["history_comfort"] = pdm.pop("comfort")
            results.append([pdm[name] for name in METRICS.values()])
        return results


_SCORER = None


def _score_task(task):
    return _SCORER(task)


def simulate(pool, workers, paths, trajectories, indices):
    """Independently simulate each selected proposal with the official PDM reference."""
    if len(indices) == 0:
        return np.empty((len(trajectories), 0, len(METRICS)), dtype=np.float64)
    tasks = ((paths[i], [poses[i] for poses in trajectories]) for i in indices)
    chunksize = max(1, min(8, len(indices) // (4 * workers)))
    rows = np.asarray(list(pool.map(_score_task, tasks, chunksize=chunksize)), dtype=np.float64)
    if rows.shape != (len(indices), len(trajectories), len(METRICS)) or not np.isfinite(rows).all():
        raise ValueError("Official scoring returned an invalid metric table")
    return rows.transpose(1, 0, 2)


def changed_indices(baseline, trajectory):
    return np.flatnonzero(np.max(np.abs(trajectory - baseline), axis=(1, 2)) > 0)


def incremental_scores(baseline_scores, changed, modified_scores):
    if modified_scores.shape != (len(changed), baseline_scores.shape[1]):
        raise ValueError("Modified scores and row indices are misaligned")
    scores = baseline_scores.copy()
    scores[changed] = modified_scores
    return scores


def verify_parity(incremental, full):
    if incremental.shape != full.shape or incremental.dtype != full.dtype:
        raise RuntimeError("Incremental and full official PDMS tables have different shapes or dtypes")
    max_diff = float(np.max(np.abs(incremental - full)))
    if not np.array_equal(incremental.view(np.uint64), full.view(np.uint64)):
        raise RuntimeError(f"Incremental vs full official PDMS differs at the bit level (max diff {max_diff})")
    return max_diff


def refiner_config(mode, rho, setting):
    risk, anchor, smooth, progress, step, count, lat, brake, forward, width, bandwidth, arm, candidate_anchor = setting
    return RefinerConfig(mode=mode, rho=rho, steps=count, step_size=step, max_lat_shift_m=lat,
                         max_lon_shift_m=brake, max_lon_accel_m=forward, footprint_half_width_m=width,
                         lambda_risk=risk, lambda_anchor=anchor,
                         lambda_smooth=smooth, lambda_prog=progress, temporal_smoothing=bandwidth,
                         motion_scaled_bounds=True, lambda_cand_risk=risk, lambda_arm=arm,
                         lambda_cand_anchor=candidate_anchor)


def refine(data, config, batch_size):
    triggered = data.risk > config.rho
    refined = data.baseline.clone()
    refiner = TrajectoryRefiner(config)
    for indices in triggered.nonzero(as_tuple=True)[0].split(batch_size):
        if not len(indices):
            continue
        field = Primitives(*(part[indices] for part in data.field))
        extras = {}
        if config.mode == "candidate_plus_refine":
            extras.update(candidates=data.candidates[indices], arm_scores=data.affinity[indices])
        refined[indices] = refiner(field, data.baseline[indices], data.velocity[indices],
                                   baseline_risk=data.risk[indices], **extras)
    return refined.cpu().numpy()


def summarize(scores, baseline, triggered, modified):
    means = metric_means(scores)
    metrics = dict(zip(METRICS, means.tolist()))
    delta = dict(zip(METRICS, ((means - metric_means(baseline)) * 100).tolist()))
    safety = {}
    for name, column in (("collision", 0), ("off_road", 1)):
        before, after = baseline[:, column] < 1, scores[:, column] < 1
        safety[f"{name}_rescued"] = int(np.count_nonzero(before & ~after))
        safety[f"{name}_degraded"] = int(np.count_nonzero(~before & after))
    net = safety["collision_rescued"] + safety["off_road_rescued"] - (
        safety["collision_degraded"] + safety["off_road_degraded"])
    return {"metrics": metrics, "delta_pp": delta, "triggered": int(triggered), "modified": int(modified),
            "trigger_pp": 100 * triggered / len(scores), **safety, "net_safety_rescues": net}


def metric_means(scores):
    # Match Stage 2's separate contiguous mean for each baseline column.
    return np.ascontiguousarray(scores.T).mean(axis=1)


def eligible(row):
    low, high = TRIGGER_BANDS[row["regime"]]
    # Quantiles act on whole scenes, so allow one row of quantization at either edge.
    slack = 100.0 / SCENES
    return (low - slack <= row["trigger_pp"] <= high + slack
            and row["delta_pp"]["Comfort"] >= -COMFORT_TOLERANCE_PP
            and row["delta_pp"]["PDMS"] > 0 and row["net_safety_rescues"] >= 0)


def recipe_priority(row):
    rescues = row["net_safety_rescues"]
    return rescues > 0, row["metrics"]["PDMS"], rescues


def evaluate_family(cohort, data, pool, args, specs, mode, setting):
    """Configs differing only in rho share the exact independent per-scene optimization."""
    config = refiner_config(mode, min(rho for _, _, rho in specs), setting)
    start = perf_counter()
    all_refined = refine(data, config, args.refine_batch_size)
    refine_seconds = perf_counter() - start
    baseline = cohort.baseline.numpy()
    risks = data.risk.cpu().numpy()
    changed = changed_indices(baseline, all_refined)
    start = perf_counter()
    modified_scores, = simulate(pool, args.workers, cohort.metric_paths, [all_refined], changed)
    simulation_seconds = perf_counter() - start
    for regime, percentile, rho in specs:
        triggered = risks > rho
        use = triggered[changed]
        scores = incremental_scores(cohort.baseline_scores, changed[use], modified_scores[use])
        report = summarize(scores, cohort.baseline_scores, triggered.sum(), use.sum())
        report.update(regime=regime, percentile=percentile, config=asdict(replace(config, rho=rho)),
                      family_refine_seconds=refine_seconds, family_simulation_seconds=simulation_seconds,
                      family_simulated_count=len(changed))
        report["eligible"] = eligible(report)
        yield report, scores, changed[use], all_refined


def run_smoke(cohort, data, pool, args, specs, destination, baseline_probe, probe_indices):
    baseline = cohort.baseline.numpy()
    baseline_diff = verify_parity(cohort.baseline_scores[probe_indices], probe_scores(baseline_probe))
    results = []
    for mode, regime in zip(MODES, PERCENTILES):
        spec = next(spec for spec in specs if spec[0] == regime)
        config = refiner_config(mode, spec[2], SETTINGS[2])
        start = perf_counter()
        trajectory = refine(data, config, args.refine_batch_size)
        refine_seconds = perf_counter() - start
        changed = changed_indices(baseline, trajectory)
        if not len(changed):
            raise RuntimeError(f"Smoke config {mode} produced zero trajectory changes")
        start = perf_counter()
        modified, = simulate(pool, args.workers, cohort.metric_paths, [trajectory], changed)
        incremental = incremental_scores(cohort.baseline_scores, changed, modified)
        # Include both exact CSV fallbacks and independently simulated changes.
        untouched = np.setdiff1d(probe_indices, changed, assume_unique=True)
        parity_indices = np.sort(np.concatenate((changed[:26], untouched)))
        if not len(untouched):
            raise RuntimeError("Smoke requires an unchanged-row parity sample")
        full, reference = simulate(pool, args.workers, cohort.metric_paths, [trajectory, baseline], parity_indices)
        diff = verify_parity(incremental[parity_indices], full)
        reference_diff = verify_parity(cohort.baseline_scores[parity_indices], reference)
        report = summarize(incremental, cohort.baseline_scores, (data.risk > config.rho).sum().item(), len(changed))
        report.update(config=asdict(config), regime=spec[0], percentile=spec[1], refine_seconds=refine_seconds,
                      simulation_and_parity_seconds=perf_counter() - start, parity_scenes=len(parity_indices),
                      parity_changed=min(26, len(changed)), parity_untouched=len(untouched), parity_max_abs_diff=diff,
                      parity_baseline_max_abs_diff=reference_diff)
        results.append(report)
        print(f"Smoke {mode}: {len(changed)} changed, PDMS {report['metrics']['PDMS']:.8%}, parity {diff:.1f}", flush=True)
    write_json(destination / "smoke.json", {"split": "val", "scenes": SCENES, "logs": LOGS["val"],
                                           "model": "A", "epoch": data.epoch, "baseline_pdms": BASELINE_PDMS,
                                           "field_extraction_seconds": data.extraction_seconds,
                                           "baseline_probe_scenes": len(probe_indices),
                                           "baseline_probe_max_abs_diff": baseline_diff,
                                           "results": results})


def run_sweep(cohort, data, pool, args, specs, destination):
    results = []
    best = {}
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "sweep.jsonl").open("w") as journal:
        for setting_id, setting in enumerate(SETTINGS, 1):
            for mode in MODES:
                for row, scores, changed, all_refined in evaluate_family(cohort, data, pool, args, specs, mode, setting):
                    row["setting"] = setting_id
                    results.append(row)
                    regime = row["regime"]
                    if row["eligible"] and (regime not in best
                            or recipe_priority(row) > recipe_priority(best[regime][2])):
                        trajectory = cohort.baseline.numpy().copy()
                        trajectory[changed] = all_refined[changed]
                        best[regime] = (trajectory, scores, row)
                    journal.write(json.dumps(row, allow_nan=False) + "\n")
                    journal.flush()
                    print(f"Val {setting_id:02d}/{mode}/P{row['percentile']}: "
                          f"{row['modified']} changed, ΔPDMS {row['delta_pp']['PDMS']:+.6f} pp, "
                          f"net rescues {row['net_safety_rescues']:+d}", flush=True)

    results.sort(key=lambda row: -row["metrics"]["PDMS"])
    flat = []
    for rank, row in enumerate(results, 1):
        row["rank"] = rank
        flat.append({**{key: value for key, value in row.items() if key not in ("metrics", "delta_pp", "config")},
                     **row["config"], **row["metrics"], **{f"delta_{key}_pp": v for key, v in row["delta_pp"].items()}})
    atomic_csv(destination / "sweep.csv", tuple(flat[0]), flat)

    comparison = []
    for regime in PERCENTILES:
        for mode in MODES:
            rows = [row for row in results if row["regime"] == regime and row["config"]["mode"] == mode]
            best_eligible = max((row for row in rows if row["eligible"]), key=recipe_priority, default=None)
            comparison.append({"regime": regime, "mode": mode, "best_pdms": rows[0],
                               "best_eligible": best_eligible})
    winners = {regime: best[regime][2] for regime in PERCENTILES if regime in best}
    write_json(destination / "mode_comparison.json", comparison)
    table = []
    for entry in comparison:
        for label in ("best_pdms", "best_eligible"):
            row = entry[label]
            table.append({"regime": entry["regime"], "mode": entry["mode"], "selection": label,
                          "rank": row["rank"] if row else None,
                          "PDMS": row["metrics"]["PDMS"] if row else None,
                          "delta_PDMS_pp": row["delta_pp"]["PDMS"] if row else None,
                          "delta_Comfort_pp": row["delta_pp"]["Comfort"] if row else None,
                          "modified": row["modified"] if row else None,
                          "net_safety_rescues": row["net_safety_rescues"] if row else None})
    atomic_csv(destination / "mode_comparison.csv", tuple(table[0]), table)
    return winners, comparison, best


def prepare_verification(cohort, data, pool, args, winners):
    baseline = cohort.baseline.numpy()
    verification = {}
    for regime, winner in winners.items():
        config = RefinerConfig(**winner["config"])
        trajectory = refine(data, config, args.refine_batch_size)
        changed = changed_indices(baseline, trajectory)
        modified, = simulate(pool, args.workers, cohort.metric_paths, [trajectory], changed)
        incremental = incremental_scores(cohort.baseline_scores, changed, modified)
        report = summarize(incremental, cohort.baseline_scores, (data.risk > config.rho).sum().item(), len(changed))
        verification[regime] = (trajectory, incremental, report)
    return verification


def lock_recipes(cohort, verified, winners, comparison, epochs):
    recipes = {}
    for regime, winner in winners.items():
        model_a = verified["A"][regime]
        if (model_a["metrics"] != winner["metrics"] or model_a["modified"] != winner["modified"]
                or model_a["triggered"] != winner["triggered"]):
            raise RuntimeError(f"Locked Model A recipe {regime} did not reproduce its sweep score")
        recipes[regime] = {"config": winner["config"], "percentile": winner["percentile"],
                           "sweep_rank": winner["rank"],
                           "val": {name: result[regime] for name, result in verified.items()}}
    path = OUTPUT / "locked_refinement_recipes.json"
    write_json(path, {
        "split": "val", "scenes": SCENES, "logs": LOGS["val"], "baseline_pdms": BASELINE_PDMS,
        "baseline_metrics": dict(zip(METRICS, metric_means(cohort.baseline_scores).tolist())),
        "selection_model": "A", "comfort_tolerance_pp": COMFORT_TOLERANCE_PP,
        "trigger_bands_percent": TRIGGER_BANDS, "minimum_net_safety_rescues": 0,
        "arm_affinity": "negative summed squared XY distance from consensus divided by eight waypoints",
        "model_checkpoints": {name: {"path": str(checkpoint.relative_to(REPO)),
                                     "epoch": epochs[name], "calibrated": calibrated,
                                     "sha256": sha256(checked_input(checkpoint))}
                              for name, (checkpoint, calibrated) in CHECKPOINTS.items()},
        "mode_comparison": comparison, "recipes": recipes,
    })
    digest = sha256(path)
    checksum = path.with_suffix(".json.sha256")
    pending = checksum.with_suffix(".pending")
    pending.write_text(f"{digest}  {path.name}\n")
    pending.replace(checksum)
    print(f"Locked {len(recipes)} val recipes. SHA-256 {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Score two real val configs and check sampled parity")
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--refine-batch-size", type=int, default=48)
    args = parser.parse_args()
    device = torch.device(args.device)
    if min(args.workers, args.batch_size, args.refine_batch_size) < 1 or device.type != "cuda":
        parser.error("Stage 3 requires CUDA and positive worker and batch counts")
    configure()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    started = perf_counter()
    cohort = load_val()
    global _SCORER
    _SCORER = OfficialScorer()
    print(f"Loaded {SCENES} val score rows on {LOGS['val']} logs in {perf_counter() - started:.1f}s", flush=True)

    # Start all CPU workers before touching CUDA. Their first jobs check the
    # cached baseline independently while the parent extracts Model A.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        probe_indices = np.linspace(0, SCENES - 1, 26, dtype=int)
        baseline = cohort.baseline.numpy()
        baseline_probe = [pool.submit(_score_task, (cohort.metric_paths[i], [baseline[i]])) for i in probe_indices]
        torch.cuda.set_device(device)
        data = extract_fields(cohort, "A", device, args.batch_size)
        all_risks = data.risk.cpu().numpy()
        specs = [(regime, q, float(np.percentile(all_risks, q)))
                 for regime, quantiles in PERCENTILES.items() for q in quantiles]
        print(f"Model A val baseline risk percentiles: {specs}", flush=True)
        if args.smoke:
            run_smoke(cohort, data, pool, args, specs, STAGE3, baseline_probe, probe_indices)
            return

        verify_parity(cohort.baseline_scores[probe_indices], probe_scores(baseline_probe))
        winners, comparison, best = run_sweep(cohort, data, pool, args, specs, STAGE3)
        if not winners:
            print("No eligible val recipes. Sweep and mode comparison saved.", flush=True)
            return
        pending = {"A": best}
        epochs = {"A": data.epoch}
        del data
        data = extract_fields(cohort, "B", device, args.batch_size)
        epochs["B"] = data.epoch
        pending["B"] = prepare_verification(cohort, data, pool, args, winners)
        del data

        cases = [(name, regime) for name, results in pending.items() for regime in results]
        print(f"Full independent verification: {SCENES} scenes × {len(cases)} model/recipe pairs", flush=True)
        full = simulate(pool, args.workers, cohort.metric_paths,
                        [pending[name][regime][0] for name, regime in cases], np.arange(SCENES))
        verified = {"A": {}, "B": {}}
        for (name, regime), scores in zip(cases, full):
            _, incremental, report = pending[name][regime]
            report["full_score_parity_max_abs_diff"] = verify_parity(incremental, scores)
            report["full_score_scenes"] = len(scores)
            report["metrics"] = dict(zip(METRICS, metric_means(scores).tolist()))
            verified[name][regime] = {key: report[key] for key in (
                "metrics", "delta_pp", "triggered", "trigger_pp", "modified", "collision_rescued",
                "collision_degraded", "off_road_rescued", "off_road_degraded",
                "net_safety_rescues", "full_score_parity_max_abs_diff", "full_score_scenes")}
        lock_recipes(cohort, verified, winners, comparison, epochs)


def probe_scores(futures):
    return np.asarray([future.result()[0] for future in futures], dtype=np.float64)


if __name__ == "__main__":
    main()
