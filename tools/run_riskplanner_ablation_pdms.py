"""Evaluate frozen-perception RiskPlanner checkpoints with NAVSIM PDMS."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
from itertools import accumulate
import json
import lzma
import multiprocessing
from operator import itemgetter
import os
from pathlib import Path
import pickle
import random
import re
import sys
import time
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from torch.utils.data import DataLoader, Subset

from navsim.agents.riskplanner.cache_builder import (
    DAY_ROOT, DEFAULT_CACHE_DIR, DEFAULT_DATASET_ROOT, DEFAULT_PERCEPTION_CHECKPOINT, RUNTIME_ROOT,
    CachedRiskPlannerDataset, PDMSFrameDataset, _partitions, build_perception_cache, configure_runtime,
    day_output_path, extract_perception_batch, load_frozen_perception, make_perception_smoothing,
    parse_gpus, pdms_rows, perception_state_sha256,
)

SPLITS = {"mini_val_794": "mini_val_pdms", "navtest_12146": "navtest_pdms"}
DISJOINT_SPLIT = "navtest_mini_log_disjoint_10781"
VARIANT_ORDER = {variant: index for index, variant in enumerate(("M0", "M1", "M2", "M3"))}
METRICS = {
    "NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance",
    "DDC": "driving_direction_compliance", "TTC": "time_to_collision_within_bound",
    "Comfort": "comfort", "EP": "ego_progress", "score": "score",
}
BOOTSTRAP_SEED = 1206
_SCORE_CONTEXT = None


@dataclass(frozen=True)
class Checkpoint:
    label: str
    path: Path
    variant: str
    perception_checkpoint: Path


def _checkpoint_specs(entries, perception_override):
    specs, hashes = {}, {}
    for entry in entries:
        label, sep, path = entry.partition("=")
        has_label = bool(sep and re.fullmatch(r"M[0-3](?:[_-][A-Za-z0-9]+)*", label))
        path = Path(path if has_label else entry).resolve(strict=True)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        config = checkpoint["riskplanner_config"]
        variant = checkpoint.get("variant", config.get("variant"))
        if variant not in VARIANT_ORDER or config.get("variant", variant) != variant:
            raise ValueError(f"Invalid or conflicting RiskPlanner variant in {path}: {variant}")
        label = label if has_label else variant
        if not re.fullmatch(rf"{variant}(?:[_-][A-Za-z0-9]+)*", label) or label in specs:
            raise ValueError(f"Use distinct checkpoint labels that start with the saved variant: {label}")
        source = perception_override or config.get("perception_checkpoint") or DEFAULT_PERCEPTION_CHECKPOINT
        source = (REPO_ROOT / source).resolve(strict=True)
        if source not in hashes:
            hashes[source] = perception_state_sha256(load_frozen_perception(source))
        saved_sha = checkpoint.get("perception_sha256")
        if saved_sha is not None and saved_sha != hashes[source]:
            raise ValueError(f"Perception SHA-256 mismatch in {path}: saved {saved_sha}, current {hashes[source]}")
        specs[label] = Checkpoint(label, path, variant, source)
    if len(set(hashes.values())) != 1:
        raise ValueError("Paired evaluation requires the same frozen perception state for every checkpoint")
    return specs, next(iter(hashes.values()))


def _load_model(spec, device):
    from navsim.agents.riskplanner import RiskPlannerConfig, RiskPlannerMeanFuserModel

    saved = torch.load(spec.path, map_location="cpu", weights_only=True, mmap=True)
    config = dict(saved["riskplanner_config"], variant=spec.variant, warm_start_meanfuser=False,
                  warm_start_read_head=False, perception_checkpoint=str(spec.perception_checkpoint))
    if config.get("calibration_json"):
        config["calibration_json"] = str(REPO_ROOT / config["calibration_json"])
    model = RiskPlannerMeanFuserModel(RiskPlannerConfig(**config))
    state = saved["state_dict"]
    if any(name.startswith("model.") for name in state):
        state = {name.removeprefix("model."): value for name, value in state.items() if name.startswith("model.")}
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


def _token_seed(token):
    return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")


class _DeterministicCumsum(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func in (torch.Tensor.cumsum, torch.cumsum) and args[0].is_cuda and args[0].is_floating_point():
            # The model only scans short trajectory and risk horizons. A fixed
            # addition order avoids the nondeterministic CUDA cumsum kernel.
            values = args[0].to(dtype=kwargs.get("dtype") or args[0].dtype)
            dim = args[1] if len(args) > 1 else kwargs["dim"]
            parts = list(accumulate(values.unbind(dim)))
            return torch.stack(parts, dim=dim) if parts else values
        return func(*args, **kwargs)


class _TokenNoise(_DeterministicCumsum):
    """Give the batched MeanFlow Gaussian draw independent token-local RNG streams."""

    def __init__(self, tokens, sample_shape, flattened, device):
        self.seeds = [_token_seed(token) for token in tokens]
        self.sample_shape = sample_shape
        self.flattened = flattened
        self.device = device
        self.draws = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is not torch.randn:
            return super().__torch_function__(func, types, args, kwargs)
        count = len(self.seeds)
        shape = ((count * self.sample_shape[0], *self.sample_shape[1:]) if self.flattened
                 else (count, *self.sample_shape))
        if not args or tuple(args[0]) != shape or self.draws or "generator" in kwargs or "out" in kwargs:
            raise RuntimeError("Unexpected MeanFlow RNG draw during batched inference")
        self.draws += 1
        options = {**kwargs, "device": self.device}
        noise = torch.stack([
            torch.randn(self.sample_shape, generator=torch.Generator(device=self.device).manual_seed(seed), **options)
            for seed in self.seeds
        ])
        return noise.reshape(shape)


def _predict(model, batch, tokens, device):
    from navsim.agents.meanfuser.meanfuser_model import ACTION_DIM_DELTA, HORIZON, MeanFlowHead

    def predict(inputs):
        if hasattr(model, "predict_trajectory"):
            return model.predict_trajectory(inputs)
        return model(inputs)["trajectory"]

    head = getattr(model, "_meanflow_head", None)
    if isinstance(head, MeanFlowHead) and head.config.noise_type in ("multi_gaussian", "gaussian"):
        shape = (head.config.num_proposals, HORIZON, ACTION_DIM_DELTA)
        with _TokenNoise(tokens, shape, head.config.noise_type == "gaussian", device) as noise:
            trajectories = predict(batch)
        if noise.draws != 1:
            raise RuntimeError("MeanFlow did not make its expected token-seeded Gaussian draw")
    else:
        # Unknown samplers can use more than one random source. Isolate each token's full prediction.
        trajectories = []
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []), _DeterministicCumsum():
            for i, token in enumerate(tokens):
                seed = _token_seed(token)
                random.seed(seed)
                np.random.seed(seed % (2 ** 32))
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed(seed)
                sample = {name: value[i:i + 1] for name, value in batch.items()}
                trajectories.append(predict(sample))
        trajectories = torch.cat(trajectories)
    if trajectories.shape != (len(tokens), 8, 3) or not torch.isfinite(trajectories).all():
        raise ValueError(f"Expected finite [B, 8, 3] RiskPlanner trajectories for tokens {tokens}")
    return trajectories


@torch.no_grad()
def _inference_worker(rank, assignments, cache_dir, split, specs, dataset_root,
                      gpus, batch_size, num_workers, output):
    torch.set_num_threads(1 if gpus else min(torch.get_num_threads(), 8))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(f"cuda:{gpus[rank]}" if gpus else "cpu")
    if gpus:
        torch.cuda.set_device(device)
    models = {label: _load_model(spec, device) for label, spec in specs.items()}
    rows = assignments[rank]
    if cache_dir is None:
        import cv2

        cv2.setNumThreads(1)
        torch.backends.mha.set_fastpath_enabled(False)
        perception = load_frozen_perception(next(iter(specs.values())).perception_checkpoint).to(device)
        smoothing = make_perception_smoothing(device)
        dataset = PDMSFrameDataset(rows, dataset_root, split, perception.config)
    else:
        cache = CachedRiskPlannerDataset(cache_dir, split)
        by_token = {token: index for index, token in enumerate(cache.tokens)}
        dataset = Subset(cache, [by_token[token] for token, _, _ in rows])
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=bool(gpus),
                        multiprocessing_context="fork" if num_workers else None)

    batches, tokens_seen = {label: [] for label in specs}, []
    for item in loader:
        if cache_dir is None:
            tokens, features = item
            packed = extract_perception_batch(perception, smoothing, features, device)
            batch = {key: value.float() for key, value in packed.items()}
        else:
            tokens = item.pop("token")
            batch = {key: value.to(device, non_blocking=True) for key, value in item.items()}
        tokens_seen.extend(tokens)
        for label, model in models.items():
            batches[label].append(_predict(model, batch, tokens, device).float().cpu().numpy())

    if tokens_seen != [row[0] for row in rows]:
        raise RuntimeError(f"{split} inference worker {rank} produced an incorrect token sequence")
    arrays = {label: np.concatenate(parts) for label, parts in batches.items()}
    np.savez(output / f"rank{rank:02d}.npz", tokens=np.asarray(tokens_seen), **arrays)
    print(f"{split} worker {rank} inferred {len(rows):,} tokens for {', '.join(specs)}", flush=True)


def _infer(rows, cache_dir, split, specs, args):
    by_log = itemgetter(1) if cache_dir is None else None
    groups = list(_partitions(rows, len(args.gpus) or 1, key=by_log))
    runtime = RUNTIME_ROOT / "agent1"
    with TemporaryDirectory(prefix=f"{split}-", dir=runtime) as scratch:
        output = Path(scratch)
        worker_args = (groups, cache_dir, split, specs, args.dataset_root, args.gpus,
                       args.batch_size, args.num_workers, output)
        if args.gpus:
            torch.multiprocessing.spawn(_inference_worker, args=worker_args, nprocs=len(groups), join=True)
        else:
            _inference_worker(0, *worker_args)
        results = {}
        for rank in range(len(groups)):
            with np.load(output / f"rank{rank:02d}.npz", allow_pickle=False) as worker:
                predictions = {label: worker[label] for label in specs}
                results.update((token, {label: values[i] for label, values in predictions.items()})
                               for i, token in enumerate(worker["tokens"].tolist()))
    if list(results) != [row[0] for row in rows]:
        raise RuntimeError(f"{split} inference results and metric cache do not cover the same ordered tokens")
    return results


def _init_score_worker():
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    global _SCORE_CONTEXT
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    _SCORE_CONTEXT = (pdm_score, Trajectory, sampling, PDMSimulator(sampling), PDMScorer(sampling))


def _score_one(job):
    (token, log_name, cache_path), trajectories, in_mini_logs = job
    with lzma.open(cache_path, "rb") as stream:
        cache = pickle.load(stream)
    pdm_score, trajectory, sampling, simulator, scorer = _SCORE_CONTEXT
    scores = {}
    rows = {}
    for label, poses in trajectories.items():
        key = poses.tobytes()
        if key not in scores:
            values = pdm_score(cache, trajectory(poses.copy()), sampling, simulator, scorer)
            scores[key] = {metric: float(getattr(values, attr)) for metric, attr in METRICS.items()}
        metrics = scores[key]
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError(f"Nonfinite PDMS metrics for {token} ({label})")
        rows[label] = {"token": token, "log_name": log_name, "in_mini_logs": in_mini_logs, **metrics}
    return rows


def _score(rows, predictions, mini_logs, workers):
    jobs = ((row, predictions[row[0]], row[1] in mini_logs) for row in rows)
    result = {label: [] for label in next(iter(predictions.values()))}
    # Start from a clean process so native thread pools initialized by live
    # perception and planner inference are never inherited by the scoring pool.
    multiprocessing.set_forkserver_preload(["tools.run_riskplanner_ablation_pdms", "navsim.evaluate.pdm_score"])
    workers = min(workers, len(rows))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_score_worker,
                             mp_context=multiprocessing.get_context("forkserver")) as pool:
        for scored in pool.map(_score_one, jobs, chunksize=max(1, min(8, len(rows) // workers))):
            for label, row in scored.items():
                result[label].append(row)
    return result


def _summarize(scored, baseline, replicates):
    first = next(iter(scored.values()))
    if not first:
        return {label: {"scenes": 0, "logs": 0, "metrics": dict.fromkeys(METRICS),
                        "paired_vs_m0": None} for label in scored}
    log_names, log_index = np.unique([row["log_name"] for row in first], return_inverse=True)
    log_sizes = np.bincount(log_index)
    matrices = {}
    for label, rows in scored.items():
        if [row["token"] for row in rows] != [row["token"] for row in first]:
            raise ValueError(f"Paired PDMS results for {label} are out of token order")
        matrices[label] = np.asarray([[row[metric] for metric in METRICS] for row in rows], dtype=np.float64)
    bootstrap_counts = None
    if baseline is not None:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        num_logs = len(log_names)
        bootstrap_counts = rng.multinomial(num_logs, np.full(num_logs, 1 / num_logs), size=replicates)
        bootstrap_sizes = bootstrap_counts @ log_sizes
    result = {}
    for label, values in matrices.items():
        comparison = None
        if baseline is not None:
            delta = values - matrices[baseline]
            log_totals = np.stack([np.bincount(log_index, weights=metric) for metric in delta.T], axis=1)
            draws = (bootstrap_counts @ log_totals) / bootstrap_sizes[:, None]
            low, high = np.quantile(draws, [0.025, 0.975], axis=0)
            comparison = {metric: {"delta": float(mean), "ci95": [float(lo), float(hi)]}
                          for metric, mean, lo, hi in zip(METRICS, delta.mean(axis=0), low, high)}
        result[label] = {"scenes": len(first), "logs": len(log_names),
                         "metrics": dict(zip(METRICS, values.mean(axis=0).tolist())),
                         "paired_vs_m0": comparison}
    return result


def _atomic_text(path, contents):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(contents)
    temporary.replace(path)


def _write_csv(path, rows, columns):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_outputs(directory, summary, per_token):
    columns = ("token", "log_name", "in_mini_logs", *METRICS)
    for split, scored in per_token.items():
        for label, rows in scored.items():
            _write_csv(directory / f"{split}_{label}_per_token.csv", rows, columns)
    checkpoints = summary["checkpoints"]
    labels = sorted(checkpoints, key=lambda label: (VARIANT_ORDER[checkpoints[label]["variant"]], label))
    ordered_results = {
        split: [(label, results[label]) for label in labels]
        for split, results in summary["results"].items()
    }
    table = []
    for split, results in ordered_results.items():
        for label, row in results:
            pair = row["paired_vs_m0"] or {}
            values = {"split": split, "checkpoint": label, "variant": summary["checkpoints"][label]["variant"],
                      "scenes": row["scenes"], "logs": row["logs"], **row["metrics"]}
            for metric in METRICS:
                delta = pair.get(metric, {"delta": None, "ci95": (None, None)})
                values.update({f"{metric}_delta_vs_M0": delta["delta"],
                               f"{metric}_ci95_low": delta["ci95"][0],
                               f"{metric}_ci95_high": delta["ci95"][1]})
            table.append(values)
    _write_csv(directory / "ablation_pdms_table.csv", table, list(table[0]))
    _atomic_text(directory / "ablation_pdms_summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")

    report = [
        "# RiskPlanner NAVSIM PDMS ablation", "",
        f"Frozen perception SHA-256 `{summary['perception_sha256']}`.", "",
        "NAVSIM simulated each planned trajectory with 40 steps at 0.1 s. "
        "The table shows scenario means on the 0–1 scale.", "",
        f"Paired 95% percentile intervals resample complete logs with replacement "
        f"({summary['bootstrap_replicates']:,} draws, seed {BOOTSTRAP_SEED}).",
    ]
    if summary["baseline"] is None:
        report.extend(["", "Paired estimates require an unambiguous M0 checkpoint."])
    else:
        report.extend(["", f"Paired reference `{summary['baseline']}`."])
    report += ["", "## Checkpoints", ""]
    for label in labels:
        report.append(f"- **{label}** — `{checkpoints[label]['path']}`")
    for split, results in ordered_results.items():
        source_split = "navtest_12146" if split == DISJOINT_SPLIT else split
        source = summary["feature_sources"][source_split]
        report += ["", f"## {split}", "", f"Perception source `{source}`.",
                   "", "| Checkpoint | Scenes | Logs | NC | DAC | DDC | TTC | Comfort | EP | PDMS | Δ PDMS (95% CI) |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, row in results:
            metrics = [f"{value:.4f}" if value is not None else "—" for value in row["metrics"].values()]
            pair = row["paired_vs_m0"]
            interval = "—"
            if pair is not None:
                delta = pair["score"]
                low, high = delta["ci95"]
                interval = f"{delta['delta']:+.4f} [{low:+.4f}, {high:+.4f}]"
            report.append("| " + " | ".join([label, str(row["scenes"]), str(row["logs"]), *metrics, interval]) + " |")
    _atomic_text(directory / "ablation_pdms_report.md", "\n".join(report) + "\n")


def _cache_for_split(args, split, rows, sha, source):
    def validate():
        cache = CachedRiskPlannerDataset(args.cache_dir, split, limit=len(rows))
        if cache.perception_sha256 != sha:
            raise ValueError(f"{split} perception SHA-256 mismatch: expected {sha}, got {cache.perception_sha256}")
        if cache.tokens != [row[0] for row in rows]:
            raise ValueError(f"{split} perception cache does not cover the requested metric-cache token sequence")
        return f"cache:{cache.manifest.get('precision', 'unspecified')}"

    try:
        return args.cache_dir, validate()
    except (OSError, KeyError, ValueError):
        if args.auto_cache:
            build_perception_cache(args.cache_dir, source, args.dataset_root, split, args.gpus,
                                   args.batch_size, args.num_workers, args.shard_size, args.limit)
            return args.cache_dir, validate()
        if (args.cache_dir / split / "manifest.json").exists():
            raise
    return None, "live:bf16" if args.gpus else "live:fp32"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="[LABEL=]PATH")
    parser.add_argument("--checkpoints", nargs="+", action="extend", default=[], metavar="[LABEL=]PATH")
    parser.add_argument("--split", "--splits", choices=SPLITS, nargs="+", action="extend", dest="splits",
                        help="Evaluate navtest_12146 by default")
    parser.add_argument("--include-mini-disjoint", action="store_true",
                        help="Also report navtest scenes from logs outside mini when evaluating navtest")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--perception-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DAY_ROOT / "ablation_pdms")
    parser.add_argument("--gpus", default="cpu", help="Comma-separated CUDA device IDs, or cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader processes per GPU")
    parser.add_argument("--cpu-workers", type=int, default=28, help="NAVSIM simulation processes")
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--auto-cache", action="store_true")
    parser.add_argument("--limit", type=int, help="Evaluate the first N canonical tokens per split")
    args = parser.parse_args()
    entries = args.checkpoint + args.checkpoints
    if not entries:
        parser.error("Provide --checkpoint or --checkpoints")
    if (min(args.batch_size, args.cpu_workers, args.shard_size, args.bootstrap_replicates) < 1
            or args.num_workers < 0 or (args.limit is not None and args.limit < 1)):
        parser.error("Sizes, bootstrap replicates and limit must be positive. Loader workers may be zero.")

    configure_runtime()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    args.cache_dir = day_output_path(args.cache_dir)
    args.output_dir = day_output_path(args.output_dir)
    args.dataset_root = args.dataset_root.resolve()
    args.gpus = parse_gpus(args.gpus)
    torch.set_num_threads(1 if args.gpus else min(torch.get_num_threads(), 8))
    specs, sha = _checkpoint_specs(entries, args.perception_checkpoint)
    os.chdir(REPO_ROOT)  # MeanFlow's GMN statistics are a repository-relative input.
    refs = [label for label, spec in specs.items() if spec.variant == "M0"]
    baseline = "M0" if "M0" in refs else refs[0] if len(refs) == 1 else None
    mini_dir = args.dataset_root / "navsim_logs" / "mini"
    mini_logs = {path.stem for path in mini_dir.glob("*.pkl")}
    summary = {
        "perception_sha256": sha,
        "checkpoints": {name: {"path": str(spec.path), "variant": spec.variant} for name, spec in specs.items()},
        "baseline": baseline, "bootstrap_replicates": args.bootstrap_replicates, "bootstrap_seed": BOOTSTRAP_SEED,
        "limit": args.limit, "feature_sources": {}, "results": {}, "elapsed_seconds": {},
    }
    per_token = {}
    for split in dict.fromkeys(args.splits or ["navtest_12146"]):
        started = time.perf_counter()
        cache_split = SPLITS[split]
        rows = pdms_rows(cache_split, args.dataset_root)
        include_disjoint = split == "navtest_12146" and args.include_mini_disjoint
        if include_disjoint and sum(row[1] not in mini_logs for row in rows) != 10_781:
            raise ValueError("--include-mini-disjoint requires mini log metadata yielding 10,781 disjoint navtest scenarios")
        rows = rows[:args.limit]
        source = next(iter(specs.values())).perception_checkpoint
        cache_dir, source_label = _cache_for_split(args, cache_split, rows, sha, source)
        summary["feature_sources"][split] = source_label
        predictions = _infer(rows, cache_dir, cache_split, specs, args)
        scored = _score(rows, predictions, mini_logs, args.cpu_workers)
        per_token[split] = scored
        summary["results"][split] = _summarize(scored, baseline, args.bootstrap_replicates)
        if include_disjoint:
            disjoint = {label: [row for row in results if not row["in_mini_logs"]] for label, results in scored.items()}
            per_token[DISJOINT_SPLIT] = disjoint
            summary["results"][DISJOINT_SPLIT] = _summarize(disjoint, baseline, args.bootstrap_replicates)
        summary["elapsed_seconds"][split] = time.perf_counter() - started
        print(f"{split} scored {len(rows):,} tokens for {', '.join(specs)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(args.output_dir, summary, per_token)


if __name__ == "__main__":
    main()
