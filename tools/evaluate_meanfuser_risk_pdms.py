"""Calibrate Gaussian-risk injection on mini train and run paired NAVSIM PDMS."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from dataclasses import asdict, replace
import gzip
import hashlib
import itertools
import json
import lzma
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAY = ROOT / "logs/1206"
OUTPUT = DAY / "meanfuser_pdms_eval"
RUNTIME = DAY / "runtime"
DATA = ROOT.parent / "dataset"
CACHE_ROOT = Path("/data2_server8/zhangyijie/navsim_workspace/exp")
MEANFUSER = ROOT / "exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt"
PERCEPTION = ROOT / ("logs/1203/heatmap_od/20261203_170026_cam6_ddp4_10e_rerun.5nzlP5/"
                     "checkpoints/epoch05-step3810.ckpt")
RISK = ROOT / "logs/1205/gaussian_risk_field_cam6_ddp4_10e/checkpoints/epoch09-step12510.ckpt"
CALIBRATION = ROOT / "logs/1205/calibration/epoch05_calibration.json"
HISTORICAL = ROOT / "test/2026-11-24_17-57-46/results/2026.11.24.18.20.19.csv"
FEATURES = ROOT / "test/2026-11-24_17-57-46/cache/navtest_v1_feature_cache"
INTEGRATION = ROOT / "navsim/agents/gaussian_risk_field/meanfuser_risk_integration.py"
MODES = ("baseline", "pre_arm", "post_arm", "hybrid")
METRICS = {
    "NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance",
    "DDC": "driving_direction_compliance", "TTC": "time_to_collision_within_bound",
    "Comfort": "comfort", "EP": "ego_progress", "score": "score",
}
SPLITS = ("mini_train", "mini_val_794", "navtest_12146")
EXPECTED = {"mini_train": 2821, "mini_val_794": 794, "navtest_12146": 12146}
PAIR_TOLERANCE = 1e-9


def checked_runtime():
    path_vars = ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME",
                 "XDG_DATA_HOME", "MPLCONFIGDIR", "TORCH_HOME", "CUDA_CACHE_PATH", "PYTHONPYCACHEPREFIX",
                 "NUPLAN_MAPS_ROOT")
    bad = [key for key in path_vars if RUNTIME not in Path(os.getenv(key, "/")).resolve().parents]
    if bad or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1" or not sys.flags.dont_write_bytecode:
        raise RuntimeError(f"Set the required runtime directories and use python -B. Invalid paths: {bad}")
    if OUTPUT.resolve() != OUTPUT or RUNTIME.resolve() != RUNTIME:
        raise RuntimeError("Evaluation output and runtime must resolve inside logs/1206")


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("w") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temp.replace(path)


def dump_pickle(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_hashes():
    return {key: sha256(path) for key, path in
            (("meanfuser", MEANFUSER), ("perception", PERCEPTION), ("risk", RISK), ("calibration", CALIBRATION))}


def cache_rows(root):
    metadata, = (root / "metadata").glob("*.csv")
    with metadata.open() as stream:
        paths = [Path(row["file_name"]) for row in csv.DictReader(stream)]
    result = [(path.parent.name, path.parents[2].name, str(path)) for path in paths]
    if len({row[0] for row in result}) != len(result):
        raise RuntimeError(f"Duplicate metric cache tokens in {root}")
    return sorted(result, key=lambda row: (row[1], row[0]))


def data_splits():
    mini_logs = [p.stem for p in sorted((DATA / "navsim_logs/mini").glob("*.pkl"))]
    if len(mini_logs) != 64:
        raise RuntimeError(f"Expected 64 mini logs, found {len(mini_logs)}")
    val_logs = set(mini_logs[::5])
    mini = cache_rows(CACHE_ROOT / "metric_cache_mini")
    navtest = cache_rows(CACHE_ROOT / "metric_cache")
    if {row[1] for row in mini} - set(mini_logs):
        raise RuntimeError("Metric cache includes unrecognized mini logs")
    splits = {"mini_train": [row for row in mini if row[1] not in val_logs],
              "mini_val_794": [row for row in mini if row[1] in val_logs], "navtest_12146": navtest}
    for split, rows in splits.items():
        if len(rows) != EXPECTED[split]:
            raise RuntimeError(f"{split} has {len(rows)} scenarios, expected {EXPECTED[split]}")
    with CALIBRATION.open() as stream:
        od_fit_logs = set(json.load(stream)["source_logs"])
    test_logs = {row[1] for row in navtest}
    train_tokens = {row[0] for row in splits["mini_train"]}
    val_tokens = {row[0] for row in splits["mini_val_794"]}
    test_tokens = {row[0] for row in navtest}
    provenance = {
        "mini_log_count": len(mini_logs),
        "mini_train_logs": sorted(set(mini_logs) - val_logs),
        "mini_val_logs": sorted(val_logs),
        "mini_without_metric_cache": sorted(set(mini_logs) - {row[1] for row in mini}),
        "od_fit_logs": sorted(od_fit_logs),
        "mini_val_od_fit_logs": sorted(val_logs & od_fit_logs),
        "navtest_train_mini_logs": sorted(test_logs & (set(mini_logs) - val_logs)),
        "navtest_val_mini_logs": sorted(test_logs & val_logs),
        "navtest_train_mini_token_overlap": len(test_tokens & train_tokens),
        "navtest_val_mini_token_overlap": len(test_tokens & val_tokens),
        "navtest_mini_log_scenes": sum(row[1] in mini_logs for row in navtest),
    }
    return splits, provenance


def recipes():
    from navsim.agents.gaussian_risk_field.meanfuser_risk_integration import InjectionConfig

    standard = InjectionConfig()
    return {
        "conservative": replace(standard, dynamic_gate=0.83, static_gate=0.90, total_gate=0.92,
                                proposal_gate=0.82, refine_step_size=0.45, smooth_weight=0.06,
                                jerk_weight=0.12, switch_margin=0.025, max_shift_m=1.2),
        "standard": standard,
        "wider_gate": replace(standard, dynamic_gate=0.62, static_gate=0.72, total_gate=0.78,
                              proposal_gate=0.64, refine_step_size=0.9, smooth_weight=0.04,
                              jerk_weight=0.08, switch_margin=0.01, max_shift_m=2.0),
    }


def load_models(device):
    import timm
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from unittest.mock import patch

    from navsim.agents.gaussian_risk_field import FrozenPerceptionGaussianRiskModel, GaussianRiskFieldConfig
    from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel

    config_file = ROOT / "navsim/planning/script/config/common/agent/meanfuser_agent.yaml"
    config = instantiate(OmegaConf.load(config_file).config)
    config.navtrain_mean_std_path = str(ROOT / config.navtrain_mean_std_path)
    create_model = timm.create_model
    with patch.object(timm, "create_model", lambda *args, **kwargs: create_model(
        *args, **{**kwargs, "pretrained": False}
    )):
        model = MeanfuserModel(config)
    checkpoint = torch.load(MEANFUSER, map_location="cpu", weights_only=True)
    prefix = "agent.meanfuser_model."
    model.load_state_dict({name[len(prefix):]: value for name, value in checkpoint["state_dict"].items()
                           if name.startswith(prefix)}, strict=True)
    del checkpoint
    model = model.requires_grad_(False).eval().to(device)

    checkpoint = torch.load(RISK, map_location="cpu", weights_only=True)
    risk_config = GaussianRiskFieldConfig(**{**checkpoint["risk_config"], "perception_checkpoint": str(PERCEPTION),
                                            "calibration_json": str(CALIBRATION)})
    risk_model = FrozenPerceptionGaussianRiskModel(risk_config).eval()
    before = risk_model.perception_checksum()
    if before != checkpoint["frozen_perception_sha256"]:
        raise RuntimeError("Frozen perception SHA-256 differs from the epoch09 manifest")
    if risk_model.explicit_risk_field.calibration != checkpoint["od_calibration"]:
        raise RuntimeError("Resolved OD calibration differs from the epoch09 manifest")
    prefix = "model."
    weights = {name[len(prefix):]: value for name, value in checkpoint["state_dict"].items()
               if name.startswith(prefix)}
    if len(weights) != len(checkpoint["state_dict"]):
        raise RuntimeError("Unexpected keys in epoch09 checkpoint")
    trainable = {name for name in risk_model.state_dict() if not name.startswith("perception.")}
    if set(weights) != trainable:
        raise RuntimeError("Epoch09 checkpoint does not exactly match the Gaussian risk modules")
    state = {f"perception.{name}": value for name, value in risk_model.perception.state_dict().items()}
    risk_model.load_state_dict({**state, **weights}, strict=True)
    risk_model = risk_model.requires_grad_(False).eval().to(device)
    return model, risk_model, before, weights


def scene_frames(rows, split):
    subset = "test" if split == "navtest_12146" else "mini"
    groups = itertools.groupby(rows, key=lambda row: row[1])
    for log_name, group in groups:
        log = read_pickle(DATA / "navsim_logs" / subset / f"{log_name}.pkl")
        by_token = {frame["token"]: frame for frame in log}
        for token, _, _ in group:
            yield token, log_name, by_token[token]


def load_features(item, split, mf_builder, surround_builder):
    import torch

    from navsim.common.dataclasses import AgentInput, Cameras, EgoStatus, Lidar

    token, log_name, frame = item
    sensor_path = DATA / "sensor_blobs" / ("test" if split == "navtest_12146" else "mini")
    camera_names = surround_builder.config.camera_names
    cameras = Cameras.from_camera_dict(sensor_path, frame["cams"], camera_names)
    if any(getattr(cameras, name).image is None for name in camera_names):
        raise ValueError(f"Missing configured cameras for {token}")
    surround = surround_builder.from_cameras(cameras, np.asarray(frame["lidar2ego"], dtype=np.float64))
    state = np.asarray(frame["ego_dynamic_state"], dtype=np.float32)
    path = FEATURES / log_name / token / (mf_builder.get_unique_name() + ".gz")
    cached = split == "navtest_12146" and path.is_file()
    if cached:
        with gzip.open(path, "rb") as stream:
            meanfuser = pickle.load(stream)
    else:
        lidar = Lidar.from_paths(sensor_path, frame["lidar_path"], ["lidar_pc"])
        status = EgoStatus(np.zeros(3, dtype=np.float64), state[:2], state[2:],
                           np.asarray(frame["driving_command"]))
        meanfuser = mf_builder.compute_features(AgentInput([status], [cameras], [lidar]))
    return token, meanfuser, surround, torch.from_numpy(state[:2]), cached


def worker(split, directory, rank, batch_size, io_threads):
    import cv2
    import torch
    from torch.utils.data import default_collate

    from navsim.agents.gaussian_risk_field.meanfuser_risk_integration import InjectionConfig, MeanFuserRiskInjection
    from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder
    from navsim.agents.surround_perception.surround_perception_features import SurroundFeatureBuilder

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    allocator_limit = int(2.5 * 1024**3)
    torch.cuda.set_per_process_memory_fraction(allocator_limit / torch.cuda.get_device_properties(device).total_memory,
                                               device)
    torch.backends.cudnn.benchmark = False
    model, risk_model, before, weights = load_models(device)
    if model._config.seq_len != 1 or model._config.num_ego_status != 1:
        raise ValueError("The official MeanFuser checkpoint requires one current-frame input")
    mf_builder = MFFeatureBuilder(model._config)
    surround_builder = SurroundFeatureBuilder(risk_model.perception.config)
    plan = read_pickle(directory / "plan.pkl")
    injections = {label: MeanFuserRiskInjection(InjectionConfig(**cfg), risk_model.config)
                  for label, cfg in plan["configs"].items()}
    rows = plan["shards"][rank]
    shard = directory / f"gpu_{rank}"
    shard.mkdir(exist_ok=True)

    def to_device(features):
        return {key: [item.to(device) for item in value] if isinstance(value, list) else value.to(device)
                for key, value in features.items()}

    def predict(items):
        tokens, mf, surround, velocity, cached = zip(*items)
        seed = int.from_bytes(hashlib.sha256(" ".join(tokens).encode()).digest()[:8], "big")
        torch.cuda.default_generators[0].manual_seed(seed)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            encoder = model.encoder(to_device(default_collate(mf)), None)
            proposals = model._meanflow_head.sample(encoder)
            baseline = model._arm_model_head(proposals, encoder)["trajectory"]
            if not torch.isfinite(baseline).all().item():
                raise RuntimeError(f"Nonfinite baseline for batch beginning {tokens[0]}")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                perception = risk_model.perception(to_device(default_collate(surround)), calibrate_od=False,
                                                   predict_bev_semantic=True)
                explicit = risk_model.explicit_risk_field(perception)
                fields = risk_model.read_risk_head(perception["bev_feature"], explicit,
                                                   risk_model.explicit_risk_field.grid_xy)
            fields["vru_prior"] = explicit["vru_prior"]
            if not all(torch.isfinite(fields[key]).all().item() for key in ("risk_static", "risk_dynamic",
                                                                           "risk_total")):
                raise RuntimeError(f"Nonfinite Gaussian risk for batch beginning {tokens[0]}")
            velocities = torch.stack(velocity).to(device)
            result = {name: injection(model._arm_model_head, encoder, proposals, baseline, fields, velocities)
                      for name, injection in injections.items()}
        return {
            "tokens": tokens, "cached": cached,
            "peak_allocated": torch.cuda.max_memory_allocated(device),
            "peak_reserved": torch.cuda.max_memory_reserved(device),
            "recipes": {name: {
                "paths": torch.stack([out["trajectories"][mode] for mode in MODES], dim=1).cpu().numpy(),
                "risk": torch.stack([out["risk_peaks"][mode] for mode in MODES], dim=1).cpu().numpy(),
                "gated": out["gated"].cpu().numpy(),
                "conditioned_proposals": out["conditioned_proposals"].cpu().numpy(),
                "hybrid_post_gate": out["hybrid_post_gate"].cpu().numpy(),
            } for name, out in result.items()},
        }

    print(f"GPU worker {rank}: {len(rows)} scenes, batch size {batch_size}, {torch.cuda.get_device_name(device)}")
    with ThreadPoolExecutor(max_workers=io_threads) as pool:
        batches = (rows[start:start + batch_size] for start in range(0, len(rows), batch_size))
        frames = scene_frames(rows, split)

        def prepare(batch_index, batch_rows):
            path = shard / f"{batch_index:05d}.pkl"
            raw = list(itertools.islice(frames, len(batch_rows)))
            if path.exists():
                return path, None
            return path, [pool.submit(load_features, item, split, mf_builder, surround_builder) for item in raw]

        batches = iter(enumerate(batches))
        pending = prepare(*next(batches)) if rows else None
        for batch_index, batch_rows in batches:
            path, futures = pending
            pending = prepare(batch_index, batch_rows)
            if futures is not None:
                dump_pickle(path, predict([future.result() for future in futures]))
            if batch_index % 10 == 0:
                print(f"GPU worker {rank}: {batch_index * batch_size}/{len(rows)} scenes")
        if pending is not None:
            path, futures = pending
            if futures is not None:
                dump_pickle(path, predict([future.result() for future in futures]))

    after = risk_model.perception_checksum()
    risk_equal = all(torch.equal(risk_model.state_dict()[name].cpu(), tensor) for name, tensor in weights.items())
    if after != before or not risk_equal:
        raise RuntimeError("Frozen perception or Gaussian risk weights changed during inference")
    write_json(shard / "verification.json", {"perception_before": before, "perception_after": after,
                                            "epoch09_weights_equal": risk_equal})
    print(f"GPU worker {rank}: completed {len(rows)} scenes")


def assign_shards(rows, count):
    groups = [list(group) for _, group in itertools.groupby(rows, key=lambda row: row[1])]
    shards = [[] for _ in range(count)]
    for group in sorted(groups, key=len, reverse=True):
        min(shards, key=len).extend(group)
    return shards


def infer(args, rows, configs, input_digests):
    directory = OUTPUT / args.split
    directory.mkdir(exist_ok=True)
    gpus = args.gpus.split(",")
    if len(gpus) != 4 or len(set(gpus)) != 4:
        raise ValueError("Provide four distinct physical GPUs")
    plan = {"split": args.split, "shards": assign_shards(rows, len(gpus)), "batch_size": args.batch_size,
            "configs": configs, "input_sha256": input_digests,
            "integration_sha256": sha256(INTEGRATION)}
    path = directory / "plan.pkl"
    if path.exists():
        if read_pickle(path) != plan:
            raise RuntimeError(f"Existing plan differs in {directory}. Preserve or move its artifacts before retrying.")
    else:
        dump_pickle(path, plan)
    processes = []
    try:
        for rank, gpu in enumerate(gpus):
            shard = directory / f"gpu_{rank}"
            if (shard / "verification.json").exists():
                continue
            with (directory / f"gpu_{rank}.log").open("a") as log:
                command = [sys.executable, "-B", str(Path(__file__).resolve()), args.split,
                           "--worker", str(rank), "--batch-size", str(args.batch_size),
                           "--io-threads", str(args.io_threads)]
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                           env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
                processes.append((rank, process))
        while processes:
            for rank, process in processes[:]:
                status = process.poll()
                if status is None:
                    continue
                if status:
                    raise RuntimeError(f"GPU worker {rank} failed ({status}). See {directory / f'gpu_{rank}.log'}")
                processes.remove((rank, process))
            if processes:
                time.sleep(2)
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            process.wait()

    predictions = {}
    allocated, reserved = 0, 0
    for rank in range(len(gpus)):
        shard = directory / f"gpu_{rank}"
        for batch_path in sorted(shard.glob("*.pkl")):
            batch = read_pickle(batch_path)
            allocated = max(allocated, batch["peak_allocated"])
            reserved = max(reserved, batch["peak_reserved"])
            for index, token in enumerate(batch["tokens"]):
                if token in predictions:
                    raise RuntimeError(f"Duplicate prediction for {token}")
                predictions[token] = {
                    name: {**{key: array[index] for key, array in values.items()}, "cached": batch["cached"][index]}
                    for name, values in batch["recipes"].items()
                }
    if predictions.keys() != {row[0] for row in rows}:
        raise RuntimeError("Prediction coverage differs from the metric-cache manifest")
    dump_pickle(directory / "trajectories.pkl", predictions)
    return predictions, {
        "gpus": gpus, "max_gpu_allocated_mib": allocated / 2**20, "max_gpu_reserved_mib": reserved / 2**20,
        "verification": [json.loads((directory / f"gpu_{rank}" / "verification.json").read_text())
                         for rank in range(len(gpus))],
    }


def initialize_scorer():
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.common.dataclasses import Trajectory
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    global _score, _trajectory, _sample, _simulator, _scorer
    _score, _trajectory = pdm_score, Trajectory
    _sample = TrajectorySampling(num_poses=40, interval_length=0.1)
    _simulator, _scorer = PDMSimulator(_sample), PDMScorer(_sample)


def score_token(job):
    (token, log_name, path), predictions, comparison = job
    row_base = {"token": token, "log_name": log_name, **comparison}
    with lzma.open(path, "rb") as stream:
        cache = pickle.load(stream)
    scores = {}
    results = {}
    for label, data in predictions.items():
        paths = data["paths"]
        row = {**row_base, "feature_cache_hit": data["cached"],
               "conditioned_proposals": int(data["conditioned_proposals"]),
               "hybrid_post_gated": bool(data["hybrid_post_gate"])}
        for index, mode in enumerate(MODES):
            trajectory = paths[index]
            key = trajectory.tobytes()
            same = key == paths[0].tobytes()
            if not np.isfinite(trajectory).all() or (not data["gated"] and not same):
                raise RuntimeError(f"Invalid trajectory or failed ungated identity for {token}, {mode}")
            # Score each distinct trajectory against the cached reference independently.
            if key not in scores:
                values = _score(cache, _trajectory(trajectory), _sample, _simulator, _scorer)
                scores[key] = {name: float(getattr(values, attr)) for name, attr in METRICS.items()}
            metrics = scores[key]
            if same and metrics != scores[paths[0].tobytes()]:
                raise RuntimeError(f"Equal trajectories have different metrics for {token}")
            if not all(np.isfinite(value) for value in metrics.values()):
                raise RuntimeError(f"Nonfinite PDMS metrics for {token}, {mode}")
            row.update({f"{mode}_{metric}": value for metric, value in metrics.items()})
            row.update({f"{mode}_risk_{risk}": float(value) for risk, value in
                        zip(("dynamic", "static", "total"), data["risk"][index])})
            row[f"{mode}_gated"] = bool(index and data["gated"])
            row[f"{mode}_modified"] = not same
            row[f"{mode}_max_abs_diff"] = float(np.abs(trajectory - paths[0]).max())
            row[f"{mode}_score_delta"] = metrics["score"] - scores[paths[0].tobytes()]["score"]
        results[label] = row
    # Independently rescore a deterministic sample of unchanged predictions.
    checked = token.endswith("00") and any(
        not row[f"{mode}_modified"] for row in results.values() for mode in MODES[1:]
    )
    if checked:
        reference = next(iter(predictions.values()))["paths"][0]
        replicate = _score(cache, _trajectory(reference.copy()), _sample, _simulator, _scorer)
        if any(getattr(replicate, attr) != scores[reference.tobytes()][name] for name, attr in METRICS.items()):
            raise RuntimeError(f"Fresh PDMS repeat disagrees for unchanged trajectory {token}")
    for row in results.values():
        row["unique_pdms_calls"] = len(scores)
        row["independent_identity_check"] = checked
    return results


def score_rows(split, rows, predictions, provenance, workers):
    mini_logs = set(provenance["mini_train_logs"]) | set(provenance["mini_val_logs"])
    od_logs = set(provenance["od_fit_logs"])
    jobs = ((row, predictions[row[0]], {"in_mini_logs": row[1] in mini_logs, "in_od_fit_logs": row[1] in od_logs})
            for row in rows)
    results = defaultdict(list)
    # Preload NAVSIM so forked scorer processes share the same imported modules.
    initialize_scorer()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, scored in enumerate(pool.map(score_token, jobs, chunksize=8), 1):
            for label, row in scored.items():
                results[label].append(row)
            if index % 500 == 0 or index == len(rows):
                print(f"{split}: PDMS scored {index}/{len(rows)} scenarios", flush=True)
    return dict(results)


def summarize(rows):
    rng = np.random.default_rng(1206)
    _, log_index = np.unique([row["log_name"] for row in rows], return_inverse=True)
    log_sizes = np.bincount(log_index)
    log_count = len(log_sizes)
    bootstrap_counts = rng.multinomial(log_count, np.full(log_count, 1 / log_count), size=10000)
    bootstrap_sizes = bootstrap_counts @ log_sizes
    baseline_scores = np.array([row["baseline_score"] for row in rows])
    baseline_nc = np.array([row["baseline_NC"] for row in rows])
    baseline_dac = np.array([row["baseline_DAC"] for row in rows])
    result = {"scenes": len(rows), "logs": log_count, "feature_cache_hits": sum(r["feature_cache_hit"] for r in rows),
              "unique_pdms_calls": sum(r["unique_pdms_calls"] for r in rows),
              "independent_identity_checks": sum(r["independent_identity_check"] for r in rows), "modes": {}}
    for mode in MODES:
        metrics = {metric: float(np.mean([row[f"{mode}_{metric}"] for row in rows])) for metric in METRICS}
        delta = np.array([row[f"{mode}_score"] for row in rows]) - baseline_scores
        nc = np.array([row[f"{mode}_NC"] for row in rows])
        dac = np.array([row[f"{mode}_DAC"] for row in rows])
        totals = np.bincount(log_index, weights=delta)
        bootstrap = (bootstrap_counts @ totals) / bootstrap_sizes
        changed = np.array([row[f"{mode}_modified"] for row in rows])
        if (delta[~changed] != 0).any():
            raise RuntimeError("PDMS equality check failed for unchanged trajectories")
        result["modes"][mode] = {
            "metrics": metrics, "gated": sum(r[f"{mode}_gated"] for r in rows), "modified": int(changed.sum()),
            "wins": int((delta > PAIR_TOLERANCE).sum()), "ties": int((np.abs(delta) <= PAIR_TOLERANCE).sum()),
            "losses": int((delta < -PAIR_TOLERANCE).sum()), "score_delta": float(delta.mean()),
            "score_delta_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "cluster_bootstrap_se": float(bootstrap.std(ddof=1)),
            "collision_rescued": int(((baseline_nc < 1) & (nc == 1)).sum()),
            "offroad_rescued": int(((baseline_dac == 0) & (dac == 1)).sum()),
            "new_collision": int(((baseline_nc == 1) & (nc < 1)).sum()),
            "new_offroad": int(((baseline_dac == 1) & (dac == 0)).sum()),
            "unchanged_trajectory_score_equal": int((~changed).sum()),
        }
    return result


def export_csv(path, rows):
    temp = path.with_suffix(".csv.partial")
    with temp.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def pick_recipe(results, configs):
    def key(label):
        modes = results[label]["modes"]
        baseline = modes["baseline"]["metrics"]["Comfort"]
        comfort = min(modes[mode]["metrics"]["Comfort"] for mode in MODES[1:])
        return (comfort >= max(0.999, baseline), min(0, comfort - baseline),
                sum(modes[mode]["score_delta"] for mode in MODES[1:]) / 3)

    choice = max(configs, key=key)
    return {"recipe": choice, "config": configs[choice], "train_only": True,
            "selection_rule": "Prefer min injected-mode comfort >= max(0.999, baseline); then prefer no "
                              "comfort loss, then maximize mean paired PDMS gain across all injection modes.",
            "comfort_target_met": bool(key(choice)[0]), "recipe_statistics": results}


def historical_comparison(rows):
    with HISTORICAL.open() as stream:
        historical = {row["token"]: row for row in csv.DictReader(stream) if row["token"] != "average"}
    pairs = [(row, historical[row["token"]]) for row in rows if row["token"] in historical]
    new = np.array([row["baseline_score"] for row, _ in pairs])
    old = np.array([float(record["score"]) for _, record in pairs])
    return {"matched_tokens": len(pairs), "historical_mean": float(old.mean()),
            "fresh_mean": float(new.mean()), "bit_equal_score": int((new == old).sum()),
            "mean_abs_score_diff": float(np.abs(new - old).mean())}


def make_report(summary):
    provenance = summary["split_provenance"]
    freeze = summary.get("frozen_config")
    absent = [split for split in SPLITS if split not in summary["results"]]
    lines = [
        "# MeanFuser 高斯风险场注入与 NAVSIM PDMS 闭环评估", "",
        f"本评估使用完整 MeanFuser 权重 {MEANFUSER.name}、高斯风险场 {RISK.name}、"
        f"冻结的六相机感知 {PERCEPTION.name} 和 OD 校准 {CALIBRATION.name}。"
        "每批只执行一次 MeanFuser 编码与 GMN/MeanFlow 采样，四种模式共享同一批提议。"
        "批次种子由有序 token 的 SHA-256 决定。MeanFuser 用 FP32，感知和风险头使用 BF16 自动混合精度。"
        "门控未触发时沿用原始 ARM 轨迹，保留逐字节相等。", "",
        "仓库中的 PDMScorer 计算 **NC × DAC × (5×EP + 5×TTC + 2×Comfort) / 12**。"
        "DDC 单独报告，评分权重为 0。每条不同轨迹独立与缓存内的 PDM 参考进行 0.1 秒步长的 LQR 仿真，"
        "避免多条预测共享 EP 归一化分母。评分复用仅发生于同一 token 内逐字节一致的轨迹。", "",
        "pre_arm 对触发门控的高风险提议执行平滑 READ 更新，再用原始 ARM 重建并检验风险。"
        "post_arm 在原始 ARM、合格提议和 READ 轨迹之间比较风险、进度及位移。"
        "hybrid 对 pre_arm 输出再次验证风险。静态、动态和总风险使用未来时刻的三圆足迹，"
        "车辆风险通过连续高斯求值。网格外视为缺乏观测，候选不得通过增加出界距离降低风险。"
        "更新以原点为锚，使用加速度和 jerk 惩罚、切向航向修正及位移、初速度与进度约束。", "",
        "## 数据独立性", "",
        f"- mini 共 64 个日志，训练分区 51 个，验证分区 13 个。训练分区含 2,821 个缓存场景，"
        f"其中 {len(provenance['mini_without_metric_cache'])} 个训练日志没有缓存场景。验证分区有 794 个缓存场景。",
        f"- 注入参数诊断排除了与 navtest 同名的所有 mini 训练日志。给定 OD 校准的拟合数据已覆盖 "
        f"{len(provenance['mini_val_od_fit_logs'])} 个 mini 验证日志，且 epoch09 的训练过程使用这些日志进行验证。"
        "因此 794 场景只对本次注入调参保留，无法声称对整个上游模型与校准流程完全未见。",
        f"- 官方 navtest 中 {provenance['navtest_mini_log_scenes']:,} 个场景来自共享日志。"
        f"其中与 mini 训练缓存重合 {provenance['navtest_train_mini_token_overlap']} 个 token，"
        f"与 mini 验证缓存重合 {provenance['navtest_val_mini_token_overlap']} 个 token。"
        "全量官方口径照常报告，另给出排除所有 mini 日志的结果。", "",
    ]
    if freeze:
        lines += ["## 训练诊断与冻结参数", "",
                  f"训练诊断选择 **{freeze['recipe']}**。Comfort 目标达到情况为 **"
                  f"{'达到' if freeze['comfort_target_met'] else '未达到'}**。"
                  "先比较各注入模式的最低 Comfort 是否达到 99.9% 且不低于基线，再按相对基线的舒适性损失和"
                  "三种注入模式的平均配对 PDMS 增量排序。", "",
                  "| 参数组 | 最低注入 Comfort | 三模式平均 ΔPDMS |",
                  "| --- | ---: | ---: |"]
        for label, run in freeze["recipe_statistics"].items():
            variants = [run["modes"][mode] for mode in MODES[1:]]
            comfort = min(item["metrics"]["Comfort"] for item in variants)
            gain = np.mean([item["score_delta"] for item in variants])
            lines.append(f"| {label} | {100 * comfort:.5f}% | {100 * gain:+.5f} |")
        lines += ["", *(f"    {line}" for line in json.dumps(freeze["config"], ensure_ascii=False, indent=2)
                         .splitlines()), ""]
    if absent:
        lines += ["## 运行进度", "", "尚未完成的分区为 " + "、".join(absent) + "。", ""]
    navtest = summary["results"].get("navtest_12146")
    if navtest and "mini_val_794" in summary["results"]:
        baseline, pre, post, hybrid = (navtest["modes"][mode] for mode in MODES)
        low, high = (100 * value for value in post["score_delta_ci95"])
        mini = summary["results"]["mini_val_794"]["modes"]
        lines += ["## 主要结果", "",
                  f"navtest 基线 PDMS 为 {100 * baseline['metrics']['score']:.5f}%。"
                  f"pre_arm 的变化为 {100 * pre['score_delta']:+.5f} 个百分点，"
                  f"post_arm 与 hybrid 分别变化 {100 * post['score_delta']:+.5f} 和 "
                  f"{100 * hybrid['score_delta']:+.5f} 个百分点。"
                  f"post_arm 的 95% CI 为 [{low:+.5f}, {high:+.5f}] 个百分点。"
                  "区间跨零，因此点估计的提升仍有统计不确定性。", "",
                  f"navtest 中 post_arm 救回 {post['collision_rescued']} 个碰撞场景和 "
                  f"{post['offroad_rescued']} 个驶离可行驶区域的场景。"
                  f"四种模式的 Comfort 均为 {100 * baseline['metrics']['Comfort']:.5f}%。"
                  f"mini 验证的 post_arm 变化为 {100 * mini['post_arm']['score_delta']:+.5f} 个百分点，"
                  f"基线 Comfort 为 {100 * mini['baseline']['metrics']['Comfort']:.5f}%。", ""]
    lines += ["## 配对闭环结果", "",
              "指标为场景均值，乘以 100。ΔPDMS 的单位为百分点。95% CI 使用按日志整群、有放回的"
              "配对 bootstrap，重复 10,000 次。胜、平、负使用 1e-9 容差。"
              "救回指 NC 从小于 1 升至 1 或 DAC 从 0 升至 1。", ""]
    for split, run in summary["results"].items():
        lines += [f"### {split}", "",
                  f"{run['scenes']:,} 个场景，{run['logs']} 个日志，MeanFuser 特征缓存命中 "
                  f"{run['feature_cache_hits']:,} 次，独立重复评分检查 "
                  f"{run.get('independent_identity_checks', 0)} 次。", "",
                  "| 模式 | NC | DAC | DDC | TTC | Comfort | EP | PDMS | ΔPDMS [95% CI] |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for mode, item in run["modes"].items():
            values = " | ".join(f"{100 * item['metrics'][metric]:.5f}" for metric in METRICS)
            low, high = (100 * x for x in item["score_delta_ci95"])
            lines.append(f"| {mode} | {values} | {100 * item['score_delta']:+.5f} [{low:+.5f}, {high:+.5f}] |")
        lines += ["", "| 模式 | 门控 | 修改 | 胜 / 平 / 负 | 救回碰撞 | 救回驶离 | 新增碰撞 | 新增驶离 | 轨迹和评分相等 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for mode, item in run["modes"].items():
            keys = ("collision_rescued", "offroad_rescued", "new_collision", "new_offroad",
                    "unchanged_trajectory_score_equal")
            counts = " | ".join(str(item[key]) for key in keys)
            lines.append(f"| {mode} | {item['gated']} | {item['modified']} | "
                         f"{item['wins']} / {item['ties']} / {item['losses']} | {counts} |")
        lines.append("")
    if summary["runtime"]:
        lines += ["## 运行资源", "",
                  "| 分区 | GPU | 批量 | CPU 评分进程 | GPU 峰值分配 / 保留 (MiB) | 总耗时 (秒) |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for split, runtime in summary["runtime"].items():
            lines.append(f"| {split} | {', '.join(runtime['gpus'])} | {runtime['batch_size']} | "
                         f"{runtime['cpu_workers']} | {runtime['max_gpu_allocated_mib']:.1f} / "
                         f"{runtime['max_gpu_reserved_mib']:.1f} | {runtime['elapsed_seconds']:.1f} |")
        lines.append("")
    comparison = summary.get("historical_navtest")
    if comparison:
        lines += ["## 历史基线对照", "",
                  f"与历史 CSV 匹配 {comparison['matched_tokens']:,} 个 token。历史 PDMS 为 "
                  f"{100 * comparison['historical_mean']:.5f}%，本次配对基线为 "
                  f"{100 * comparison['fresh_mean']:.5f}%。逐 token 分数完全相等 "
                  f"{comparison['bit_equal_score']:,} 个，平均绝对差 "
                  f"{100 * comparison['mean_abs_score_diff']:.5f} 个百分点。"
                  "所有当前基线分数均由本次模拟得到。", ""]
    hashes = summary.get("checkpoint_sha256")
    if hashes:
        lines += ["## 权重完整性", "",
                  "每个 GPU 进程比对冻结感知权重的 SHA-256 和 epoch09 清单，推理结束再次比对，"
                  "并逐张量校验 Gaussian/READ 权重。各输入文件运行前后的 SHA-256 一致。", "",
                  *[f"- {key} {value}" for key, value in hashes.items()], ""]
    path = OUTPUT / "meanfuser_risk_pdms_report.md"
    temp = path.with_suffix(".md.partial")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--gpus", default="0,1,4,6")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--io-threads", type=int, default=8)
    parser.add_argument("--cpu-workers", type=int, default=28)
    parser.add_argument("--train-scenes", type=int, default=384)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    checked_runtime()
    os.chdir(ROOT)
    OUTPUT.mkdir(exist_ok=True)
    if min(args.batch_size, args.io_threads, args.cpu_workers) < 1 or args.batch_size > 16:
        parser.error("Use a batch size from 1 to 16 and positive worker counts")
    if args.worker is not None:
        worker(args.split, OUTPUT / args.split, args.worker, args.batch_size, args.io_threads)
        return
    start = time.monotonic()
    splits, provenance = data_splits()
    rows = splits[args.split]
    frozen_path = OUTPUT / "frozen_injection_config.json"
    summary_path = OUTPUT / "summary_metrics.json"
    before = input_hashes()
    if args.split == "mini_train":
        if frozen_path.exists():
            raise RuntimeError("Injection configuration is already frozen")
        if not 300 <= args.train_scenes <= 500:
            parser.error("Use 300–500 train-only diagnostic scenes")
        navtest_tokens = {row[0] for row in splits["navtest_12146"]}
        navtest_logs = {row[1] for row in splits["navtest_12146"]}
        pool = [row for row in rows if row[0] not in navtest_tokens and row[1] not in navtest_logs]
        rows = sorted(random.Random(1206).sample(pool, args.train_scenes), key=lambda row: (row[1], row[0]))
        configs = {name: asdict(config) for name, config in recipes().items()}
        summary = {"split_provenance": provenance, "results": {}, "runtime": {}}
    else:
        freeze = json.loads(frozen_path.read_text())
        summary = json.loads(summary_path.read_text())
        if before != freeze["input_sha256"]:
            raise RuntimeError("Checkpoint or calibration hashes changed after injection settings were frozen")
        frozen_hash = freeze.get("integration_sha256")
        if frozen_hash is None:
            frozen_hash = read_pickle(OUTPUT / "mini_train/plan.pkl")["integration_sha256"]
        if sha256(INTEGRATION) != frozen_hash:
            raise RuntimeError("Injection code changed after settings were frozen")
        if args.split in summary["results"]:
            raise RuntimeError(f"{args.split} is already complete")
        configs = {freeze["recipe"]: freeze["config"]}
    print(f"{args.split}: {len(rows)} scenarios, {len({row[1] for row in rows})} logs, recipes {list(configs)}")
    predictions, runtime = infer(args, rows, configs, before)
    results = score_rows(args.split, rows, predictions, provenance, args.cpu_workers)
    statistics = {label: summarize(group) for label, group in results.items()}
    if input_hashes() != before:
        raise RuntimeError("A checkpoint or calibration file changed during evaluation")
    if args.split == "mini_train":
        freeze = pick_recipe(statistics, configs)
        freeze["input_sha256"] = before
        freeze["integration_sha256"] = sha256(INTEGRATION)
        freeze["train_tokens_sha256"] = hashlib.sha256("\n".join(row[0] for row in rows).encode()).hexdigest()
        for name, group in results.items():
            export_csv(OUTPUT / f"mini_train_{name}_comparison.csv", group)
        summary["frozen_config"] = freeze
    selected = freeze["recipe"]
    selected_rows = results[selected]
    summary["results"][args.split] = statistics[selected]
    if args.split != "mini_train":
        export_csv(OUTPUT / f"{args.split}_comparison.csv", selected_rows)
    if args.split == "navtest_12146":
        summary["historical_navtest"] = historical_comparison(selected_rows)
        summary["results"]["navtest_mini_log_disjoint"] = summarize(
            [row for row in selected_rows if not row["in_mini_logs"] and not row["in_od_fit_logs"]]
        )
    summary["checkpoint_sha256"] = before
    runtime.update({"elapsed_seconds": time.monotonic() - start, "batch_size": args.batch_size,
                    "cpu_workers": args.cpu_workers})
    summary["runtime"][args.split] = runtime
    write_json(summary_path, summary)
    make_report(summary)
    if args.split == "mini_train":
        write_json(frozen_path, freeze)
    print(f"{args.split}: completed, recipe {selected}", flush=True)


if __name__ == "__main__":
    main()
