"""Run the frozen, paired MeanFuser and full-trainval READ evaluation on navtest."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import ctypes
from dataclasses import asdict, fields
import glob
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DAY = ROOT / "logs/1208"
OUT = DAY / "dual_branch_full_perc_pdms"
RUNTIME = DAY / "rt/dual_branch"
TEMP = DAY / "tmp"
AUDIT = DAY / "codex_reports/option1_dual_branch_report.md"
DATA = ROOT.parent / "dataset"
INPUTS = {
    "meanfuser_checkpoint": ROOT / "exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt",
    "perception_checkpoint": ROOT / "logs/1207/perception_full_trainval_8e/checkpoints/best_full_perception.ckpt",
    "m3_checkpoint": ROOT / "logs/1207/ablation_full_perception_m3_m0/M3/checkpoints/best.ckpt",
    "calibration_json": ROOT / "logs/1207/calibration/full_perception_calibration.json",
}
FEATURES = ROOT / "test/2026-11-24_17-57-46/cache/navtest_v1_feature_cache"
PERCEPTION_CACHE = ROOT / "logs/1207/frozen_full_perception_cache/navtest_pdms"
PREVIOUS = ROOT / "logs/1206/meanfuser_pdms_eval"
GPUS = (2, 3, 4, 5)
SCENES, LOGS = 12146, 136
RISK_KEYS = ("bev_feature", "od_boxes", "od_exist_logits", "od_center_scale", "static_prior", "vru_prior")


def setup_runtime():
    if not sys.flags.dont_write_bytecode or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise RuntimeError("Use PYTHONDONTWRITEBYTECODE=1 and the riskplanner interpreter with -B")
    if len(os.fsencode(TEMP)) >= 60 or DAY.resolve() != DAY:
        raise RuntimeError(f"Invalid runtime root or TMPDIR: {DAY}, {TEMP}")

    # Landlock limits file writes and creation for this process and its descendants.
    # CUDA needs device handles and procfs thread naming. Scoring uses POSIX semaphores.
    # The syscall numbers are shared by x86-64 and aarch64.
    if os.uname().machine not in ("x86_64", "aarch64"):
        raise RuntimeError("Landlock syscall numbers are unavailable for this architecture")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError(f"Landlock ABI >= 3 is required for write and truncate protection, got {abi}")
    write, truncate = 1 << 1, 1 << 14
    mutations = write | truncate | sum(1 << bit for bit in range(4, 14))

    def checked(result):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    policy = checked(libc.syscall(444, ctypes.byref(ctypes.c_uint64(mutations)), 8, 0))
    try:
        writable = [(DAY, mutations), (Path("/proc"), write | truncate),
                    (Path("/dev/shm"), write | (1 << 5) | (1 << 8))]
        writable += [(Path(name), write) for name in (
            "/dev/null", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset",
            *(f"/dev/nvidia{gpu}" for gpu in GPUS), *glob.glob("/dev/nvidia-caps/*"),
        ) if Path(name).exists()]
        for path, access in writable:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                checked(libc.syscall(445, policy, 1, ctypes.byref(PathRule(access, fd)), 0))
            finally:
                os.close(fd)
        checked(libc.prctl(38, 1, 0, 0, 0))
        checked(libc.syscall(446, policy, 0))
    finally:
        os.close(policy)

    paths = {
        "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config", "XDG_STATE_HOME": "state",
        "XDG_DATA_HOME": "data", "MPLCONFIGDIR": "matplotlib", "TORCH_HOME": "cache/torch",
        "CUDA_CACHE_PATH": "cache/cuda", "PYTHONPYCACHEPREFIX": "pycache", "NUPLAN_MAPS_ROOT": "maps",
        "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "TRITON_CACHE_DIR": "cache/triton",
        "HF_HOME": "cache/huggingface", "NUMBA_CACHE_DIR": "cache/numba",
    }
    for name, suffix in paths.items():
        path = RUNTIME / suffix
        if path.resolve() != path:
            raise RuntimeError(f"Unexpected runtime symlink: {path}")
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    TEMP.mkdir(exist_ok=True)
    if TEMP.resolve() != TEMP:
        raise RuntimeError(f"Unexpected temporary-directory symlink: {TEMP}")
    os.environ.update(
        TMPDIR=str(TEMP), TEMP=str(TEMP), TMP=str(TEMP), GDAL_PAM_ENABLED="NO",
        OPENSCENE_DATA_ROOT=str(DATA), CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1",
    )
    sys.path.insert(0, str(ROOT))
    return abi


def stage_maps():
    source = (DATA / "maps").resolve(strict=True)
    target = Path(os.environ["NUPLAN_MAPS_ROOT"])
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if ".maplocks" in relative.parts or not path.is_file():
            continue
        link = target / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(path)
        except FileExistsError:
            if not link.is_symlink() or link.resolve() != path.resolve():
                raise


def physical_gpu_uuids():
    devices = {}
    for path in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        info = dict((key.strip(), value.strip()) for key, _, value in
                    (line.partition(":") for line in path.read_text().splitlines()))
        devices[int(info["Device Minor"])] = info["GPU UUID"]
    return {gpu: devices[gpu] for gpu in GPUS}


def state_sha256(state):
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(repr((name, tuple(value.shape), str(value.dtype))).encode("utf-8"))
        digest.update(memoryview(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def read_config_and_weights():
    import torch
    from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig

    checkpoint = torch.load(INPUTS["m3_checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    saved = checkpoint["riskplanner_config"]
    if saved["variant"] != "M3" or checkpoint.get("variant", "M3") != "M3":
        raise ValueError("Expected the full-trainval M3 checkpoint")
    for field, key in (("perception_checkpoint", "perception_checkpoint"), ("calibration_json", "calibration_json")):
        if (ROOT / saved[field]).resolve() != INPUTS[key].resolve():
            raise ValueError(f"M3 provenance differs for {field}")
    keys = {field.name for field in fields(GaussianRiskFieldConfig)}
    options = {key: value for key, value in saved.items() if key in keys}
    options.update(perception_checkpoint=str(INPUTS["perception_checkpoint"]),
                   calibration_json=str(INPUTS["calibration_json"]))
    config = GaussianRiskFieldConfig(**options)
    prefix = "read_risk_head."
    weights = {}
    for name, value in checkpoint["state_dict"].items():
        if name.removeprefix("model.").startswith(prefix):
            weights[name.removeprefix("model.").removeprefix(prefix)] = value
    if len(weights) != 18:
        raise ValueError(f"Expected 18 READ tensors, found {len(weights)}")
    return config, weights, checkpoint["perception_sha256"]


def inspect_cache(rows, expected_sha):
    import torch
    from navsim.agents.riskplanner.cache_builder import _read_manifest

    try:
        manifest = _read_manifest(PERCEPTION_CACHE.parent, PERCEPTION_CACHE.name)
        if (manifest["perception_sha256"] != expected_sha or manifest["precision"] != "bf16"
                or manifest["dataset_mode"] != "navtest_pdms"
                or set(manifest["tokens"]) != {row[0] for row in rows}):
            raise ValueError("Cache identity, precision or token coverage differs")
        groups = defaultdict(list)
        for token, (name, index) in zip(manifest["tokens"], manifest["index"]):
            if index != len(groups[name]):
                raise ValueError(f"Unexpected index in {name}")
            groups[name].append(token)
        for name, tokens in groups.items():
            shard = torch.load(PERCEPTION_CACHE / name, map_location="cpu", mmap=True, weights_only=True)
            if shard["token"] != tokens:
                raise ValueError(f"Token order differs in {name}")
            dtypes = {key: str(shard[key].dtype).removeprefix("torch.") for key in RISK_KEYS}
            if any(dtype != "bfloat16" for dtype in dtypes.values()):
                stored = ", ".join(f"{key} {dtype}" for key, dtype in dtypes.items())
                return {"source": "live_bf16", "cache_column_dtypes": dtypes,
                        "reason": f"the cache stores {stored} in place of exact BF16 columns"}
            if any(shard[key].shape[0] != len(tokens) for key in RISK_KEYS):
                raise ValueError(f"Column length differs from the token index in {name}")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        return {"source": "live_bf16", "reason": str(error)}
    return {"source": "cache_bf16", "manifest": str(PERCEPTION_CACHE / "manifest.json")}


def load_planning_model(device, audit):
    import timm
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from unittest.mock import patch

    from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel

    checkpoint = torch.load(INPUTS["meanfuser_checkpoint"], map_location="cpu", weights_only=True)
    config_file = audit.ROOT / "navsim/planning/script/config/common/agent/meanfuser_agent.yaml"
    config = instantiate(OmegaConf.load(config_file).config)
    config.navtrain_mean_std_path = str(ROOT / config.navtrain_mean_std_path)
    create_model = timm.create_model
    with patch.object(timm, "create_model", lambda *args, **kwargs: create_model(
        *args, **{**kwargs, "pretrained": False}
    )):
        model = MeanfuserModel(config)
    prefix = "agent.meanfuser_model."
    model.load_state_dict({name.removeprefix(prefix): value for name, value in checkpoint["state_dict"].items()
                           if name.startswith(prefix)}, strict=True)
    if config.seq_len != 1 or config.num_ego_status != 1:
        raise ValueError("Expected the single-frame official MeanFuser configuration")
    return model.requires_grad_(False).eval().to(device)


def load_sample(item, feature_name, surround_builder):
    import numpy as np
    import torch
    from navsim.common.dataclasses import Cameras

    token, log_name, frame = item
    path = FEATURES / log_name / token / (feature_name + ".gz")
    with gzip.open(path, "rb") as stream:
        planning = pickle.load(stream)
    if surround_builder is None:
        return planning
    names = surround_builder.config.camera_names
    cameras = Cameras.from_camera_dict(DATA / "sensor_blobs/test", frame["cams"], names)
    if any(getattr(cameras, name).image is None for name in names):
        raise ValueError(f"Missing configured camera for {token}")
    features = surround_builder.from_cameras(cameras, np.asarray(frame["lidar2ego"], dtype=np.float64))
    return planning, features, torch.as_tensor(np.asarray(frame["ego_dynamic_state"], dtype=np.float32)[:2])


def gpu_worker(directory, rank, plan, io_threads, audit):
    import cv2
    import torch
    from torch.utils.data import default_collate

    from navsim.agents.gaussian_risk_field.explicit_risk_field import (
        ExplicitGaussianRiskField, box_covariance, postprocess_od_predictions, render_gaussians,
    )
    from navsim.agents.gaussian_risk_field.meanfuser_risk_integration import InjectionConfig, MeanFuserRiskInjection
    from navsim.agents.gaussian_risk_field.read_risk_head import READSpatiotemporalRiskHead
    from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder
    from navsim.agents.riskplanner.cache_builder import CachedRiskPlannerDataset, load_frozen_perception
    from navsim.agents.surround_perception.surround_perception_features import SurroundFeatureBuilder

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    device_uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}"
    if torch.cuda.device_count() != 1 or device_uuid != plan["gpu_uuids"][GPUS[rank]]:
        raise RuntimeError(f"GPU worker {rank} resolved to unexpected device {device_uuid}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Perception inference requires BF16")
    torch.backends.cudnn.benchmark = False
    model = load_planning_model(device, audit)
    config, weights, expected_perception = read_config_and_weights()
    head = READSpatiotemporalRiskHead(config, 64)
    head.load_state_dict(weights, strict=True)
    explicit_field = ExplicitGaussianRiskField(config).requires_grad_(False).eval().to(device)
    head = head.requires_grad_(False).eval().to(device)
    use_cache = plan["cache"]["source"] == "cache_bf16"
    perception = cached = surround_builder = None
    if use_cache:
        cached = CachedRiskPlannerDataset(PERCEPTION_CACHE.parent, PERCEPTION_CACHE.name)
        cache_index = {token: index for index, token in enumerate(cached.tokens)}
        if cached.perception_sha256 != expected_perception:
            raise RuntimeError("Cache perception state SHA-256 differs from M3")
    else:
        perception = load_frozen_perception(INPUTS["perception_checkpoint"]).to(device)
        surround_builder = SurroundFeatureBuilder(perception.config)
    frozen = {"meanfuser_state": model.state_dict, "read_state": head.state_dict}
    if perception is not None:
        frozen["perception_state"] = perception.state_dict

    def checksums():
        return {name: state_sha256(state()) for name, state in frozen.items()}

    before = checksums()
    if before["read_state"] != state_sha256(weights) or (
        perception is not None and before["perception_state"] != expected_perception
    ):
        raise RuntimeError("Loaded perception or READ state differs from source")
    injections = {label: MeanFuserRiskInjection(InjectionConfig(**cfg), config)
                  for label, cfg in plan["configs"].items()}
    feature_name = MFFeatureBuilder(model._config).get_unique_name()
    rows = plan["shards"][rank]
    shard = directory / f"gpu_{rank}"
    shard.mkdir(exist_ok=True)
    batch_size = plan["batch_size"]

    def to_device(features):
        return {key: [item.to(device) for item in value] if isinstance(value, list) else value.to(device)
                for key, value in features.items()}

    def cached_explicit(outputs):
        calibration = explicit_field.calibration
        od = postprocess_od_predictions(outputs, calibration, nms_radius=calibration["nms_radius_m"],
                                        score_threshold=config.min_od_prob, use_distance_bins=config.use_distance_bin_scale,
                                        min_scale=config.min_od_scale, max_scale=config.max_od_scale)
        covariance = box_covariance(od["od_boxes"], od["od_calibrated_scale"], config)
        od["od_covariance"] = covariance
        dynamic = render_gaussians(explicit_field.grid_xy, od["od_boxes"][:, None, :, :2], covariance[:, None],
                                   od["od_effective_probs"][:, None])
        return {"od_post": od, "static_prior": outputs["static_prior"], "vru_prior": outputs["vru_prior"],
                "dynamic_t0": dynamic}

    @torch.no_grad()
    def predict(tokens, frames, items):
        if use_cache:
            planning = items
            outputs = (cached[cache_index[token]] for token in tokens)
            surround = [{key: sample[key] for key in RISK_KEYS} for sample in outputs]
            velocity = [torch.as_tensor(frame["ego_dynamic_state"][:2], dtype=torch.float32) for _, _, frame in frames]
        else:
            planning, surround, velocity = zip(*items)
        seed = int.from_bytes(hashlib.sha256(" ".join(tokens).encode()).digest()[:8], "big")
        torch.cuda.default_generators[0].manual_seed(seed)
        encoder = model.encoder(to_device(default_collate(planning)), None)
        proposals = model._meanflow_head.sample(encoder)
        baseline = model._arm_model_head(proposals, encoder)["trajectory"]
        if not torch.isfinite(baseline).all().item():
            raise RuntimeError(f"Nonfinite baseline for {tokens[0]}")
        features = to_device(default_collate(surround))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if use_cache:
                outputs = features
                explicit = cached_explicit(outputs)
            else:
                outputs = perception(features, calibrate_od=False, predict_bev_semantic=True)
                explicit = explicit_field(outputs)
            risk = head(outputs["bev_feature"], explicit, explicit_field.grid_xy)
        risk["vru_prior"] = explicit["vru_prior"]
        if not all(torch.isfinite(risk[key]).all().item() for key in ("risk_static", "risk_dynamic", "risk_total")):
            raise RuntimeError(f"Nonfinite risk for {tokens[0]}")
        velocities = torch.stack(velocity).to(device)
        recipes = {}
        for label, injection in injections.items():
            result = injection(model._arm_model_head, encoder, proposals, baseline, risk, velocities)
            if not torch.equal(result["trajectories"]["baseline"], baseline):
                raise RuntimeError(f"{label} altered the planning baseline for {tokens[0]}")
            recipes[label] = {
                "paths": torch.stack([result["trajectories"][mode] for mode in audit.MODES], dim=1).cpu().numpy(),
                "risk": torch.stack([result["risk_peaks"][mode] for mode in audit.MODES], dim=1).cpu().numpy(),
                "gated": result["gated"].cpu().numpy(),
                "conditioned_proposals": result["conditioned_proposals"].cpu().numpy(),
                "hybrid_post_gate": result["hybrid_post_gate"].cpu().numpy(),
            }
        return {"tokens": tokens, "recipes": recipes}

    print(f"GPU {GPUS[rank]}: {len(rows):,} scenes, batch size {batch_size}, {plan['cache']['source']}", flush=True)
    frames = audit.scene_frames(rows, "navtest_12146")
    batches = range(0, len(rows), batch_size)
    with ThreadPoolExecutor(max_workers=io_threads) as pool:
        def prepare(start):
            batch_frames = list(itertools.islice(frames, min(batch_size, len(rows) - start)))
            path = shard / f"{start // batch_size:05}.pkl"
            tokens = tuple(frame[0] for frame in batch_frames)
            futures = None if path.exists() else [
                pool.submit(load_sample, frame, feature_name, surround_builder) for frame in batch_frames
            ]
            return path, tokens, batch_frames, futures

        pending = prepare(0)
        for index, start in enumerate(batches):
            path, tokens, batch_frames, futures = pending
            if index + 1 < len(batches):
                pending = prepare(start + batch_size)
            if futures is not None:
                audit.dump_pickle(path, predict(tokens, batch_frames, [future.result() for future in futures]))
            if index % 10 == 0 or index + 1 == len(batches):
                print(f"GPU {GPUS[rank]}: {min(start + batch_size, len(rows)):,}/{len(rows):,}", flush=True)

    after = checksums()
    if before != after:
        raise RuntimeError(f"Frozen parameters or buffers changed on GPU {GPUS[rank]}")
    audit.write_json(shard / "verification.json", {
        "before": before, "after": after, "gpu_uuid": device_uuid,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    })


def infer(directory, plan, io_threads, audit):
    directory.mkdir(exist_ok=True)
    path = directory / "plan.pkl"
    if path.exists():
        if audit.read_pickle(path) != plan:
            raise RuntimeError(f"Existing inference plan differs in {directory}")
    else:
        audit.dump_pickle(path, plan)
    processes = {}
    try:
        for rank, rows in enumerate(plan["shards"]):
            if not rows or (directory / f"gpu_{rank}/verification.json").exists():
                continue
            with (directory / f"gpu_{rank}.log").open("a") as log:
                processes[rank] = subprocess.Popen(
                    [sys.executable, "-B", __file__, "--worker", str(rank), "--directory", str(directory),
                     "--io-threads", str(io_threads)],
                    cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": plan["gpu_uuids"][GPUS[rank]]},
                    stdout=log, stderr=subprocess.STDOUT,
                )
        while processes:
            for rank, process in list(processes.items()):
                status = process.poll()
                if status is None:
                    continue
                if status:
                    raise RuntimeError(f"GPU {GPUS[rank]} failed ({status}). See {directory / f'gpu_{rank}.log'}")
                del processes[rank]
            if processes:
                time.sleep(2)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            process.wait()

    predictions, verification = {}, {}
    for rank, rows in enumerate(plan["shards"]):
        if not rows:
            continue
        shard = directory / f"gpu_{rank}"
        verification[str(GPUS[rank])] = json.loads((shard / "verification.json").read_text())
        shard_tokens = []
        for path in sorted(shard.glob("*.pkl")):
            batch = audit.read_pickle(path)
            shard_tokens.extend(batch["tokens"])
            for index, token in enumerate(batch["tokens"]):
                if token in predictions:
                    raise RuntimeError(f"Duplicate prediction for {token}")
                predictions[token] = {
                    recipe: {**{name: array[index] for name, array in data.items()}, "cached": True}
                    for recipe, data in batch["recipes"].items()
                }
        if shard_tokens != [row[0] for row in rows]:
            raise RuntimeError(f"Shard {rank} does not match the audited token order")
    return predictions, verification


def score_rows(rows, predictions, workers, audit):
    audit.initialize_scorer()
    results = defaultdict(list)
    jobs = ((row, predictions[row[0]], {}) for row in rows)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, scored in enumerate(pool.map(audit.score_token, jobs, chunksize=8), 1):
            for label, result in scored.items():
                results[label].append(result)
            if index % 500 == 0 or index == len(rows):
                print(f"PDMS scored {index:,}/{len(rows):,} scenes", flush=True)
    return dict(results)


def compare_baseline(scored, predictions, reference, reference_rows, reference_paths, audit):
    import numpy as np

    tokens = [row["token"] for row in scored]
    metrics = {}
    for key in audit.METRICS:
        current = np.asarray([row[f"baseline_{key}"] for row in scored])
        previous = np.asarray([float(reference_rows[token][f"baseline_{key}"]) for token in tokens])
        metrics[key] = {
            "reference_mean": reference[key],
            "fresh_mean": float(current.mean()),
            "bit_equal_scenes": int((current == previous).sum()),
            "max_abs_scene_difference": float(np.max(np.abs(current - previous))),
            "mean_abs_scene_difference": float(np.abs(current - previous).mean()),
        }
    old = np.stack([reference_paths[token]["conservative"]["paths"][0] for token in tokens])
    new = np.stack([predictions[token]["conservative"]["paths"][0] for token in tokens])
    return {
        "metrics": metrics,
        "exact_aggregate_match": all(record["fresh_mean"] == record["reference_mean"] for record in metrics.values()),
        "match_to_five_percent_decimals": all(
            f"{record['fresh_mean'] * 100:.5f}" == f"{record['reference_mean'] * 100:.5f}"
            for record in metrics.values()
        ),
        "bit_equal_trajectories": int(np.all(new == old, axis=(1, 2)).sum()),
        "max_abs_trajectory_difference": float(np.abs(new - old).max()),
    }


def run_sanity(plan, args, reference_rows, reference_paths, audit):
    import numpy as np

    # Preserve one complete audited batch per GPU to exercise the historical RNG and batch shapes.
    sanity = {**plan, "shards": [shard[:plan["batch_size"]] for shard in plan["shards"]]}
    directory = RUNTIME / "sanity"
    predictions, checksums = infer(directory, sanity, args.io_threads, audit)
    rows = sorted(itertools.chain.from_iterable(sanity["shards"]), key=lambda row: (row[1], row[0]))
    for token, data in predictions.items():
        paths = data["conservative"]["paths"]
        if paths.shape != (4, 8, 3):
            raise RuntimeError(f"Unexpected trajectory shape for {token}: {paths.shape}")
        for recipe in data.values():
            np.testing.assert_array_equal(recipe["paths"][0], paths[0])
        np.testing.assert_allclose(paths[0], reference_paths[token]["conservative"]["paths"][0],
                                   rtol=1e-5, atol=1e-4)
    results = score_rows(rows, predictions, min(4, args.cpu_workers), audit)
    for records in results.values():
        for record in records:
            for metric in audit.METRICS:
                np.testing.assert_allclose(record[f"baseline_{metric}"],
                                           float(reference_rows[record["token"]][f"baseline_{metric}"]),
                                           rtol=0, atol=1e-5)
    summary = {
        "passed": True, "scenes": len(rows), "gpu_checksums": checksums,
        "checks": ["strict READ load and frozen state hashes", "four finite trajectory modes",
                   "identical baseline across recipes", "baseline trajectories and scores match audited sample",
                   "paired PDMS and ungated identity"],
    }
    audit.write_json(directory / "sanity.json", summary)
    print(f"Sanity checks passed on {len(rows)} navtest scenes across GPUs {GPUS}", flush=True)
    return summary


def write_text(path, content):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(content, encoding="utf-8")
    partial.replace(path)


def write_reports(summary):
    def pct(value):
        return f"{100 * value:.5f}"

    previous = summary["prior_mini_perception"]["modes"]
    prior_baseline = pct(previous["baseline"]["metrics"]["score"])
    prior_post = pct(previous["post_arm"]["metrics"]["score"])
    prior_delta = previous["post_arm"]["score_delta"] * 100
    baseline = summary["baseline_verification"]
    rows = [
        "# Dual-branch RiskPlanner PDMS on navtest_12146", "",
        f"**12,146 scenes across 136 logs.** Every mode used the same frozen official 3-camera MeanFuser "
        f"baseline at **{pct(baseline['metrics']['score']['fresh_mean'])}% PDMS**. "
        "The prior mini-perception conservative run is shown on the same navtest tokens. "
        f"Its post-ARM PDMS moved from {prior_baseline}% to {prior_post}% ({prior_delta:+.5f} pp).", "",
        "Scores are percentages. ΔPDMS is the scene-paired change in percentage points from the "
        "corresponding baseline. The 95% intervals use 10,000 bootstrap draws clustered by log. "
        "Modified counts use trajectory differences. Rescues and new accidents are reported separately "
        "for at-fault collisions and drivable-area violations, so a scene can count in both columns.", "",
        "| Perception | Recipe | Mode | NC | DAC | DDC | TTC | Comfort | EP | PDMS | ΔPDMS [95% CI], pp | "
        "Modified | Collision rescued | Offroad rescued | New collision | New offroad |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def table_row(perception, recipe, mode, data):
        values = " | ".join(pct(data["metrics"][metric]) for metric in ("NC", "DAC", "DDC", "TTC",
                                                                         "Comfort", "EP", "score"))
        low, high = (value * 100 for value in data["score_delta_ci95"])
        counts = " | ".join(str(data[key]) for key in (
            "modified", "collision_rescued", "offroad_rescued", "new_collision", "new_offroad",
        ))
        return (f"| {perception} | {recipe} | {mode} | {values} | "
                f"{100 * data['score_delta']:+.5f} [{low:+.5f}, {high:+.5f}] | {counts} |")

    for recipe, result in summary["recipes"].items():
        rows.extend(table_row("Full trainval", recipe, mode, data) for mode, data in result["modes"].items())
    rows.extend(table_row("Prior mini", "conservative", mode, data) for mode, data in previous.items())
    rows.extend(["", "## Conservative recipe comparison", "",
                 "| Mode | Full-trainval ΔPDMS | Prior ΔPDMS | Change in gain, pp |",
                 "| --- | ---: | ---: | ---: |"])
    for mode in ("pre_arm", "post_arm", "hybrid"):
        new = summary["recipes"]["conservative"]["modes"][mode]["score_delta"] * 100
        old = previous[mode]["score_delta"] * 100
        rows.append(f"| {mode} | {new:+.5f} | {old:+.5f} | {new - old:+.5f} |")
    cache = summary["perception_input"]
    if cache["source"] == "live_bf16":
        rows.extend(["", f"The risk branch ran live with BF16 autocast. Cache eligibility failed because {cache['reason']}."])
    else:
        rows.extend(["", "The risk branch used the validated BF16 perception cache."])
    rows.extend(["", "[Prior audited navtest report](../../1206/meanfuser_pdms_eval/meanfuser_risk_pdms_report.md)", ""])
    write_text(OUT / "report.md", "\n".join(rows))

    hashes = summary["input_sha256"]
    states = next(iter(summary["gpu_verification"].values()))["after"]
    match = ("All seven baseline metric means match the archived navtest baseline exactly."
             if baseline["exact_aggregate_match"] else
             "All seven baseline metric means match the archived navtest baseline to five decimal places in percent."
             if baseline["match_to_five_percent_decimals"] else
             "The freshly scored baseline differs from the archived baseline at the displayed precision.")
    metrics = baseline["metrics"]
    audit = [
        "# Option 1 dual-branch audit", "",
        f"- Evaluated 12,146 navtest scenes across 136 logs. {match} Fresh PDMS is "
        f"{pct(metrics['score']['fresh_mean'])}% and archived PDMS is {pct(metrics['score']['reference_mean'])}%. "
        f"PDMS matched bit-for-bit on {metrics['score']['bit_equal_scenes']:,} scenes. "
        f"Numeric trajectories matched exactly on {baseline['bit_equal_trajectories']:,} scenes. The largest "
        f"trajectory component difference was {baseline['max_abs_trajectory_difference']:.3g}.",
        f"- The pre-run sanity check passed on {summary['sanity']['scenes']} navtest scenes. "
        "All three recipes used the archived MeanFlow batch partition and seed rule. The conservative "
        "configuration matched the frozen JSON exactly.",
        "- Loaded the 18 READ tensors from the full-trainval M3 checkpoint. Input file hashes and "
        "in-memory hashes matched before and after inference. All model parameters were frozen.",
        f"- Zero evaluation file writes to `/tmp` or `/root`. Linux Landlock ABI "
        f"{summary['runtime']['landlock_abi']} restricted filesystem writes for the evaluator and its "
        f"descendants to `logs/1208`, with kernel interfaces for CUDA device access, procfs thread naming, "
        f"and shared-memory IPC. "
        f"`TMPDIR` was `{TEMP}` ({len(os.fsencode(TEMP))} characters). "
        "nuPlan map symlinks and any map locks were staged under the runtime directory. "
        "Inference used threads for I/O, with no tensor transport through shared memory.",
        "", "## File SHA-256", "",
        *[f"- {label} `{digest}`" for label, digest in hashes.items()],
        "", "## Frozen state SHA-256", "",
        *[f"- {label} `{digest}`" for label, digest in states.items()],
        "", "[Full metric report](../dual_branch_full_perc_pdms/report.md)", "",
    ]
    write_text(AUDIT, "\n".join(audit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--io-threads", type=int, default=12)
    parser.add_argument("--cpu-workers", type=int, default=28)
    parser.add_argument("--worker", type=int, choices=range(len(GPUS)), help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.cpu_workers <= 28 or args.io_threads < 1:
        parser.error("Use 1 to 28 CPU workers and at least one I/O thread")
    if args.worker is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    landlock = setup_runtime()
    import evaluate_meanfuser_risk_pdms as audit

    if args.worker is not None:
        if args.directory not in (OUT / "inference", RUNTIME / "sanity"):
            parser.error("Worker directory must be the evaluation or sanity output")
        gpu_worker(args.directory, args.worker, audit.read_pickle(args.directory / "plan.pkl"), args.io_threads, audit)
        return

    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    AUDIT.parent.mkdir(exist_ok=True)
    stage_maps()
    rows = audit.cache_rows(audit.CACHE_ROOT / "metric_cache")
    if len(rows) != SCENES or len({row[1] for row in rows}) != LOGS:
        raise RuntimeError("Expected 12,146 navtest metric-cache rows across 136 logs")
    old_dir = PREVIOUS / "navtest_12146"
    old_plan = audit.read_pickle(old_dir / "plan.pkl")
    shards = audit.assign_shards(rows, len(GPUS))
    if shards != old_plan["shards"] or old_plan["batch_size"] != 12:
        raise RuntimeError("Navtest batching differs from the prior audited run")
    configs = {name: asdict(config) for name, config in audit.recipes().items()}
    frozen_path = PREVIOUS / "frozen_injection_config.json"
    frozen = json.loads(frozen_path.read_text())
    if frozen["recipe"] != "conservative" or frozen["config"] != configs["conservative"]:
        raise RuntimeError("Conservative recipe differs from the frozen audit")
    paths = {**INPUTS, "integration_code": audit.INTEGRATION, "previous_evaluator": Path(audit.__file__),
             "frozen_recipe_json": frozen_path}
    hashes = {name: audit.sha256(path) for name, path in paths.items()}
    if (hashes["meanfuser_checkpoint"] != frozen["input_sha256"]["meanfuser"]
            or hashes["integration_code"] != old_plan["integration_sha256"]):
        raise RuntimeError("Baseline checkpoint or integration code differs from the prior audit")
    _, _, expected_perception = read_config_and_weights()
    cache = inspect_cache(rows, expected_perception)
    print(f"navtest_12146: {SCENES:,} scenes across {LOGS} logs. Perception: {cache}", flush=True)
    plan = {
        "shards": shards, "batch_size": old_plan["batch_size"], "configs": configs, "cache": cache,
        "input_sha256": hashes, "evaluation_script_sha256": audit.sha256(Path(__file__)),
        "gpu_uuids": physical_gpu_uuids(),
    }
    prior = json.loads((PREVIOUS / "summary_metrics.json").read_text())["results"]["navtest_12146"]
    with (PREVIOUS / "navtest_12146_comparison.csv").open() as stream:
        reference_rows = {row["token"]: row for row in csv.DictReader(stream)}
    reference_paths = audit.read_pickle(old_dir / "trajectories.pkl")
    if {row[0] for row in rows} != reference_rows.keys() or reference_rows.keys() != reference_paths.keys():
        raise RuntimeError("Archived navtest references have different token coverage")

    sanity = run_sanity(plan, args, reference_rows, reference_paths, audit)
    if args.sanity_only:
        return
    inference_start = time.monotonic()
    predictions, verification = infer(OUT / "inference", plan, args.io_threads, audit)
    inference_seconds = time.monotonic() - inference_start
    states = [data["after"] for data in verification.values()]
    if len(states) != len(GPUS) or any(state != states[0] for state in states):
        raise RuntimeError("Inference workers used different frozen model states")
    for token, by_recipe in predictions.items():
        baseline = by_recipe["conservative"]["paths"][0].tobytes()
        if any(by_recipe[recipe]["paths"][0].tobytes() != baseline for recipe in configs):
            raise RuntimeError(f"Recipe baselines differ for {token}")
    scoring_start = time.monotonic()
    results = score_rows(rows, predictions, args.cpu_workers, audit)
    statistics = {label: audit.summarize(records) for label, records in results.items()}
    for label, records in results.items():
        audit.export_csv(OUT / f"{label}_per_scene.csv", records)
    comparison = compare_baseline(results["conservative"], predictions, prior["modes"]["baseline"]["metrics"],
                                  reference_rows, reference_paths, audit)
    if any(audit.sha256(path) != hashes[label] for label, path in paths.items()):
        raise RuntimeError("A frozen input file changed during the evaluation")
    summary = {
        "split": "navtest_12146", "scenes": SCENES, "logs": LOGS,
        "metric_cache": str(audit.CACHE_ROOT / "metric_cache"), "planning_feature_cache": str(FEATURES),
        "input_sha256": hashes, "perception_input": cache, "perception_expected_state_sha256": expected_perception,
        "calibration": read_config_and_weights()[0].od_calibration(), "read_tensors_loaded": 18,
        "gpu_verification": verification, "sanity": sanity, "configs": configs,
        "recipes": statistics, "prior_mini_perception": prior, "baseline_verification": comparison,
        "runtime": {
            "gpus": list(GPUS), "batch_size": plan["batch_size"], "cpu_workers": args.cpu_workers,
            "io_threads_per_gpu": args.io_threads, "inference_seconds": inference_seconds,
            "scoring_and_reports_seconds": time.monotonic() - scoring_start,
            "elapsed_seconds": time.monotonic() - start, "landlock_abi": landlock, "tmpdir": str(TEMP),
        },
    }
    audit.write_json(OUT / "summary_metrics.json", summary)
    write_reports(summary)
    if not comparison["match_to_five_percent_decimals"]:
        raise RuntimeError("Fresh baseline differs from the requested audited score. See baseline_verification.")
    print("Full navtest_12146 evaluation complete", flush=True)


if __name__ == "__main__":
    main()
