"""Frozen MeanFuser inputs and official closed-loop scoring on Stage 2 val."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import lzma
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np

from .aux_cache import frozen_manifest
from .config import AUX, DATASET, FRAMES, FROZEN_CACHE, LOGS, MEANFUSER, OUTPUT, REPO, FROZEN_SHA256
from .runtime import configure, sha256 as file_sha256, stage_maps, write_json

PREDICTIONS = OUTPUT / "val_meanfuser_preds"
METRIC_CACHE = OUTPUT / "val_metric_cache"
LOG_ROOT = DATASET / "navsim_logs" / "trainval"
CACHE_3CAM = REPO / "logs/1208/dual_branch_3cam_cache/val"
FILTER = {"num_history_frames": 4, "num_future_frames": 10, "frame_interval": 1, "has_route": True}
WORKERS = 26
METRICS = {
    "NC": "no_at_fault_collisions",
    "DAC": "drivable_area_compliance",
    "DDC": "driving_direction_compliance",
    "TTC": "time_to_collision_within_bound",
    "Comfort": "history_comfort",
    "EP": "ego_progress",
    "PDMS": "score",
}


def val_by_log():
    manifest = frozen_manifest("val")
    aux = AUX / "supervision_masks" / "val"
    supervision = json.loads((aux / "manifest.json").read_text())
    token_to_log = {token: Path(name).stem for token, (name, _) in supervision["index"].items()}
    if token_to_log.keys() != set(manifest["tokens"]):
        raise ValueError("Stage 1 supervision does not cover the full_trainval val manifest")
    logs = defaultdict(list)
    for token in manifest["tokens"]:
        logs[token_to_log[token]].append(token)
    if len(logs) != LOGS["val"] or any(not (LOG_ROOT / f"{name}.pkl").is_file() for name in logs):
        raise ValueError("Stage 1 val log set is incomplete")
    return dict(sorted(logs.items())), manifest


def atomic_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{os.getpid()}.pending")
    try:
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def cache_log(item):
    from navsim.common.dataloader import filter_scenes
    from navsim.common.dataclasses import Scene, SceneFilter, SensorConfig
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    log, tokens = item
    settings = SceneFilter(log_names=[log], tokens=tokens, **FILTER)
    scenes = filter_scenes(LOG_ROOT, settings)
    sensor = SensorConfig.build_no_sensors()
    root = os.environ["NUPLAN_MAPS_ROOT"]
    processor = MetricCacheProcessor(str(METRIC_CACHE), False)
    cached = []
    for token, frames in scenes.items():
        scene = Scene.from_scene_dict_list(frames, None, FILTER["num_history_frames"],
                                          FILTER["num_future_frames"], sensor)
        scenario = NavSimScenario(scene, map_root=root, map_version="nuplan-maps-v1.0")
        assert (token, log) == (scenario.token, scenario.log_name)
        path = METRIC_CACHE / log / scenario.scenario_type / token / "metric_cache.pkl"
        if path.is_file():
            try:
                with lzma.open(path, "rb") as stream:
                    pickle.load(stream)
            except (OSError, EOFError, pickle.UnpicklingError):
                path.unlink()
        if not path.exists():
            entry = processor.compute_metric_cache(scenario)
            if entry is None or Path(entry.file_name) != path:
                raise RuntimeError(f"NAVSIM did not cache {log}/{token}")
        cached.append({"token": token, "log_name": log, "file_name": str(path)})
    print(f"metric cache {log}: {len(cached)}/{len(tokens)} eligible", flush=True)
    return cached


def metric_cache():
    started = perf_counter()
    maps = stage_maps(DATASET / "maps")
    os.environ["NUPLAN_MAPS_ROOT"] = str(maps)
    logs, manifest = val_by_log()
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context("fork")) as pool:
        rows = [row for result in pool.map(cache_log, logs.items()) for row in result]
    if len({row["token"] for row in rows}) != len(rows):
        raise ValueError("Duplicate tokens in val metric cache")
    by_log = Counter(row["log_name"] for row in rows)
    if by_log.keys() != logs.keys():
        raise ValueError(f"Metric cache has zero eligible tokens for {logs.keys() - by_log.keys()}")
    atomic_csv(METRIC_CACHE / "metadata" / "val_metric_cache_metadata.csv", ("file_name",),
               ({"file_name": row["file_name"]} for row in rows))
    write_json(METRIC_CACHE / "manifest.json", {
        "scene_filter": FILTER, "workers": WORKERS, "val_frames": len(manifest["tokens"]),
        "num_scenes": len(rows), "num_logs": len(by_log), "scenes_by_log": dict(by_log),
        "wall_seconds": perf_counter() - started, "rows": rows,
    })
    print(f"metric cache finished: {len(rows)} scenes on {len(by_log)} logs", flush=True)


def score_log(rows):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    config = OmegaConf.load(REPO / "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml")
    simulator, scorer = instantiate(config.simulator), instantiate(config.scorer)
    scores = []
    for row, poses in rows:
        with lzma.open(row["file_name"], "rb") as stream:
            cache = pickle.load(stream)
        pdm = asdict(pdm_score(cache, Trajectory(poses), simulator.proposal_sampling, simulator, scorer))
        pdm["history_comfort"] = pdm.pop("comfort")
        if set(pdm) != set(METRICS.values()) or not np.isfinite(list(pdm.values())).all():
            raise ValueError(f"Invalid PDMS values for {row['token']}: {pdm}")
        scores.append({"token": row["token"], "log_name": row["log_name"], **pdm})
    return scores


def baseline():
    import torch

    started = perf_counter()
    scores_by_log = defaultdict(list)
    plan = json.loads((METRIC_CACHE / "manifest.json").read_text())
    data = torch.load(PREDICTIONS / "predictions.pt", weights_only=True, map_location="cpu")
    all_poses = dict(zip(data["tokens"], data["tau_0"].numpy()))
    for row in plan["rows"]:
        scores_by_log[row["log_name"]].append((row, all_poses[row["token"]]))
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context("fork")) as pool:
        scores = [score for group in pool.map(score_log, scores_by_log.values()) for score in group]
    assert len(scores) == plan["num_scenes"] and len(scores_by_log) == plan["num_logs"]
    atomic_csv(PREDICTIONS / "val_baseline_pdms.csv", ("token", "log_name", *METRICS.values()), scores)
    summary = {"num_scenes": len(scores), "num_logs": len(scores_by_log),
               "metrics": {label: float(np.mean([row[key] for row in scores])) for label, key in METRICS.items()},
               "wall_seconds": perf_counter() - started}
    write_json(PREDICTIONS / "val_baseline_pdms_summary.json", summary)
    print(summary, flush=True)


QUERY_SHAPES = {"bev_query": (1024, 128), "context_query": (30, 128),
                "status_query": (1, 128), "trajectory_query": (1, 128)}
MODEL_CONFIG = REPO / "navsim/planning/script/config/common/agent/meanfuser_agent.yaml"
NOISE = REPO / "tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl"
OFFICIAL_BATCH = 12
CACHE_BUILD_BATCH = 16
CAMERAS = ("cam_f0", "cam_l0", "cam_r0")


def official_model(device):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel

    config = instantiate(OmegaConf.load(MODEL_CONFIG).config)
    config.navtrain_mean_std_path = str(NOISE)
    config.image_pretrained = False
    assert config.latent and (config.seq_len, config.num_ego_status, config.num_proposals) == (1, 1, 8)
    model = MeanfuserModel(config)
    saved = torch.load(MEANFUSER, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    prefix = "agent.meanfuser_model."
    model.load_state_dict({key.removeprefix(prefix): val for key, val in saved.items()
                           if key.startswith(prefix)}, strict=True)
    return model.requires_grad_(False).eval().to(device)


class EncoderCache:
    def __init__(self, manifest):
        from functools import lru_cache
        from .aux_cache import read_shard

        cached = json.loads((CACHE_3CAM / "manifest.json").read_text())
        identity = {"version": 1, "precision": "fp32", "split": "val",
                    "total_frames": FRAMES["val"], "meanfuser_sha256": FROZEN_SHA256[MEANFUSER],
                    "meanfuser_config_sha256": file_sha256(MODEL_CONFIG), "noise_sha256": file_sha256(NOISE),
                    "perception_sha256": manifest["perception_sha256"],
                    "perception_manifest_sha256": file_sha256(FROZEN_CACHE / "val/manifest.json"),
                    "query_shapes": {key: list(shape) for key, shape in QUERY_SHAPES.items()}}
        for key, value in identity.items():
            if cached.get(key) != value:
                raise ValueError(f"FP32 3cam cache mismatch in {key}")
        if (len(cached["tokens"]) != len(cached["index"]) or len(cached["tokens"]) != FRAMES["val"]
                or set(cached["tokens"]) != set(manifest["tokens"])):
            raise ValueError("FP32 3cam cache does not cover exactly the 8,444 frozen val tokens")
        offsets = defaultdict(list)
        for shard, offset in cached["index"]:
            offsets[shard].append(offset)
        if offsets.keys() != cached["shard_sizes"].keys():
            raise ValueError("Unexpected FP32 encoder shards")
        for name, size in cached["shard_sizes"].items():
            path = (CACHE_3CAM / name).resolve()
            if CACHE_3CAM not in path.parents or path.stat().st_size != size:
                raise ValueError(f"Missing or mis-sized FP32 encoder shard {name}")
            if sorted(offsets[name]) != list(range(len(offsets[name]))):
                raise ValueError(f"Invalid FP32 encoder row offsets in {name}")
        self.lookup = dict(zip(cached["tokens"], cached["index"]))
        self.load = lru_cache(maxsize=8)(lambda name: read_shard(CACHE_3CAM / name))

    def batch(self, tokens, device):
        import torch

        rows = []
        for token in tokens:
            name, offset = self.lookup[token]
            shard = self.load(name)
            if shard["token"][offset] != token:
                raise ValueError(f"FP32 cache token mismatch at {token}")
            rows.append([shard[key][offset] for key in QUERY_SHAPES])
        result = {key: torch.stack(parts).to(device) for key, parts in zip(QUERY_SHAPES, zip(*rows))}
        if any(tensor.dtype != torch.float32 or tensor.shape != (len(tokens), *QUERY_SHAPES[key])
               for key, tensor in result.items()):
            raise ValueError("Unexpected FP32 encoder query tensor")
        return result


class LiveFeatures:
    def __init__(self, config):
        from functools import lru_cache
        from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder

        self.builder = MFFeatureBuilder(config)
        self.raw = lru_cache(maxsize=8)(self.read_log)

    @staticmethod
    def read_log(log):
        with (LOG_ROOT / f"{log}.pkl").open("rb") as stream:
            return {frame["token"]: frame for frame in pickle.load(stream)}

    def frame(self, frame):
        from navsim.common.dataclasses import AgentInput, Cameras, EgoStatus, Lidar

        dynamic = np.asarray(frame["ego_dynamic_state"], dtype=np.float32)
        status = EgoStatus(np.zeros(3, dtype=np.float32), dynamic[:2], dynamic[2:], frame["driving_command"])
        cameras = Cameras.from_camera_dict(DATASET / "sensor_blobs/trainval", frame["cams"], CAMERAS)
        if any(getattr(cameras, name).image is None for name in CAMERAS):
            raise FileNotFoundError(f"Missing 3cam input for {frame['token']}")
        # This latent checkpoint has no LiDAR dependency. The feature builder
        # still expects a point cloud when computing the unused histogram.
        inputs = AgentInput([status], [cameras], [Lidar(np.empty((3, 0), dtype=np.float32))])
        features = self.builder.compute_features(inputs)
        return {key: features[key] for key in ("camera_feature", "status_feature")}

    def load(self, rows, pool):
        return [pool.submit(self.frame, self.raw(log)[token]) for token, log in rows]

    @staticmethod
    def gather(futures, device):
        from torch.utils.data import default_collate

        batch = default_collate([future.result() for future in futures])
        return {key: [value.to(device) for value in values] for key, values in batch.items()}


def seed_batch(tokens, device):
    import torch

    seed = int.from_bytes(sha256(" ".join(tokens).encode()).digest()[:8], "big")
    torch.cuda.default_generators[device.index].manual_seed(seed)
    return seed


def heads(model, encoder, tokens, device):
    seed_batch(tokens, device)
    sampled = model._meanflow_head.sample(encoder)
    proposals = sampled["pred_trajectorys"].detach().clone()
    tau = model._arm_model_head(sampled, encoder)["trajectory"]
    return tau, proposals


def verify_encoder_cache(logs, manifest, assignments, device):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    import torch

    model = official_model(device)
    live = LiveFeatures(model._config)
    try:
        cache = EncoderCache(manifest)
        cache_error = None
    except (OSError, ValueError, KeyError) as error:
        cache, cache_error = None, str(error)
    tokens_and_logs = [(log, tokens[:CACHE_BUILD_BATCH]) for log, tokens in logs.items()
                       if len(tokens) >= CACHE_BUILD_BATCH]
    assert len(tokens_and_logs) >= 2
    construction_batches = [[(token, log) for token in tokens]
                            for log, tokens in (tokens_and_logs[0], tokens_and_logs[-1])]
    actual_batches = [assignments[0][0], assignments[1][0], assignments[0][-1], assignments[2][-1]]
    assert sum(map(len, actual_batches)) == 32
    tests = [("cache_construction", frames) for frames in construction_batches]
    tests.extend(("official_evaluation", frames) for frames in actual_batches)
    comparison = []
    with torch.no_grad(), ThreadPoolExecutor(max_workers=8) as pool:
        for batch_type, frames in tests:
            tokens = [token for token, _ in frames]
            inputs = live.gather(live.load(frames, pool), device)
            seed = seed_batch(tokens, device)
            reference = model(inputs)
            reference_rng = torch.cuda.get_rng_state(device)
            captured = []
            original = model._meanflow_head.sample

            def capture(*args, **kwargs):
                parts = original(*args, **kwargs)
                captured.append(parts["pred_trajectorys"].detach().clone())
                return parts

            seed_batch(tokens, device)
            with patch.object(model._meanflow_head, "sample", capture):
                instrumented = model(inputs)
            instrumented_rng = torch.cuda.get_rng_state(device)
            exact_tau = torch.equal(reference["trajectory"], instrumented["trajectory"])
            exact_proposals = torch.equal(reference["pred_trajectorys"], captured[0])
            rng_equal = torch.equal(reference_rng, instrumented_rng)
            if len(captured) != 1 or not exact_tau or not exact_proposals or not rng_equal:
                raise RuntimeError("Proposal capture changed the official MeanFuser output or RNG")
            live_tau, live_proposals = heads(model, reference["encoder_output"], tokens, device)
            if (not torch.equal(live_tau, reference["trajectory"]) or not torch.equal(live_proposals, captured[0])
                    or not torch.equal(torch.cuda.get_rng_state(device), reference_rng)):
                raise RuntimeError("Split encoder and head path differs from the official MeanFuser call")
            row = {"batch_type": batch_type, "logs": sorted({log for _, log in frames}),
                   "tokens": tokens, "seed": seed,
                   "capture_tau_max_abs": 0.0, "capture_proposals_equal": exact_proposals,
                   "capture_rng_equal": rng_equal, "split_forward_equal": True}
            if cache is not None:
                encoder = cache.batch(tokens, device)
                tau, proposals = heads(model, encoder, tokens, device)
                query_max = {key: (encoder[key] - reference["encoder_output"][key]).abs().max().item()
                             for key in QUERY_SHAPES}
                row.update(encoder_max_abs=query_max,
                           encoder_bit_equal=all(torch.equal(encoder[key], reference["encoder_output"][key])
                                                 for key in QUERY_SHAPES),
                           tau_max_abs=(tau - reference["trajectory"]).abs().max().item(),
                           tau_bit_equal=torch.equal(tau, reference["trajectory"]),
                           proposals_max_abs=(proposals - captured[0]).abs().max().item(),
                           proposals_bit_equal=torch.equal(proposals, captured[0]))
            comparison.append(row)
    certified = cache is not None and all(row["encoder_bit_equal"] and row["tau_bit_equal"]
                                          and row["proposals_bit_equal"] for row in comparison)
    actual = [row for row in comparison if row["batch_type"] == "official_evaluation"]
    result = {"frames_compared": sum(len(row["tokens"]) for row in actual),
              "cache_token_coverage_verified": cache is not None, "cache_certified": certified,
              "cache_error": cache_error, "source": "fp32_cache" if certified else "live_3cam",
              "capture_tau_max_abs": 0.0, "comparisons": comparison,
              "evaluation_cache_tau_max_abs": max(row["tau_max_abs"] for row in actual) if cache else None,
              "evaluation_cache_proposals_max_abs": max(row["proposals_max_abs"] for row in actual) if cache else None}
    write_json(PREDICTIONS / "cache_verification.json", result)
    print(f"32-frame MeanFuser verification complete: {result['source']}", flush=True)
    return certified


def predict_worker(rank, groups, manifest, certified, workdir):
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import torch

    from .aux_cache import save_shard

    configure()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    model = official_model(device)
    cache = EncoderCache(manifest) if certified else None
    live = None if certified else LiveFeatures(model._config)
    trajectory_parts, proposal_parts, seen = [], [], []
    with torch.no_grad(), ThreadPoolExecutor(max_workers=8) as pool:
        futures = live.load(groups[0], pool) if live is not None else None
        for index, rows in enumerate(groups):
            tokens = [token for token, _ in rows]
            if live is not None:
                inputs = live.gather(futures, device)
                if index + 1 < len(groups):
                    futures = live.load(groups[index + 1], pool)
                encoder = model.encoder(inputs, None)
            else:
                encoder = cache.batch(tokens, device)
            tau, proposals = heads(model, encoder, tokens, device)
            seen.extend(tokens)
            trajectory_parts.append(tau.cpu())
            proposal_parts.append(proposals.cpu())
            if index % 50 == 0:
                print(f"MeanFuser GPU rank {rank}: {len(seen)} frames", flush=True)
    save_shard(workdir / f"rank{rank}.pt", {"tokens": seen, "tau_0": torch.cat(trajectory_parts),
                                           "proposals": torch.cat(proposal_parts)})


def prediction_groups(logs):
    # Match the repository's audited official four-way evaluation batching:
    # sorted rows within logs, descending-size log groups on the least-loaded GPU.
    ranks = [[] for _ in range(4)]
    for log, tokens in sorted(logs.items(), key=lambda item: -len(item[1])):
        min(ranks, key=len).extend((token, log) for token in sorted(tokens))
    return [[rows[start:start + OFFICIAL_BATCH] for start in range(0, len(rows), OFFICIAL_BATCH)] for rows in ranks]


def predictions():
    from tempfile import TemporaryDirectory

    import cv2
    import torch

    from .aux_cache import save_shard

    started = perf_counter()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 4:
        raise ValueError("Stage 2 MeanFuser inference requires four visible GPUs")
    logs, manifest = val_by_log()
    torch.cuda.set_device(0)
    assignments = prediction_groups(logs)
    certified = verify_encoder_cache(logs, manifest, assignments, torch.device("cuda", 0))
    with TemporaryDirectory(prefix="inference-", dir=PREDICTIONS) as directory:
        directory = Path(directory)
        torch.multiprocessing.spawn(_predict_rank, args=(assignments, manifest, certified, directory),
                                    nprocs=4, join=True)
        shards = [torch.load(directory / f"rank{rank}.pt", weights_only=True) for rank in range(4)]
    tokens = [token for shard in shards for token in shard["tokens"]]
    index = {token: i for i, token in enumerate(tokens)}
    if len(tokens) != len(index) or index.keys() != set(manifest["tokens"]):
        raise ValueError("MeanFuser inference does not cover exactly the frozen validation tokens")
    order = [index[token] for token in manifest["tokens"]]
    data = {"tokens": manifest["tokens"]}
    for key, shape in (("tau_0", (8444, 8, 3)), ("proposals", (8444, 8, 8, 3))):
        array = torch.cat([part[key] for part in shards])[order]
        if array.shape != shape or array.dtype != torch.float32 or not torch.isfinite(array).all().item():
            raise ValueError(f"Invalid official FP32 MeanFuser tensor {key}")
        data[key] = array
    save_shard(PREDICTIONS / "predictions.pt", data)
    write_json(PREDICTIONS / "prediction_manifest.json", {
        "frames": len(tokens), "logs": len(logs), "tau_0_shape": list(data["tau_0"].shape),
        "proposals_shape": list(data["proposals"].shape), "dtype": "float32",
        "seed_rule": "unsigned big-endian integer from first 8 SHA-256 bytes of space-joined ordered tokens",
        "batch_size": OFFICIAL_BATCH, "source": "fp32_cache" if certified else "live_3cam",
        "prediction_batches": [[[token for token, _ in group] for group in rank] for rank in assignments],
        "meanfuser_checkpoint_sha256": FROZEN_SHA256[MEANFUSER], "wall_seconds": perf_counter() - started,
    })
    print(f"MeanFuser predictions complete for {len(tokens)} frames", flush=True)


def _predict_rank(rank, assignments, manifest, certified, directory):
    predict_worker(rank, assignments[rank], manifest, certified, directory)
