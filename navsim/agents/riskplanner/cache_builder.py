"""Build and read the frozen epoch05 RiskPlanner perception/target cache."""

import argparse
from bisect import bisect_left
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import fields
from datetime import datetime
import fcntl
from functools import partial
import hashlib
from itertools import accumulate, groupby
import json
from multiprocessing import get_context
from operator import itemgetter
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
LOGS_ROOT = REPO_ROOT / "logs"
DAY_ROOT = LOGS_ROOT / os.environ.get("RISKPLANNER_LOG_DATE", datetime.now().strftime("%m%d"))
RUNTIME_ROOT = DAY_ROOT / "rt"
DEFAULT_CACHE_DIR = DAY_ROOT / "frozen_epoch05_cache"
DEFAULT_FULL_TRAINVAL_CACHE_DIR = DAY_ROOT / "frozen_epoch05_trainval_cache"
DEFAULT_DATASET_ROOT = REPO_ROOT.parent / "dataset"
DEFAULT_PERCEPTION_CHECKPOINT = REPO_ROOT / (
    "logs/1203/heatmap_od/20261203_170026_cam6_ddp4_10e_rerun.5nzlP5/checkpoints/epoch05-step3810.ckpt"
)
METRIC_CACHE_ROOT = Path("/data2_server8/zhangyijie/navsim_workspace/exp")
MODE_SPLITS = {
    "mini_trainval": ("train", "val"),
    "full_trainval": ("train", "val"),
    "mini_val_pdms": ("mini_val_pdms",),
    "navtest_pdms": ("navtest_pdms",),
}
EXPECTED_FRAMES = {"train": 40_018, "val": 11_081, "mini_val_pdms": 794, "navtest_pdms": 12_146}
FEATURE_DTYPES = {
    "bev_feature": torch.float16,
    "ego_status": torch.float32,
    "od_boxes": torch.float32,
    "od_exist_logits": torch.float32,
    "od_center_scale": torch.float32,
    "static_prior": torch.float16,
    "vru_prior": torch.float16,
}
HALF_KEYS = ("bev_feature", "static_prior", "vru_prior", "static_gt")
FORMAT_VERSION = 1


def day_output_path(path):
    path = Path(path).resolve()
    if LOGS_ROOT not in path.parents:
        raise ValueError(f"Output must be a subdirectory of {LOGS_ROOT}: {path}")
    return path


def configure_runtime():
    """Keep runtime paths local, with short TMPDIR (<60 chars) so AF_UNIX sockets fit 107 bytes."""
    runtime = day_output_path(RUNTIME_ROOT / "agent1")
    runtime.mkdir(parents=True, exist_ok=True)
    short_tmp = day_output_path(DAY_ROOT / "tmp")
    short_tmp.mkdir(parents=True, exist_ok=True)
    for key in ("TMPDIR", "TEMP", "TMP"):
        current = Path(os.environ.get(key, "/")).resolve()
        if LOGS_ROOT not in current.parents or len(str(current)) > 64:
            os.environ[key] = str(short_tmp)
        else:
            current.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(current)
    paths = {
        "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
        "XDG_STATE_HOME": "state", "XDG_DATA_HOME": "data",
        "MPLCONFIGDIR": "matplotlib", "TORCH_HOME": "cache/torch",
        "CUDA_CACHE_PATH": "cache/cuda", "PYTHONPYCACHEPREFIX": "pycache",
        "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "TRITON_CACHE_DIR": "cache/triton",
        "HF_HOME": "cache/huggingface", "NUMBA_CACHE_DIR": "cache/numba",
    }
    for key, folder in paths.items():
        path = Path(os.environ.get(key, "/")).resolve()
        if LOGS_ROOT not in path.parents:
            path = day_output_path(runtime / folder)
            if LOGS_ROOT not in path.parents:
                raise ValueError(f"Unsafe runtime directory: {path}")
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    tempfile.tempdir = os.environ["TMPDIR"]
    os.environ["GDAL_PAM_ENABLED"] = "NO"


def parse_gpus(gpus):
    if gpus is None or isinstance(gpus, str) and gpus.strip().lower() in ("", "cpu"):
        return ()
    ids = tuple(int(value) for value in (gpus.split(",") if isinstance(gpus, str) else gpus))
    if len(ids) != len(set(ids)) or any(index < 0 for index in ids):
        raise ValueError("GPU IDs must be distinct nonnegative integers")
    return ids


def mini_log_splits(dataset_root):
    from navsim.planning.script.run_surround_perception import log_splits

    train, val = log_splits(Path(dataset_root) / "navsim_logs" / "mini", None, None)
    if (len(train), len(val)) != (51, 13):
        raise ValueError(f"Expected 51 mini train logs and 13 mini val logs, found {len(train)} and {len(val)}")
    return train, val


def _full_trainval_config():
    from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig

    return GaussianRiskFieldConfig(require_full_horizon=True, future_timestamp_tolerance_s=0.15)


def _count_readable_frames(path, *, sensor_path, camera_names, config):
    from navsim.agents.gaussian_risk_field.risk_dataset import has_camera_files, linked_future

    with path.open("rb") as stream:
        frames = pickle.load(stream)
    by_token = {frame["token"]: frame for frame in frames}
    return sum(len(linked_future(frame, by_token, config)) == config.horizon_steps
               and has_camera_files(frame, sensor_path, camera_names) for frame in frames)


def full_trainval_log_counts(dataset_root=DEFAULT_DATASET_ROOT):
    """Count readable, complete-horizon frames per nonempty log in log-name order."""
    from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig

    dataset_root = Path(dataset_root)
    logs_root = dataset_root / "navsim_logs"
    logs = sorted((logs_root / "trainval").glob("*.pkl"), key=lambda path: path.stem)
    if len(logs) != 1_310:
        raise ValueError(f"Expected 1,310 trainval log files, found {len(logs):,} in {logs_root / 'trainval'}")
    test_dir = logs_root / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Cannot verify trainval log separation without {test_dir}")
    overlap = {path.stem for path in logs}.intersection(path.stem for path in test_dir.glob("*.pkl"))
    if overlap:
        raise ValueError(f"Found {len(overlap):,} trainval logs in navtest, including {min(overlap)}")

    sensor_path = (dataset_root / "sensor_blobs" / "trainval").resolve()
    scan = partial(_count_readable_frames, sensor_path=sensor_path,
                   camera_names=SurroundPerceptionConfig().camera_names, config=_full_trainval_config())
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 1), mp_context=get_context("fork")) as workers:
        return {path: count for path, count in zip(logs, workers.map(scan, logs, chunksize=4)) if count}


def _split_full_trainval_logs(counts, val_mod=20):
    train, val = [], []
    for index, path in enumerate(counts):
        (val if index % val_mod == 0 else train).append(path)
    return train, val


def full_trainval_log_splits(dataset_root=DEFAULT_DATASET_ROOT, *, val_mod: int = 20):
    """Split readable, complete-horizon NAVSIM trainval logs in log-name order."""
    if val_mod < 1:
        raise ValueError("val_mod must be positive")
    return _split_full_trainval_logs(full_trainval_log_counts(dataset_root), val_mod)


def pdms_rows(split_name, dataset_root=DEFAULT_DATASET_ROOT):
    """Return the canonical ordered (token, log name, metric cache path) rows."""
    if split_name not in ("mini_val_pdms", "navtest_pdms"):
        raise ValueError(f"Unknown PDMS split: {split_name}")
    held_out = None
    if split_name == "mini_val_pdms":
        _, val = mini_log_splits(dataset_root)
        held_out = {path.stem for path in val}
    root = METRIC_CACHE_ROOT / ("metric_cache" if held_out is None else "metric_cache_mini")
    rows = []
    for metadata in sorted((root / "metadata").glob(f"{root.name}_metadata*.csv")):
        with metadata.open(newline="") as stream:
            for row in csv.DictReader(stream):
                path = Path(row["file_name"])
                log_name = path.parents[2].name
                if held_out is None or log_name in held_out:
                    rows.append((path.parent.name, log_name, path))
    if len(rows) != EXPECTED_FRAMES[split_name] or len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"Invalid {split_name} metadata in {root}: expected "
                         f"{EXPECTED_FRAMES[split_name]} distinct tokens, found {len(rows)} rows")
    return sorted(rows, key=lambda row: (row[1], row[0]))


def _configure_maps(dataset_root):
    # nuPlan creates map locks beside its inputs. Stage existing read-only map files
    # as symlinks so any new directories or locks stay in the runtime directory.
    from navsim.agents.surround_perception.dataset import map_for_location
    from navsim.common import dataclasses

    source = (Path(dataset_root) / "maps").resolve(strict=True)
    source_key = hashlib.sha256(os.fsencode(source)).hexdigest()[:16]
    target = day_output_path(RUNTIME_ROOT / "agent1" / "maps" / source_key)
    for path in source.glob("**/*"):
        if path.is_file() and ".maplocks" not in path.relative_to(source).parts:
            link = target / path.relative_to(source)
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(path)
            except FileExistsError:
                if not link.is_symlink() or link.resolve() != path.resolve():
                    raise
    if dataclasses.NUPLAN_MAPS_ROOT != str(target):
        os.environ["NUPLAN_MAPS_ROOT"] = str(target)
        dataclasses.NUPLAN_MAPS_ROOT = str(target)
        map_for_location.cache_clear()


def load_frozen_perception(checkpoint):
    from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig
    from navsim.agents.surround_perception.surround_perception_agent import (
        SurroundPerceptionAgent, read_perception_checkpoint,
    )
    from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig

    checkpoint = (REPO_ROOT / checkpoint).resolve()
    state, saved = read_perception_checkpoint(checkpoint, mmap=True)
    del state
    if saved is None:
        raise ValueError(f"Missing perception config in {checkpoint}")
    names = {field.name for field in fields(SurroundPerceptionConfig)}
    config = SurroundPerceptionConfig(**{key: value for key, value in saved.items() if key in names})
    if (len(config.camera_names) != 6 or config.num_bounding_boxes != 64 or config.bev_features_channels != 64
            or not config.use_bev_semantic or config.task == "map"
            or tuple(config.bev_bounds) != GaussianRiskFieldConfig().bev_bounds):
        raise ValueError(f"Perception config is incompatible with the epoch05 cache schema: {checkpoint}")
    perception = SurroundPerceptionAgent(config, checkpoint, initialize_image=False)
    perception.initialize()
    return perception.requires_grad_(False).eval()


def perception_state_sha256(perception):
    """Use the byte and metadata ordering of FrozenPerceptionGaussianRiskModel.perception_checksum."""
    sha = hashlib.sha256()
    for name, tensor in sorted(perception.state_dict().items()):
        sha.update(repr((name, tuple(tensor.shape), str(tensor.dtype))).encode("utf-8"))
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        sha.update(memoryview(data))
    return sha.hexdigest()


class PDMSFrameDataset(Dataset):
    """Read only the six cameras and ego state for metric-cache tokens."""

    def __init__(self, rows, dataset_root, split_name, perception_config):
        from navsim.agents.surround_perception.surround_perception_features import SurroundFeatureBuilder

        self.builder = SurroundFeatureBuilder(perception_config)
        self.camera_names = list(perception_config.camera_names)
        subset = "test" if split_name == "navtest_pdms" else "mini"
        self.sensor_root = Path(dataset_root) / "sensor_blobs" / subset
        log_root = Path(dataset_root) / "navsim_logs" / subset
        self.frames = []
        keys = ("cams", "lidar2ego", "driving_command", "ego_dynamic_state")
        for log_name, group in groupby(rows, key=lambda row: row[1]):
            with (log_root / f"{log_name}.pkl").open("rb") as stream:
                frames = {frame["token"]: frame for frame in pickle.load(stream)}
            for token, _, _ in group:
                frame = frames[token]
                self.frames.append((token, {key: frame[key] for key in keys}))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        from navsim.common.dataclasses import Cameras

        token, frame = self.frames[index]
        cameras = Cameras.from_camera_dict(self.sensor_root, frame["cams"], self.camera_names)
        features = self.builder.from_cameras(cameras, np.asarray(frame["lidar2ego"], dtype=np.float64))
        features["ego_status"] = torch.as_tensor(
            np.concatenate((frame["driving_command"], frame["ego_dynamic_state"])), dtype=torch.float32,
        )
        return token, features


class _TokenDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        features, targets = self.dataset[index]
        return self.dataset.frames[index]["token"], features, targets


def make_perception_smoothing(device):
    from navsim.agents.gaussian_risk_field.explicit_risk_field import SemanticRiskSmoothing
    from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig

    return SemanticRiskSmoothing(GaussianRiskFieldConfig()).to(device)


@torch.no_grad()
def extract_perception_batch(perception, smoothing, features, device):
    features = {name: value.to(device, non_blocking=True) for name, value in features.items()}
    # The CPU smoke path uses FP32. Production GPU caches use frozen BF16 autocast.
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        outputs = perception(features, calibrate_od=False, predict_bev_semantic=True)
    probability = outputs["bev_semantic_logits"].float().softmax(dim=1)
    density = (probability[:, :1] + probability[:, 2:3]
               + smoothing.config.static_barrier_weight * probability[:, 4:5]).clamp(0, 1)
    static, vru = smoothing(density, probability[:, 6:7])
    values = {**outputs, "ego_status": features["ego_status"], "static_prior": static, "vru_prior": vru}
    return {name: values[name].to(dtype=dtype) for name, dtype in FEATURE_DTYPES.items()}


@torch.no_grad()
def _prepare_targets(targets, smoothing, device):
    labels = targets["bev_semantic_map"].to(device, non_blocking=True)
    drivable = targets["gt_drivable_mask"]
    clear = (drivable.to(device, non_blocking=True) & (labels != 6))[:, None]
    return {
        **targets,
        "static_gt": smoothing.from_labels(labels).to(device="cpu", dtype=torch.float16),
        "clear_drivable_128": (F.interpolate(clear.float(), size=(128, 128), mode="area") >= 0.99).cpu(),
    }


def _pack_shard(tokens, features, targets=None):
    """Build one columnar shard. Each future list stores only active boxes."""
    packed = {"token": list(tokens), **{name: features[name].to(device="cpu", dtype=dtype)
                                       for name, dtype in FEATURE_DTYPES.items()}}
    if targets is not None:
        for name in ("gt_trajectory", "gt_trajectory_mask", "agent_states", "agent_labels",
                     "agent_visible_mask", "matched_gt_future_xy", "matched_gt_future_mask",
                     "clear_drivable_128", "static_gt"):
            packed[name] = targets[name]
        masks = targets["gt_drivable_mask"].numpy().reshape(len(tokens), -1)
        packed["gt_drivable_packed"] = torch.from_numpy(np.packbits(masks, axis=1))
        packed["future_boxes_compact"] = [
            [step_boxes[step_valid] for step_boxes, step_valid in zip(boxes, valid)]
            for boxes, valid in zip(targets["future_agent_boxes"], targets["future_agent_valid"])
        ]
    return packed


def _unpack_sample(shard, offset):
    compact = shard.get("future_boxes_compact")
    sample = {name: column[offset] for name, column in shard.items()
              if name not in ("future_boxes_compact", "gt_drivable_packed")}
    for name in HALF_KEYS:
        if name in sample:
            sample[name] = sample[name].float()
    if compact is not None:
        bits = np.unpackbits(shard["gt_drivable_packed"][offset].numpy()).reshape(256, 256)
        sample["gt_drivable_mask"] = torch.from_numpy(bits.astype(bool))
        boxes = torch.zeros((8, 128, 5), dtype=torch.float32)
        valid = torch.zeros((8, 128), dtype=torch.bool)
        for step, active in enumerate(compact[offset]):
            boxes[step, :len(active)] = active
            valid[step, :len(active)] = True
        sample.update(future_agent_boxes=boxes, future_agent_valid=valid)
    return sample


def _read_manifest(cache_dir, split_name):
    if split_name not in EXPECTED_FRAMES:
        raise ValueError(f"Unknown RiskPlanner cache split: {split_name}")
    directory = Path(cache_dir) / split_name
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if "dataset_mode" in manifest and split_name not in MODE_SPLITS.get(manifest["dataset_mode"], ()):
        raise ValueError(f"Invalid dataset mode for {split_name} in {manifest_path}")
    digest, index = manifest["perception_sha256"], manifest["index"]
    try:
        valid_digest = len(digest) == 64 and len(bytes.fromhex(digest)) == 32
    except (TypeError, ValueError):
        valid_digest = False
    tokens = manifest["tokens"]
    if (manifest["version"] != FORMAT_VERSION or not valid_digest or not index
            or manifest["total_frames"] != len(index) or len(tokens) != len(index)
            or len(set(tokens)) != len(tokens)):
        raise ValueError(f"Invalid RiskPlanner cache manifest: {manifest_path}")
    if any(not isinstance(token, str) for token in tokens):
        raise ValueError(f"Invalid token sequence in {manifest_path}")
    offsets = {}
    for filename, offset in index:
        if offset != offsets.get(filename, 0):
            raise ValueError(f"Invalid offset {offset} for {filename} in {manifest_path}")
        offsets[filename] = offset + 1
    sizes = manifest["shard_sizes"]
    if set(offsets) != set(sizes):
        raise ValueError(f"Shard index and shard sizes differ in {manifest_path}")
    directory = directory.resolve()
    for filename, size in sizes.items():
        shard = (directory / filename).resolve()
        if directory not in shard.parents or not shard.is_file() or shard.stat().st_size != size:
            raise ValueError(f"Missing or incomplete shard {filename} referenced by {manifest_path}")
    return manifest


def verify_cache_perception_sha256(cache_dir, split_name, expected_sha256=None):
    """Validate the manifest and its shards, then check the frozen state hash if supplied."""
    actual = _read_manifest(cache_dir, split_name)["perception_sha256"]
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"{split_name} perception SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return actual


class CachedRiskPlannerDataset(Dataset):
    """Index memory-mapped shards with a small LRU local to each DataLoader process."""

    def __init__(self, cache_dir, split_name, *, limit=None):
        if limit is not None and limit < 0:
            raise ValueError("Dataset limit must be nonnegative")
        self.directory = Path(cache_dir).resolve() / split_name
        self.manifest = _read_manifest(cache_dir, split_name)
        self.index = self.manifest["index"][:limit]
        self.tokens = self.manifest["tokens"][:limit]
        self.perception_sha256 = self.manifest["perception_sha256"]
        self._shards = OrderedDict()
        self._pid = os.getpid()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_shards"] = type(self._shards)()
        return state

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        filename, offset = self.index[index]
        if self._pid != os.getpid():
            self._shards.clear()
            self._pid = os.getpid()
        if filename not in self._shards:
            self._shards[filename] = torch.load(
                self.directory / filename, map_location="cpu", mmap=True, weights_only=True,
            )
            if len(self._shards) > 4:
                self._shards.popitem(last=False)
        self._shards.move_to_end(filename)
        sample = _unpack_sample(self._shards[filename], offset)
        if sample["token"] != self.tokens[index]:
            raise ValueError(f"Token/index mismatch in {filename} at offset {offset}")
        return sample


def _partitions(items, count, *, key=None, weight=None):
    """Contiguous slices preserve canonical order across worker counts."""
    if key is None and weight is None:
        count = min(len(items), count)
        for rank in range(count):
            yield items[len(items) * rank // count:len(items) * (rank + 1) // count]
        return
    groups = [[item] for item in items] if key is None else [list(group) for _, group in groupby(items, key)]
    count = min(len(groups), count)
    sizes = (len(group) if weight is None else sum(map(weight, group)) for group in groups)
    ends = list(accumulate(sizes))
    start = 0
    for rank in range(count):
        target = ends[-1] * (rank + 1) // count
        stop = min(len(groups) - count + rank + 1, max(start + 1, bisect_left(ends, target) + 1))
        yield [item for group in groups[start:stop] for item in group]
        start = stop


def _full_trainval_assignments(logs, frame_counts, count, requested_count):
    weighted_logs = []
    remaining = requested_count
    for path in logs:
        frames = min(frame_counts[path], remaining)
        weighted_logs.append((path, frames))
        remaining -= frames
        if remaining == 0:
            break
    return [([path for path, _ in group], sum(frames for _, frames in group))
            for group in _partitions(weighted_logs, count, weight=itemgetter(1))]


def _write_shard(generation, rank, index, chunks, size):
    columns = {}
    for name, value in chunks[0].items():
        parts = [chunk[name] for chunk in chunks]
        if isinstance(value, list):
            columns[name] = [item for part in parts for item in part][:size]
        else:
            # Clone a partial final batch so the archive never includes a larger backing storage.
            column = torch.cat(parts)
            columns[name] = column[:size].clone() if len(column) > size else column
    if "future_boxes_compact" in columns:
        steps = [step for frame in columns["future_boxes_compact"] for step in frame]
        views = torch.cat(steps).split([len(step) for step in steps])
        columns["future_boxes_compact"] = [list(views[i:i + 8]) for i in range(0, len(views), 8)]
    path = generation / f"rank{rank:02d}-{index:05d}.pt"
    torch.save(columns, path)
    return path.name, columns["token"], path.stat().st_size


def _build_worker(rank, assignments, generation, checkpoint, dataset_root, split_name, dataset_mode,
                  gpus, batch_size, num_workers, shard_size, expected_sha256):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1 if gpus else min(torch.get_num_threads(), 8))
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device(f"cuda:{gpus[rank]}" if gpus else "cpu")
    if gpus:
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise ValueError(f"Frozen GPU caching requires BF16 support on {device}")
    perception = load_frozen_perception(checkpoint)
    if perception_state_sha256(perception) != expected_sha256:
        raise ValueError("Frozen perception checkpoint changed while building the cache")
    items, limit = assignments[rank]
    training = split_name in ("train", "val")
    if training:
        from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig
        from navsim.agents.gaussian_risk_field.risk_dataset import GaussianRiskDataset

        _configure_maps(dataset_root)
        full_trainval = dataset_mode == "full_trainval"
        subset = "trainval" if full_trainval else "mini"
        risk_config = _full_trainval_config() if full_trainval else GaussianRiskFieldConfig(require_full_horizon=True)
        dataset = _TokenDataset(GaussianRiskDataset(
            items, dataset_root / "sensor_blobs" / subset, perception.config, risk_config,
            limit=limit, readable_only=full_trainval,
        ))
        if full_trainval and len(dataset) != limit:
            raise ValueError(f"{split_name} worker {rank} expected {limit:,} readable frames, found {len(dataset):,}")
    else:
        dataset = PDMSFrameDataset(items, dataset_root, split_name, perception.config)
    loader = DataLoader(dataset, batch_size=min(batch_size, shard_size), num_workers=num_workers,
                        pin_memory=bool(gpus), shuffle=False,
                        multiprocessing_context="fork" if num_workers else None)
    perception = perception.to(device)
    smoothing = make_perception_smoothing(device)
    chunks, buffered, shards = [], 0, []
    for tokens, features, *targets in loader:
        frozen = extract_perception_batch(perception, smoothing, features, device)
        prepared = _prepare_targets(targets[0], smoothing, device) if training else None
        chunk = _pack_shard(tokens, frozen, prepared)
        chunks.append(chunk)
        buffered += len(tokens)
        if buffered >= shard_size:
            shards.append(_write_shard(generation, rank, len(shards), chunks, shard_size))
            buffered -= shard_size
            chunks = [{name: column[-buffered:] for name, column in chunk.items()}] if buffered else []
    if buffered:
        shards.append(_write_shard(generation, rank, len(shards), chunks, buffered))
    (generation / f"rank{rank:02d}.json").write_text(json.dumps(shards))
    print(f"{split_name} worker {rank} cached {len(dataset):,} frames in {len(shards)} shards", flush=True)


def build_perception_cache(cache_dir=None, perception_checkpoint=DEFAULT_PERCEPTION_CHECKPOINT,
                           dataset_root=DEFAULT_DATASET_ROOT, mode="mini_trainval", gpus=None,
                           batch_size=16, num_workers=6, shard_size=512, limit=None):
    """Build each requested split up to limit, reusing any intact cache that covers it."""
    configure_runtime()
    if cache_dir is None:
        cache_dir = DEFAULT_FULL_TRAINVAL_CACHE_DIR if mode == "full_trainval" else DEFAULT_CACHE_DIR
    cache_dir = day_output_path(cache_dir)
    if mode not in MODE_SPLITS:
        raise ValueError(f"Unknown cache build mode: {mode}")
    if min(batch_size, shard_size) < 1 or num_workers < 0 or (limit is not None and limit < 1):
        raise ValueError("Batch size, shard size and limit must be positive, and workers must be nonnegative")
    gpus = parse_gpus(gpus)
    checkpoint = (REPO_ROOT / perception_checkpoint).resolve()
    dataset_root = Path(dataset_root).resolve()
    training_mode = "train" in MODE_SPLITS[mode]
    identity = {"dataset_mode": mode, "dataset_root": str(dataset_root), "precision": "bf16" if gpus else "fp32"}
    if training_mode:
        if mode == "full_trainval":
            frame_counts = full_trainval_log_counts(dataset_root)
            train, val = _split_full_trainval_logs(frame_counts)
            if not train or not val:
                raise ValueError("Expected readable, complete-horizon logs in both full trainval splits")
        else:
            train, val = mini_log_splits(dataset_root)
        split_logs = {"train": train, "val": val}
        identity.update(train_logs_count=len(train), val_logs_count=len(val))
    # Match the reference checksum over the exact initialized agent state, including buffers.
    perception = load_frozen_perception(checkpoint)
    sha = perception_state_sha256(perception)
    del perception
    identity["perception_sha256"] = sha

    manifests = {}
    for split_name in MODE_SPLITS[mode]:
        directory = day_output_path(cache_dir / split_name)
        directory.mkdir(parents=True, exist_ok=True)
        manifest_path = directory / "manifest.json"
        total_frames = (sum(frame_counts[path] for path in split_logs[split_name])
                        if mode == "full_trainval" else EXPECTED_FRAMES[split_name])
        requested_count = min(total_frames, limit) if limit is not None else total_frames
        with (directory / ".build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = None if training_mode else pdms_rows(split_name, dataset_root)[:limit]
            try:
                previous = _read_manifest(cache_dir, split_name)
            except (OSError, KeyError, TypeError, ValueError):
                previous = {}
            if (all(previous.get(key) == value for key, value in identity.items())
                    and previous["total_frames"] >= requested_count
                    and (rows is None or previous["tokens"][:requested_count] == [row[0] for row in rows])):
                print(f"{split_name} cache is ready ({previous['total_frames']:,} frames, {sha})", flush=True)
                manifests[split_name] = manifest_path
                continue
            worker_count = len(gpus) or 1
            if mode == "full_trainval":
                assignments = _full_trainval_assignments(split_logs[split_name], frame_counts, worker_count,
                                                         requested_count)
            elif rows is None:
                assignments = [(group, limit) for group in _partitions(split_logs[split_name], 1 if limit else worker_count)]
            else:
                assignments = [(group, None) for group in _partitions(rows, worker_count, key=itemgetter(1))]

            generation = directory / f"shards-{uuid4().hex}"
            generation.mkdir()
            pending = directory / f".{generation.name}.json"
            try:
                args = (assignments, generation, checkpoint, dataset_root, split_name, mode, gpus,
                        batch_size, num_workers, shard_size, sha)
                if gpus:
                    torch.multiprocessing.spawn(_build_worker, args=args, nprocs=len(assignments), join=True)
                else:
                    _build_worker(0, *args)
                manifest = {**identity, "version": FORMAT_VERSION, "total_frames": requested_count,
                            "index": [], "tokens": [], "shard_sizes": {}}
                for rank in range(len(assignments)):
                    record = generation / f"rank{rank:02d}.json"
                    for name, tokens, size in json.loads(record.read_text()):
                        relative = f"{generation.name}/{name}"
                        manifest["index"].extend((relative, offset) for offset in range(len(tokens)))
                        manifest["tokens"].extend(tokens)
                        manifest["shard_sizes"][relative] = size
                    record.unlink()
                if len(manifest["tokens"]) != requested_count or len(set(manifest["tokens"])) != requested_count:
                    raise ValueError(f"{split_name} expected {requested_count:,} unique frames, found "
                                     f"{len(manifest['tokens']):,} rows")
                pending.write_text(json.dumps(manifest) + "\n")
                pending.replace(manifest_path)
            except BaseException:
                # Failed builds leave the prior manifest and its shards available.
                pending.unlink(missing_ok=True)
                shutil.rmtree(generation)
                raise
            manifests[split_name] = manifest_path
    return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="Override the cache directory for the selected mode")
    parser.add_argument("--perception-checkpoint", type=Path, default=DEFAULT_PERCEPTION_CHECKPOINT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--mode", choices=MODE_SPLITS, default="mini_trainval")
    parser.add_argument("--gpus", default="cpu", help="Comma-separated CUDA device IDs, or cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--limit", type=int)
    build_perception_cache(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
