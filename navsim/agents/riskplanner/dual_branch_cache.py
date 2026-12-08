"""Build FP32 official MeanFuser encoder shards aligned to frozen perception tokens."""

import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
from itertools import groupby, islice
import json
import os
from pathlib import Path
import pickle
import shutil
import time
from uuid import uuid4

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder
from navsim.common.dataclasses import AgentInput, Cameras, EgoStatus, Lidar

from .cache_builder import CachedRiskPlannerDataset, _read_manifest, parse_gpus, pdms_rows
from .dual_branch_config import (
    CACHE_3CAM, CACHE_6CAM, DATASET_ROOT, MEANFUSER, MEANFUSER_CONFIG, NAVTEST_FEATURES, NOISE,
    PERCEPTION_STATE_SHA256,
)
from .dual_branch_model import QUERY_SHAPES, file_sha256, load_official_meanfuser
from .dual_branch_runtime import configure_runtime, output_path, restrict_writes

EXPECTED = {"train": 142_982, "val": 8_444, "navtest_pdms": 12_146}
NAVTEST_BATCH = 12
CAMERAS = ("cam_f0", "cam_l0", "cam_r0")
FORMAT_VERSION = 1


def perception_manifest(root, split):
    manifest = _read_manifest(root, split)
    mode = "navtest_pdms" if split == "navtest_pdms" else "full_trainval"
    if (manifest.get("dataset_mode") != mode or manifest["total_frames"] != EXPECTED[split]
            or manifest["perception_sha256"] != PERCEPTION_STATE_SHA256
            or Path(manifest["dataset_root"]).resolve() != DATASET_ROOT.resolve()):
        raise ValueError(f"{split} is not the expected frozen full-trainval perception cache")
    return manifest


def navtest_batches(rows):
    """Preserve the audited official four-way batching independently of GPU count."""
    groups = [list(group) for _, group in groupby(rows, key=lambda row: row[1])]
    shards = [[] for _ in range(4)]
    for group in sorted(groups, key=len, reverse=True):
        min(shards, key=len).extend(group)
    return [shard[start:start + NAVTEST_BATCH] for shard in shards
            for start in range(0, len(shard), NAVTEST_BATCH)]


def navtest_seed(tokens, device):
    seed = int.from_bytes(hashlib.sha256(" ".join(tokens).encode()).digest()[:8], "big")
    if device.type == "cuda":
        torch.cuda.default_generators[device.index].manual_seed(seed)
    else:
        torch.default_generator.manual_seed(seed)


def load_navtest_features(root, token, log_name, feature_name="transfuser_feature"):
    with gzip.open(Path(root) / log_name / token / f"{feature_name}.gz", "rb") as stream:
        features = pickle.load(stream)
    return {name: features[name] for name in ("camera_feature", "status_feature")}


def trainval_features(frame, builder):
    dynamic = np.asarray(frame["ego_dynamic_state"], dtype=np.float32)
    status = EgoStatus(np.zeros(3, dtype=np.float32), dynamic[:2], dynamic[2:], frame["driving_command"])
    cameras = Cameras.from_camera_dict(DATASET_ROOT / "sensor_blobs/trainval", frame["cams"], CAMERAS)
    if any(getattr(cameras, camera).image is None for camera in CAMERAS):
        raise ValueError(f"Missing planning camera for {frame['token']}")
    # MFFeatureBuilder always computes a histogram. An empty point cloud avoids
    # LiDAR I/O and the latent checkpoint ignores the resulting histogram.
    inputs = AgentInput([status], [cameras], [Lidar(np.empty((3, 0), dtype=np.float32))])
    features = builder.compute_features(inputs)
    if features["camera_feature"][0] is None:
        raise ValueError(f"Invalid stitched planning image for {frame['token']}")
    return {name: features[name] for name in ("camera_feature", "status_feature")}


def _read_frames(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def _trainval_groups(tokens, io_threads):
    # The perception manifest contains token order and counts, but no per-token
    # log names. Resolve exactly those tokens against the full trainval logs.
    remaining = set(tokens)
    locations = {}
    requested = set(tokens)

    def locate(path):
        return path, {frame["token"] for frame in _read_frames(path) if frame["token"] in requested}

    paths = iter(sorted((DATASET_ROOT / "navsim_logs/trainval").glob("*.pkl")))
    with ThreadPoolExecutor(max_workers=io_threads) as pool:
        while remaining:
            window = list(islice(paths, 2 * io_threads))
            if not window:
                break
            for path, found in pool.map(locate, window):
                if found.intersection(locations):
                    raise ValueError(f"Duplicate requested trainval tokens in {path}")
                locations.update(dict.fromkeys(found, path))
                remaining.difference_update(found)
    if remaining:
        raise ValueError(f"{len(remaining):,} manifest tokens are absent from the full trainval logs")
    groups = defaultdict(list)
    for token in tokens:
        groups[locations[token]].append(token)
    return list(groups.items())


def encode_features(model, features, device):
    batch = default_collate(features)
    batch = {key: [value.to(device) for value in values] for key, values in batch.items()}
    encoder = model.encoder(batch, None)
    for key, shape in QUERY_SHAPES.items():
        if encoder[key].shape != (len(features), *shape) or encoder[key].dtype != torch.float32:
            raise ValueError(f"Unexpected official encoder tensor {key}: {encoder[key].shape}, {encoder[key].dtype}")
    return {key: encoder[key] for key in QUERY_SHAPES}


@torch.no_grad()
def _cache_worker(rank, assignments, generation, split, gpus, checkpoint, navtest_root, batch_size, io_threads,
                  selected_navtest_tokens):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = torch.device(f"cuda:{rank}" if gpus else "cpu")
    if gpus:
        torch.cuda.set_device(device)
    model = load_official_meanfuser(checkpoint).to(device)
    builder = MFFeatureBuilder(model._config)
    pending, records, count = [], [], 0

    def flush():
        if not pending:
            return
        name = f"rank{rank:02d}-{len(records):04d}.pt"
        tokens = [token for batch_tokens, _ in pending for token in batch_tokens]
        path = generation / name
        torch.save({"token": tokens, **{key: torch.cat([batch[key] for _, batch in pending])
                                       for key in QUERY_SHAPES}}, path)
        records.append((name, tokens, path.stat().st_size))
        pending.clear()

    with ThreadPoolExecutor(max_workers=io_threads) as pool:
        def make_batches():
            for group in assignments[rank]:
                if split == "navtest_pdms":
                    tokens = [row[0] for row in group]
                    futures = [pool.submit(load_navtest_features, navtest_root, token, log, builder.get_unique_name())
                               for token, log, _ in group]
                    yield tokens, futures
                else:
                    path, tokens = group
                    needed = set(tokens)
                    frames = {frame["token"]: frame for frame in _read_frames(path) if frame["token"] in needed}
                    for start in range(0, len(tokens), batch_size):
                        part = tokens[start:start + batch_size]
                        yield part, [pool.submit(trainval_features, frames[token], builder) for token in part]

        batches = iter(make_batches())
        current = next(batches, None)
        batch_index = 0
        while current is not None:
            tokens, futures = current
            current = next(batches, None)
            encoder = encode_features(model, [future.result() for future in futures], device)
            if selected_navtest_tokens is not None:
                selected = [index for index, token in enumerate(tokens) if token in selected_navtest_tokens]
                tokens = [tokens[index] for index in selected]
                encoder = {key: tensor[selected] for key, tensor in encoder.items()}
            pending.append((tokens, {key: tensor.cpu() for key, tensor in encoder.items()}))
            count += len(tokens)
            batch_index += 1
            if sum(len(part) for part, _ in pending) >= 256:
                flush()
            if batch_index % 20 == 0 or current is None:
                print(f"{split} rank {rank}: encoded {count:,} frames", flush=True)
    flush()
    (generation / f"rank{rank:02d}.json").write_text(json.dumps(records))


def _cache_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    tokens, index, sizes = (manifest[key] for key in ("tokens", "index", "shard_sizes"))
    if (manifest["version"] != FORMAT_VERSION or manifest["precision"] != "fp32" or not index
            or manifest["total_frames"] != len(index) or len(index) != len(tokens)
            or len(set(tokens)) != len(tokens) or {name for name, _ in index} != sizes.keys()
            or {key: tuple(shape) for key, shape in manifest["query_shapes"].items()} != QUERY_SHAPES):
        raise ValueError(f"Invalid 3-camera cache manifest under {directory}")
    for name, size in sizes.items():
        path = (directory / name).resolve()
        if directory not in path.parents or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete encoder shard: {path}")
    return manifest


def build_cache(cache_dir, perception_dir, split, *, gpus=(), limit=None, batch_size=16, io_threads=8,
                checkpoint=MEANFUSER, navtest_root=NAVTEST_FEATURES):
    directory = output_path(Path(cache_dir) / split)
    source = perception_manifest(perception_dir, split)
    tokens = source["tokens"][:limit]
    if not tokens or batch_size < 1 or io_threads < 1:
        raise ValueError("Cache build needs positive frame, batch and thread counts")
    identity = {"version": FORMAT_VERSION, "split": split, "precision": "fp32",
                "query_shapes": {key: list(shape) for key, shape in QUERY_SHAPES.items()},
                "meanfuser_sha256": file_sha256(checkpoint),
                "meanfuser_config_sha256": file_sha256(MEANFUSER_CONFIG), "noise_sha256": file_sha256(NOISE),
                "perception_sha256": source["perception_sha256"],
                "perception_manifest_sha256": file_sha256(Path(perception_dir) / split / "manifest.json"),
                "input_features": str(Path(navtest_root).resolve()) if split == "navtest_pdms" else str(DATASET_ROOT)}
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            existing = _cache_manifest(directory)
        except (OSError, ValueError, KeyError, TypeError):
            existing = {}
        if all(existing.get(key) == value for key, value in identity.items()) and (
            existing["tokens"][:len(tokens)] == tokens
        ):
            print(f"{split}: reusing {len(existing['tokens']):,} encoder rows", flush=True)
            return directory / "manifest.json"

        generation = directory / f"shards-{uuid4().hex}"
        generation.mkdir()
        pending = generation / "manifest.partial"
        try:
            selected_navtest_tokens = None
            if split == "navtest_pdms":
                rows = pdms_rows(split)
                if {row[0] for row in rows} != set(source["tokens"]):
                    raise ValueError("Official metric-cache and perception token coverage differ")
                groups = navtest_batches(rows)
                if len(tokens) < len(rows):
                    selected_navtest_tokens = set(tokens)
                    groups = [group for group in groups if any(row[0] in selected_navtest_tokens for row in group)]
            else:
                groups = sorted(_trainval_groups(tokens, io_threads), key=lambda group: len(group[1]), reverse=True)
            assignments = [[] for _ in range(min(len(groups), len(gpus) or 1))]
            loads = [0] * len(assignments)
            for group in groups:
                rank = loads.index(min(loads))
                assignments[rank].append(group)
                loads[rank] += len(group) if split == "navtest_pdms" else len(group[1])
            args = (assignments, generation, split, gpus, checkpoint, navtest_root, batch_size, io_threads,
                    selected_navtest_tokens)
            if gpus:
                torch.multiprocessing.spawn(_cache_worker, args=args, nprocs=len(assignments))
            else:
                _cache_worker(0, *args)
            index, sizes = {}, {}
            for rank in range(len(assignments)):
                record = generation / f"rank{rank:02d}.json"
                for name, shard_tokens, size in json.loads(record.read_text()):
                    relative = f"{generation.name}/{name}"
                    sizes[relative] = size
                    for offset, token in enumerate(shard_tokens):
                        if token in index:
                            raise ValueError(f"Duplicated cached token: {token}")
                        index[token] = (relative, offset)
                record.unlink()
            if index.keys() != set(tokens):
                raise ValueError("3-camera cache tokens differed from requested perception tokens")
            pending.write_text(json.dumps({**identity, "total_frames": len(tokens), "tokens": tokens,
                                          "index": [index[token] for token in tokens], "shard_sizes": sizes}) + "\n")
            pending.replace(directory / "manifest.json")
        except BaseException:
            shutil.rmtree(generation)
            raise
    return directory / "manifest.json"


class PairedDualBranchDataset(Dataset):
    """Token-checked pairs with compact loader batches and process-local mmap shards."""

    def __init__(self, cache_3cam, cache_6cam, split, *, limit=None, frozen=None):
        self.directory = Path(cache_3cam).resolve() / split
        self.encoder_manifest = _cache_manifest(self.directory)
        perception_manifest(cache_6cam, split)
        self.perception = CachedRiskPlannerDataset(cache_6cam, split, limit=limit)
        self.tokens = self.perception.tokens
        if (self.encoder_manifest["tokens"][:len(self.tokens)] != self.tokens
                or self.encoder_manifest["perception_manifest_sha256"]
                != file_sha256(Path(cache_6cam) / split / "manifest.json")):
            raise ValueError(f"Incomplete or misaligned {split} encoder cache")
        if frozen and any(self.encoder_manifest[key] != frozen[name] for key, name in (
            ("meanfuser_sha256", "meanfuser_checkpoint"), ("meanfuser_config_sha256", "meanfuser_config"),
            ("noise_sha256", "meanfuser_noise"), ("perception_sha256", "perception_state")
        )):
            raise ValueError(f"{split} cache frozen inputs differ from the expected SHA-256 manifest")
        self.index = self.encoder_manifest["index"][:len(self.tokens)]
        self._shards = OrderedDict()
        self._pid = os.getpid()

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        if self._pid != os.getpid():
            self._shards.clear()
            self._pid = os.getpid()
        filename, offset = self.index[index]
        if filename not in self._shards:
            self._shards[filename] = torch.load(self.directory / filename, weights_only=True, mmap=True)
            if len(self._shards) > 4:
                self._shards.popitem(last=False)
        self._shards.move_to_end(filename)
        shard = self._shards[filename]
        sample = self.perception[index]
        if shard["token"][offset] != sample["token"]:
            raise ValueError(f"3-camera and 6-camera token mismatch at index {index}")
        sample["encoder"] = {name: shard[name][offset] for name in QUERY_SHAPES}
        return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", choices=tuple(EXPECTED), default=list(EXPECTED))
    parser.add_argument("--cache-3cam-dir", type=Path, default=CACHE_3CAM)
    parser.add_argument("--cache-6cam-dir", type=Path, default=CACHE_6CAM)
    parser.add_argument("--gpus", default="2,3,4,5")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--io-threads", type=int, default=8)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    configure_runtime()
    restrict_writes()
    gpus = parse_gpus(args.gpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    for split in args.split:
        start = time.monotonic()
        build_cache(args.cache_3cam_dir, args.cache_6cam_dir, split, gpus=gpus, limit=args.limit,
                    batch_size=args.batch_size, io_threads=args.io_threads)
        print(f"{split} cache ready in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
