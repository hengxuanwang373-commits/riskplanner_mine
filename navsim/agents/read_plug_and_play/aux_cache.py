"""Build token-aligned sidecars directly from cached tensors and NAVSIM logs."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from functools import lru_cache
from itertools import groupby
from multiprocessing import get_context
import pickle
import time

import numpy as np

from .config import AUX, DATASET, DT, FRAMES, FROZEN_CACHE, GRID, LOGS, PERCEPTION
from .config import FROZEN_SHA256, PERCEPTION_STATE_SHA, STEPS, VELOCITY
from .runtime import configure, gpu_inventory, sha256, stage_maps, write_json

MAP_KEYS = ("road_boundary_mu", "road_boundary_exist_logits", "road_boundary_scale")
DYNAMIC = ("vehicle", "pedestrian", "bicycle")
VERSION = 1


def frozen_manifest(split):
    from navsim.agents.riskplanner.cache_builder import _read_manifest

    manifest = _read_manifest(FROZEN_CACHE, split)
    if manifest["total_frames"] != FRAMES[split] or manifest["perception_sha256"] != PERCEPTION_STATE_SHA:
        raise ValueError(f"Unexpected frozen cache identity for {split}")
    return manifest


def source_groups(manifest):
    rows = zip(manifest["tokens"], manifest["index"])
    groups = {}
    for name, group in groupby(rows, lambda row: row[1][0]):
        items = list(group)
        if name in groups or [index[1] for _, index in items] != list(range(len(items))):
            raise ValueError(f"Non-contiguous shard: {name}")
        groups[name] = [token for token, _ in items]
    return groups


def manifest_identity(split):
    return {"version": VERSION, "source_manifest_sha256": sha256(FROZEN_CACHE / split / "manifest.json"),
            "perception_checkpoint_sha256": FROZEN_SHA256[PERCEPTION]}


def read_shard(path):
    import torch

    return torch.load(path, mmap=True, weights_only=True, map_location="cpu")


def save_shard(path, data):
    import os
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{os.getpid()}.pending")
    try:
        torch.save(data, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def perception_config(saved):
    from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig

    return SurroundPerceptionConfig(**{item.name: saved[item.name] for item in fields(SurroundPerceptionConfig)
                                       if item.name in saved})


def _load_map_head():
    from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
    from navsim.agents.meanfuser.vector_map_head import VectorMapHead
    from navsim.agents.surround_perception.surround_perception_agent import read_perception_checkpoint

    state, saved = read_perception_checkpoint(PERCEPTION, mmap=True)
    config = perception_config(saved)
    if config.map_use_meanfuser_settings:
        config = replace(config, **{name: getattr(MeanfuserConfig, name)
                                    for name in ("tf_d_model", "tf_d_ffn", "tf_num_head", "tf_dropout")})
    head = VectorMapHead(config)
    head.load_state_dict({key.removeprefix("map_head."): value for key, value in state.items()
                          if key.startswith("map_head.")}, strict=True)
    return head.requires_grad_(False).eval()


def _map_worker(rank, assignments, batch_size):
    configure()
    import torch

    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    head = _load_map_head().to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index, (split, name, tokens, identity) in enumerate(assignments[rank]):
            dest = AUX / "map_preds" / split / name
            if dest.exists():
                existing = read_shard(dest)
                if existing["tokens"] == tokens and existing["identity"] == identity:
                    continue
            source = read_shard(FROZEN_CACHE / split / name)
            if source["token"] != tokens:
                raise ValueError(f"Frozen map rows misaligned: {name}")
            columns = defaultdict(list)
            for block in source["bev_feature"].split(batch_size):
                predictions = head(block.to(device=device, dtype=torch.bfloat16))
                for key in MAP_KEYS:
                    columns[key].append(predictions[key].to(device="cpu", dtype=torch.float32))
            save_shard(dest, {"tokens": tokens, "identity": identity,
                              **{key: torch.cat(parts) for key, parts in columns.items()}})
            if index % 10 == 0:
                print(f"map rank {rank}: {index+1}/{len(assignments[rank])} shards", flush=True)


def build_maps(batch_size=64):
    import torch

    print(gpu_inventory(), flush=True)
    started = time.perf_counter()
    manifests = {split: frozen_manifest(split) for split in FRAMES}
    groups = {split: source_groups(manifest) for split, manifest in manifests.items()}
    identities = {split: manifest_identity(split) for split in FRAMES}
    work = [(split, name, tokens, identities[split])
            for split, shards in groups.items() for name, tokens in shards.items()]
    torch.multiprocessing.spawn(_map_worker, args=([work[i::4] for i in range(4)], batch_size), nprocs=4)
    for split, shards in groups.items():
        write_json(AUX / "map_preds" / split / "manifest.json", {
            **identities[split], "frames": FRAMES[split], "shards": list(shards), "inference": "bf16_autocast",
            "wall_seconds_all_splits": time.perf_counter() - started,
        })


def static_cells(semantics):
    blocks = np.asarray(semantics).reshape(GRID, 4, GRID, 4)
    static = np.isin(blocks, (0, 2, 4))
    forbidden = np.isin(blocks, (1, 3, 5, 6))
    return static.any(axis=(1, 3)) & ~forbidden.any(axis=(1, 3))


def oriented_cells(states, vehicles):
    """Rasterize the cell centers within each OBB's clipped bounding rectangle."""
    grid = np.zeros((GRID, GRID), dtype=bool)
    if not len(states):
        return grid
    x, y, heading, length, width = states.T
    hl = np.maximum(length * 0.5, np.where(vehicles, 0.0, 0.5))
    hw = np.maximum(width * 0.5, np.where(vehicles, 0.0, 0.5))
    c, s = np.cos(heading), np.sin(heading)
    rx = abs(c) * hl + abs(s) * hw
    ry = abs(s) * hl + abs(c) * hw
    lo_x = np.maximum(0, np.ceil(x - rx + 31.5)).astype(np.int64)
    lo_y = np.maximum(0, np.ceil(y - ry + 31.5)).astype(np.int64)
    hi_x = np.minimum(63, np.floor(x + rx + 31.5)).astype(np.int64)
    hi_y = np.minimum(63, np.floor(y + ry + 31.5)).astype(np.int64)
    i = lo_x[:, None, None] + np.arange(max(0, (hi_x - lo_x + 1).max()))[None, :, None]
    j = lo_y[:, None, None] + np.arange(max(0, (hi_y - lo_y + 1).max()))[None, None, :]
    dx, dy = i - 31.5 - x[:, None, None], j - 31.5 - y[:, None, None]
    cc, ss = c[:, None, None], s[:, None, None]
    inside = ((i <= hi_x[:, None, None]) & (j <= hi_y[:, None, None])
              & (abs(cc * dx + ss * dy) <= hl[:, None, None])
              & (abs(-ss * dx + cc * dy) <= hw[:, None, None]))
    grid[np.broadcast_to(i, inside.shape)[inside], np.broadcast_to(j, inside.shape)[inside]] = True
    fallback = (~inside.any(axis=(1, 2)) & (~vehicles | (np.minimum(length, width) < 1))
                & (abs(x) <= 32) & (abs(y) <= 32))
    containing = np.minimum(63, np.floor(states[fallback, :2] + 32).astype(np.int64))
    grid[containing[:, 0], containing[:, 1]] = True
    return grid


def _dynamic_boxes(frame):
    boxes = np.asarray(frame["anns"]["gt_boxes"], dtype=np.float64)
    names = np.asarray(frame["anns"]["gt_names"])
    return boxes[np.isin(names, DYNAMIC)], names[np.isin(names, DYNAMIC)] == "vehicle"


def dynamic_cells(current, future, boxes_by_token=None):
    from navsim.common.enums import BoundingBoxIndex as Box

    result = np.zeros((STEPS, GRID, GRID), dtype=bool)
    inverse = np.linalg.inv(np.asarray(current["ego2global"], dtype=np.float64))
    for step, frame in enumerate(future):
        boxes, vehicles = (_dynamic_boxes(frame) if boxes_by_token is None else boxes_by_token[frame["token"]])
        relative = inverse @ np.asarray(frame["ego2global"], dtype=np.float64)
        xyz = boxes[:, :3] @ relative[:3, :3].T + relative[:3, 3]
        yaw = boxes[:, Box.HEADING]
        heading = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1) @ relative[:2, :2].T
        states = np.column_stack((xyz[:, :2], np.arctan2(heading[:, 1], heading[:, 0]),
                                  boxes[:, Box.LENGTH], boxes[:, Box.WIDTH]))
        result[step] = oriented_cells(states, vehicles)
    return result


@lru_cache(maxsize=8)
def _road_rows(split, name):
    source = read_shard(FROZEN_CACHE / split / name)
    return source["token"], source["gt_drivable_packed"].numpy().copy(), source["gt_trajectory_mask"].numpy().copy()


def _initialize_masks(rows, maps, saved, identities):
    import cv2
    import torch
    from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig
    from navsim.agents.surround_perception.surround_perception_targets import SurroundBEVTargets
    from navsim.common import dataclasses

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dataclasses.NUPLAN_MAPS_ROOT = str(maps)
    global _ROWS, _BUILDER, _RISK_CONFIG, _IDENTITIES
    _ROWS = rows
    _IDENTITIES = identities
    _BUILDER = SurroundBEVTargets(perception_config(saved))
    _RISK_CONFIG = GaussianRiskFieldConfig()


def _log_masks(path):
    import torch
    from nuplan.common.actor_state.state_representation import StateSE2
    from navsim.agents.gaussian_risk_field.risk_dataset import linked_future
    from navsim.agents.surround_perception.dataset import map_for_location
    from navsim.common.dataclasses import Scene

    with path.open("rb") as stream:
        frames = pickle.load(stream)
    by_token = {frame["token"]: frame for frame in frames}
    selected = [(token, _ROWS[token]) for token in by_token if token in _ROWS]
    if not selected:
        return None
    split = selected[0][1][0]
    if any(row[0] != split for _, row in selected):
        raise ValueError(f"Split leakage within {path}")
    tokens = [token for token, _ in selected]
    identity = _IDENTITIES[split]
    dest = AUX / "supervision_masks" / split / f"{path.stem}.pt"
    if dest.exists():
        old = read_shard(dest)
        if old["tokens"] == tokens and old["identity"] == identity:
            return split, path.stem, tokens, old["summary"]

    boxes_by_token = {token: _dynamic_boxes(frame) for token, frame in by_token.items()}
    categories = Counter(str(name) for frame in frames for name in frame["anns"]["gt_names"])
    static = np.empty((len(tokens), GRID * GRID // 8), dtype=np.uint8)
    dynamic = np.empty((len(tokens), STEPS, GRID * GRID // 8), dtype=np.uint8)
    static_count = 0
    dynamic_count = np.zeros(STEPS, dtype=np.int64)
    for index, (token, (_, name, offset)) in enumerate(selected):
        frame = by_token[token]
        shard_tokens, road, valid = _road_rows(split, name)
        if shard_tokens[offset] != token:
            raise ValueError(f"Frozen supervision rows misaligned: {name}:{offset}")
        future = linked_future(frame, by_token, _RISK_CONFIG)
        if not np.array_equal(np.arange(STEPS) < len(future), valid[offset]):
            raise ValueError(f"Frozen future validity changed for {token}")
        road_mask = np.unpackbits(road[offset]).reshape(256, 256).astype(bool)
        pose = StateSE2(*Scene._build_ego_status(frame).ego_pose)
        semantic = _BUILDER._compute_bev_semantic_map(Scene._build_annotations(frame),
                                                      map_for_location(frame["map_location"]),
                                                      pose, road_mask=road_mask)
        mask = static_cells(semantic.numpy())
        agents = dynamic_cells(frame, future, boxes_by_token)
        static[index] = np.packbits(mask)
        dynamic[index] = np.packbits(agents.reshape(STEPS, -1), axis=-1)
        static_count += int(mask.sum())
        dynamic_count += agents.sum(axis=(1, 2))
    summary = {"categories": dict(categories), "static_cells": static_count, "dynamic_cells": dynamic_count.tolist()}
    save_shard(dest, {"identity": identity, "tokens": tokens, "summary": summary,
                      "static_packed": torch.from_numpy(static), "dynamic_packed": torch.from_numpy(dynamic)})
    return split, path.stem, tokens, summary


def build_masks(dataset_root=DATASET, workers=4):
    from navsim.agents.surround_perception.surround_perception_agent import read_perception_checkpoint

    if not 1 <= workers <= 4:
        raise ValueError("Mask multiprocessing requires 1–4 workers")
    started = time.perf_counter()
    maps = stage_maps(dataset_root / "maps")
    _, saved = read_perception_checkpoint(PERCEPTION, mmap=True)
    del _
    manifests = {split: frozen_manifest(split) for split in ("train", "val")}
    identities = {split: manifest_identity(split) for split in manifests}
    rows = {token: (split, name, offset) for split, manifest in manifests.items()
            for token, (name, offset) in zip(manifest["tokens"], manifest["index"])}
    paths = sorted((dataset_root / "navsim_logs/trainval").glob("*.pkl"))
    records = defaultdict(list)
    with ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=_initialize_masks,
                             initargs=(rows, maps, saved, identities)) as pool:
        for index, result in enumerate(pool.map(_log_masks, paths)):
            if result is not None:
                records[result[0]].append(result[1:])
            if index % 50 == 0:
                print(f"supervision: {index+1}/{len(paths)} logs, {time.perf_counter()-started:.1f}s", flush=True)
    for split, manifest in manifests.items():
        index = {}
        categories = Counter()
        static_count = 0
        dynamic_counts = [0] * STEPS
        for log, tokens, summary in records[split]:
            for row, token in enumerate(tokens):
                if token in index:
                    raise ValueError(f"Duplicate supervision token {token}")
                index[token] = [f"{log}.pt", row]
            categories.update(summary["categories"])
            static_count += summary["static_cells"]
            dynamic_counts = [a + b for a, b in zip(dynamic_counts, summary["dynamic_cells"])]
        if index.keys() != set(manifest["tokens"]) or len(records[split]) != LOGS[split]:
            raise ValueError(f"Incomplete supervision for {split}: {len(index)} frames, {len(records[split])} logs")
        if not all(categories[name] for name in DYNAMIC):
            raise ValueError(f"Missing expected dynamic categories for {split}: {categories}")
        write_json(AUX / "supervision_masks" / split / "manifest.json", {
            **identities[split], "frames": len(index), "logs": len(records[split]),
            "categories": dict(categories), "static_cells": static_count, "dynamic_cells_per_step": dynamic_counts,
            "wall_seconds_all_splits": time.perf_counter() - started, "index": index,
        })


def compute_residual_scales():
    manifest = frozen_manifest("train")
    if manifest["train_logs_count"] != LOGS["train"]:
        raise ValueError("Unexpected training log count")
    errors, masks = [], []
    times = DT * np.arange(1, STEPS + 1, dtype=np.float64)
    for name, tokens in source_groups(manifest).items():
        shard = read_shard(FROZEN_CACHE / "train" / name)
        if shard["token"] != tokens:
            raise ValueError(f"Frozen residual rows misaligned: {name}")
        cv = shard["ego_status"].numpy()[:, None, VELOCITY] * times[None, :, None]
        errors.append(np.linalg.norm(cv - shard["gt_trajectory"].numpy()[..., :2], axis=-1))
        masks.append(shard["gt_trajectory_mask"].numpy())
    errors, masks = np.concatenate(errors), np.concatenate(masks).astype(bool)
    stats = []
    for step, seconds in enumerate(times):
        residuals = errors[masks[:, step], step]
        quantiles = np.percentile(residuals, (50, 90, 95, 99))
        stats.append({"step": step + 1, "seconds": float(seconds), "valid_count": len(residuals),
                      "mean": float(residuals.mean()), **dict(zip(("p50", "p90", "p95", "p99"), quantiles.tolist()))})
    write_json(AUX / "cv_residual_p90_scales.json", {
        **manifest_identity("train"), "frames": len(errors), "logs": LOGS["train"], "velocity_indices": [4, 5],
        "scales_m": [row["p90"] for row in stats], "steps": stats,
    })
    print(f"CV P90 scales: {[row['p90'] for row in stats]}", flush=True)


def main():
    import argparse

    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("map", "masks", "scales"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--map-batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.part == "map":
        build_maps(args.map_batch_size)
    elif args.part == "masks":
        build_masks(workers=args.workers)
    else:
        compute_residual_scales()


if __name__ == "__main__":
    main()
