"""Build token-level OD view metadata for existing MeanFuser feature caches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pickle

import numpy as np
from PIL import Image
import yaml

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.meanfuser_features import MFTargetBuilder
from navsim.agents.meanfuser.od_camera_fov import CAMERA_CROPS, camera_projection, centers_in_view
from navsim.common.dataclasses import Scene


CONFIG = MeanfuserConfig()
CALIBRATION = ("rotation", "translation", "intrinsics", "distortion", "rectangles", "radius_sq")
BUILDER = MFTargetBuilder(CONFIG)


def read_log(task):
    log_file, token_paths, sensors = task
    with log_file.open("rb") as stream:
        frames = {frame["token"]: frame for frame in pickle.load(stream)}
    tokens = [path.name for path in token_paths]
    image_sizes = {}
    # Source images are fixed-resolution within a log; verify both ends of the selected samples.
    for name, _ in CAMERA_CROPS:
        for token in (tokens[0], tokens[-1]):
            photo = sensors / frames[token]["cams"][name.upper()]["data_path"]
            with Image.open(photo) as image:
                if image_sizes.setdefault(name, image.size) != image.size:
                    raise ValueError(f"Inconsistent image shape in {log_file.name}: {name}")
    boxes, valid, camera, features = [], [], [], []
    for token, token_path in zip(tokens, token_paths):
        frame = frames[token]
        states, labels = BUILDER._compute_agent_targets(Scene._build_annotations(frame))
        boxes.append(states.numpy())
        valid.append(labels.numpy())
        camera.append(camera_projection(frame["cams"], image_sizes))
        feature = token_path / "transfuser_feature.gz"
        if not feature.is_file() or not feature.stat().st_size:
            raise FileNotFoundError(feature)
        features.append(str(feature))
    calibration = tuple(map(np.stack, zip(*camera)))
    boxes, valid = np.stack(boxes), np.stack(valid)
    in_view = centers_in_view(boxes[..., :2], calibration, CONFIG.bev_bounds) & valid
    return {
        "tokens": np.array(tokens),
        "logs": np.repeat(log_file.stem, len(tokens)),
        "features": np.array(features),
        "boxes": boxes,
        "valid": valid,
        "in_view": in_view,
        **dict(zip(CALIBRATION, calibration)),
    }


def tasks_for_split(cache, logs, sensors, log_names, expected):
    for log in sorted(log_names):
        source = cache / log
        if not source.is_dir():
            continue
        tokens = sorted(path for path in source.iterdir() if path.name in expected)
        if tokens:
            yield logs / f"{log}.pkl", tokens, sensors


def write_index(pool, tasks, output):
    records = []
    for i, record in enumerate(pool.map(read_log, tasks), 1):
        records.append(record)
        if i % 50 == 0:
            print(f"{output.stem}: {i} logs indexed", flush=True)
    if not records:
        raise RuntimeError(f"No scenes for {output.stem}")
    data = {key: np.concatenate([record[key] for record in records]) for key in records[0]}
    unique = set(data["tokens"].tolist())
    if len(unique) != len(data["tokens"]):
        raise RuntimeError(f"Duplicate tokens in {output.stem}")
    np.savez_compressed(output, **data)
    print(f"{output.stem}: {len(unique)} frames, {data['valid'].sum()} GT, {data['in_view'].sum()} in-view", flush=True)
    return unique


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--navtest-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    base = Path("navsim/planning/script/config")
    scene_filters = base / "common/train_test_split/scene_filter"
    splits = yaml.safe_load((base / "training/default_train_val_test_log_split.yaml").read_text())
    official = yaml.safe_load((scene_filters / "navtrain.yaml").read_text())
    test_filter = yaml.safe_load((scene_filters / "navtest.yaml").read_text())
    trainval = set(official["tokens"])
    dataset = args.dataset.resolve()
    cache = args.cache.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        seen = set()
        for split in ("val", "train"):
            tasks = tasks_for_split(cache, dataset / "navsim_logs/trainval", dataset / "sensor_blobs/trainval",
                                    splits[f"{split}_logs"], trainval)
            tokens = write_index(pool, list(tasks), args.out / f"{split}.npz")
            if seen & tokens:
                raise RuntimeError("Overlapping train and validation tokens")
            seen |= tokens
        if seen != trainval:
            raise RuntimeError(f"Incomplete NAVSIM index: {len(trainval - seen)} missing tokens")
        # Keep all available navtest frames for selecting representative qualitative examples.
        expected_test = set(test_filter["tokens"])
        tasks = tasks_for_split(args.navtest_cache.resolve(), dataset / "navsim_logs/test",
                                dataset / "sensor_blobs/test", test_filter["log_names"], expected_test)
        write_index(pool, list(tasks), args.out / "navtest.npz")


if __name__ == "__main__":
    main()
