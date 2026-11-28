"""Audit NAVSIM camera geometry and counts, with optional standalone model inference."""

import argparse
from dataclasses import replace
import json
import pickle
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from navsim.agents.surround_perception.dataset import SurroundDataset
from navsim.agents.surround_perception.surround_perception_agent import SurroundPerceptionAgent
from navsim.agents.surround_perception.surround_perception_config import CAMERAS, SurroundPerceptionConfig
from navsim.agents.surround_perception.surround_perception_features import SurroundFeatureBuilder
from navsim.agents.surround_perception.visualization import bev_panel, camera_coverage, camera_panel
from navsim.common.dataclasses import Cameras


def survey_rigs(log_paths, sensor_path, config):
    """Group the first readable frame of each log by calibration and audit each distinct rig."""
    builder = SurroundFeatureBuilder(replace(config, camera_names=CAMERAS))
    rigs, unreadable = {}, []
    fields = ("sensor2lidar_rotation", "sensor2lidar_translation", "cam_intrinsic", "distortion")
    for path in log_paths:
        with path.open("rb") as stream:
            frames = pickle.load(stream)
        frame = next((item for item in frames if all(
            (sensor_path / item["cams"][name.upper()]["data_path"]).is_file() for name in CAMERAS
        )), None)
        if frame is None:
            unreadable.append(path.stem)
            continue
        signature = (np.asarray(frame["lidar2ego"]).tobytes(), *(
            np.asarray(frame["cams"][name.upper()][key]).tobytes() for name in CAMERAS for key in fields
        ))
        if signature not in rigs:
            cameras = Cameras.from_camera_dict(sensor_path, frame["cams"], CAMERAS)
            features = builder.from_cameras(cameras, np.asarray(frame["lidar2ego"]))
            result = camera_coverage({key: value[None] for key, value in features.items()}, config.camera_names)
            rigs[signature] = {"example_token": frame["token"], "logs": [], **result}
        rigs[signature]["logs"].append(path.stem)
    return {"rigs": list(rigs.values()), "unreadable_logs": unreadable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="mini")
    parser.add_argument("--log")
    parser.add_argument("--token")
    parser.add_argument("--stride", type=int, default=60)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--survey-rigs", action="store_true", help="Audit a readable frame from each log")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = SurroundPerceptionConfig()
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = replace(config, **saved["config"])
    root = args.dataset_root
    log_root = root / "navsim_logs" / args.split
    paths = [log_root / f"{args.log}.pkl"] if args.log else sorted(log_root.glob("*.pkl"))
    sensor_path = root / "sensor_blobs" / args.split
    if args.survey_rigs:
        rigs = survey_rigs(paths, sensor_path, config)
        (args.output / "camera_rigs.json").write_text(json.dumps(rigs, indent=2) + "\n")
    dataset = SurroundDataset(paths, sensor_path, config,
                              stride=1 if args.token else args.stride, limit=None if args.token else args.limit,
                              readable_only=True, enforce_capacity=False, cache=True)
    index = next(i for i, frame in enumerate(dataset.frames) if frame["token"] == args.token) if args.token else 0
    feature, target = dataset[index]
    report = camera_panel(dataset, index, target, args.output / "camera_mosaic.png")
    if not args.token:
        counts = torch.stack([dataset[i][1]["target_counts"] for i in range(len(dataset))]).numpy()
        report["frames"] = len(dataset)
        report["logs"] = len({frame["log_name"] for frame in dataset.frames})
        report["counts"] = {
            key: dict(zip(("p50", "p95", "p99", "max"), np.percentile(values, (50, 95, 99, 100)).tolist()))
            for key, values in zip(("od_full", "od_visible", "map_full", "map_visible"), counts.T)
        }
    if args.checkpoint:
        agent = SurroundPerceptionAgent(config, args.checkpoint)
        agent.initialize()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        agent.to(device).eval()
        features = {name: value.unsqueeze(0) for name, value in feature.items()}
        with torch.inference_mode():
            predictions = agent({name: value.to(device) for name, value in features.items()})
        bev_panel(features, target, {key: value.cpu() for key, value in predictions.items()},
                  config.bev_bounds, args.output / "bev_predictions.png")
        report["shapes"] = agent.model.shape_report
    (args.output / "camera_and_targets.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
