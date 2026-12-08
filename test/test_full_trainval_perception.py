"""CPU checks for full trainval perception continuation."""

from dataclasses import replace
import math
import os
from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest
from shapely.geometry import LineString
import torch

from navsim.agents.surround_perception import surround_perception_targets
from navsim.agents.surround_perception.dataset import SurroundDataset
from navsim.agents.surround_perception.heatmap_training import joint_heatmap_optimizer
from navsim.agents.surround_perception.surround_perception_agent import SurroundPerceptionAgent
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig
from navsim.agents.surround_perception.surround_perception_targets import SurroundTargetBuilder


ROOT = Path(__file__).resolve().parents[1]
DAY = ROOT / "logs" / "1207"
LAUNCHER = ROOT / "scripts/training/run_surround_perception_cam6_full_trainval_8gpu.sh"


@pytest.fixture(scope="module")
def full_config():
    config_dir = ROOT / "navsim/planning/script/config/training"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="surround_perception_cam6_full_trainval")
    overrides = {**OmegaConf.to_container(cfg.warm_start_model, resolve=True),
                 **OmegaConf.to_container(cfg.model, resolve=True)}
    return cfg, replace(SurroundPerceptionConfig(), **overrides)


@pytest.fixture
def scratch():
    tmp = DAY / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="perception-test-", dir=tmp) as path:
        yield Path(path)


def test_dense_targets_keep_nearest_and_preserve_visibility(monkeypatch):
    config = SurroundPerceptionConfig(use_bev_semantic=False)
    builder = SurroundTargetBuilder(config)
    monkeypatch.setattr(surround_perception_targets, "visible", lambda points, _: points[..., 1] >= 0)
    monkeypatch.setattr(builder.bev, "_drivable_area", lambda *_: None)
    near_boxes = [(6., index / 10) for index in range(62, -1, -1)]
    box_xy = [(1., 31.), (0., -20.), *near_boxes, (0., 20.)]
    near_lines = [LineString([(x, 0), (x, 1)]) for x in range(31, 0, -1)]
    # The first tied line ends near ego despite starting far away.
    lines = [LineString([(0, 40), (1, 40)]), LineString([(0, -60), (0, -32)]),
             *near_lines, LineString([(0, 32), (0, 33)])]

    def targets(box_centers, map_lines, enforce_capacity):
        annotations = SimpleNamespace(
            boxes=np.array([[x, y, 0, 4, 2, 1, 0] for x, y in box_centers]),
            names=["vehicle"] * len(box_centers),
        )
        monkeypatch.setattr(builder.bev, "_road_boundary_polylines", lambda *_, **__: map_lines)
        return builder.from_frame(annotations, (0., 0., 0.), None, {}, enforce_capacity=enforce_capacity)

    raw = targets(box_xy, lines, False)
    dense = targets(box_xy, lines, True)
    od_order = [*range(64, 1, -1), 1]
    map_order = [*range(32, 1, -1), 1]
    for key in ("agent_states", "agent_visible_mask"):
        torch.testing.assert_close(dense[key], raw[key][od_order])
    for key in ("road_boundary_points", "road_boundary_point_visible_mask"):
        torch.testing.assert_close(dense[key], raw[key][map_order])
    assert dense["agent_labels"].all() and dense["road_boundary_valid_mask"].all()
    assert raw["target_counts"].tolist() == [66, 65, 34, 33]
    torch.testing.assert_close(dense["target_counts"], raw["target_counts"])

    for trim in (0, 1):
        num_boxes = config.num_bounding_boxes - trim
        num_lines = config.road_boundary_max_instances - trim
        padded = targets(box_xy[:num_boxes], lines[:num_lines], True)
        for key in ("agent_states", "agent_visible_mask"):
            torch.testing.assert_close(padded[key][:num_boxes], raw[key][:num_boxes])
        for key in ("road_boundary_points", "road_boundary_point_visible_mask"):
            torch.testing.assert_close(padded[key][:num_lines], raw[key][:num_lines])
        assert padded["agent_labels"].sum() == num_boxes
        assert padded["road_boundary_valid_mask"].sum() == num_lines


def test_readable_dataset_skips_incomplete_cameras(scratch):
    config = SurroundPerceptionConfig()
    Image.new("RGB", (4, 4)).save(scratch / "camera.jpg")
    (scratch / "directory.jpg").mkdir()
    cameras = {name.upper(): {"data_path": "camera.jpg"} for name in config.camera_names}
    first = config.camera_names[0].upper()
    frames = [
        {"token": "no-cameras"},
        {"token": "missing-camera", "cams": {key: value for key, value in cameras.items() if key != first}},
        {"token": "missing-path", "cams": {**cameras, first: {}}},
        {"token": "empty-path", "cams": {**cameras, first: {"data_path": ""}}},
        {"token": "missing-file", "cams": {**cameras, first: {"data_path": "missing.jpg"}}},
        {"token": "directory-path", "cams": {**cameras, first: {"data_path": "directory.jpg"}}},
        {"token": "readable", "cams": cameras},
    ]
    log = scratch / "log.pkl"
    with log.open("wb") as stream:
        pickle.dump(frames, stream)
    dataset = SurroundDataset([log], scratch, config, limit=1, readable_only=True)
    assert len(dataset) == 1
    assert dataset.frames[0]["token"] == "readable"
    assert dataset.skipped_missing == len(frames) - 1


def test_joint_optimizer_groups_and_step_schedule(full_config):
    _, config = full_config
    # Use distinct decay values to check the scale override independently of the production defaults.
    config = replace(config, weight_decay=.02, scale_weight_decay=.03)
    model = SurroundPerceptionAgent(config, initialize_image=False).model.requires_grad_(False)
    steps_per_epoch, total_steps = 4, 32
    result = joint_heatmap_optimizer(model, steps_per_epoch, total_steps, config)
    optimizer = result["optimizer"]
    scheduler = result["lr_scheduler"]["scheduler"]
    assert isinstance(optimizer, torch.optim.AdamW)
    assert result["lr_scheduler"]["interval"] == "step"

    expected = {
        "resnet34": ("backbone.image_encoder.", 2e-5, .02),
        "fusion": ("backbone.", 4e-5, .02),
        "bev_encoder": ("bev_encoder.", 4e-5, .02),
        "od_scale": ("od_head.center_scale.", 4e-5, .03),
        "map_scale": ("map_head.scale.", 4e-5, .03),
        "od_head": ("od_head.", 1e-4, .02),
        "semantic_head": ("semantic_head.", 1e-4, .02),
        "map_head": ("map_head.", 1e-4, .02),
    }
    assert {group["name"] for group in optimizer.param_groups} == expected.keys()
    name_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    assigned = []
    for group in optimizer.param_groups:
        prefix, peak, decay = expected[group["name"]]
        assert group["initial_lr"] == peak
        assert group["weight_decay"] == decay
        assert group["params"]
        for parameter in group["params"]:
            assert parameter.requires_grad
            name = name_by_id[id(parameter)]
            longest_prefix = max((rule[0] for rule in expected.values() if name.startswith(rule[0])), key=len)
            assert prefix == longest_prefix
            assigned.append(id(parameter))
    assert len(assigned) == len(set(assigned)) == len(name_by_id)
    assert set(assigned) == name_by_id.keys()

    rates = []
    for _ in range(total_steps + 1):
        rates.append(dict(zip((group["name"] for group in optimizer.param_groups), scheduler.get_last_lr())))
        optimizer.step()
        scheduler.step()
    for group, (_, peak, _) in expected.items():
        warmup = [rates[step][group] for step in range(steps_per_epoch)]
        assert warmup == pytest.approx([peak * fraction for fraction in (.25, .5, .75, 1.)])
        cosine = [rates[step][group] for step in range(steps_per_epoch, total_steps)]
        assert all(left > right for left, right in zip([peak, *cosine], cosine))
        assert cosine[0] == pytest.approx(5e-6 + (peak - 5e-6) * (1 + math.cos(math.pi / 28)) / 2)
        assert cosine[13] == pytest.approx((peak + 5e-6) / 2)
        assert cosine[-1] == rates[-1][group] == pytest.approx(5e-6)


def test_full_trainval_checkpoint_loads_strictly(full_config):
    cfg, config = full_config
    assert cfg.split == "full_trainval" and cfg.readable_only
    assert cfg.save_every_epoch and not cfg.staged_heatmap_finetune and not cfg.legacy_bce_warm_start
    assert (cfg.batch_size, cfg.num_workers, cfg.trainer.devices, cfg.trainer.max_epochs) == (16, 4, 8, 8)
    assert config.use_heatmap_od and not config.nll_warmup and config.lr_warmup_epochs == 1
    checkpoint = ROOT / cfg.warm_start_checkpoint
    if not checkpoint.is_file():
        pytest.skip(f"Requires the real epoch05 checkpoint at {checkpoint}")
    agent = SurroundPerceptionAgent(config, checkpoint, legacy_bce_warm_start=cfg.legacy_bce_warm_start)
    with patch.object(agent.model, "load_state_dict", wraps=agent.model.load_state_dict) as load:
        agent.initialize()
    load.assert_called_once()
    assert load.call_args.kwargs == {"strict": True}
    assert load.call_args.args[0].keys() == agent.model.state_dict().keys()
    assert agent.heatmap_warm_start_report is None


def test_launcher_syntax_and_runtime_paths(scratch):
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    assert os.access(LAUNCHER, os.X_OK)
    output = scratch / "output"
    keys = (
        "RISKPLANNER_LOG_DATE", "TMPDIR", "TMP", "TEMP", "PYTHONDONTWRITEBYTECODE", "GDAL_PAM_ENABLED",
        "CUDA_VISIBLE_DEVICES", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR", "MPLCONFIGDIR", "TORCH_HOME", "CUDA_CACHE_PATH", "PYTHONPYCACHEPREFIX",
    )
    # Capture the launcher environment and command without starting a training process.
    capture = ('exec() { printf "%s\\n" ' + " ".join(f'"${key}"' for key in keys)
               + ' "$@"; }; launcher="$1"; shift; source "$launcher"')
    result = subprocess.run(
        ["bash", "-c", capture, "launcher-test", str(LAUNCHER)],
        env={**os.environ, "LOG_DATE": "1207", "GPUS": "0,2,3", "OUTPUT_DIR": str(output)},
        capture_output=True, text=True, check=True,
    )
    lines = result.stdout.splitlines()
    env = dict(zip(keys, lines[:len(keys)]))
    assert env["RISKPLANNER_LOG_DATE"] == "1207"
    assert env["TMPDIR"] == env["TMP"] == env["TEMP"] == str(DAY / "tmp")
    assert len(env["TMPDIR"]) < 60
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and env["GDAL_PAM_ENABLED"] == "NO"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,2,3"
    runtime = DAY / "rt" / "perception"
    for key in keys[7:]:
        assert runtime in Path(env[key]).resolve().parents
    python = "/root/miniconda3/envs/riskplanner/bin/python"
    assert lines[len(keys):] == [
        python, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=3",
        "--log-dir", str(runtime / "torchrun"), "--no-python", python, "-B", "-m",
        "navsim.planning.script.run_surround_perception", "--config-name",
        "surround_perception_cam6_full_trainval", f"output_dir={output}", "trainer.devices=3",
    ]
