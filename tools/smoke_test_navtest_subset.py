"""Run the official MeanFuser checkpoint on one readable local navtest scene."""

import os
from pathlib import Path
from unittest.mock import patch

from hydra.utils import instantiate
from omegaconf import OmegaConf
import timm
import torch

from navsim.agents.meanfuser.meanfuser_features import MFFeatureBuilder
from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    config_root = root / "navsim/planning/script/config/common"
    agent_config = OmegaConf.load(config_root / "agent/meanfuser_agent.yaml")
    config = instantiate(agent_config.config)
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    checkpoint_path = root / "exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt"
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    create_model = timm.create_model

    def create_backbone(*args, **kwargs):
        # The complete checkpoint supplies all backbone parameters.
        return create_model(*args, **{**kwargs, "pretrained": False})

    with patch.object(timm, "create_model", create_backbone):
        model = MeanfuserModel(config)
    prefix = "agent.meanfuser_model."
    model.load_state_dict(
        {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)},
        strict=True,
    )
    del state
    model = model.to(device).eval()
    print(f"Loaded checkpoint on {torch.cuda.get_device_name(device)}", flush=True)

    subset = root / "exp/navtest_subset"
    scene_filter = instantiate(
        OmegaConf.load(config_root / "train_test_split/scene_filter/navtest.yaml")
    )
    sensors = SensorConfig.build_no_sensors()
    sensors.cam_l0 = sensors.cam_f0 = sensors.cam_r0 = [3]
    sensors.lidar_pc = [3]
    loader = SceneLoader(
        data_path=subset / "navsim_logs/test",
        sensor_blobs_path=subset / "sensor_blobs/test",
        scene_filter=scene_filter,
        sensor_config=sensors,
    )
    builder = MFFeatureBuilder(config)
    for token in loader.tokens:
        try:
            agent_input = loader.get_agent_input_from_token(token)
        except FileNotFoundError:
            # The staged subset stores only selected frames from the log.
            continue

        features = builder.compute_features(agent_input)
        batch = {
            key: [tensor.unsqueeze(0).to(device) for tensor in value]
            if isinstance(value, list)
            else value.unsqueeze(0).to(device)
            for key, value in features.items()
        }
        with torch.inference_mode():
            trajectory = model(batch, {"trajectory": None})["trajectory"]
        if trajectory.shape != (1, 8, 3) or not torch.isfinite(trajectory).all().item():
            raise RuntimeError(f"Invalid trajectory for {token}: {trajectory.shape}")
        print(f"PASS token={token} trajectory_shape={tuple(trajectory.shape)}")
        return

    raise RuntimeError(f"No scene had all required sensors among {len(loader)} navtest tokens")


if __name__ == "__main__":
    main()
