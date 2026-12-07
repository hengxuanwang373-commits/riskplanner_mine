"""Tests for paired Gaussian-risk injection at the MeanFuser ARM boundary."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from navsim.agents.gaussian_risk_field.explicit_risk_field import bev_cell_centers
from navsim.agents.gaussian_risk_field.meanfuser_risk_integration import InjectionConfig, MeanFuserRiskInjection
from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig
from navsim.agents.meanfuser.arm_model import ARMModel
from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import cumsum_traj, diff_traj


class AveragingARM:
    """Use the actual ARM delta input contract with a predictable reconstruction."""

    def __init__(self):
        self.calls = 0

    def __call__(self, proposals, encoder):
        self.calls += 1
        return {"trajectory": cumsum_traj(proposals["pred_diff_traj"].mean(dim=1))}


def make_inputs(batch=1):
    path = torch.zeros(batch, 8, 3)
    path[..., 0] = torch.arange(1, 9) * 1.2
    proposals = path[:, None].expand(-1, 8, -1, -1).clone()
    values = {"pred_trajectorys": proposals, "pred_diff_traj": diff_traj(proposals.flatten(0, 1))
              .reshape(batch, 8, 8, 4)}
    ego_velocity = torch.tensor([2.4, 0.0]).expand(batch, -1)
    return path, values, ego_velocity


def make_fields(config, batch, hazard=None):
    grid = bev_cell_centers(config.risk_grid_shape, config.bev_bounds)
    x, y = grid.unbind(dim=-1)
    density = 0.94 * torch.exp(-0.5 * (((x - 6.0) / 2.0).square() + ((y + 0.35) / 0.6).square()))
    static = torch.zeros(batch, 1, *density.shape)
    dynamic = torch.zeros(batch, 9, *density.shape)
    if hazard == "dynamic":
        dynamic[0, 1:] = density
    elif hazard == "static":
        static[0, 0] = density
    return {"risk_static": static, "risk_dynamic": dynamic, "risk_total": 1 - (1 - static) * (1 - dynamic)}


@pytest.mark.parametrize("field_value", [0.0, 0.04])
def test_safe_modes_are_bit_identical_and_do_not_reconstruct_arm(field_value):
    risk_config = GaussianRiskFieldConfig()
    injection = MeanFuserRiskInjection(InjectionConfig(), risk_config)
    baseline, proposals, velocity = make_inputs()
    fields = make_fields(risk_config, 1)
    for field in fields.values():
        field.fill_(field_value)
    arm = AveragingARM()
    with torch.inference_mode():
        first = injection(arm, {}, proposals, baseline, fields, velocity)
        second = injection(arm, {}, proposals, baseline, fields, velocity)
    assert arm.calls == 0
    assert not first["gated"].any()
    for mode, path in first["trajectories"].items():
        assert torch.equal(path, baseline)
        assert torch.equal(path, second["trajectories"][mode])


@pytest.mark.parametrize("hazard", ["dynamic", "static"])
def test_injection_reduces_hazard_with_smooth_heading_and_keeps_safe_neighbor(hazard):
    risk_config = GaussianRiskFieldConfig()
    config = replace(InjectionConfig(), dynamic_gate=0.55, static_gate=0.55, total_gate=0.65,
                     proposal_gate=0.55, refine_steps=6, refine_step_size=0.9)
    injection = MeanFuserRiskInjection(config, risk_config)
    baseline, proposals, velocity = make_inputs(2)
    original = {key: value.clone() for key, value in proposals.items()}
    arm = AveragingARM()
    with torch.inference_mode():
        fields = make_fields(risk_config, 2, hazard)
        result = injection(arm, {}, proposals, baseline, fields, velocity)
        repeated = injection(arm, {}, proposals, baseline, fields, velocity)
    assert result["gated"].tolist() == [True, False]
    assert result["conditioned_proposals"][0] == 8
    assert arm.calls == 2
    base_risk = result["risk_peaks"]["baseline"][0, 2]
    risk_channel = 0 if hazard == "dynamic" else 1
    for mode in ("pre_arm", "post_arm", "hybrid"):
        path = result["trajectories"][mode]
        assert torch.equal(path, repeated["trajectories"][mode])
        assert torch.equal(path[1], baseline[1])
        assert result["risk_peaks"][mode][0, 2] < base_risk
        assert result["risk_peaks"][mode][0, risk_channel] < result["risk_peaks"]["baseline"][0, risk_channel]
        assert torch.isfinite(path).all()
        xy = F.pad(path[0, :, :2], (0, 0, 1, 0))
        jerk = torch.diff(xy, n=3, dim=0).norm(dim=-1) / risk_config.dt ** 3
        assert jerk.max() <= config.max_jerk_increase + 1e-3
        assert path[0, :, 2].abs().max() <= config.max_heading_change + 1e-5
        segment = torch.diff(xy, dim=0)
        heading_error = path[0, :, 2] - torch.atan2(segment[:, 1], segment[:, 0])
        assert heading_error.abs().max() < 0.02
    for key, value in proposals.items():
        assert torch.equal(value, original[key])


def test_diff_traj_round_trip_and_real_arm_delta_shape():
    torch.manual_seed(41)
    _, proposals, _ = make_inputs(2)
    poses = proposals["pred_trajectorys"].clone()
    poses[..., 1] = torch.linspace(0, 1, 8)
    poses[..., 2] = torch.linspace(-torch.pi + 0.01, torch.pi - 0.01, 8)
    delta = diff_traj(poses.flatten(0, 1))
    torch.testing.assert_close(cumsum_traj(delta), poses.flatten(0, 1), atol=2e-6, rtol=1e-6)
    config = MeanfuserConfig(tf_d_model=32, tf_num_head=4, tf_d_ffn=64, num_proposals=8)
    arm = ARMModel(config).eval()
    with torch.no_grad():
        output = arm({"pred_diff_traj": delta.reshape(2, 8, 8, 4)},
                     {"context_query": torch.randn(2, 30, 32)})
    assert output["trajectory"].shape == (2, 8, 3)
    assert torch.isfinite(output["trajectory"]).all()
    torch.testing.assert_close(cumsum_traj(output["diff_trajectory"]), output["trajectory"])


def test_production_checkpoints_are_loaded_and_frozen():
    from tools.evaluate_meanfuser_risk_pdms import input_hashes, load_models

    hashes = input_hashes()
    model, risk_model, perception_sha, epoch09_weights = load_models(torch.device("cpu"))
    assert not model.training and not risk_model.training and not risk_model.perception.training
    assert all(not weight.requires_grad for weight in risk_model.parameters())
    assert model._config.noise_type == "multi_gaussian"
    assert model._config.num_proposals == 8 and model._config.num_sample_steps == 1
    height, width = risk_model.config.risk_grid_shape
    channels = risk_model.perception.config.bev_features_channels
    explicit_field = risk_model.explicit_risk_field
    outputs = {
        "od_boxes": torch.zeros(1, 2, 5),
        "od_exist_logits": torch.zeros(1, 2),
        "od_center_scale": torch.ones(1, 2, 2),
        "bev_semantic_logits": torch.zeros(1, 7, height, width),
    }
    # Run the learned field with the same key layout as frozen perception.
    with torch.no_grad():
        explicit = explicit_field(outputs)
        read = risk_model.read_risk_head(torch.zeros(1, channels, 16, 16), explicit, explicit_field.grid_xy)
    assert read["risk_total"].shape == (1, 9, height, width)
    assert torch.isfinite(read["risk_total"]).all()
    assert risk_model.perception_checksum() == perception_sha
    assert all(torch.equal(risk_model.state_dict()[name], value) for name, value in epoch09_weights.items())
    assert hashes == input_hashes()
