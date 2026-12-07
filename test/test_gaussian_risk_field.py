"""Unit tests for calibrated risk, temporal targets and differentiable planning."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch
from torch import nn

from navsim.agents.gaussian_risk_field import (
    ExplicitGaussianRiskField, FrozenPerceptionGaussianRiskModel, GaussianRiskFieldConfig,
    RiskInformedTrajectoryHead, query_point_risk,
)
from navsim.agents.gaussian_risk_field.explicit_risk_field import (
    _fallback_postprocess, bev_cell_centers, box_covariance, gaussian_noisy_or, inverse_covariance,
    postprocess_od_predictions,
)
from navsim.agents.gaussian_risk_field.risk_dataset import future_targets, linked_future
from navsim.agents.gaussian_risk_field.risk_losses_and_metrics import GaussianRiskLoss, GaussianRiskMetrics


@pytest.fixture(scope="module", autouse=True)
def fewer_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def config():
    return GaussianRiskFieldConfig(risk_grid_shape=(32, 32), d_model=16, num_heads=4, horizon_steps=3)


def _predictions(labels):
    batch = labels.shape[0]
    shape = labels.shape[-2:]
    logits = torch.full((batch, 7, *shape), -50.)
    logits.scatter_(1, labels[:, None], 50.)
    boxes = torch.tensor([[5., 0., 0.2, 4.0, 2.0], [5.5, 0., 0., 4.0, 2.0], [17., 0., 0., 4.0, 2.0]])
    return {"bev_semantic_logits": logits, "od_boxes": boxes[None].expand(batch, -1, -1),
            "od_exist_logits": torch.tensor([[3., 2., 3.]]).expand(batch, -1),
            "od_center_scale": torch.full((batch, 3, 2), 0.5)}


def test_query_point_exact_xy_alignment():
    bounds = (-32., -32., 32., 32.)
    # Two different resolutions make a transposition fail in both index and value.
    # Chosen cell counts place x=12 and y=-5 exactly on cell centers.
    height, width = 8, 32
    row, col = 5, 13
    grid = torch.arange(height * width, dtype=torch.float32).view(1, 1, height, width)
    point = torch.tensor([[[12., -5.]]], requires_grad=True)
    for higher_order in (False, True):
        sampled = query_point_risk(grid, point, bounds, higher_order=higher_order)
        assert sampled.item() == grid[0, 0, row, col].item()
        derivative, = torch.autograd.grad(sampled.sum(), point)
        torch.testing.assert_close(derivative, torch.tensor([[[4.0, 0.5]]]))
    torch.testing.assert_close(bev_cell_centers((height, width), bounds)[row, col], point.detach()[0, 0])


def test_covariance_is_spd_and_laplace_scale_expands_risk(config):
    box = torch.tensor([[[[0., 0., torch.pi / 3, 4., 2.]]]])
    narrow = torch.tensor([[[[0.3, 0.7]]]])
    broad = narrow * 2
    with torch.autocast("cpu", dtype=torch.bfloat16):
        body = box_covariance(box, None, config)
        covariance = box_covariance(box, narrow, config)
        expanded = box_covariance(box, broad, config)
        inverse = inverse_covariance(covariance)
    assert inverse.dtype == covariance.dtype == torch.float32
    expected = torch.diag_embed(2.0 * narrow.square())
    torch.testing.assert_close(covariance - body, expected)
    assert covariance[0, 0, 0, 0, 1] > 0
    assert torch.linalg.eigvalsh(covariance).min() > 0
    torch.testing.assert_close(covariance @ inverse, torch.eye(2).expand_as(inverse))
    points = torch.tensor([[2.5, -1.0], [-1.0, 2.0], [0.0, 0.0]])
    weights = torch.full((1, 1, 1), .8)
    r_narrow = gaussian_noisy_or(points, box[..., :2], inverse, weights)
    r_expanded = gaussian_noisy_or(points, box[..., :2], inverse_covariance(expanded), weights)
    assert torch.all(r_expanded[..., :2] > r_narrow[..., :2])
    torch.testing.assert_close(r_expanded[..., 2], r_narrow[..., 2])


def test_static_semantics_exclude_vehicles_and_pedestrians(config):
    explicit = ExplicitGaussianRiskField(config)
    labels = torch.arange(7)[:, None, None].expand(-1, 32, 32)
    risk = explicit(_predictions(labels))
    assert torch.all(risk["static_prior"][[0, 2, 4]] > .999)
    assert torch.all(risk["static_prior"][[1, 3, 5, 6]] < 1e-6)
    assert torch.all(risk["vru_prior"][6] > .999)
    assert torch.all(risk["vru_prior"][:6] < 1e-6)
    mixed = torch.ones((1, 32, 32), dtype=torch.long)
    mixed[:, :16] = 2
    mixed[:, 24:28, 16:20] = 5
    prior = explicit(_predictions(mixed))["static_prior"]
    assert 0 < prior[0, 0, 16, 16] < prior[0, 0, 15, 16] < 1
    assert prior[0, 0, 26, 18] < 1e-4


def test_calibration_file_and_fallback_match(config, tmp_path):
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps({"od": {"full_fit": {
        "platt_a": 0.8, "platt_b": -0.1, "laplace_alpha": 1.2,
        "laplace_alpha_le_15m": 0.8, "laplace_alpha_gt_15m": 1.6, "nms_radius_m": 1.1,
    }}}))
    config = replace(config, calibration_json=str(calibration_path), platt_b=0.25)
    explicit = ExplicitGaussianRiskField(config)
    inputs = _predictions(torch.ones((2, 32, 32), dtype=torch.long))
    od = explicit(inputs)["od_post"]
    torch.testing.assert_close(od["od_probs"], (.8 * inputs["od_exist_logits"] + .25).sigmoid())
    torch.testing.assert_close(od["od_calibrated_scale"][0, :, 0], torch.tensor([.4, .4, .8]))
    assert od["od_nms_keep_mask"][0].tolist() == [True, False, True]
    identity = replace(config, calibration_overrides={"platt_a": 1.0})
    assert identity.od_calibration()["platt_a"] == 1.0
    if postprocess_od_predictions is not None:
        kwargs = dict(nms_radius=1.1, score_threshold=.05, use_distance_bins=True, min_scale=.3, max_scale=10.)
        fallback = _fallback_postprocess(inputs, explicit.calibration, **kwargs)
        for name in fallback:
            torch.testing.assert_close(fallback[name], od[name])


class TinyPerception(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 4, 1)
        self.bn = nn.BatchNorm2d(4)
        self.semantic = nn.Conv2d(4, 7, 1)

    def forward(self, features, *, calibrate_od, predict_bev_semantic):
        assert not calibrate_od and predict_bev_semantic
        bev = self.bn(self.conv(features["mock_bev"]))
        labels = torch.ones((len(bev), 16, 16), device=bev.device, dtype=torch.long)
        outputs = _predictions(labels)
        outputs["bev_semantic_logits"] = self.semantic(bev)
        outputs["bev_feature"] = bev
        return outputs


def _batch(config, mask=True):
    batch, steps = 2, config.horizon_steps
    features = {"mock_bev": torch.randn(batch, 2, 8, 8), "ego_status": torch.zeros(batch, 8)}
    gt = torch.tensor([[5., 0., 0.2, 4.0, 2.0], [0., 0., 0., 0., 0.]]).expand(batch, -1, -1).clone()
    valid = torch.tensor([[True, False]]).expand(batch, -1).clone()
    future = gt[:, None].expand(-1, steps, -1, -1).clone()
    trajectory = torch.zeros(batch, steps, 3)
    trajectory[..., 0] = torch.arange(1, steps + 1)
    targets = {"agent_states": gt, "agent_labels": valid, "agent_visible_mask": valid,
               "bev_semantic_map": torch.ones((batch, 16, 16), dtype=torch.uint8),
               "gt_drivable_mask": torch.ones((batch, 16, 16), dtype=torch.bool),
               "future_agent_boxes": future, "future_agent_valid": valid[:, None].expand(-1, steps, -1) & mask,
               "matched_gt_future_xy": future[..., :2].transpose(1, 2),
               "matched_gt_future_mask": valid[..., None].expand(-1, -1, steps) & mask,
               "gt_trajectory": trajectory, "gt_trajectory_mask": torch.full((batch, steps), mask)}
    return features, targets


def test_frozen_perception_unchanged_after_training_step(config):
    torch.manual_seed(5)
    model = FrozenPerceptionGaussianRiskModel(config, TinyPerception(), bev_channels=4).train()
    assert not any(p.requires_grad for p in model.perception.parameters())
    assert not any(module.training for module in model.perception.modules())
    before = model.perception_checksum()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    features, targets = _batch(config)
    outputs = model(features)
    assert outputs["risk_total"].shape == (2, 4, 32, 32)
    assert outputs["traj_proposals"].shape == (2, 8, 3, 3)
    objective, pieces = GaussianRiskLoss(config)(outputs, targets)
    assert all(torch.isfinite(value) for value in pieces.values())
    objective.backward()
    for name, submodule in model.named_children():
        grads = [parameter.grad for parameter in submodule.parameters()]
        if name in ("read_risk_head", "traj_head"):
            assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
            assert any(torch.count_nonzero(grad) for grad in grads)
        else:
            assert all(grad is None for grad in grads)
    optimizer.step()
    assert before == model.perception_checksum()


@pytest.mark.parametrize("mixed_precision", [False, True])
def test_read_refinement_reduces_risk_with_finite_gradients(config, mixed_precision):
    config = replace(config, risk_grid_shape=(128, 128), refine_smooth_weight=0.01)
    planner = RiskInformedTrajectoryHead(config, bev_channels=4).train()
    field_xy = bev_cell_centers(config.risk_grid_shape, config.bev_bounds)
    path = torch.tensor([[[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [6.0, 0.0, 0.0]]], requires_grad=True)
    obstacle = torch.tensor([4.0, 0.0])
    dist_sq = (field_xy - obstacle).square().sum(dim=-1)
    cell_risk = .75 * torch.exp(-dist_sq / 2)
    risk_map = cell_risk.expand(1, config.horizon_steps + 1, -1, -1).clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed_precision):
        refined = planner.refine_trajectories(risk_map, path)
        before = planner.query_trajectory_risk(risk_map, path).mean()
        after = planner.query_trajectory_risk(risk_map, refined).mean()
        loss = after + refined.square().mean()
    assert after < before - 1e-3
    torch.testing.assert_close(refined[..., 2], path[..., 2])
    assert (refined[..., :2] - path[..., :2]).norm(dim=-1).max() <= config.max_refine_shift_m
    loss.backward()
    assert torch.isfinite(path.grad).all() and torch.count_nonzero(path.grad)
    assert torch.isfinite(risk_map.grad).all() and torch.count_nonzero(risk_map.grad)
    with torch.inference_mode():
        evaluation = planner.eval().refine_trajectories(risk_map.clone(), path.clone())
        torch.testing.assert_close(evaluation, refined.detach())


def test_masked_losses_and_metrics(config):
    model = FrozenPerceptionGaussianRiskModel(config, TinyPerception(), bev_channels=4).eval()
    features, targets = _batch(config, mask=False)
    targets["agent_labels"].zero_()
    targets["agent_visible_mask"].zero_()
    loss_fn = GaussianRiskLoss(config)
    with torch.no_grad():
        outputs = model(features)
        risk_gt = loss_fn.make_targets(targets)
        loss, pieces = loss_fn(outputs, targets, risk_gt)
        assert torch.isfinite(loss)
        for name in ("motion", "demo", "ranking", "smooth", "traj_wta", "traj_refined", "mode"):
            assert pieces[name].item() == 0.
        metrics = GaussianRiskMetrics(config)
        metrics.update(outputs, targets, risk_gt)
        results = metrics.compute()
    assert results["val/frames"] == 2 and results["val/full_horizon_frames"] == 0
    assert all(np.isfinite(value) for value in results.values())


def test_future_linkage_relative_pose_and_tracks(config):
    def frame(token, next_token, timestamp, position, yaw, box, tracks):
        cosine, sine = np.cos(yaw), np.sin(yaw)
        ego = np.array([[cosine, -sine, 0, position[0]], [sine, cosine, 0, position[1]],
                        [0, 0, 1, 0], [0, 0, 0, 1]])
        return {"log_name": "log", "token": token, "sample_next": next_token, "timestamp": timestamp,
                "ego2global": ego,
                "anns": {"gt_boxes": np.array(box), "gt_names": ["vehicle"] * len(box), "track_tokens": tracks}}

    current = frame("a", "c", 1_000_000, (10., 0.), np.pi / 2, [[4., 0., 0., 4., 2., 1., 0.]], ["same"])
    future = frame("c", "d", 1_500_000, (10., 1.), np.pi / 2,
                   [[9., 1., 0., 4., 2., 1., 0.], [4., 1., 0., 4., 2., 1., np.pi / 4]], ["new", "same"])
    gap = frame("d", None, 2_250_000, (10., 2.), 0., [[99., 1., 0., 4., 2., 1., 0.]], ["same"])
    linked = linked_future(current, {f["token"]: f for f in (current, future, gap)}, config)
    assert [item["token"] for item in linked] == ["c"]
    targets = future_targets(current, linked, config, 2)
    assert targets["gt_trajectory_mask"].tolist() == [True, False, False]
    torch.testing.assert_close(targets["gt_trajectory"][0], torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(targets["future_agent_boxes"][0, 1], torch.tensor([5., 1., torch.pi / 4, 4., 2.]))
    torch.testing.assert_close(targets["matched_gt_future_xy"][0, 0], torch.tensor([5., 1.]))
    assert targets["matched_gt_future_mask"].tolist() == [[True, False, False], [False, False, False]]


def test_runtime_temp_and_cache_are_repo_local(tmp_path):
    logs = Path(__file__).resolve().parents[1] / "logs"
    temp = Path(os.environ["TMPDIR"]).resolve()
    runtimes = [logs / day / "runtime" for day in ("1205", "1206")]
    matching = [runtime for runtime in runtimes if temp.is_relative_to(runtime)]
    assert len(matching) == 1
    runtime, = matching
    for key in ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TORCH_HOME", "PYTHONPYCACHEPREFIX"):
        assert Path(os.environ[key]).resolve().is_relative_to(runtime)
    assert Path(tempfile.gettempdir()).resolve().is_relative_to(runtime)
    assert tmp_path.resolve().is_relative_to(runtime)
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1" and sys.dont_write_bytecode
