"""Numerical, supervision, refinement and validation scoring tests for READ."""

from dataclasses import replace
import errno
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

from navsim.agents.read_plug_and_play.runtime import configure

configure()

import numpy as np
import pytest
import torch

from navsim.agents.read_plug_and_play import stage3_val_tuning
from navsim.agents.read_plug_and_play.aux_cache import oriented_cells, static_cells
from navsim.agents.read_plug_and_play.config import DAY, FROZEN_SHA256, LOSS_WEIGHTS, RefinerConfig
from navsim.agents.read_plug_and_play.gaussian_field import (
    GaussianRiskField, Primitives, centers, dense_risk, ego_disc_centers, query_points, query_points_with_gradient,
)
from navsim.agents.read_plug_and_play.losses import read_losses, total_loss
from navsim.agents.read_plug_and_play.refiner import TrajectoryRefiner, _dot, _tangent, mean_risk, waypoint_risk
from navsim.agents.read_plug_and_play.runtime import verify_frozen
from navsim.agents.read_plug_and_play.stage3_val_tuning import (
    METRICS, SCENES, VAL_FEATURES, candidate_pool, changed_indices, checked_input,
    incremental_scores, verify_parity,
)
from navsim.agents.read_plug_and_play.uncertainty_priors import Calibration, uncertainty_priors


def fixture_field(seed=16, times=8):
    generator = torch.Generator().manual_seed(seed)
    shape = (1, times, 64, 64)
    return Primitives(torch.rand(shape, generator=generator) * 0.04,
                      0.5 + torch.rand(shape, generator=generator) * 2.6,
                      0.5 + torch.rand(shape, generator=generator) * 2.6)


def test_analytical_continuous_gradient():
    field = fixture_field()
    points = torch.tensor([[-3.27, 0.11], [10.15, -4.24], [29.14, 18.33],
                           [-31.07, 29.21], [0.0, 0.0]], dtype=torch.float32)
    points = points.expand(1, 8, -1, -1).clone().requires_grad_()
    risk, analytical = query_points_with_gradient(field, points)
    automatic, = torch.autograd.grad(risk.sum(), points)
    h = 0.008
    fd = torch.stack([(query_points(field, points + axis) - query_points(field, points - axis)) / (2.0 * h)
                      for axis in torch.eye(2) * h], dim=-1)
    error = (fd - analytical).abs().max().item()
    print(f"central finite-difference max absolute gradient error={error:.12g}")
    assert error < 1e-4
    torch.testing.assert_close(analytical, automatic, atol=3e-7, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dense_all_centers_and_backward(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    field = Primitives(*(parameter.to(device).requires_grad_() for parameter in fixture_field(times=1)))
    grid = centers(device).reshape(1, 1, 4096, 2)
    exact = query_points(field, grid).reshape_as(field.weight)
    dense = dense_risk(field)
    error = (exact - dense).abs().max().item()
    print(f"{device} dense 4096-cell max absolute error={error:.12g}")
    assert error < 1e-5
    probe = torch.linspace(-1, 2, 4096, device=device).reshape_as(dense)
    dense_grad = torch.autograd.grad((probe * dense).sum(), field)
    exact_grad = torch.autograd.grad((probe * exact).sum(), field)
    for actual, expected in zip(dense_grad, exact_grad):
        torch.testing.assert_close(actual, expected, atol=4e-5, rtol=5e-6)


def test_fov_zero_risk_and_gradient_strictly():
    field = fixture_field()
    pose = torch.zeros(1, 8, 3)
    pose[0, 0] = torch.tensor([35.0, 0.0, 0.3])
    pose[0, 1] = torch.tensor([-30.01, 1.0, -0.1])
    pose[0, 2] = torch.tensor([5.25, 32.0, 0.0])
    pose[0, 3, 0] = 30.0
    pose.requires_grad_()
    risks = waypoint_risk(field, pose)
    gradients, = torch.autograd.grad(risks.sum(), pose)
    assert torch.equal(risks[0, :3], torch.zeros(3))
    assert torch.equal(gradients[0, :3], torch.zeros(3, 3))
    assert risks[0, 3] > 0
    assert mean_risk(field, pose.detach() + 100.0).item() == 0.0
    print("OOB waypoint risk=0.0, max OOB gradient=0.0")


def test_width_aware_footprint_gradient_and_fov():
    field = fixture_field()
    config = RefinerConfig(footprint_half_width_m=0.90)
    pose = torch.tensor([3.27, -1.18, 0.37]).repeat(1, 8, 1)
    pose[0, 0, 0] = 35.0
    pose[0, 1, 0] = 30.0  # Center on the FOV edge with samples on either side.
    pose.requires_grad_()

    def risk(poses):
        return waypoint_risk(field, poses, config.footprint_half_width_m)

    actual = risk(pose)
    heading = pose[..., 2]
    c, s = heading.cos(), heading.sin()
    rotation = torch.stack((c, -s, s, c), dim=-1).unflatten(-1, (2, 2))
    edges = pose.new_tensor([(dx, dy) for dx in (-1.3, 0.0, 1.3) for dy in (-0.9, 0.9)])
    points = edges @ rotation.transpose(-1, -2) + pose[..., None, :2]
    expected = query_points(field, torch.cat((ego_disc_centers(pose), points), dim=-2)).mean(dim=-1)
    torch.testing.assert_close(actual[:, 1:], expected[:, 1:], atol=1e-7, rtol=0)

    analytical, = torch.autograd.grad(actual.sum(), pose)
    h = 0.004
    fd = torch.stack([(risk(pose + axis) - risk(pose - axis)) / (2.0 * h)
                      for axis in torch.eye(3) * h], dim=-1)
    error = (fd[:, 2:] - analytical[:, 2:]).abs().max().item()
    print(f"width-aware finite-difference max absolute gradient error={error:.12g}")
    assert error < 1e-4
    assert actual[0, 0].item() == 0.0
    assert torch.equal(analytical[0, 0], torch.zeros(3))


def test_asymmetric_longitudinal_bound_blocks_forward_shift_and_allows_braking():
    baseline = torch.zeros(2, 8, 3)
    baseline[..., 0] = torch.arange(1, 9)
    x = centers()[..., 0]
    displacement = torch.tensor([-1.4, 1.4])[:, None, None, None]
    obstacle = baseline[..., 0, None, None] + displacement
    weight = 0.45 * torch.exp(-((x - obstacle) / 0.8).square())
    field = Primitives(weight, torch.ones_like(weight), torch.ones_like(weight))
    velocity = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    config = RefinerConfig(rho=0.01, max_lon_shift_m=0.5, steps=8, step_size=0.25,
                           lambda_risk=4, lambda_anchor=0.01, lambda_smooth=0.001, lambda_prog=0.01)
    symmetric = TrajectoryRefiner(config)(field, baseline, velocity)
    defensive = TrajectoryRefiner(replace(config, max_lon_accel_m=0.0))(field, baseline, velocity)
    tangent = _tangent(baseline[..., :2], baseline[..., 2])
    symmetrical_shift = _dot(symmetric[..., :2] - baseline[..., :2], tangent)
    shift = _dot(defensive[..., :2] - baseline[..., :2], tangent)
    assert symmetrical_shift[0].max() > 0.05
    assert shift.max() <= 1e-6
    assert shift[1].min() < -0.05
    assert shift.min() >= -config.max_lon_shift_m - 1e-6


def test_width_aware_objective_accepts_curb_rescue_with_higher_centerline_risk():
    y = centers()[..., 1]
    weight = (0.2 * (y == 1.5) + 0.1 * (y == -0.5))[None, None].expand(1, 8, -1, -1)
    field = Primitives(weight, torch.ones_like(weight), torch.full_like(weight, 0.35))
    baseline = torch.zeros(1, 8, 3)
    baseline[..., 0] = torch.arange(1, 9)
    baseline[..., 1] = 0.3
    candidate = baseline.clone()
    candidate[..., 1] = 0.1
    velocity = torch.tensor([[2.0, 0.0]])
    config = RefinerConfig(mode="candidate_plus_refine", rho=0.0, steps=0, footprint_half_width_m=0.90,
                           lambda_anchor=0.01, lambda_smooth=0.001)
    extras = {"candidates": candidate[:, None], "arm_scores": torch.zeros(1, 1)}
    refined = TrajectoryRefiner(config)(field, baseline, velocity, **extras)
    assert mean_risk(field, refined).item() > mean_risk(field, baseline).item() + 1e-4
    assert (waypoint_risk(field, refined, config.footprint_half_width_m).mean()
            < waypoint_risk(field, baseline, config.footprint_half_width_m).mean())
    center_risk = mean_risk(field, baseline).item()
    skipped = TrajectoryRefiner(replace(config, rho=center_risk))(field, baseline, velocity, **extras)
    assert torch.equal(skipped, baseline)


def test_refiner_identity_and_non_degradation():
    field = fixture_field()
    base64 = torch.randn(1, 8, 3, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    base64[0, 0, 0] = -0.0
    v = torch.tensor([[2.0, 0.0]])
    disabled = TrajectoryRefiner(RefinerConfig(enabled=False))(field, base64, v)
    rejected = TrajectoryRefiner(RefinerConfig(rho=1e6))(field, base64, v)
    assert torch.equal(disabled.view(torch.int64), base64.view(torch.int64))
    assert torch.equal(rejected.view(torch.int64), base64.view(torch.int64))
    print(f"disabled refinement max absolute error={(disabled - base64).abs().max().item():.1f}")

    xy = centers()
    weight = (0.7 * torch.exp(-((xy[..., 1] - 0.7) / 1.5).square()))[None, None].expand(1, 8, -1, -1)
    obstacle = Primitives(weight, torch.ones_like(weight), torch.ones_like(weight))
    base = torch.zeros(1, 8, 3)
    base[..., 0] = torch.arange(1, 9)
    base[:, -1, 0] = 35.0
    cfg = RefinerConfig(rho=0.05, max_lat_shift_m=0.75, steps=18, lambda_smooth=0.01)
    candidate = base.clone()
    candidate[..., 1] = -0.15
    refiner = TrajectoryRefiner(cfg)
    with torch.inference_mode():
        fixed = refiner(obstacle, base, v)
        selected = TrajectoryRefiner(replace(cfg, mode="candidate_plus_refine"))(
            obstacle, base, v, candidates=torch.stack((base, candidate), dim=1),
            arm_scores=torch.tensor([[0.0, 0.5]]))
    for better in (fixed, selected):
        assert torch.isfinite(better).all()
        assert mean_risk(obstacle, better).item() < mean_risk(obstacle, base).item()
        assert torch.equal(better[:, -1], base[:, -1])
        assert (better[..., 1] - base[..., 1]).abs().max() <= cfg.max_lat_shift_m + 1e-5


def test_read_loss_values_and_isolation():
    w = torch.zeros(1, 8, 64, 64, requires_grad=True)
    field = Primitives(w, torch.ones_like(w), torch.ones_like(w))
    gt = torch.zeros(1, 8, 3)
    gt[0, 0, 0] = 2.0
    gt[0, 1, 0] = 34.0  # Excluded from GT-risk but included in the CV residual.
    valid = torch.tensor([[True, True, False, False, False, False, False, False]])
    static = torch.zeros(1, 64, 64, dtype=torch.bool)
    dynamic = torch.zeros(1, 8, 64, 64, dtype=torch.bool)
    static[0, 0, 0] = True
    dynamic[0, 0, 4, 5] = True
    batch = {"ego_status": torch.zeros(1, 8), "gt_trajectory": gt, "gt_trajectory_mask": valid,
             "static_mask": static, "dynamic_mask": dynamic}
    batch["ego_status"][0, 4] = 2.0
    vals = read_losses(field, batch, torch.full((8,), 2.0))
    assert tuple(vals) == tuple(LOSS_WEIGHTS)
    expected = {"ndr": 1.0, "agent": 1.0, "reg": 0.0, "gt": 0.0, "res": 0.625}
    assert {key: v.item() for key, v in vals.items()} == expected
    total = total_loss(vals)
    assert total.item() == 3.625
    total.backward()
    assert torch.isfinite(w.grad).all()
    source = Path(__file__).resolve().parents[1] / "navsim/agents/read_plug_and_play/losses.py"
    assert "create_graph" not in source.read_text()


def test_supervision_grid_static_and_agents():
    semantics = np.zeros((256, 256), dtype=np.uint8)
    semantics[0, 4] = 1
    semantics[0, 8] = 3
    semantics[0, 12] = 5
    semantics[0, 16] = 6
    semantics[0, 20] = 2
    semantics[0, 24] = 4
    assert static_cells(semantics)[0, :7].tolist() == [True, False, False, False, False, True, True]
    states = np.array([[0, 0, np.pi / 4, .1, .2], [2.0, 2.0, 0, 2.0, .1], [20.5, 0.5, 0, 3.0, 2.0]])
    mask = oriented_cells(states, np.array([False, True, True]))
    assert mask[32, 32] and mask[34, 34] and mask[52, 32]
    assert not mask[33, 33]
    assert np.flatnonzero(mask[52]).tolist() == [31, 32, 33]


def test_calibrated_prior_parity_and_expected_values():
    batch = {
        "od_boxes": torch.tensor([[[0.5, 0.5, 0.2, 4.0, 2.0], [0.6, 0.6, 0.2, 4.0, 2.0],
                                   [17.5, 0.5, -0.7, 4.0, 2.0]]]),
        "od_exist_logits": torch.tensor([[1.0, -2.0, 0.3]]),
        "od_center_scale": torch.ones(1, 3, 2),
        "road_boundary_mu": torch.tensor([[[[1.5, 4.5], [16.5, 5.5]]]]),
        "road_boundary_exist_logits": torch.tensor([[1.5]]),
        "road_boundary_scale": torch.ones(1, 1, 2, 2),
        "static_prior": torch.full((1, 1, 128, 128), 0.1),
        "vru_prior": torch.full((1, 1, 128, 128), 0.2),
    }
    calibrated, raw = Calibration.load(), Calibration.load(False)
    calibrated_raster = uncertainty_priors(batch, calibrated)
    raw_raster = uncertainty_priors(batch, raw)
    assert calibrated_raster.shape == raw_raster.shape == (1, 10, 64, 64)
    expected_od = torch.tensor(calibrated.od_a + calibrated.od_b).sigmoid()
    expected_map = torch.tensor(1.5 / calibrated.map_temperature).sigmoid()
    torch.testing.assert_close(calibrated_raster[0, 0, 32, 32], expected_od)
    torch.testing.assert_close(calibrated_raster[0, 2, 32, 32],
                               expected_od * torch.log1p(torch.tensor(2 * calibrated.od_near ** 2)))
    torch.testing.assert_close(calibrated_raster[0, 4, 33, 36], expected_map)
    torch.testing.assert_close(calibrated_raster[0, 6, 48, 37],
                               expected_map * torch.log1p(torch.tensor(2 * calibrated.map_far ** 2)))
    map_difference = (calibrated_raster - raw_raster).abs().max().item()
    assert map_difference > 0.01
    assert torch.equal(calibrated_raster[:, 8:], raw_raster[:, 8:])
    print(f"calibrated vs raw prior max absolute difference={map_difference:.12g}")
    with torch.no_grad():
        output = GaussianRiskField()(torch.cat((torch.zeros(1, 64, 64, 64), calibrated_raster), dim=1),
                                     torch.zeros(1, 8))
    assert output.weight.shape == (1, 8, 64, 64)
    assert 0.016 < output.weight.mean() < 0.020
    assert 1.17 < output.sigma_x.mean() < 1.23


def test_landlock_and_tmpdir():
    assert int(os.environ["READ_LANDLOCK_ABI"]) >= 3
    assert Path(tempfile.gettempdir()) == DAY / "tmp"
    assert len(tempfile.gettempdir()) < 60
    with tempfile.TemporaryFile() as file:
        file.write(b"covered by Landlock")
    for directory in (Path("/tmp"), Path("/root")):
        existing = next(path for path in directory.iterdir() if path.is_file() and not path.is_symlink())
        with pytest.raises(PermissionError) as failure:
            fd = os.open(existing, os.O_WRONLY)  # Opening with no creation, truncation or write.
            os.close(fd)
        assert failure.value.errno == errno.EACCES
    with pytest.raises(PermissionError):
        fd = os.open(next(iter(FROZEN_SHA256)), os.O_WRONLY)
        os.close(fd)


def test_frozen_sha256():
    assert len(verify_frozen()) == 3


def test_stage3_motion_scaled_bounds_and_cached_risk():
    grid = centers()
    weights = (0.7 * torch.exp(-((grid[..., 1] - 0.7) / 1.5).square()))
    weights = weights[None, None].expand(3, 8, -1, -1)
    field = Primitives(weights, torch.ones_like(weights), torch.ones_like(weights))
    baseline = torch.zeros(3, 8, 3)
    baseline[..., 0] = torch.tensor([0.2, 0.8, 8.0])[:, None] * torch.arange(1, 9) / 8
    velocity = torch.tensor([[0.2, 0.0], [0.4, 0.0], [2.0, 0.0]])
    config = RefinerConfig(rho=0.05, steps=8, step_size=0.25, lambda_risk=4, lambda_anchor=0.03,
                           lambda_smooth=0.001, temporal_smoothing=1.25, motion_scaled_bounds=True)
    before = mean_risk(field, baseline)
    assert (before > config.rho).all()
    refiner = TrajectoryRefiner(config)
    refined = refiner(field, baseline, velocity, baseline_risk=before)
    assert torch.equal(refined, refiner(field, baseline, velocity))
    assert torch.equal(refined[0].view(torch.int32), baseline[0].view(torch.int32))
    assert (mean_risk(field, refined)[1:] < before[1:]).all()
    offset = (refined - baseline).abs()
    assert offset[1, :, 1].max() <= 0.4 * config.max_lat_shift_m + 1e-6
    assert offset[1, :, 0].max() <= 0.4 * config.max_lon_shift_m + 1e-6


def test_stage3_temporal_kernel_reduces_alternating_displacement():
    y = centers()[..., 1]
    obstacle = (torch.arange(8) % 2 * 2 - 1).float()[:, None, None] * 0.8
    weight = (0.5 * torch.exp(-((y - obstacle) / 1.1).square()))[None]
    field = Primitives(weight, torch.ones_like(weight), torch.ones_like(weight))
    baseline = torch.zeros(1, 8, 3)
    baseline[..., 0] = torch.arange(1, 9)
    velocity = torch.tensor([[2.0, 0.0]])
    config = RefinerConfig(rho=0, lambda_smooth=1e-4, lambda_anchor=0.01, steps=1)
    raw = TrajectoryRefiner(config)(field, baseline, velocity)
    smooth = TrajectoryRefiner(replace(config, temporal_smoothing=1.25))(field, baseline, velocity)
    assert mean_risk(field, smooth).item() < mean_risk(field, baseline).item()
    assert smooth[..., 1].diff().abs().sum() < raw[..., 1].diff().abs().sum()


def test_stage3_candidate_pool_affinity_and_switch():
    baseline = torch.zeros(1, 8, 3)
    baseline[..., 0] = torch.arange(1, 9)
    proposals = baseline[:, None].repeat(1, 8, 1, 1)
    proposals[:, 0, :, 1] = -0.5
    proposals[:, 1, :, 1] = 0.5
    proposals[:, 2, :, 2] = 0.25
    candidates, arm = candidate_pool(baseline, proposals)
    assert candidates.shape == (1, 9, 8, 3)
    assert torch.equal(candidates[:, 0], baseline)
    assert arm[0, :4].tolist() == [0.0, -0.25, -0.25, 0.0]
    y = centers()[..., 1]
    weights = (0.5 * torch.exp(-((y - 1.0) / 1.5).square()))[None, None].expand(1, 8, -1, -1)
    field = Primitives(weights, torch.ones_like(weights), torch.ones_like(weights))
    config = RefinerConfig(mode="candidate_plus_refine", rho=0.01, steps=0, lambda_anchor=0.001,
                           lambda_smooth=1e-4, lambda_arm=0.01, lambda_cand_anchor=0.001)
    refined = TrajectoryRefiner(config)(field, baseline, torch.tensor([[2.0, 0.0]]),
                                        candidates=candidates, arm_scores=arm)
    assert torch.equal(refined[..., :2], proposals[:, 0, :, :2])
    assert mean_risk(field, refined).item() < mean_risk(field, baseline).item()


def test_stage3_incremental_pdms_parity_for_8399_rows():
    rng = np.random.default_rng(8399)
    baseline_poses = rng.normal(size=(SCENES, 8, 3)).astype(np.float32)
    refined = baseline_poses.copy()
    modified_rows = np.array([0, 17, 40, 1200, SCENES - 1])
    refined[modified_rows, 4, 1] += 0.25

    def simulate_fixture(poses):
        result = np.abs(np.tanh(poses[:, 4, :1].astype(np.float64) + poses[:, 4, 1:2]))
        return result * np.linspace(0.25, 1.0, len(METRICS))

    changed = changed_indices(baseline_poses, refined)
    np.testing.assert_array_equal(changed, modified_rows)
    baseline = simulate_fixture(baseline_poses)
    incremental = incremental_scores(baseline, changed, simulate_fixture(refined[changed]))
    full = simulate_fixture(refined)
    assert verify_parity(incremental, full) == 0.0
    full[17, 0] = np.nextafter(full[17, 0], 1.0)
    with pytest.raises(RuntimeError, match="differs at the bit level"):
        verify_parity(incremental, full)


def test_stage3_rejects_out_of_split_input_paths():
    assert checked_input(VAL_FEATURES / "manifest.json", VAL_FEATURES).parent == VAL_FEATURES
    with pytest.raises(ValueError, match="outside the fixed val paths"):
        checked_input(VAL_FEATURES.parent / "train" / "manifest.json", VAL_FEATURES)
    with pytest.raises(ValueError, match="outside the fixed val paths"):
        checked_input(VAL_FEATURES / ".." / "navtest_12146" / "manifest.json", VAL_FEATURES)


@pytest.mark.parametrize("active_pdms_delta", [0.0, 0.01])
def test_stage3_recipe_selection_prefers_rescues_and_allows_one_regime(monkeypatch, active_pdms_delta):
    stage3 = stage3_val_tuning
    cohort = SimpleNamespace(baseline=torch.zeros(1, 8, 3))
    setting = stage3.SETTINGS[0]
    monkeypatch.setattr(stage3, "SETTINGS", (setting,))

    def evaluate_fixture(cohort, data, pool, args, specs, mode, setting):
        for regime, percentile, delta, rescues in (
            ("conservative", 99, 0.01, 1),
            ("conservative", 98, 0.01, 2),
            ("conservative", 97, 0.02, 0),
            ("active", 95, active_pdms_delta, 0),
        ):
            row = {"regime": regime, "percentile": percentile, "config": {"mode": mode},
                   "metrics": {"PDMS": 0.89 + delta / 100}, "delta_pp": {"PDMS": delta, "Comfort": -0.02},
                   "trigger_pp": 100 - percentile, "modified": 1, "net_safety_rescues": rescues}
            row["eligible"] = stage3.eligible(row)
            yield row, None, np.array([0]), cohort.baseline.numpy()

    monkeypatch.setattr(stage3, "evaluate_family", evaluate_fixture)
    with tempfile.TemporaryDirectory(dir=stage3.OUTPUT) as temp:
        destination = Path(temp)
        winners, comparison, _ = stage3.run_sweep(cohort, None, None, None, None, destination)
        assert len((destination / "sweep.jsonl").read_text().splitlines()) == 8
        assert len((destination / "sweep.csv").read_text().splitlines()) == 9
        assert (destination / "mode_comparison.json").is_file()

    assert winners["conservative"]["percentile"] == 98
    assert comparison[0]["best_pdms"]["percentile"] == 97
    assert comparison[0]["best_eligible"]["percentile"] == 98
    if active_pdms_delta:
        assert winners["active"]["net_safety_rescues"] == 0
    else:
        assert set(winners) == {"conservative"}


def test_stage4_locked_recipes_and_disabled_identity():
    import json
    from navsim.agents.read_plug_and_play import stage4_navtest_eval as stage4

    assert stage4.verify_lock()[str(stage4.LOCK.relative_to(stage4.REPO))] == stage4.LOCK_SHA256
    config = stage4.load_configs(json.loads(stage4.LOCK.read_text()))
    assert config["single"].rho == config["candidate_plus_refine"].rho == 0.1794662535190582
    assert config["single"].footprint_half_width_m == 0.95
    assert config["single"].max_lon_accel_m == 0.0
    baseline = torch.zeros(48, 8, 3)
    baseline[0, 0, 0] = -0.0
    disabled, parity = stage4.disabled_baseline(baseline)
    assert disabled.tobytes() == baseline.numpy().tobytes()
    assert parity == {"disabled_max_trajectory_diff": 0.0, "disabled_modified_scenes": 0}
    proof = stage4.numerical_proofs(config["single"].footprint_half_width_m)
    assert proof["oob_x_m"] == 35.0
    assert proof["oob_risk"] == proof["oob_gradient_max_abs"] == 0.0
    assert proof["central_finite_difference_max_abs_error"] < 1e-4


def test_stage4_archive_partition_preserves_complete_batches():
    from navsim.agents.read_plug_and_play import stage4_navtest_eval as stage4

    rows = [(f"{log}-{token:02d}", log, f"{log}/{token}") for log, n in
            (("a", 37), ("b", 38), ("c", 39), ("d", 40)) for token in range(n)]
    shards = stage4.official.assign_shards(rows, 4)
    plan = {"split": stage4.SPLIT, "batch_size": 12, "shards": shards}
    batches, probe = stage4.archived_batches(rows, plan)
    assert [row for batch in batches for row in batch] == [row for shard in shards for row in shard]
    assert [len(batch) for batch in batches if len(batch) < 12] == [4, 3, 2, 1]
    assert len(probe) == 4 and sum(len(batches[idx]) for idx in probe) == 48
    with pytest.raises(RuntimeError, match="official navtest partition"):
        stage4.archived_batches(rows, {**plan, "shards": shards[::-1]})


def test_stage4_paired_log_bootstrap_retains_scene_weights():
    from navsim.agents.read_plug_and_play import stage4_navtest_eval as stage4

    logs = ["short", "long", "long", "long"]
    bootstrap = stage4.PairedBootstrap(logs)
    before = np.zeros((len(logs), len(stage4.METRICS)))
    after = before.copy()
    after[:, stage4.PDMS] = [1.0, -0.25, -0.25, -0.25]
    result = bootstrap.compare(after, before)
    assert result == {"delta_pp": 6.25, "ci95_pp": [-25.0, 100.0]}
    assert stage4.PairedBootstrap(logs).compare(after, before) == result
    assert bootstrap.compare(before, before) == {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0]}


def test_stage4_metric_transitions_and_diagnostic_fallback():
    from navsim.agents.read_plug_and_play import stage4_navtest_eval as stage4

    before = np.ones((12, len(stage4.METRICS)))
    before[:, stage4.PDMS] = 0.5
    nc, dac, ttc = [stage4.NAMES.index(name) for name in ("NC", "DAC", "TTC")]
    before[:2, nc] = 0.0
    before[1, dac] = before[1, ttc] = 0.0
    after = before.copy()
    after[0, nc] = 0.5
    after[1, [nc, dac, ttc]] = 1.0
    after[2, [nc, dac, ttc]] = 0.0
    after[[0, 1, 3, 4, 5, 6], stage4.PDMS] += 0.1
    after[[2, 7, 8, 9, 10, 11], stage4.PDMS] -= 0.1
    modified = np.ones(len(before), dtype=bool)
    modified[11] = False
    after[11] = before[11]

    masks = stage4.safety_events(before, after)
    assert np.flatnonzero(masks["NC"]["rescued"]).tolist() == [0, 1]
    assert np.flatnonzero(masks["NC"]["full_rescue"]).tolist() == [1]
    for metric in ("DAC", "TTC"):
        assert np.flatnonzero(masks[metric]["rescued"]).tolist() == [1]
    for metric in ("NC", "DAC", "TTC"):
        assert np.flatnonzero(masks[metric]["degraded"]).tolist() == [2]
    picks, sizes = stage4.choose_diagnostics(before, after, modified)
    assert sizes == {"net_safety_rescue": 2, "safety_degradation": 1,
                     "positive_pdms_modified": 6, "negative_pdms_modified": 5}
    assert len(picks["rescued"]) == len(picks["degraded"]) == 5
    assert {i for i, kind in picks["rescued"] if kind == "net_safety_rescue"} == {0, 1}
    assert {i for i, kind in picks["degraded"] if kind == "safety_degradation"} == {2}
    assert picks == stage4.choose_diagnostics(before, after, modified)[0]


def test_stage4_chinese_report_with_locked_metadata(monkeypatch):
    import json
    from dataclasses import asdict
    from navsim.agents.read_plug_and_play import stage4_navtest_eval as stage4

    lock = json.loads(stage4.LOCK.read_text())
    configs = stage4.load_configs(lock)
    mean = dict.fromkeys(stage4.METRICS, 100.0)
    mean["PDMS"] = stage4.OFFICIAL_PDMS * 100
    scores = np.asarray([[mean[name] / 100 for name in stage4.METRICS]])
    bootstrap = stage4.PairedBootstrap(["log"])
    row = stage4.summarize_variant(scores, scores, np.array([False]), np.array([False]), bootstrap)
    parity = {
        "disabled_max_trajectory_diff": 0.0, "disabled_modified_scenes": 0, "baseline_archived_pdms_diff_pp": 0.0,
        "archived_scores_max_abs_diff": 0.0, "archived_trajectory_max_abs_diff": 0.0, "official_batches": 1014,
        "tau_0_shape": [12146, 8, 3], "proposals_shape": [12146, 8, 8, 3], "native_forward_parity_scenes": 48,
        "independent_primary_scores": {"A_single": {"scenes": 12146, "max_abs_diff": 0.0}},
    }
    summary = {
        "scenes": 12146, "logs": 136, "configs": {mode: asdict(config) for mode, config in configs.items()},
        "parity": parity, "numerical_proofs": stage4.numerical_proofs(0.95), "write_boundary": {"landlock_abi": 4},
        "asset_sha256_after": stage4.verify_lock(),
        "variants": {name: {"label": label, **row} for name, label in stage4.VARIANTS.items()},
        "paired_a_minus_b": {mode: bootstrap.compare(scores, scores) for mode in configs},
    }
    before = dict.fromkeys(stage4.METRICS, 1.0)
    after = {**before, "EP": 0.9, "PDMS": 0.96}
    diagnostic = {"selection_pool": "negative_pdms_modified", "file": "degraded_01_test.png", "token": "test",
                  "log_name": "log", "risk_before": 0.3, "risk_after": 0.2, "max_xy_shift_m": 0.1,
                  "waypoints_outside_fov": 0, "baseline": before, "refined": after}
    diagnostics = {"candidate_pool_sizes": {"negative_pdms_modified": 1},
                   "groups": {"rescued": [], "degraded": [diagnostic]}}
    with tempfile.TemporaryDirectory(dir=stage4.OUTPUT) as tmp:
        path = Path(tmp) / "report.md"
        monkeypatch.setattr(stage4, "REPORT", path)
        stage4.generate_report(summary, diagnostics, lock)
        report = path.read_text()
    assert "89.024372266%" in report
    assert "NC 完全救援" in report and "同配方 A − B" in report
    assert "degraded_01_test.png" in report and "PDMS 负变化的修改场景" in report
    assert stage4.LOCK_SHA256 in report
