import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import Mock, sentinel

import numpy as np
import pytest
from scipy.special import expit
import torch

from navsim.agents.surround_perception.od_postprocess import (
    bev_center_nms_mask,
    calibrate_laplace_scale,
    laplace_scale_to_gaussian_var,
    load_calibration_json,
    platt_probability,
    postprocess_od_predictions,
)
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig
from tools import calibrate_surround_perception as calibration
from tools.calibrate_surround_perception import (
    REPO,
    FrameMetadata,
    Samples,
    calibration_report,
    collect_map,
    collect_od,
    existence_metrics,
    fit_laplace_alpha,
    fit_platt,
    fit_temperature,
    laplace_metrics,
    local_runtime,
    nms_ablation,
    split_groups,
)


SCALE_BOUNDS = (0.3, 10.0)


def test_platt_recovers_shift_and_improves_heldout_nll_and_ece():
    rng = np.random.default_rng(642)
    a_true, b_true = 1.55, 1.25
    logits = rng.normal(-1.3, 1.2, 120_000)
    labels = rng.random(logits.size) < expit(a_true * logits + b_true)
    fit_logits, eval_logits = np.split(logits, 2)
    fit_labels, eval_labels = np.split(labels, 2)

    temperature = fit_temperature(fit_logits, fit_labels)
    a, b = fit_platt(fit_logits, fit_labels, temperature)
    assert (a, b) == pytest.approx((a_true, b_true), abs=.04)

    temperature_metrics = existence_metrics(eval_logits / temperature, eval_labels, 15)
    platt_metrics = existence_metrics(a * eval_logits + b, eval_labels, 15)
    assert platt_metrics["nll"] < temperature_metrics["nll"]
    assert platt_metrics["ece"] < temperature_metrics["ece"]
    assert platt_metrics["brier"] < temperature_metrics["brier"]
    assert platt_metrics["empirical_pos_rate"] == eval_labels.mean()
    assert platt_metrics["mean_pred_prob"] == pytest.approx(eval_labels.mean(), abs=.01)


@pytest.mark.parametrize("positive", [False, True])
def test_platt_handles_single_class(positive):
    logits = np.linspace(-5., 5., 101)
    labels = np.full(len(logits), positive)
    temperature = fit_temperature(logits, labels)
    a, b = fit_platt(logits, labels, temperature)
    assert 1e-3 <= a <= 1e3
    assert -30. <= b <= 30.
    assert (b > 0) == positive
    assert existence_metrics(a * logits + b, labels, 15)["nll"] < .001


@pytest.mark.parametrize(
    "group_by, expected",
    [("scene_name", (["a", "c"], ["b", "d"])), ("log_name", (["log1", "log3"], ["log2", "log4"]))],
)
def test_alternating_group_split_is_deterministic_and_disjoint(group_by, expected):
    frames = [
        FrameMetadata("log4", "c"),
        FrameMetadata("log2", "c"),
        FrameMetadata("log4", "a"),
        FrameMetadata("log1", "b"),
        FrameMetadata("log3", "d"),
        FrameMetadata("log1", "b"),
    ]
    fit, evaluation = split_groups(frames, group_by)
    assert (fit, evaluation) == expected == split_groups(reversed(frames), group_by)
    assert set(fit).isdisjoint(evaluation)
    assert {getattr(frame, group_by) for frame in frames} == set(fit) | set(evaluation)
    assert FrameMetadata.from_frame({"log_name": "fallback"}).scene_name == "fallback"
    assert FrameMetadata.from_frame({"log_name": "fallback", "scene_name": None}).scene_name == "fallback"


def test_full_and_heldout_reports_fit_only_their_assigned_observations():
    samples = Samples()
    for log, scene, error, logits in [
        ("log1", "scene1", 1., [-2., 0., 1., 2.]),
        ("log1", "scene2", 3., [1., 2., -1., -2.]),
        ("log2", "scene3", 5., [-3., -2., -1., 2.]),
        ("log2", "scene4", 7., [3., 2., -1., -2.]),
    ]:
        prediction = torch.tensor([[15., 0.], [16., 0.]])
        residual = torch.tensor([[error, error], [error + 2., error + 2.]])
        samples.add(FrameMetadata(log, scene), torch.tensor(logits), torch.tensor([1, 3]),
                    prediction, prediction - residual, torch.ones_like(prediction))

    report = calibration_report(samples, 15, 1.5, SCALE_BOUNDS)
    required_keys = {
        "platt_a", "platt_b", "temperature", "laplace_alpha", "laplace_alpha_le_15m", "laplace_alpha_gt_15m",
        "nms_radius_m", "count", "positives", "metrics_before", "metrics_after_temperature", "metrics_after_platt",
        "laplace_metrics_before", "laplace_metrics_after_global", "laplace_metrics_after_distance_bins",
    }
    full_fit = report["full_fit"]
    assert full_fit.keys() == required_keys
    assert (full_fit["count"], full_fit["positives"]) == (16, 8)
    assert full_fit["laplace_alpha"] == 5.
    assert full_fit["laplace_alpha_le_15m"] == 4.
    assert full_fit["laplace_alpha_gt_15m"] == 6.
    assert report["existence"]["after"] == full_fit["metrics_after_temperature"]
    assert report["laplace"]["global"]["alpha"] == 5.

    for key, fit_alpha in (("heldout_scene_split", 4.), ("heldout_log_split", 3.)):
        split = report[key]
        assert (split["fit_frames"], split["eval_frames"]) == (2, 2)
        assert split["parameters"]["laplace_alpha"] == fit_alpha
        fit_logits, fit_labels, *_ = samples.arrays(split["group_by"], split["fit_groups"])
        temperature = fit_temperature(fit_logits, fit_labels)
        a, b = fit_platt(fit_logits, fit_labels, temperature)
        assert (split["parameters"]["platt_a"], split["parameters"]["platt_b"]) == (a, b)

        for fold in ("fit", "eval"):
            logits, labels, *_ = samples.arrays(split["group_by"], split[f"{fold}_groups"])
            metrics = split[fold]
            assert (metrics["count"], metrics["positives"]) == (8, 4)
            assert metrics["metrics_after_temperature"] == existence_metrics(logits / temperature, labels, 15)
            assert metrics["metrics_after_platt"] == existence_metrics(a * logits + b, labels, 15)
            for bounds in ("unclipped", "clamped"):
                scales = metrics["laplace_metrics_after_distance_bins"]
                assert scales[bounds]["mean_calibrated_scale"] == fit_alpha
                for name, alpha in (("le_15m", fit_alpha - 1.), ("gt_15m", fit_alpha + 1.)):
                    distance_metrics = scales["distance_bins"][name][bounds]
                    assert distance_metrics["coordinate_count"] == 4
                    assert distance_metrics["mean_calibrated_scale"] == alpha

    json.dumps(report, allow_nan=False)


def test_single_group_and_empty_distance_bin_fall_back_to_global():
    samples = Samples()
    prediction = torch.tensor([[3., 0.]])
    samples.add(FrameMetadata("log1", "scene1"), torch.tensor([-.5, .2]), torch.tensor([1]),
                prediction, prediction + 20., torch.ones_like(prediction))
    report = calibration_report(samples, 15, 0., SCALE_BOUNDS)
    assert report["heldout_log_split"]["status"] == report["heldout_scene_split"]["status"] == "skipped"
    full = report["full_fit"]
    assert full["laplace_alpha"] == full["laplace_alpha_le_15m"] == 20.
    assert full["laplace_alpha_gt_15m"] is None
    assert full["laplace_metrics_after_distance_bins"] == full["laplace_metrics_after_global"]
    metrics = full["laplace_metrics_after_global"]
    assert metrics["unclipped"]["mean_calibrated_scale"] == 20.
    assert metrics["clamped"]["mean_calibrated_scale"] == 10.
    assert metrics["distance_bins"]["gt_15m"]["unclipped"]["nll"] is None
    json.dumps(report, allow_nan=False)


def test_laplace_mle_improves_heldout_likelihood_and_matches_gaussian_variance():
    rng = np.random.default_rng(19)
    b = rng.uniform(.5, 2., (60_000, 2))
    residual = np.abs(rng.laplace(scale=2.4 * b))
    fit_b, eval_b = np.split(b, 2)
    fit_residual, eval_residual = np.split(residual, 2)
    alpha = fit_laplace_alpha(fit_residual, fit_b)
    assert alpha == pytest.approx(2.4, abs=.03)
    before = laplace_metrics(eval_residual, eval_b)
    after = laplace_metrics(eval_residual, eval_b * alpha)
    assert after["nll"] < before["nll"]
    assert after["coverage_90"] == pytest.approx(.90, abs=.01)
    assert after["mean_gaussian_std"] == pytest.approx(math.sqrt(2.) * after["mean_calibrated_scale"])

    scales = torch.tensor(eval_b, dtype=torch.float32)
    calibrated = calibrate_laplace_scale(torch.zeros_like(scales), scales, alpha=alpha)
    torch.testing.assert_close(calibrated, scales * alpha, rtol=0, atol=0)
    torch.testing.assert_close(laplace_scale_to_gaussian_var(calibrated), 2. * calibrated.square(), rtol=0, atol=0)


def test_zero_laplace_mle_is_json_safe():
    residual = np.zeros((2, 2))
    scale = np.ones_like(residual)
    assert fit_laplace_alpha(residual, scale) == 0.
    assert laplace_metrics(residual, np.zeros_like(scale))["nll"] is None
    assert math.isfinite(laplace_metrics(residual, scale * .3)["nll"])


def test_bev_nms_uses_kept_centers_stable_scores_and_strict_radius():
    boxes = torch.tensor([[0., 0., 1.], [1., 0., 2.], [2., 0., 1.], [3.5, 0., 1.], [20., 0., 1.]])
    other = boxes.clone()
    other[3, 0] = 3.49
    second_scores = torch.tensor([.9, .8, .7, .6, .49])
    scores = torch.tensor([.9, .9, .8, .6, .50])
    batch_scores = torch.stack((scores, second_scores))
    expected = torch.tensor([[True, False, True, True, True], [True, False, True, False, False]])
    actual = bev_center_nms_mask(torch.stack((boxes, other)), batch_scores, score_threshold=.50)
    assert torch.equal(actual, expected)
    assert actual.dtype == torch.bool

    # Both neighbors are suppressed if the center query is highest-scored.
    centered = bev_center_nms_mask(boxes, torch.tensor([.8, .95, .8, .7, .1]), score_threshold=.5)
    assert centered.tolist() == [False, True, False, True, False]
    assert torch.equal(bev_center_nms_mask(boxes, scores, radius=0, score_threshold=.7), scores >= .7)
    assert torch.equal(bev_center_nms_mask(boxes, scores, radius=-1, score_threshold=.7), scores >= .7)
    assert bev_center_nms_mask(boxes[:0], scores[:0]).shape == (0,)
    assert bev_center_nms_mask(boxes[None, :0], scores[None, :0]).shape == (1, 0)
    assert not bev_center_nms_mask(boxes, scores, score_threshold=1.).any()


def test_od_postprocess_shapes_calibration_loading_and_scale_clamping(tmp_path):
    boxes = torch.tensor([[[15., 0., 5.], [15.5, 0., 1.], [0., 16., 1.]]])
    logits = torch.tensor([[1., .5, -1.]], dtype=torch.bfloat16)
    scales = torch.tensor([[[.25, 2.], [1., 1.], [2., 4.]]], dtype=torch.bfloat16)
    outputs = {"od_boxes": boxes, "od_exist_logits": logits, "od_center_scale": scales}
    flat = {"platt_a": 2., "platt_b": 1., "laplace_alpha": 2.,
            "laplace_alpha_le_15m": .5, "laplace_alpha_gt_15m": 8.}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"od": {"full_fit": flat}}), encoding="utf-8")
    result = postprocess_od_predictions(outputs, load_calibration_json(str(path)), use_distance_bins=True)
    flat_result = postprocess_od_predictions(outputs, flat, use_distance_bins=True)
    assert result["od_boxes"] is boxes
    assert result["od_probs"].shape == result["od_nms_keep_mask"].shape == result["od_effective_probs"].shape == (1, 3)
    assert result["od_calibrated_scale"].shape == result["od_gaussian_var"].shape == (1, 3, 2)
    assert all(torch.isfinite(value).all() for value in result.values())
    assert all(torch.equal(value, flat_result[key]) for key, value in result.items())
    assert torch.equal(result["od_probs"], platt_probability(logits, 2., 1.))
    assert result["od_nms_keep_mask"].tolist() == [[True, False, True]]
    assert torch.equal(result["od_effective_probs"], result["od_probs"] * result["od_nms_keep_mask"])
    expected_scale = torch.tensor([[[.3, 1.], [8., 8.], [10., 10.]]])
    assert torch.equal(result["od_calibrated_scale"], expected_scale)
    assert torch.equal(result["od_gaussian_var"], 2. * expected_scale.square())

    # A missing factor in either distance bin falls back to the global fit.
    missing_far = {**flat, "laplace_alpha_gt_15m": None}
    global_result = postprocess_od_predictions(outputs, flat)
    assert torch.equal(postprocess_od_predictions(outputs, missing_far, use_distance_bins=True)["od_calibrated_scale"],
                       global_result["od_calibrated_scale"])
    assert torch.equal(global_result["od_calibrated_scale"], (scales.float() * 2.).clamp(*SCALE_BOUNDS))
    raw = postprocess_od_predictions(outputs, nms_radius=0., score_threshold=.6)
    assert torch.equal(raw["od_probs"], logits.float().sigmoid())
    assert raw["od_nms_keep_mask"].tolist() == [[True, True, False]]


def test_nms_ablation_reuses_visible_gt_and_drivable_targets():
    config = SurroundPerceptionConfig()
    metadata = [FrameMetadata("log1", "scene1"), FrameMetadata("log2", "scene2")]
    boxes = torch.tensor([[0., 0.], [.5, 0.], [4., 0.], [40., 20.], [8., 0.]])
    outputs = {
        "od_boxes": boxes.expand(2, -1, -1),
        "od_exist_logits": torch.logit(torch.tensor([[.9, .8, .48, .7, .37], [.01] * 5])),
        "od_center_scale": torch.ones(2, 5, 2),
    }
    targets = {
        "agent_states": boxes[[0, 2, 3]].expand(2, -1, -1),
        "agent_visible_mask": torch.tensor([[True, True, False], [False, False, False]]),
        "bev_semantic_map": torch.ones(2, 64, 64, dtype=torch.uint8),
    }
    samples, frames = Samples(), []
    collect_od(samples, frames, metadata, outputs, targets, config)
    assert samples.metadata == metadata
    assert samples.labels[0].tolist() == [True, False, True, False, False]
    assert samples.labels[1].tolist() == [False] * 5
    assert frames[0].drivable.tolist() == [True, True, True, False, True]

    report = nms_ablation(frames, {"platt_a": 1., "platt_b": .2}, 1.5, config)
    assert report["raw_no_nms_050"] == pytest.approx({
        "global_precision": 1 / 3, "global_recall": .5, "global_f1": .4, "corridor_f1": .5,
        "drivable_fp_per_frame": .5, "mean_predictions_per_frame": 1.5,
    })
    assert report["raw_nms_050"] == pytest.approx({
        "global_precision": .5, "global_recall": .5, "global_f1": .5, "corridor_f1": 2 / 3,
        "drivable_fp_per_frame": 0., "mean_predictions_per_frame": 1.,
    })
    assert report["platt_nms_050"] == pytest.approx({
        "global_precision": 2 / 3, "global_recall": 1., "global_f1": .8, "corridor_f1": 1.,
        "drivable_fp_per_frame": 0., "mean_predictions_per_frame": 1.5,
    })
    assert report["platt_no_nms_050"]["mean_predictions_per_frame"] == 2.
    assert report["platt_nms_040"]["mean_predictions_per_frame"] == 2.
    assert report["platt_no_nms_040"]["mean_predictions_per_frame"] == 2.5
    assert report["platt_nms_040"]["drivable_fp_per_frame"] == .5


def test_map_collection_keeps_frame_identity_and_visible_reversed_points():
    metadata = [FrameMetadata("log1", "scene1")]
    line = torch.tensor([[0., 0.], [4., 0.], [8., 0.]])
    reversed_prediction = torch.tensor([[8., 1.], [4., 1.], [99., 99.]])
    outputs = {
        "road_boundary_mu": torch.stack((reversed_prediction, line + 10.))[None],
        "road_boundary_scale": torch.full((1, 2, 3, 2), 2.),
        "road_boundary_exist_logits": torch.tensor([[.2, 8.]]),
    }
    targets = {
        "road_boundary_points": line[None, None],
        "road_boundary_point_visible_mask": torch.tensor([[[False, True, True]]]),
    }
    samples = Samples()
    collect_map(samples, metadata, outputs, targets, torch.tensor([[True, False]]))
    logits, labels, residual, scale, distance = samples.arrays()
    assert samples.metadata == metadata
    assert logits == pytest.approx([.2])
    assert labels.tolist() == [True]
    assert residual.tolist() == [[0., 1.], [0., 1.]]
    assert scale.tolist() == [[2., 2.], [2., 2.]]
    assert distance == pytest.approx([math.sqrt(65), math.sqrt(17)])


def test_runtime_paths_are_confined_to_workspace(monkeypatch):
    from navsim.agents.riskplanner import cache_builder

    temp_vars = ("TMPDIR", "TEMP", "TMP")
    runtime_vars = (
        "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR",
        "MPLCONFIGDIR", "TORCH_HOME", "PYTHONPYCACHEPREFIX", "CUDA_CACHE_PATH", "HF_HOME",
        "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "NUMBA_CACHE_DIR",
    )
    setting_vars = ("PYTHONDONTWRITEBYTECODE", "OPENSCENE_DATA_ROOT", "NUPLAN_MAP_VERSION", "GDAL_PAM_ENABLED")
    for name in (*temp_vars, *runtime_vars, *setting_vars):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RISKPLANNER_LOG_DATE", "1207")
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    dataset_root = REPO.parent / "dataset"
    day_root = REPO / "logs" / "1207"
    short_tmp = day_root / "tmp"
    runtime = day_root / "rt" / "calibration"

    def verify_map_setup(root):
        assert root == dataset_root
        assert str(REPO) in sys.path
        assert len(str(short_tmp)) < 60 and short_tmp.is_dir()
        assert tempfile.gettempdir() == str(short_tmp)
        assert all(os.environ[name] == str(short_tmp) for name in temp_vars)
        for name in runtime_vars:
            path = Path(os.environ[name]).resolve()
            assert path.is_dir() and runtime in path.parents
        assert os.environ["OPENSCENE_DATA_ROOT"] == str(dataset_root)

    configure_maps = Mock(side_effect=verify_map_setup)
    monkeypatch.setattr(cache_builder, "_configure_maps", configure_maps)
    local_runtime(dataset_root)
    configure_maps.assert_called_once_with(dataset_root)
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1" and sys.dont_write_bytecode


@pytest.mark.parametrize("split", ["full_trainval", "trainval"])
@pytest.mark.parametrize("explicit", [False, True])
def test_calibration_trainval_cli_selects_readable_validation_logs(monkeypatch, split, explicit):
    from navsim.agents.riskplanner import cache_builder
    from navsim.agents.surround_perception import dataset, surround_perception_agent

    dataset_root = REPO.parent / "dataset"
    log_root = dataset_root / "navsim_logs" / "trainval"
    train = [log_root / f"train-{i:04}.pkl" for i in range(1132)]
    validation = [log_root / f"val-{i:02}.pkl" for i in range(60)]
    log_splits = Mock(return_value=(train, validation))
    monkeypatch.setattr(cache_builder, "full_trainval_log_splits", log_splits)
    monkeypatch.setattr(calibration, "local_runtime", Mock())
    monkeypatch.setattr(surround_perception_agent, "read_perception_checkpoint", Mock(return_value=({}, {})))
    monkeypatch.setattr(surround_perception_agent, "SurroundPerceptionAgent", Mock())
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch, "set_float32_matmul_precision", Mock())

    class DatasetSelected(Exception):
        pass

    dataset_factory = Mock(side_effect=DatasetSelected)
    monkeypatch.setattr(dataset, "SurroundDataset", dataset_factory)
    argv = ["calibrate_surround_perception.py", "--split", split, "--dataset-root", str(dataset_root),
            "--checkpoint", "frozen.ckpt", "--output", str(REPO / "logs" / "1207" / "rt" / "smoke_full_calib.json"),
            "--limit", "4", "--device", "cpu", "--precision", "float32"]
    if explicit:
        argv += ["--val-log", validation[0].name, "--val-log", validation[1].stem]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(DatasetSelected):
        calibration.main()

    if explicit:
        log_splits.assert_not_called()
    else:
        log_splits.assert_called_once_with(dataset_root)
    paths, sensor_path, target_config = dataset_factory.call_args.args
    assert paths == (validation[:2] if explicit else validation)
    assert sensor_path == dataset_root / "sensor_blobs" / "trainval"
    assert target_config.use_bev_semantic
    assert dataset_factory.call_args.kwargs == {"limit": 4, "readable_only": True}


@pytest.mark.parametrize("overridden", [False, True])
def test_ablation_cli_uses_configured_perception_for_cache_sha(monkeypatch, tmp_path, overridden):
    from navsim.agents.riskplanner import RiskPlannerConfig, cache_builder
    from navsim.planning.script import run_riskplanner_ablation as ablation

    perception = tmp_path / "full perception.ckpt"
    calibration_json = tmp_path / "full perception calibration.json"
    argv = ["run_riskplanner_ablation.py", "--variant", "M3", "--output-dir", str(tmp_path / "M3")]
    overrides = {}
    if overridden:
        argv += ["--perception-checkpoint", str(perception), "--calibration-json", str(calibration_json)]
        overrides = {"perception_checkpoint": str(perception), "calibration_json": str(calibration_json)}
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(ablation, "LOGS_ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cache_builder, "CachedRiskPlannerDataset",
                        Mock(return_value=Mock(perception_sha256="cached-sha")))
    load_perception = Mock(return_value=sentinel.perception)
    hash_perception = Mock(return_value="configured-sha")
    monkeypatch.setattr(cache_builder, "load_frozen_perception", load_perception)
    monkeypatch.setattr(cache_builder, "perception_state_sha256", hash_perception)
    train = Mock(wraps=ablation._train)
    monkeypatch.setattr(ablation, "_train", train)

    with pytest.raises(ValueError, match="caches must match the frozen perception checkpoint"):
        ablation.main()

    args, config, *_ = train.call_args.args
    assert args.perception_checkpoint == (perception if overridden else None)
    assert args.calibration_json == (calibration_json if overridden else None)
    assert config == RiskPlannerConfig.for_variant("M3", **overrides)
    load_perception.assert_called_once_with(config.perception_checkpoint)
    hash_perception.assert_called_once_with(sentinel.perception)


def test_ablation_pipeline_shell_syntax():
    subprocess.run(["bash", "-n", str(REPO / "scripts/training/run_riskplanner_m0_m3_pipeline.sh")], check=True)
