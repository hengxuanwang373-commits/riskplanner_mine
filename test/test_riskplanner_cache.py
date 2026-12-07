"""Check RiskPlanner target slots, frozen cache shards and PDMS reports."""

import csv
import json
from math import hypot
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from navsim.agents.riskplanner import cache_builder as cache

FEATURE_SHAPES = {
    "bev_feature": (64, 64, 64), "ego_status": (8,), "od_boxes": (64, 5),
    "od_exist_logits": (64,), "od_center_scale": (64, 2),
    "static_prior": (1, 128, 128), "vru_prior": (1, 128, 128),
}
TARGET_SPECS = {
    "gt_trajectory": ((8, 3), torch.float32), "gt_trajectory_mask": ((8,), torch.bool),
    "agent_states": ((64, 5), torch.float32), "agent_labels": ((64,), torch.bool),
    "agent_visible_mask": ((64,), torch.bool), "static_gt": ((1, 128, 128), torch.float32),
    "clear_drivable_128": ((1, 128, 128), torch.bool), "gt_drivable_mask": ((256, 256), torch.bool),
    "future_agent_boxes": ((8, 128, 5), torch.float32), "future_agent_valid": ((8, 128), torch.bool),
    "matched_gt_future_xy": ((64, 8, 2), torch.float32), "matched_gt_future_mask": ((64, 8), torch.bool),
}
SMOKE_CACHE = cache.RUNTIME_ROOT / "smoke_cache"
FULL_TRAINVAL_SMOKE_CACHE = cache.RUNTIME_ROOT / "smoke_full_trainval_cache"


@pytest.fixture
def local_cache():
    cache.configure_runtime()
    with tempfile.TemporaryDirectory(dir=cache.RUNTIME_ROOT / "agent1") as path:
        yield Path(path)


@pytest.fixture
def audit_writes():
    active = True
    forbidden = (Path("/tmp"), Path("/root"))
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def hook(event, arguments):
        if not active:
            return
        if event == "open" and arguments[2] & write_flags:
            paths = arguments[:1]
        elif event in ("os.mkdir", "os.rmdir", "os.remove", "os.truncate"):
            paths = arguments[:1]
        elif event == "os.rename":
            paths = arguments[:2]
        elif event in ("os.link", "os.symlink"):
            paths = arguments[1:2]
        else:
            return
        for argument in paths:
            if isinstance(argument, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(argument)).resolve()
                assert not any(path == root or root in path.parents for root in forbidden), path

    sys.addaudithook(hook)
    yield
    active = False


@pytest.fixture(scope="module")
def full_trainval_counts():
    if not (cache.DEFAULT_DATASET_ROOT / "sensor_blobs" / "trainval").is_dir():
        pytest.skip("The real NAVSIM trainval logs and camera files are required")
    return cache.full_trainval_log_counts()


def test_dense_target_slots_keep_closest_vehicles(monkeypatch):
    from navsim.agents.gaussian_risk_field import risk_dataset
    from navsim.agents.gaussian_risk_field.risk_config import GaussianRiskFieldConfig
    from navsim.agents.surround_perception.surround_perception_targets import SurroundTargetBuilder

    def frame(entries):
        return {"ego2global": np.eye(4), "anns": {
            "gt_boxes": np.array([[x, y, 0, 4, 2, 1, 0] for _, x, y, _ in entries]),
            "gt_names": [name for _, _, _, name in entries],
            "track_tokens": [token for token, *_ in entries],
        }}

    near = [(f"near-{i}", i / 4, 0, "vehicle") for i in range(63, 0, -1)]
    first_tie = ("tie-first", 20, 0, "vehicle")
    second_tie = ("tie-second", -20, 0, "vehicle")
    current = frame([("far", 29, 0, "vehicle"), first_tie, *near, second_tie,
                     ("outside", 33, 0, "vehicle"), ("pedestrian", 0, 0, "pedestrian")])
    expected_current = [*reversed(near), first_tie]
    future_entries = [
        (token, 30 if token == "near-8" else x, 1, name)
        for token, x, _, name in [first_tie, *near, second_tie] if token != "near-7"
    ]
    future_entries += [(f"fill-{i}", 0, 19 - i / 32, "vehicle") for i in range(66)]
    future_entries += [("far", 29, 1, "vehicle"), ("outside", 33, 1, "vehicle")]
    expected_future = sorted((entry for entry in future_entries if abs(entry[1]) <= 32),
                             key=lambda entry: hypot(entry[1], entry[2]))[:128]

    config = GaussianRiskFieldConfig()
    dataset = risk_dataset.GaussianRiskDataset.__new__(risk_dataset.GaussianRiskDataset)
    dataset.targets = SimpleNamespace(
        config=SimpleNamespace(bev_bounds=config.bev_bounds, num_bounding_boxes=64),
        _pad=SurroundTargetBuilder._pad,
        bev=SimpleNamespace(_drivable_area=lambda *_: None, drivable_mask=lambda *_: np.ones((2, 2), dtype=bool),
                            _compute_bev_semantic_map=lambda *_, **__: torch.zeros((2, 2))),
    )
    annotations = SimpleNamespace(boxes=current["anns"]["gt_boxes"], names=current["anns"]["gt_names"])
    monkeypatch.setattr(risk_dataset, "visible", lambda boxes, _: boxes[..., 0] < 12)
    targets = dataset._current_targets(annotations, [0, 0, 0], None, {})
    targets.update(risk_dataset.future_targets(current, [frame(future_entries)], config, 64))

    current_xy = torch.tensor([(x, y) for _, x, y, _ in expected_current], dtype=torch.float32)
    assert torch.equal(targets["agent_states"][:, :2], current_xy)
    assert targets["agent_labels"].all()
    assert torch.equal(targets["agent_visible_mask"], current_xy[:, 0] < 12)
    future_xy = torch.tensor([(x, y) for _, x, y, _ in expected_future], dtype=torch.float32)
    assert expected_future[-1][0] == "tie-first"
    assert torch.equal(targets["future_agent_boxes"][0, :, :2], future_xy)
    assert targets["future_agent_valid"][0].all()
    assert not targets["future_agent_valid"][1:].any()
    by_track = {token: (x, y) for token, x, y, _ in future_entries}
    expected_matches = torch.tensor([token in by_track for token, *_ in expected_current])
    assert torch.equal(targets["matched_gt_future_mask"][:, 0], expected_matches)
    assert not targets["matched_gt_future_mask"][:, 1:].any()
    assert torch.equal(targets["matched_gt_future_xy"][:, 0], torch.tensor([
        by_track.get(token, (0, 0)) for token, *_ in expected_current
    ], dtype=torch.float32))


def test_real_full_trainval_log_splits(monkeypatch, full_trainval_counts):
    monkeypatch.setattr(cache, "full_trainval_log_counts", lambda _: full_trainval_counts)
    train, val = cache.full_trainval_log_splits()
    all_logs = sorted(full_trainval_counts, key=lambda path: path.stem)
    test_logs = {path.stem for path in (cache.DEFAULT_DATASET_ROOT / "navsim_logs" / "test").glob("*.pkl")}
    assert (len(train), len(val), len(all_logs)) == (1_132, 60, 1_192)
    assert test_logs
    assert not set(train) & set(val)
    assert not {path.stem for path in all_logs} & test_logs
    assert val == all_logs[::20]
    assert train == [path for index, path in enumerate(all_logs) if index % 20]
    assert all(count > 0 for count in full_trainval_counts.values())
    assert sum(full_trainval_counts.values()) == 151_426

    for logs in (train, val):
        total = sum(full_trainval_counts[path] for path in logs)
        assignments = cache._full_trainval_assignments(logs, full_trainval_counts, 8, total)
        assert len(assignments) == 8
        assert [path for group, _ in assignments for path in group] == logs
        assert sum(frames for _, frames in assignments) == total
        for group, frames in assignments:
            assert frames == sum(full_trainval_counts[path] for path in group)
            assert abs(frames - total / 8) <= max(full_trainval_counts[path] for path in logs)
        limited = full_trainval_counts[logs[0]] + 1
        assert cache._full_trainval_assignments(logs, full_trainval_counts, 8, limited) == [
            ([logs[0]], limited - 1), ([logs[1]], 1),
        ]


def _example():
    generator = torch.Generator().manual_seed(1206)
    features = {name: torch.rand((1, *shape), generator=generator) for name, shape in FEATURE_SHAPES.items()}
    targets = {name: torch.zeros((1, *shape), dtype=dtype) for name, (shape, dtype) in TARGET_SPECS.items()}
    targets["static_gt"] = torch.rand((1, 1, 128, 128), generator=generator).half()
    targets["gt_drivable_mask"] = torch.rand((1, 256, 256), generator=generator) >= 0.65
    for step, count in enumerate((0, 2, 17, 1, 128, 5, 0, 3)):
        targets["future_agent_valid"][0, step, :count] = True
        targets["future_agent_boxes"][0, step, :count] = torch.randn((count, 5), generator=generator)
    return features, targets


def test_compact_round_trip(local_cache):
    features, targets = _example()
    packed = cache._pack_shard(["frame"], features, targets)
    assert packed["gt_drivable_packed"].dtype == torch.uint8
    assert packed["gt_drivable_packed"].shape == (1, 8192)
    assert np.array_equal(packed["gt_drivable_packed"][0].numpy(),
                          np.packbits(targets["gt_drivable_mask"][0].numpy().reshape(-1)))
    assert [boxes.shape for boxes in packed["future_boxes_compact"][0]] == [
        (count, 5) for count in (0, 2, 17, 1, 128, 5, 0, 3)
    ]
    name, _, _ = cache._write_shard(local_cache, 0, 0, [packed], 1)
    packed = torch.load(local_cache / name, mmap=True, weights_only=True)
    unpacked = cache._unpack_sample(packed, 0)
    assert unpacked["token"] == "frame"
    assert set(unpacked) == {"token", *FEATURE_SHAPES, *TARGET_SPECS}
    for name, original in {**features, **targets}.items():
        if name in cache.HALF_KEYS:
            assert packed[name].dtype == torch.float16
            assert unpacked[name].dtype == torch.float32
            original = original.half().float()
        assert torch.equal(unpacked[name], original[0]), name


def test_shard_index_collation_and_verification(local_cache):
    directory = local_cache / "train"
    directory.mkdir()
    digest = "01" * 32
    index, tokens, sizes = [], [], {}
    features, targets = _example()
    for shard_index in range(5):
        filename = f"data-{shard_index}.pt"
        shard_tokens = [f"token-{shard_index}-0", f"token-{shard_index}-1"]
        columns = cache._pack_shard(shard_tokens,
                                    {name: value.repeat(2, *([1] * (value.ndim - 1))) for name, value in features.items()},
                                    {name: value.repeat(2, *([1] * (value.ndim - 1))) for name, value in targets.items()})
        torch.save(columns, directory / filename)
        sizes[filename] = (directory / filename).stat().st_size
        tokens.extend(shard_tokens)
        index.extend((filename, offset) for offset in range(2))
    manifest = {"version": cache.FORMAT_VERSION, "perception_sha256": digest, "index": index, "tokens": tokens,
                "total_frames": len(tokens), "shard_sizes": sizes}
    (directory / "manifest.json").write_text(json.dumps(manifest))

    dataset = cache.CachedRiskPlannerDataset(local_cache, "train")
    assert len(dataset) == 10
    assert dataset[-1]["token"] == tokens[-1]
    assert dataset[3]["token"] == tokens[3]
    with pytest.raises(IndexError):
        dataset[10]
    for i in range(0, 10, 2):
        assert dataset[i]["token"] == tokens[i]
    assert len(dataset._shards) == 4
    assert "data-0.pt" not in dataset._shards
    limited = cache.CachedRiskPlannerDataset(local_cache, "train", limit=3)
    batches = list(DataLoader(limited, batch_size=2, num_workers=2, multiprocessing_context="forkserver"))
    assert batches[0]["token"] == tokens[:2]
    assert batches[1]["token"] == tokens[2:3]
    assert batches[0]["bev_feature"].shape == (2, 64, 64, 64)
    assert batches[0]["future_agent_valid"].shape == (2, 8, 128)
    assert batches[0]["gt_drivable_mask"].dtype == torch.bool

    assert cache.verify_cache_perception_sha256(local_cache, "train", digest) == digest
    (directory / "manifest.json").write_text(json.dumps({**manifest, "dataset_mode": "navtest_pdms"}))
    with pytest.raises(ValueError, match="Invalid dataset mode"):
        cache.CachedRiskPlannerDataset(local_cache, "train")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cache.verify_cache_perception_sha256(local_cache, "train", "ab" * 32)
    with (directory / "data-3.pt").open("ab") as stream:
        stream.write(b"incomplete")
    with pytest.raises(ValueError, match="Missing or incomplete shard"):
        cache.verify_cache_perception_sha256(local_cache, "train")


@pytest.mark.parametrize(("mode", "cache_dir", "log_counts"), (
    ("mini_trainval", SMOKE_CACHE, (51, 13)),
    ("full_trainval", FULL_TRAINVAL_SMOKE_CACHE, (1_132, 60)),
))
def test_real_epoch05_cache_cpu_smoke(mode, cache_dir, log_counts, monkeypatch, audit_writes, request):
    from navsim.agents.gaussian_risk_field.read_risk_head import FrozenPerceptionGaussianRiskModel

    subset = "trainval" if mode == "full_trainval" else "mini"
    if not (cache.DEFAULT_PERCEPTION_CHECKPOINT.is_file()
            and (cache.DEFAULT_DATASET_ROOT / "navsim_logs" / subset).is_dir()):
        pytest.skip(f"The frozen epoch05 checkpoint and real {subset} dataset are required")
    if mode == "full_trainval":
        counts = request.getfixturevalue("full_trainval_counts")
        monkeypatch.setattr(cache, "full_trainval_log_counts", lambda _: counts)

    cache.configure_runtime()
    assert sys.dont_write_bytecode
    for key in ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME",
                "MPLCONFIGDIR", "TORCH_HOME", "CUDA_CACHE_PATH", "PYTHONPYCACHEPREFIX"):
        assert cache.LOGS_ROOT in Path(os.environ[key]).resolve().parents

    threads = torch.get_num_threads()
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        build = dict(cache_dir=cache_dir, mode=mode, gpus="cpu",
                     batch_size=2, num_workers=0, shard_size=3, limit=4)
        manifests = cache.build_perception_cache(**build)
        assert set(manifests) == {"train", "val"}
        before = {split: path.read_bytes() for split, path in manifests.items()}
        perception = cache.load_frozen_perception(cache.DEFAULT_PERCEPTION_CHECKPOINT)
        expected = FrozenPerceptionGaussianRiskModel.perception_checksum(SimpleNamespace(perception=perception))
        assert not perception.training
        assert all(not parameter.requires_grad for parameter in perception.parameters())
        for split in manifests:
            dataset = cache.CachedRiskPlannerDataset(cache_dir, split)
            assert dataset.manifest["dataset_mode"] == mode
            assert (dataset.manifest["train_logs_count"], dataset.manifest["val_logs_count"]) == log_counts
            assert cache.verify_cache_perception_sha256(cache_dir, split, expected) == expected
            assert len(dataset) == 4
            assert dataset.index[2][0] != dataset.index[3][0]
            specs = {name: (shape, torch.float32) for name, shape in FEATURE_SHAPES.items()}
            specs.update(TARGET_SPECS)
            for sample in dataset:
                assert set(sample) == {"token", *specs}
                assert sample["gt_trajectory_mask"].all()
                assert not (sample["matched_gt_future_mask"] & ~sample["agent_visible_mask"][:, None]).any()
                for name, (shape, dtype) in specs.items():
                    value = sample[name]
                    assert value.shape == shape and value.dtype == dtype, name
                    if dtype == torch.float32:
                        assert torch.isfinite(value).all(), name

        def unexpected_rebuild(*args, **kwargs):
            pytest.fail("An intact, matching cache must be reused")

        monkeypatch.setattr(cache, "_build_worker", unexpected_rebuild)
        assert cache.build_perception_cache(**build) == manifests
        assert {split: path.read_bytes() for split, path in manifests.items()} == before
    finally:
        torch.set_num_threads(threads)
        torch.backends.mha.set_fastpath_enabled(fastpath)


def test_pdms_gaussian_noise_is_token_stable():
    from tools.run_riskplanner_ablation_pdms import _TokenNoise, _token_seed

    cpu, shape = torch.device("cpu"), (8, 8, 4)
    tokens = ("first", "second", "third")
    with _TokenNoise(tokens, shape, False, cpu):
        batched = torch.randn((len(tokens), *shape), device=cpu)
    with _TokenNoise(tokens[::-1], shape, True, cpu):
        permuted = torch.randn((len(tokens) * shape[0], *shape[1:]), device=cpu)
    assert torch.equal(batched, permuted.reshape_as(batched).flip((0,)))
    for sample, token in zip(batched, tokens):
        generator = torch.Generator(device=cpu).manual_seed(_token_seed(token))
        assert torch.equal(sample, torch.randn(shape, generator=generator, device=cpu))


def test_pdms_cluster_bootstrap_preserves_paired_logs():
    from tools.run_riskplanner_ablation_pdms import METRICS, _summarize

    baseline = [{"token": f"token-{i}", "log_name": log, **dict.fromkeys(METRICS, 0.0)}
                for i, log in enumerate(("large", "large", "small"))]
    variant = [{**row, "score": float(row["log_name"] == "small")} for row in baseline]
    result = _summarize({"M0": baseline, "M1": variant}, "M0", 1_000)
    assert result["M1"]["scenes"] == 3
    assert result["M1"]["logs"] == 2
    assert result["M1"]["paired_vs_m0"]["score"] == {"delta": 1 / 3, "ci95": [0.0, 1.0]}
    assert result["M0"]["paired_vs_m0"]["score"] == {"delta": 0.0, "ci95": [0.0, 0.0]}


@pytest.mark.parametrize(("split", "has_mini", "include_disjoint"), (
    (None, False, False),
    ("navtest_12146", False, False),
    ("navtest_12146", True, False),
    ("navtest_12146", True, True),
    ("mini_val_794", True, False),
))
def test_pdms_cli_writes_only_selected_splits_in_variant_order(
    split, has_mini, include_disjoint, local_cache, monkeypatch,
):
    from tools import run_riskplanner_ablation_pdms as pdms

    source = local_cache / "perception.ckpt"
    source.touch()
    checkpoints = []
    for label in ("M3", "M2", "M1_beta", "M1_alpha", "M0"):
        path = local_cache / f"{label}.ckpt"
        torch.save({"riskplanner_config": {"variant": label[:2]}}, path)
        checkpoints.append(f"{label}={path}")
    mini_dir = local_cache / "navsim_logs" / "mini"
    if has_mini:
        mini_dir.mkdir(parents=True)
        (mini_dir / "mini-log.pkl").touch()

    mini_row = ("mini-token", "mini-log", local_cache / "metric-cache")
    navtest_rows = [(f"token-{index}", "test-log", mini_row[2]) for index in range(10_781)]
    navtest_rows.insert(0, mini_row)
    requested_split = split or "navtest_12146"

    def rows_for_split(cache_split, dataset_root):
        assert dataset_root == local_cache
        assert cache_split == pdms.SPLITS[requested_split]
        return [mini_row] if split == "mini_val_794" else navtest_rows

    def score(rows, labels, mini_logs, workers):
        assert list(labels) == ["M3", "M2", "M1_beta", "M1_alpha", "M0"]
        return {label: [{"token": token, "log_name": log, "in_mini_logs": log in mini_logs,
                         **dict.fromkeys(pdms.METRICS, int(label[1]) / 10)} for token, log, _ in rows]
                for label in labels}

    output_dir = local_cache / "report"
    argv = ["run_riskplanner_ablation_pdms.py", "--checkpoints", *checkpoints,
            "--perception-checkpoint", str(source), "--dataset-root", str(local_cache),
            "--output-dir", str(output_dir), "--cache-dir", str(local_cache / "features"),
            "--limit", "2", "--bootstrap-replicates", "10"]
    if split:
        argv += ["--split", split]
    if include_disjoint:
        argv += ["--include-mini-disjoint"]
    monkeypatch.chdir(cache.REPO_ROOT)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(pdms, "load_frozen_perception", lambda _: None)
    monkeypatch.setattr(pdms, "perception_state_sha256", lambda _: "ab" * 32)
    monkeypatch.setattr(pdms, "pdms_rows", rows_for_split)
    monkeypatch.setattr(pdms, "_infer", lambda rows, directory, name, specs, args: specs)
    monkeypatch.setattr(pdms, "_score", score)
    pdms.main()

    expected_splits = [requested_split, pdms.DISJOINT_SPLIT] if include_disjoint else [requested_split]
    expected_labels = ["M0", "M1_alpha", "M1_beta", "M2", "M3"]
    with (output_dir / "ablation_pdms_table.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    assert [(row["split"], row["checkpoint"]) for row in table] == [
        (name, label) for name in expected_splits for label in expected_labels
    ]
    assert float(table[4]["score_delta_vs_M0"]) == pytest.approx(0.3)
    assert float(table[4]["score_ci95_low"]) == pytest.approx(0.3)
    report = (output_dir / "ablation_pdms_report.md").read_text().splitlines()
    assert [line[3:] for line in report if line.startswith("## ") and line != "## Checkpoints"] == expected_splits
    assert [line.split("|")[1].strip() for line in report if line.startswith("| M")] == expected_labels * len(expected_splits)
    assert any("+0.3000 [+0.3000, +0.3000]" in line for line in report if line.startswith("| M3 "))
    assert {path.name for path in output_dir.glob("*_per_token.csv")} == {
        f"{name}_{label}_per_token.csv" for name in expected_splits for label in expected_labels
    }
    with (output_dir / f"{requested_split}_M0_per_token.csv").open(newline="") as stream:
        assert next(csv.DictReader(stream))["in_mini_logs"] == str(has_mini)


def test_real_metric_cache_split_counts():
    if not cache.METRIC_CACHE_ROOT.is_dir() or not (cache.DEFAULT_DATASET_ROOT / "navsim_logs" / "mini").is_dir():
        pytest.skip("The real mini logs and metric-cache metadata are required")
    train, val = cache.mini_log_splits(cache.DEFAULT_DATASET_ROOT)
    held_out = {path.stem for path in val}
    mini_logs = held_out | {path.stem for path in train}
    mini_rows = cache.pdms_rows("mini_val_pdms")
    navtest_rows = cache.pdms_rows("navtest_pdms")
    assert len(mini_rows) == 794 and {log for _, log, _ in mini_rows} == held_out
    assert len(navtest_rows) == 12_146 and len({log for _, log, _ in navtest_rows}) == 136
    assert sum(log not in mini_logs for _, log, _ in navtest_rows) == 10_781
