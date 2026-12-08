"""Option 2A audit against the official checkpoints and real, paired caches."""

import os
import pickle
import subprocess
import sys

import pytest
import torch
from torch.utils.data import default_collate

from navsim.agents.riskplanner.cache_builder import CachedRiskPlannerDataset, pdms_rows
from navsim.agents.riskplanner.dual_branch_cache import (
    PairedDualBranchDataset, encode_features, load_navtest_features, navtest_batches, navtest_seed,
)
from navsim.agents.riskplanner.dual_branch_config import (
    CACHE_6CAM, MEANFUSER, NAVTEST_FEATURES, ROOT, VARIANTS, DualBranchConfig,
)
from navsim.agents.riskplanner.dual_branch_model import (
    QUERY_SHAPES, DualBranchRiskPlanner, frozen_manifest, load_official_meanfuser, state_sha256,
)
from navsim.agents.riskplanner.dual_branch_runtime import configure_runtime
from navsim.planning.script.run_dual_branch_ablation import device_batch

AUDITED_TRAJECTORIES = ROOT / "logs/1206/meanfuser_pdms_eval/navtest_12146/trajectories.pkl"


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.fail("The real Option 2A parity audit requires CUDA")
    configure_runtime()
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture(scope="module")
def train_cache(device, tmp_path_factory):
    directory = tmp_path_factory.mktemp("encoder-smoke")
    result = subprocess.run([
        sys.executable, "-B", "-m", "navsim.agents.riskplanner.dual_branch_cache",
        "--split", "train", "--limit", "16", "--cache-3cam-dir", str(directory),
        "--gpus", os.environ.get("OPTION2A_TEST_GPU", "4"), "--io-threads", "4",
    ], cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout)
    return directory


def test_train_camera_cache_smoke(train_cache):
    dataset = PairedDualBranchDataset(train_cache, CACHE_6CAM, "train", limit=16)
    assert len(dataset) == 16
    assert dataset.tokens == dataset.perception.manifest["tokens"][:16]
    for index, token in enumerate(dataset.tokens):
        sample = dataset[index]
        assert sample["token"] == token
        assert sample["gt_trajectory_mask"].all()
        for key, value in sample["encoder"].items():
            assert value.shape == QUERY_SHAPES[key]
            assert value.dtype == torch.float32
            assert value.isfinite().all()
    print(f"3-camera FP32 cache aligned to all {len(dataset)} 6-camera tokens")


def test_pipeline_default_commands_without_launching(tmp_path):
    launcher = ROOT / "scripts/training/run_dual_branch_2a_pipeline.sh"
    python_stub = tmp_path / "python"
    python_stub.write_text('#!/usr/bin/env bash\nprintf "%s|%s|%s\\n" "$TMPDIR" "${CUDA_VISIBLE_DEVICES:-}" "$*"\n')
    python_stub.chmod(0o700)
    options = ("GPUS", "VARIANTS", "EPOCHS", "BATCH_SIZE", "OUTPUT_DIR", "CACHE_3CAM_DIR", "CACHE_6CAM_DIR",
               "CUDA_VISIBLE_DEVICES")
    env = {key: value for key, value in os.environ.items() if key not in options}
    result = subprocess.run(["bash", str(launcher)], cwd=ROOT, env={**env, "PYTHON_BIN": str(python_stub)},
                            check=True, capture_output=True, text=True)
    rows = [line.split("|", 2) for line in result.stdout.splitlines()]
    assert len(rows) == 5
    assert all(tmp == str(ROOT / "logs/1208/tmp") and len(tmp) < 60 for tmp, _, _ in rows)
    assert "dual_branch_cache" in rows[0][2] and "--gpus 2,3,4,5" in rows[0][2]
    for (_, devices, command), variant in zip(rows[1:4], ("M3_2A", "M2_2A", "M1_2A")):
        assert devices == "2,3,4,5"
        assert command.startswith("-B -m torch.distributed.run --standalone --nproc-per-node=4")
        assert f"train --variant {variant}" in command and "--epochs 6 --batch-size 32" in command
    assert "run_dual_branch_ablation evaluate" in rows[-1][2]
    assert "--cpu-workers 28" in rows[-1][2]


@torch.no_grad()
def test_epoch_zero_official_navtest_parity(device):
    official = load_official_meanfuser(MEANFUSER).to(device)
    six_cam = CachedRiskPlannerDataset(CACHE_6CAM, "navtest_pdms")
    indices = {token: index for index, token in enumerate(six_cam.tokens)}
    batches = navtest_batches(pdms_rows("navtest_pdms"))
    with AUDITED_TRAJECTORIES.open("rb") as stream:
        archived = pickle.load(stream)
    inputs, references = [], []
    archived_max_error = 0.
    for group in (batches[0], batches[len(batches) // 2]):
        tokens = [row[0] for row in group]
        features = [load_navtest_features(NAVTEST_FEATURES, token, log) for token, log, _ in group]
        encoder = encode_features(official, features, device)
        collated = device_batch(default_collate([{**six_cam[indices[token]], "encoder": {
            key: value[index].cpu() for key, value in encoder.items()
        }} for index, token in enumerate(tokens)]), device)
        navtest_seed(tokens, device)
        raw = default_collate(features)
        raw = {name: [value.to(device) for value in values] for name, values in raw.items()}
        reference = official(raw)["trajectory"]
        archived_reference = torch.as_tensor([archived[token]["conservative"]["paths"][0].tolist() for token in tokens],
                                             device=device, dtype=reference.dtype)
        archived_max_error = max(archived_max_error, (reference - archived_reference).abs().max().item())
        torch.testing.assert_close(reference, archived_reference, atol=1e-5, rtol=0)
        inputs.append((tokens, collated))
        references.append(reference)
    print(f"Official live-encoder vs archived trajectories, max abs error {archived_max_error:.9g}")

    fp16_max_error = 0.
    for variant in VARIANTS:
        model = DualBranchRiskPlanner(DualBranchConfig(variant=variant)).to(device).eval()
        max_error = 0.
        for (tokens, batch), reference in zip(inputs, references):
            assert not model.meanfuser.training
            assert all(not parameter.requires_grad for parameter in model.meanfuser.parameters())
            navtest_seed(tokens, device)
            actual = model(batch)["trajectory"]
            torch.testing.assert_close(actual, reference, atol=1e-5, rtol=0)
            max_error = max(max_error, (actual - reference).abs().max().item())
            if variant == "M0_2A":
                fp16_batch = {**batch, "encoder": {key: value.half().float() for key, value in batch["encoder"].items()}}
                navtest_seed(tokens, device)
                fp16_error = (model(fp16_batch)["trajectory"] - reference).abs().max().item()
                fp16_max_error = max(fp16_max_error, fp16_error)
        print(f"{variant} compared on {sum(map(len, references))} navtest scenes, max abs error {max_error:.9g}")
    assert fp16_max_error > 1e-5
    print(f"FP16 relative to FP32 on paired navtest scenes, max abs error {fp16_max_error:.9g}")


@pytest.mark.parametrize("variant", VARIANTS[1:])
def test_frozen_planner_and_adapter_gradients(variant, train_cache, device, tmp_path):
    torch.manual_seed(1208)
    config = DualBranchConfig(variant=variant)
    dataset = PairedDualBranchDataset(train_cache, CACHE_6CAM, "train", limit=16)
    batch = device_batch(default_collate([dataset[index] for index in range(8)]), device)
    assert all(not value.requires_grad for value in batch.values() if isinstance(value, torch.Tensor))
    model = DualBranchRiskPlanner(config).to(device).train()
    assert not model.meanfuser.training
    assert not any(module.training for module in model.meanfuser.modules())
    model_parameters = dict(model.meanfuser.named_parameters())
    before = state_sha256(model.meanfuser.state_dict())
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=config.lr, weight_decay=config.weight_decay)
    assert hasattr(model, "read_risk_head") == config.use_read
    assert config.arm_risk_loss_weight == config.mf_risk_loss_weight == 0.
    if config.use_read:
        checkpoint = torch.load(config.read_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        warm = {key.removeprefix("model.").removeprefix("read_risk_head."): value
                for key, value in checkpoint["state_dict"].items()
                if key.removeprefix("model.").startswith("read_risk_head.")}
        assert len(warm) == 18
        assert state_sha256(warm) == state_sha256(model.read_risk_head.state_dict())

    first = model(batch, compute_loss=True)
    objective = config.arm_loss_weight * first["arm_loss"] + config.meanflow_loss_weight * first["meanflow_loss"]
    if config.use_read:
        read_parameters = list(model.read_risk_head.parameters())
        planning_to_read = torch.autograd.grad(objective, read_parameters, allow_unused=True, retain_graph=True)
        assert all(grad is None for grad in planning_to_read)
        read_to_adapters = torch.autograd.grad(
            first["read_field_loss"], [p for name, p in trainable.items() if not name.startswith("read_risk_head.")],
            allow_unused=True, retain_graph=True,
        )
        assert all(grad is None for grad in read_to_adapters)
        objective = objective + 0.5 * first["read_field_loss"]
    torch.testing.assert_close(first["loss"], objective, atol=0, rtol=0)
    first["loss"].backward()
    delayed = ("uncertainty_agent_encoder.", "unc_norm.", "unc_cross_attn.",
               "bev_risk_encoder.0.", "proposal_risk_mlp.0.")
    for name, p in trainable.items():
        assert p.grad is not None and p.grad.isfinite().all(), name
        assert bool(torch.count_nonzero(p.grad)) == (not name.startswith(delayed)), name
    torch.nn.utils.clip_grad_norm_(trainable.values(), config.max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert all(not p.requires_grad and p.grad is None for p in model_parameters.values())
    assert state_sha256(model.meanfuser.state_dict()) == before
    del first, objective

    second = model(batch, compute_loss=True)
    # Check each frozen head's loss independently before checking the combined objective.
    arm_weights = [model.unc_gate, model.unc_cross_attn.out_proj.weight]
    flow_weights = [model.unc_gate, model.unc_cross_attn.out_proj.weight, model.uncertainty_bev_adapter[1].weight]
    if config.use_risk:
        arm_weights.append(model.proposal_risk_mlp[-1].weight)
        flow_weights.append(model.bev_risk_encoder[-1].weight)
    for name, weights in (("arm_loss", arm_weights), ("meanflow_loss", flow_weights)):
        grads = torch.autograd.grad(second[name], weights, retain_graph=True)
        assert all(grad.isfinite().all() and torch.count_nonzero(grad) for grad in grads), name
    second["loss"].backward()
    for name, p in trainable.items():
        assert p.grad is not None and p.grad.isfinite().all() and torch.count_nonzero(p.grad), name
    assert all(p.grad is None and not p.requires_grad for p in model_parameters.values())
    assert state_sha256(model.meanfuser.state_dict()) == before

    path = tmp_path / "adapters.ckpt"
    frozen = frozen_manifest(config)
    torch.save(model.adapter_checkpoint(frozen, epoch=1), path)
    payload = torch.load(path, weights_only=True)
    assert path.stat().st_size < 10_000_000
    assert payload["state_dict"].keys() == trainable.keys()
    model.load_adapters(payload, frozen)
    with pytest.raises(ValueError, match="SHA-256"):
        model.load_adapters(payload, {**frozen, "meanfuser_checkpoint": "0" * 64})
    print(f"{variant} frozen SHA-256 {before}, {len(model_parameters)} frozen tensors, "
          f"{len(trainable)} of {len(trainable)} trainable tensors with nonzero gradients after the first update, "
          f"{path.stat().st_size:,}-byte checkpoint")
