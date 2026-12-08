"""Train Option 2A adapters and score paired official navtest trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import groupby
import json
import math
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, default_collate

from navsim.agents.riskplanner.cache_builder import parse_gpus, pdms_rows
from navsim.agents.riskplanner.dual_branch_cache import PairedDualBranchDataset, navtest_batches, navtest_seed
from navsim.agents.riskplanner.dual_branch_config import CACHE_3CAM, CACHE_6CAM, DAY, VARIANTS, DualBranchConfig
from navsim.agents.riskplanner.dual_branch_model import DualBranchRiskPlanner, frozen_manifest
from navsim.agents.riskplanner.dual_branch_runtime import configure_runtime, output_path, restrict_writes, stage_maps
from navsim.planning.script.run_riskplanner_ablation import ShardTrainingSampler, ValidationSampler
from tools.run_riskplanner_ablation_pdms import (
    BOOTSTRAP_SEED, METRICS, _atomic_text, _init_score_worker, _score_one, _summarize, _write_csv,
)

BASELINE = "M0_2A"
BASELINE_PDMS_PERCENT = "89.02437"
SPLIT = "navtest_12146"
LOSS_NAMES = ("loss", "arm_loss", "meanflow_loss", "read_field_loss")


def device_batch(batch, device):
    data = {key: value.to(device, non_blocking=True) for key, value in batch.items()
            if isinstance(value, torch.Tensor)}
    data["encoder"] = {key: value.to(device, non_blocking=True) for key, value in batch["encoder"].items()}
    return data


def _schedule(optimizer, config, steps_per_epoch, epochs):
    total = steps_per_epoch * epochs
    warmup = min(total - 1, math.ceil(config.warmup_epochs * steps_per_epoch))
    floor = config.min_lr / config.lr

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, total - 1 - warmup))
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _loss_epoch(model, loader, device, *, optimizer=None, scheduler=None, grad_clip=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(len(LOSS_NAMES) + 1, dtype=torch.float64, device=device)
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(device_batch(batch, device), compute_loss=True)
            if training:
                outputs["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            size = len(batch["token"])
            totals[-1] += size
            for index, key in enumerate(LOSS_NAMES):
                if key in outputs:
                    totals[index] += outputs[key].detach() * size
            if training and step % 100 == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
                print(f"training {step:,}/{len(loader):,} steps, batch loss {outputs['loss'].item():.5f}", flush=True)
    if dist.is_initialized():
        dist.all_reduce(totals)
    metrics = (totals[:-1] / totals[-1]).cpu().tolist()
    if not all(map(math.isfinite, metrics)):
        raise ValueError("Nonfinite training or validation loss")
    return dict(zip(LOSS_NAMES if model_config(model).use_read else LOSS_NAMES[:-1], metrics))


def model_config(model):
    return (model.module if isinstance(model, DistributedDataParallel) else model).config


def _save_checkpoint(path, model, frozen, **metadata):
    temporary = path.with_suffix(".partial")
    torch.save(model.adapter_checkpoint(frozen, **metadata), temporary)
    if temporary.stat().st_size >= 10_000_000:
        temporary.unlink()
        raise ValueError("Option 2A adapter checkpoint exceeds 10 MB")
    temporary.replace(path)


def train(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        torch.manual_seed(args.seed + rank)
        config = DualBranchConfig(variant=args.variant)
        frozen = frozen_manifest(config)
        train_set, val_set = (PairedDualBranchDataset(args.cache_3cam_dir, args.cache_6cam_dir, split, frozen=frozen)
                              for split in ("train", "val"))
        shard_sizes = [sum(1 for _ in group) for _, group in
                       groupby(train_set.perception.index, key=lambda pointer: pointer[0])]
        sampler = ShardTrainingSampler(train_set, world, rank, args.seed, shard_sizes)
        load_options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
        if args.num_workers:
            load_options.update(prefetch_factor=1, persistent_workers=True)
        train_loader = DataLoader(train_set, sampler=sampler, **load_options)
        val_loader = DataLoader(val_set, sampler=ValidationSampler(val_set, world, rank), **load_options)

        model = DualBranchRiskPlanner(config).to(device)
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                      lr=config.lr, weight_decay=config.weight_decay)
        scheduler = _schedule(optimizer, config, len(train_loader), args.epochs)
        distributed_model = (DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
                             if world > 1 else model)
        output = output_path(args.output_dir)
        checkpoints = output / "checkpoints"
        if rank == 0:
            checkpoints.mkdir(parents=True, exist_ok=True)

        def validation():
            # Repeat the same proposal/time-noise stream for every epoch.
            with torch.random.fork_rng(devices=[local_rank]):
                torch.cuda.default_generators[local_rank].manual_seed(args.seed + rank)
                return _loss_epoch(model, val_loader, device)

        best = validation()
        if rank == 0:
            _save_checkpoint(checkpoints / "best.ckpt", model, frozen, epoch=0, val=best)
            history = [{"epoch": 0, "val": best}]
            _atomic_text(output / "history.json", json.dumps(history, indent=2) + "\n")
            print(f"{args.variant} epoch 0 val loss {best['loss']:.6f}", flush=True)
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            training = _loss_epoch(distributed_model, train_loader, device, optimizer=optimizer,
                                   scheduler=scheduler, grad_clip=config.max_grad_norm)
            val = validation()
            if rank == 0:
                record = {"epoch": epoch + 1, "train": training, "val": val}
                _save_checkpoint(checkpoints / "last.ckpt", model, frozen, **record)
                if val["loss"] < best["loss"]:
                    best = val
                    _save_checkpoint(checkpoints / "best.ckpt", model, frozen, **record)
                history.append(record)
                _atomic_text(output / "history.json", json.dumps(history, indent=2) + "\n")
                print(json.dumps(record), flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _load_eval_models(specs, device):
    models = {}
    for label, config_spec, path, frozen in specs:
        if label == "M0_2A_fp16":
            continue  # Same official model as the FP32 baseline.
        config = DualBranchConfig(**config_spec)
        model = DualBranchRiskPlanner(config)
        if path is not None:
            model.load_adapters(torch.load(path, map_location="cpu", weights_only=True), frozen)
        models[label] = model.to(device).eval()
    return models


@torch.no_grad()
def _predict_worker(rank, parts, specs, cache_3cam, cache_6cam, directory):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    models = _load_eval_models(specs, device)
    dataset = PairedDualBranchDataset(cache_3cam, cache_6cam, "navtest_pdms", frozen=specs[0][3])
    positions = {token: index for index, token in enumerate(dataset.tokens)}
    tokens_seen, outputs = [], {label: [] for label, *_ in specs}
    for batch_index, group in enumerate(parts[rank], 1):
        tokens = [row[0] for row in group]
        batch = device_batch(default_collate([dataset[positions[token]] for token in tokens]), device)
        tokens_seen.extend(tokens)
        for label in outputs:
            inputs = batch
            model_label = label
            if label == "M0_2A_fp16":
                inputs = {**batch, "encoder": {name: query.half().float() for name, query in batch["encoder"].items()}}
                model_label = BASELINE
            navtest_seed(tokens, device)
            outputs[label].append(models[model_label](inputs)["trajectory"].cpu())
        if batch_index % 50 == 0 or batch_index == len(parts[rank]):
            print(f"Inference GPU rank {rank}: {len(tokens_seen):,} scenes", flush=True)
    torch.save({"tokens": tokens_seen, "predictions": {label: torch.cat(batches) for label, batches in outputs.items()}},
               directory / f"rank{rank:02d}.pt")


def _inference(rows, specs, args, gpus, output):
    batches = navtest_batches(rows)
    parts = [batches[rank::len(gpus)] for rank in range(len(gpus))]
    with TemporaryDirectory(prefix="inference-", dir=output) as scratch:
        scratch = Path(scratch)
        torch.multiprocessing.spawn(_predict_worker, args=(
            parts, specs, args.cache_3cam_dir, args.cache_6cam_dir, scratch,
        ), nprocs=len(parts))
        predictions = {}
        for rank in range(len(parts)):
            result = torch.load(scratch / f"rank{rank:02d}.pt", weights_only=True)
            arrays = {label: values.numpy() for label, values in result["predictions"].items()}
            for offset, token in enumerate(result["tokens"]):
                if token in predictions or not all(np.isfinite(values[offset]).all() for values in arrays.values()):
                    raise ValueError(f"Invalid inference results for {token}")
                predictions[token] = {label: values[offset] for label, values in arrays.items()}
    if predictions.keys() != {row[0] for row in rows}:
        raise ValueError("Inference and metric-cache tokens differ")
    return predictions


def _score(rows, predictions, workers):
    by_label = {label: [] for label in next(iter(predictions.values()))}
    jobs = ((row, predictions[row[0]], False) for row in rows)
    multiprocessing.set_forkserver_preload(["tools.run_riskplanner_ablation_pdms", "navsim.evaluate.pdm_score"])
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_score_worker,
                             mp_context=multiprocessing.get_context("forkserver")) as pool:
        for index, results in enumerate(pool.map(_score_one, jobs, chunksize=8), 1):
            for label, result in results.items():
                by_label[label].append({key: result[key] for key in ("token", "log_name", *METRICS)})
            if index % 1000 == 0 or index == len(rows):
                print(f"Scored {index:,}/{len(rows):,} scenes", flush=True)
    return by_label


def _report(output, scored, specs, replicates, parity):
    summary = _summarize(scored, BASELINE, replicates)
    records = []
    report = [
        "# RiskPlanner Option 2A NAVSIM PDMS ablation", "",
        f"Paired reference `{BASELINE}` on {SPLIT}. NAVSIM simulated 40 steps at 0.1 s.", "",
        f"Paired 95% percentile intervals resample entire logs ({replicates:,} draws, seed {BOOTSTRAP_SEED}).",
        "", "## Checkpoints", "",
    ]
    report += [f"- **{label}** — {path or 'initialization'}" for label, _, path, _ in specs]
    report += ["", f"## {SPLIT}", "",
               "| Checkpoint | Scenes | Logs | NC | DAC | DDC | TTC | Comfort | EP | PDMS | Δ PDMS (95% CI) |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rescue_table = []
    for label, rows in scored.items():
        _write_csv(output / f"{SPLIT}_{label}_per_token.csv", rows, ("token", "log_name", *METRICS))
        result = summary[label]
        entry = {"split": SPLIT, "checkpoint": label, "scenes": result["scenes"], "logs": result["logs"],
                 **result["metrics"]}
        for key, pair in result["paired_vs_m0"].items():
            entry.update({f"{key}_delta_vs_M0_2A": pair["delta"], f"{key}_ci95_low": pair["ci95"][0],
                          f"{key}_ci95_high": pair["ci95"][1]})
        before = scored[BASELINE]
        scene_events = []
        for base, candidate in zip(before, rows):
            event = {"token": base["token"], "log_name": base["log_name"]}
            for key in ("NC", "DAC", "TTC"):
                event.update({f"{key}_rescued": int(base[key] < 1 and candidate[key] == 1),
                              f"{key}_regressed": int(base[key] == 1 and candidate[key] < 1)})
            if any(event[key] for key in event if key not in ("token", "log_name")):
                scene_events.append(event)
        event_keys = tuple(f"{key}_{direction}" for key in ("NC", "DAC", "TTC")
                           for direction in ("rescued", "regressed"))
        counts = {key: sum(event[key] for event in scene_events) for key in event_keys}
        _write_csv(output / f"{SPLIT}_{label}_scene_events.csv", scene_events, ("token", "log_name", *event_keys))
        result["scene_events"] = counts
        entry.update(counts)
        records.append(entry)
        delta = result["paired_vs_m0"]["score"]
        low, high = delta["ci95"]
        metrics = [f"{result['metrics'][key]:.5f}" for key in METRICS]
        report.append("| " + " | ".join([label, str(result["scenes"]), str(result["logs"]), *metrics,
                                       f"{delta['delta']:+.5f} [{low:+.5f}, {high:+.5f}]"]) + " |")
        rescue_table.append("| " + " | ".join([label, *[str(counts[key]) for key in event_keys]]) + " |")
    report += ["", "A rescue moves a scene to full compliance. A regression moves it below full compliance.", "",
               "| Checkpoint | NC rescued | NC regressed | DAC rescued | DAC regressed | TTC rescued | TTC regressed |",
               "|---|---:|---:|---:|---:|---:|---:|", *rescue_table]
    _write_csv(output / "ablation_pdms_table.csv", records, list(records[0]))
    _atomic_text(output / "ablation_pdms_report.md", "\n".join(report) + "\n")
    _atomic_text(output / "ablation_pdms_summary.json", json.dumps({
        "baseline": BASELINE, "split": SPLIT, "bootstrap_replicates": replicates,
        "checkpoints": {label: {"path": path, "config": config, "frozen_sha256": frozen}
                        for label, config, path, frozen in specs},
        "results": {SPLIT: summary}, "initialization_parity": parity,
    }, indent=2, allow_nan=False) + "\n")
    return summary[BASELINE]["metrics"]["score"]


def evaluate(args):
    stage_maps()
    output = output_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    gpus = parse_gpus(args.gpus)
    if not gpus:
        raise ValueError("Use at least one GPU to preserve official navtest sampling")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    baseline = DualBranchConfig()
    specs = [(BASELINE, asdict(baseline), None, frozen_manifest(baseline))]
    labels = {BASELINE}
    for entry in args.checkpoints:
        label, separator, path = entry.partition("=")
        if not separator or label not in VARIANTS[1:] or label in labels:
            raise ValueError(f"Expected a unique trained variant and checkpoint as VARIANT=PATH, got {entry}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = DualBranchConfig(**saved["config"])
        if config.variant != label:
            raise ValueError(f"Checkpoint variant {config.variant} differs from {label}")
        frozen = frozen_manifest(config)
        if saved["frozen_sha256"] != frozen:
            raise ValueError(f"Frozen SHA-256 manifest differs for {label}")
        if any(frozen[key] != specs[0][3][key] for key in specs[0][3]):
            raise ValueError(f"{label} uses different frozen inputs from {BASELINE}")
        specs.append((label, asdict(config), str(Path(path).resolve()), frozen))
        labels.add(label)
    if args.verify_initialization:
        if args.checkpoints:
            raise ValueError("Run initialization verification separately from trained checkpoints")
        for label in VARIANTS[1:]:
            config = DualBranchConfig(variant=label)
            specs.append((label, asdict(config), None, frozen_manifest(config)))
        specs.append(("M0_2A_fp16", asdict(baseline), None, specs[0][3]))
    rows = pdms_rows("navtest_pdms")
    predictions = _inference(rows, specs, args, gpus, output)
    parity = None
    if args.verify_initialization:
        parity = {}
        for label, *_ in specs:
            deltas = np.stack([sample[label] - sample[BASELINE] for sample in predictions.values()])
            parity[label] = {"max_abs_trajectory_difference": float(np.abs(deltas).max()),
                             "exact_trajectories": int(np.all(deltas == 0, axis=(1, 2)).sum())}
            if label in VARIANTS and parity[label]["max_abs_trajectory_difference"] >= 1e-5:
                raise ValueError(f"Epoch-0 parity failed for {label}: {parity[label]}")
        tokens = [row[0] for row in rows]
        path = output / "epoch0_trajectories.pt"
        temporary = path.with_suffix(".partial")
        torch.save({"tokens": tokens, "trajectories": {
            label: torch.from_numpy(np.stack([predictions[token][label] for token in tokens]))
            for label, *_ in specs
        }}, temporary)
        temporary.replace(path)
    scored = _score(rows, predictions, args.cpu_workers)
    baseline_score = _report(output, scored, specs, args.bootstrap_replicates, parity)
    if f"{100 * baseline_score:.5f}" != BASELINE_PDMS_PERCENT:
        raise ValueError(f"Official {BASELINE} PDMS parity failed: {100 * baseline_score:.5f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache-3cam-dir", type=Path, default=CACHE_3CAM)
    common.add_argument("--cache-6cam-dir", type=Path, default=CACHE_6CAM)
    subparsers = parser.add_subparsers(dest="command", required=True)
    training = subparsers.add_parser("train", parents=[common])
    training.add_argument("--variant", choices=VARIANTS[1:], required=True)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--epochs", type=int, default=6)
    training.add_argument("--num-workers", type=int, default=2)
    training.add_argument("--seed", type=int, default=1208)
    evaluation = subparsers.add_parser("evaluate", parents=[common])
    evaluation.add_argument("--output-dir", type=Path, default=DAY / "ablation_dual_branch_2a/pdms_best")
    evaluation.add_argument("--checkpoints", nargs="*", default=[])
    evaluation.add_argument("--gpus", default="2,3,4,5")
    evaluation.add_argument("--cpu-workers", type=int, default=28)
    evaluation.add_argument("--bootstrap-replicates", type=int, default=10_000)
    evaluation.add_argument("--verify-initialization", action="store_true")
    args = parser.parse_args()
    if args.command == "train" and (args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0):
        parser.error("Training needs positive epoch and batch counts and a nonnegative worker count")
    if args.command == "evaluate" and (not 1 <= args.cpu_workers <= 28 or args.bootstrap_replicates < 1):
        parser.error("Scoring needs 1–28 CPU workers and a positive bootstrap count")
    configure_runtime()
    restrict_writes()
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
