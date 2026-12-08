"""Train the nested RiskPlanner variants from frozen six-camera perception caches."""

import argparse
import csv
import json
import math
import os
import random
from dataclasses import asdict
from datetime import datetime
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from navsim.agents.gaussian_risk_field.read_risk_head import ego_circle_centers
from navsim.agents.gaussian_risk_field.risk_losses_and_metrics import GaussianRiskMetrics
from navsim.agents.riskplanner import RiskPlannerConfig, RiskPlannerLoss, RiskPlannerMeanFuserModel


REPO_ROOT = Path(__file__).resolve().parents[3]
LOGS_ROOT = REPO_ROOT / "logs"
RUN_ROOT = LOGS_ROOT / os.environ.get("RISKPLANNER_LOG_DATE", datetime.now().strftime("%m%d"))


class ShardTrainingSampler(DistributedSampler):
    """Shuffle shards and their contents while preserving worker read locality."""

    def __init__(self, dataset, world_size, rank, seed, shard_sizes):
        super().__init__(dataset, num_replicas=world_size, rank=rank, seed=seed)
        self.shard_sizes = shard_sizes

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        starts = np.cumsum([0, *self.shard_sizes[:-1]])
        order = torch.randperm(len(self.shard_sizes), generator=generator).tolist()
        indices = []
        for shard in order:
            rows = torch.randperm(self.shard_sizes[shard], generator=generator)
            indices.extend((rows + int(starts[shard])).tolist())
        repeats = math.ceil(self.total_size / len(indices))
        indices = (indices * repeats)[:self.total_size]
        return iter(indices[self.rank:self.total_size:self.num_replicas])


class ValidationSampler(Sampler):
    """Use every held-out frame once, including uneven final batches."""

    def __init__(self, dataset, world_size, rank):
        self.indices = range(rank, len(dataset), world_size)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def _device_batch(batch, device):
    return {key: value.to(device, non_blocking=device.type == "cuda")
            for key, value in batch.items() if isinstance(value, torch.Tensor)}


@torch.no_grad()
def validate(model, loader, config, device, seed, mixed_precision):
    model.eval()
    safety = GaussianRiskMetrics(config)
    sums = torch.zeros(5, device=device, dtype=torch.float64)
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        for raw in loader:
            target = _device_batch(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                prediction = model.predict_trajectory(target)
            mask = target["gt_trajectory_mask"].bool()
            if "sample_valid" in target:
                mask = mask & target["sample_valid"][:, None].bool()
            error = (prediction[..., :2] - target["gt_trajectory"][..., :2]).norm(dim=-1)
            circles = ego_circle_centers(prediction, config.ego_circle_offsets_m)
            collision = safety._touches_obstacle(
                circles, target["future_agent_boxes"], target["future_agent_valid"].bool() & mask[..., None],
            )
            # The borrowed off-road check is frame-level. Test only labelled trajectory steps.
            batch_size, horizon = mask.shape
            offroad = safety._touches_offroad(
                circles.reshape(batch_size * horizon, 1, circles.shape[-2], 2),
                target["gt_drivable_mask"].float().repeat_interleave(horizon, dim=0),
            ).reshape_as(mask)
            sums += torch.stack((torch.where(mask, error, 0.).sum(dtype=torch.float64), mask.sum(),
                                 collision.sum(), (offroad & mask).any(dim=-1).sum(), mask.any(dim=-1).sum()))
    if dist.is_initialized():
        dist.all_reduce(sums)
    total_error, steps, collisions, offroads, frames = sums.tolist()
    if not steps or not frames:
        raise ValueError("Validation cache has no labelled trajectories")
    ade, collision_rate, offroad_rate = total_error / steps, collisions / frames, offroads / frames
    metrics = {"val/ade": ade, "val/collision_rate": collision_rate, "val/offroad_rate": offroad_rate,
               "val/composite": ade + 2.0 * collision_rate + offroad_rate, "val/frames": int(frames)}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Non-finite validation metrics")
    return metrics


def _optimizer(model, config, steps_per_epoch, epochs):
    pretrained_prefixes = []
    if config.warm_start_meanfuser:
        pretrained_prefixes.extend(f"{name}." for name in model.shared_module_names)
    if getattr(model, "read_head_warm_started", False):
        pretrained_prefixes.append("read_risk_head.")
    pretrained_prefixes = tuple(pretrained_prefixes)
    groups = {"new": [], "pretrained": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            pretrained = bool(pretrained_prefixes) and name.startswith(pretrained_prefixes)
            groups["pretrained" if pretrained else "new"].append(parameter)
    param_groups = [{"params": groups["new"], "lr": config.lr}]
    if groups["pretrained"]:
        param_groups.append({"params": groups["pretrained"], "lr": config.pretrained_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)

    def schedule(step):
        if step < steps_per_epoch:
            return (step + 1) / steps_per_epoch
        remaining = max(1, (epochs - 1) * steps_per_epoch - 1)
        progress = min(1., (step - steps_per_epoch) / remaining)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    return optimizer, scheduler


def _train_epoch(model, loss_fn, loader, optimizer, scheduler, device, mixed_precision, epoch):
    model.train()
    totals = {}
    count = 0
    steps = max(1, len(loader))
    for step_index, raw in enumerate(loader):
        batch = _device_batch(raw, device)
        progress_epochs = epoch + (step_index + 0.5) / steps
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            losses = loss_fn(model(batch), batch, progress_epochs=progress_epochs)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), loss_fn.config.max_grad_norm)
        optimizer.step()
        scheduler.step()
        samples = len(batch["ego_status"])
        for name, value in losses.items():
            if name not in totals:
                totals[name] = torch.zeros((), device=device, dtype=torch.float64)
            totals[name] += samples * value.detach()
        count += samples
    values = torch.stack([*totals.values(), torch.tensor(count, device=device, dtype=torch.float64)])
    if dist.is_initialized():
        dist.all_reduce(values)
    reduced = values.tolist()
    if not all(math.isfinite(value) for value in reduced):
        raise FloatingPointError("Non-finite training losses")
    return {f"train/{name}": value / reduced[-1] for name, value in zip(totals, reduced)}


def _save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _train(args, config, output, rank, world_size, device):
    from navsim.agents.riskplanner.cache_builder import (
        CachedRiskPlannerDataset, load_frozen_perception, perception_state_sha256,
    )

    if rank == 0:
        (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    train_data = CachedRiskPlannerDataset(args.cache_dir, "train")
    val_data = CachedRiskPlannerDataset(args.cache_dir, "val")
    if args.require_full_trainval:
        for split, dataset in (("train", train_data), ("val", val_data)):
            mode = dataset.manifest.get("dataset_mode")
            if mode != "full_trainval":
                raise ValueError(f"--require-full-trainval needs a full_trainval {split} cache, found {mode!r}")
    train_sha = perception_state_sha256(load_frozen_perception(config.perception_checkpoint))
    if any(dataset.perception_sha256 != train_sha for dataset in (train_data, val_data)):
        raise ValueError("Training and validation caches must match the frozen perception checkpoint")
    if not len(train_data) or not len(val_data):
        raise ValueError("Training and validation caches must be nonempty")
    shard_sizes = [sum(1 for _ in rows) for _, rows in groupby(train_data.index, key=lambda row: row[0])]
    train_sampler = ShardTrainingSampler(train_data, world_size, rank, args.seed, shard_sizes)
    val_sampler = ValidationSampler(val_data, world_size, rank)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda",
                         persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_data, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_data, sampler=val_sampler, **loader_kwargs)

    torch.manual_seed(args.seed)
    model = RiskPlannerMeanFuserModel(config).to(device)
    loss_fn = RiskPlannerLoss(config).to(device)
    optimizer, scheduler = _optimizer(model, config, len(train_loader), args.epochs)
    train_model = model
    if world_size > 1:
        device_ids = [device.index] if device.type == "cuda" else None
        train_model = DistributedDataParallel(model, device_ids=device_ids, broadcast_buffers=False)
    torch.manual_seed(args.seed + rank)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best = math.inf
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        training = _train_epoch(train_model, loss_fn, train_loader, optimizer, scheduler, device, mixed_precision, epoch)
        validation = validate(model, val_loader, config, device, args.seed + rank, mixed_precision)
        if rank == 0:
            values = {"epoch": epoch + 1, **training, **validation}
            with (output / "metrics.csv").open("a" if epoch else "w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(values))
                if not epoch:
                    writer.writeheader()
                writer.writerow(values)
            with (output / f"validation_epoch_{epoch + 1:03d}.json").open("w") as stream:
                json.dump({"epoch": epoch + 1, **validation}, stream, indent=2, allow_nan=False)
                stream.write("\n")

            score = validation["val/composite"]
            best = min(best, score)
            payload = {"state_dict": model.state_dict(), "riskplanner_config": asdict(config),
                       "variant": config.variant, "epoch": epoch + 1, "metrics": validation, "best_score": best,
                       "perception_sha256": train_sha, "optimizer_state_dict": optimizer.state_dict(),
                       "scheduler_state_dict": scheduler.state_dict()}
            _save_checkpoint(output / "checkpoints" / "last.ckpt", payload)
            if score == best:
                _save_checkpoint(output / "checkpoints" / "best.ckpt", payload)
            print(f"{config.variant} epoch {epoch + 1}/{args.epochs} | "
                  f"loss {training['train/loss']:.4f} | validation {score:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("M0", "M1", "M2", "M3"))
    parser.add_argument("--cache-dir", type=Path, default=RUN_ROOT / "frozen_epoch05_trainval_cache")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--perception-checkpoint", type=Path)
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per GPU")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--require-full-trainval", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.num_workers < 0:
        parser.error("Epochs, batch size and learning rate must be positive, and workers nonnegative")
    overrides = {name: str(value) for name, value in (
        ("perception_checkpoint", args.perception_checkpoint), ("calibration_json", args.calibration_json),
    ) if value is not None}
    config = RiskPlannerConfig.for_variant(args.variant, lr=args.lr, **overrides)
    output = (args.output_dir or RUN_ROOT / "ablation_full_m3_m0" / args.variant).resolve()
    if LOGS_ROOT.resolve() not in output.parents:
        parser.error(f"--output-dir must be inside {LOGS_ROOT}")
    if (output / "checkpoints" / "last.ckpt").exists():
        parser.error(f"{output} already contains a run. Choose a fresh --output-dir")

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        _train(args, config, output, rank, world_size, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
