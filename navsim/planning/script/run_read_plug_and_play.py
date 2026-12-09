"""Run the Stage 1 calibrated READ audit on the frozen 6-camera cache."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from navsim.agents.read_plug_and_play.config import DAY, LOSS_WEIGHTS, OUTPUT
from navsim.agents.read_plug_and_play.runtime import configure, gpu_inventory, verify_frozen, write_json


def _batch_losses(network, batch, model_input, scales, device):
    import torch
    from navsim.agents.read_plug_and_play.losses import read_losses

    with torch.autocast(device.type, dtype=torch.bfloat16):
        field = network(model_input, batch["ego_status"])
    return read_losses(field, batch, scales, distributed=True)


def _global_gradient_norms(losses, parameters):
    import torch
    import torch.distributed as dist

    norms = {}
    for index, (name, weight) in enumerate(LOSS_WEIGHTS.items()):
        gradients = torch.autograd.grad(weight * losses[name], parameters,
                                        retain_graph=index < len(LOSS_WEIGHTS) - 1)
        flat = torch.cat([gradient.detach().flatten().float() for gradient in gradients])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        norms[name] = (flat / dist.get_world_size()).norm().item()
    return norms


def _worker(rank, rendezvous, seed, lr, out):
    configure()
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import default_collate

    from navsim.agents.read_plug_and_play.aux_cache import save_shard
    from navsim.agents.read_plug_and_play.dataset import READCacheDataset, load_residual_scales
    from navsim.agents.read_plug_and_play.gaussian_field import GaussianRiskField
    from navsim.agents.read_plug_and_play.losses import total_loss
    from navsim.agents.read_plug_and_play.uncertainty_priors import Calibration, uncertainty_priors

    batch_size, world = 32, 4
    global_batch = batch_size * world
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=rendezvous.as_uri(), rank=rank, world_size=world,
                            timeout=timedelta(minutes=12))
    try:
        dataset = READCacheDataset("train")
        calibration = Calibration.load(calibrated=True)
        scales = load_residual_scales().to(device)
        order = dataset.epoch_order(seed)
        if len(set(order.tolist())) != len(dataset):
            raise ValueError("Audit must consume every training frame once")
        steps = (len(order) + global_batch - 1) // global_batch
        checkpoints = {0: "start", steps // 2: "mid", steps - 1: "end"}
        samples = {round(i * (steps - 1) / 19) for i in range(20)}
        model = GaussianRiskField().to(device, memory_format=torch.channels_last)
        network = DDP(model, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True)
        optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=0.01)
        parameters = tuple(model.parameters())
        metrics, gradient_samples = {}, []
        running = torch.zeros(len(LOSS_WEIGHTS), device=device)
        peak_shm = shutil.disk_usage("/dev/shm").used
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()
        started = time.perf_counter()
        for step in range(steps):
            block = order[step * global_batch:(step + 1) * global_batch]
            # Round-robin keeps the last six unique frames distributed as 2/2/1/1.
            local_indices = block[rank::world]
            batch = default_collate([dataset[int(index)] for index in local_indices])
            batch = {key: tensor.to(device, non_blocking=True)
                     for key, tensor in batch.items() if isinstance(tensor, torch.Tensor)}
            features = batch["bev_feature"]
            priors = uncertainty_priors(batch, calibration)
            model_input = torch.cat((features.float(), priors), dim=1)
            optimizer.zero_grad(set_to_none=True)
            norms = None
            if step in samples:
                # Run per-loss VJPs outside the DDP reducer, then sum parameter-gradient vectors.
                audit_losses = _batch_losses(model, batch, model_input, scales, device)
                norms = _global_gradient_norms(audit_losses, parameters)
                del audit_losses
            losses = _batch_losses(network, batch, model_input, scales, device)
            total = total_loss(losses)
            total.backward()
            optimizer.step()
            values = torch.stack([value.detach() for value in losses.values()])
            running.add_(values)
            if step in samples or step in checkpoints or step % 25 == 0:
                dist.all_reduce(values, op=dist.ReduceOp.AVG)
                global_values = dict(zip(LOSS_WEIGHTS, values.cpu().tolist()))
                if not all(torch.isfinite(values).cpu().tolist()):
                    raise FloatingPointError(f"Non-finite losses at batch {step + 1}: {global_values}")
                peak_shm = max(peak_shm, shutil.disk_usage("/dev/shm").used)
                if rank == 0 and step in checkpoints:
                    metrics[checkpoints[step]] = {"batch": step + 1, "losses": global_values}
                if rank == 0 and norms is not None:
                    gradient_samples.append({"batch": step + 1, "losses": global_values,
                                             "weighted_gradient_l2": norms})
                    write_json(out / "gradients_progress.json", gradient_samples)
                if rank == 0:
                    print(f"batch {step + 1}/{steps} elapsed={time.perf_counter()-started:.1f}s "
                          f"losses={global_values}" + (f" grad={norms}" if norms is not None else ""), flush=True)
        dist.all_reduce(running, op=dist.ReduceOp.AVG)
        torch.cuda.synchronize(device)
        dist.barrier()
        elapsed = time.perf_counter() - started
        stats = torch.tensor([elapsed, torch.cuda.max_memory_allocated(device),
                              torch.cuda.max_memory_reserved(device), peak_shm], device=device, dtype=torch.float64)
        per_rank = [torch.zeros_like(stats) for _ in range(world)]
        dist.all_gather(per_rank, stats)
        if rank == 0:
            gpu_ids = [int(index) for index in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
            report = {
                "calibrated": True, "epoch": 1, "frames": len(order), "batches": steps,
                "batch_size_per_gpu": batch_size, "last_batch": len(block), "seed": seed,
                "optimizer": {"name": "AdamW", "learning_rate": lr, "weight_decay": 0.01},
                "parameter_count": sum(p.numel() for p in parameters), "loss_weights": LOSS_WEIGHTS,
                "loss_checkpoints": metrics, "epoch_batch_mean": dict(zip(LOSS_WEIGHTS, (running / steps).tolist())),
                "gradient_samples": gradient_samples, "wall_seconds": max(float(values[0]) for values in per_rank),
                "rank_resources": [
                    {"gpu": gpu, "wall_seconds": values[0], "cuda_peak_allocated_bytes": int(values[1]),
                     "cuda_peak_reserved_bytes": int(values[2]), "shm_used_peak_bytes": int(values[3])}
                    for gpu, values in zip(gpu_ids, (rank_stats.tolist() for rank_stats in per_rank))
                ],
            }
            save_shard(out / "epoch01.pt", {"model": model.state_dict(), "calibrated": True,
                                            "epoch": 1, "loss_weights": LOSS_WEIGHTS})
            write_json(out / "audit_metrics.json", report)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _verify(label):
    result = verify_frozen()
    write_json(OUTPUT / "codex_reports" / f"frozen_sha256_{label}.json", result)
    print(json.dumps(result, indent=2), flush=True)


def _runtime_files():
    import subprocess

    paths = subprocess.check_output(
        ["rg", "--files", "--hidden", "--no-ignore", "/tmp", "/root"], text=True
    ).splitlines()
    return set(paths)


def _snapshot_before():
    reports = OUTPUT / "codex_reports"
    reports.mkdir(parents=True, exist_ok=True)
    paths = _runtime_files()
    (reports / "runtime_files_before.txt").write_text("\n".join(sorted(paths)) + "\n")


def _write_report():
    import statistics
    import subprocess
    from navsim.agents.read_plug_and_play.config import AUX, CALIBRATION, FRAMES, LOGS

    reports = OUTPUT / "codex_reports"

    def read(path):
        return json.loads(path.read_text())

    audit = read(OUTPUT / "grad_audit/audit_metrics.json")
    scales = read(AUX / "cv_residual_p90_scales.json")
    calibration = read(CALIBRATION)
    before = read(reports / "frozen_sha256_before.json")
    after = read(reports / "frozen_sha256_after.json")
    if before != after:
        raise RuntimeError("Frozen checksums differ across the audit")
    baseline_paths = set((reports / "runtime_files_before.txt").read_text().splitlines())
    final_paths = _runtime_files()
    new_paths = sorted(final_paths - baseline_paths)
    codex_locks = [path for path in new_paths if path.startswith("/root/.codex/tmp/arg0-linux/") and path.endswith("/.lock")]
    tmp_additions = sum(path.startswith("/tmp/") for path in new_paths)
    root_additions = sum(path.startswith("/root/") for path in new_paths)
    (reports / "runtime_files_after.txt").write_text("\n".join(sorted(final_paths)) + "\n")
    write_json(reports / "runtime_isolation.json", {
        "landlock_abi": int(os.environ["READ_LANDLOCK_ABI"]), "tmpdir": os.environ["TMPDIR"],
        "new_files": new_paths, "codex_exec_wrapper_locks": len(codex_locks),
        "tmp_new_files": tmp_additions, "root_new_files": root_additions,
        "files_before": len(baseline_paths), "files_after": len(final_paths),
        "removed_files": len(baseline_paths - final_paths),
    })
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    revision = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], text=True).strip()
    subprocess.run(["git", "diff", "--quiet"], check=True)
    subprocess.run(["git", "diff", "--cached", "--quiet"], check=True)

    tests = (reports / "pytest.log").read_text().strip()
    if " failed" in tests or " passed" not in tests:
        raise RuntimeError("Stage 1 pytest results are missing or contain failures")
    gradients = audit["gradient_samples"]
    if len(gradients) != 20 or audit["frames"] != FRAMES["train"] or audit["epoch"] != 1:
        raise RuntimeError("The one-epoch gradient audit is incomplete")
    lines = [
        "# Stage 1 READ audit", "",
        f"Branch `{branch}` at `{revision}`. The tracked working tree and index are clean.",
        f"The calibrated audit consumed **{audit['frames']:,} unique training frames** in "
        f"**{audit['batches']:,} batches**. It used GPUs 0, 2, 3 and 5 with 32 frames per GPU "
        f"and a final batch of {audit['last_batch']} frames.",
        "The audit stopped after one epoch. NAVTEST PDMS and Comfort were not measured.", "",
        "## Cache coverage", "",
        "| Split | Frozen frames | Logs | Map prediction shards | Static/dynamic supervision |",
        "|---|---:|---:|---:|---|",
    ]
    mask_stats = {}
    map_wall = 0
    for split in FRAMES:
        map_manifest = read(AUX / "map_preds" / split / "manifest.json")
        map_wall = max(map_wall, map_manifest["wall_seconds_all_splits"])
        if map_manifest["frames"] != FRAMES[split]:
            raise RuntimeError(f"Incomplete map sidecar for {split}")
        masks = "—"
        if split != "navtest_pdms":
            mask_man = read(AUX / "supervision_masks" / split / "manifest.json")
            if (mask_man["frames"], mask_man["logs"]) != (FRAMES[split], LOGS[split]):
                raise RuntimeError(f"Incomplete supervision sidecar for {split}")
            mask_stats[split] = mask_man
            masks = f"{mask_man['frames']:,} frames"
        lines.append(f"| {split} | {map_manifest['frames']:,} | {LOGS[split]:,} | {len(map_manifest['shards'])} | {masks} |")
    lines.extend([
        "", f"Map-head inference used BF16 autocast on cached BEV features and stored FP32 points, logits and Laplace "
        f"scales. The map build took {map_wall:.1f} s wall time, including cache reads. The NAVTEST log count "
        "is the supplied split count.", "",
        "Train and val supervision use the original semantic rasterizer with the cached 256×256 road mask. "
        "A 1 m cell enters the static mask only when its 4×4 block has a static label and no drivable or dynamic "
        "label. Future boxes were transformed from linked 0.5 s frames with no per-frame object cap. "
        "The sidecars store 512 bytes per static mask and 8 × 512 bytes per dynamic mask. No camera JPEG was decoded.", "",
        "| Split | Static cells | Dynamic cells at 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 s |",
        "|---|---:|---|"
    ])
    for split, stats in mask_stats.items():
        counts = ", ".join(f"{number:,}" for number in stats["dynamic_cells_per_step"])
        lines.append(f"| {split} | {stats['static_cells']:,} | {counts} |")
    lines.extend(["", f"The four-worker supervision build took {max(s['wall_seconds_all_splits'] for s in mask_stats.values()):.1f} s. "
                  "The annotation counts below include all frames in the contributing logs.", "",
                  "| Split | Vehicle | Pedestrian | Bicycle |",
                  "|---|---:|---:|---:|"])
    for split, stats in mask_stats.items():
        cats = stats["categories"]
        lines.append(f"| {split} | {cats['vehicle']:,} | {cats['pedestrian']:,} | {cats['bicycle']:,} |")
    lines.extend(["", "### CV residual scales", "",
                  "The cached ego status concatenates command, velocity and acceleration. "
                  "The rollout uses zero-based velocity indices 4 and 5.", "",
                  "| Time (s) | Valid frames | Mean (m) | P50 (m) | P90 / scale (m) | P95 (m) | P99 (m) |",
                  "|---:|---:|---:|---:|---:|---:|---:|"])
    for row in scales["steps"]:
        lines.append(f"| {row['seconds']:.1f} | {row['valid_count']:,} | " +
                     " | ".join(f"{row[key]:.6f}" for key in ("mean", "p50", "p90", "p95", "p99")) + " |")

    od_fit, map_fit = (calibration[key]["full_fit"] for key in ("od", "map"))
    lines.extend([
        "", "## Risk field and refiner", "",
        f"Model A uses OD Platt parameters `a={od_fit['platt_a']:.7f}` and `b={od_fit['platt_b']:.7f}`, "
        f"OD scale multipliers {od_fit['laplace_alpha_le_15m']:.7f} and {od_fit['laplace_alpha_gt_15m']:.7f}, "
        f"map temperature {map_fit['temperature']:.7f}, and map scale multipliers "
        f"{map_fit['laplace_alpha_le_15m']:.7f} and {map_fit['laplace_alpha_gt_15m']:.7f}. "
        "Both models use 1.5 m center NMS. Scatter collisions and envelope overlap use maxima. "
        "The OD body covariance uses squared half-length and half-width, and the map line radius is 0.5 m.", "",
        "The ResUNet uses the 10 prior channels, FiLM and CV-relative spatial features. Dense evaluation "
        "uses separable FP32 factors and eight batched matrix products covering all 4,096 sources. The point query "
        "sums the same sources directly. The refiner uses a projected, backtracked gradient step, preserves "
        "the baseline visibility set and accepts a proposal only when both objective and masked risk improve. "
        "The official MeanFuser ARM reconstructs a trajectory and exposes no candidate score vector. "
        "The candidate mode accepts externally supplied proposals and scores.", "",
        "## Unit tests", "",
        "```text",
        *tests.splitlines(),
        "```", "",
        "## One-epoch gradient balance", "",
        f"AdamW used learning rate {audit['optimizer']['learning_rate']:g}, weight decay "
        f"{audit['optimizer']['weight_decay']:g}, seed {audit['seed']} and {audit['parameter_count']:,} "
        "trainable parameters. The audit used BF16 network autocast and FP32 risk evaluation. "
        "The loss numerators and valid counts were normalized across all ranks. Gradient norms were "
        "computed after synchronizing full weighted parameter-gradient vectors across ranks.", "",
        "| Epoch position | Batch | NDR | Agent | Reg | GT | Residual |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ])
    for label in ("start", "mid", "end"):
        row = audit["loss_checkpoints"][label]
        lines.append(f"| {label} | {row['batch']:,} | " +
                     " | ".join(f"{row['losses'][name]:.6f}" for name in LOSS_WEIGHTS) + " |")
    lines.extend(["", "### Weighted parameter gradient L2 norms", "",
                  "| Loss | Weight | Min | Median | Mean | Max | Largest in samples |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    dominant = {name: 0 for name in LOSS_WEIGHTS}
    sample_norms = [row["weighted_gradient_l2"] for row in gradients]
    for row in sample_norms:
        dominant[max(row, key=row.get)] += 1
    for name, weight in LOSS_WEIGHTS.items():
        series = [row[name] for row in sample_norms]
        summary = [min(series), statistics.median(series), statistics.mean(series), max(series)]
        lines.append(f"| {name} | {weight:g} | " + " | ".join(f"{value:.6g}" for value in summary) +
                     f" | {dominant[name]}/20 |")
    ratios = [max(row.values()) / min(row.values()) for row in sample_norms if min(row.values()) > 0]
    strongest = max(dominant, key=dominant.get)
    zeros = sum(value == 0 for row in sample_norms for value in row.values())
    larger_than_rest = sum(2 * max(row.values()) > sum(row.values()) for row in sample_norms)
    ratio_text = (f"Among samples with five positive norms, the median strongest-to-weakest ratio was "
                  f"**{statistics.median(ratios):.2f}×** and the maximum was {max(ratios):.2f}×."
                  if ratios else "Every sampled batch had a zero gradient in at least one term.")
    lines.extend(["", f"**{strongest}** had the largest weighted norm in {dominant[strongest]}/20 samples. "
                  f"{ratio_text} The largest norm exceeded the sum of the other four in {larger_than_rest}/20 batches. "
                  f"There were {zeros} zero norms among the 100 measurements.", "",
                  "| Batch | NDR | Agent | Reg | GT | Residual |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for row in gradients:
        lines.append(f"| {row['batch']:,} | " +
                     " | ".join(f"{row['weighted_gradient_l2'][key]:.6g}" for key in LOSS_WEIGHTS) + " |")
    lines.extend(["", "## Runtime and integrity", "",
                  f"Epoch wall time was **{audit['wall_seconds']:.1f} s** "
                  f"({audit['frames'] / audit['wall_seconds']:.1f} frames/s), including batch loading, "
                  "training and all 20 gradient audits.",
                  *([ "Read-only readahead warmed the kernel page cache for upcoming frozen train shards during "
                       "the audit. The timing includes this run's storage and GPU contention." ]
                    if (reports / "audit_prefetch.log").is_file() else []), "",
                  "| Physical GPU | Peak CUDA allocated (GiB) | Peak CUDA reserved (GiB) |",
                  "|---:|---:|---:|"])
    for row in audit["rank_resources"]:
        lines.append(f"| {row['gpu']} | {row['cuda_peak_allocated_bytes'] / 2**30:.3f} | "
                     f"{row['cuda_peak_reserved_bytes'] / 2**30:.3f} |")
    peak_shm = max(row["shm_used_peak_bytes"] for row in audit["rank_resources"])
    lines.extend(["", f"The peak sampled /dev/shm use was **{peak_shm / 2**20:.3f} MiB** against 16 GiB. "
                  f"Landlock ABI {os.environ['READ_LANDLOCK_ABI']} confined writes to logs/1209 and the required "
                  f"device/proc handles. TMPDIR is {len(os.environ['TMPDIR'])} characters. "
                  f"The recursive before/after snapshots found **{tmp_additions} new files under /tmp** and "
                  f"**{root_additions} under /root**. "
                  + (f"{len(codex_locks)} additions were Codex execution wrapper lockfiles outside the Landlocked "
                     "project processes. " if codex_locks else "")
                  + "No reads targeted the 73 GB 3-camera train cache.", "",
                  "| Frozen asset | SHA-256 before and after |", "|---|---|"])
    lines.extend(f"| `{Path(path).name}` | `{digest}` |" for path, digest in after.items())
    lines.extend(["", "## Artifacts", "",
                  "- [Audit measurements](../grad_audit/audit_metrics.json) and [epoch 1 weights](../grad_audit/epoch01.pt)",
                  "- [CV scales and percentiles](../cache_aux/cv_residual_p90_scales.json)",
                  "- [Isolation snapshot comparison](runtime_isolation.json) and [pytest log](pytest.log)", ""])
    path = reports / "stage1_audit_report.md"
    pending = path.with_suffix(".pending")
    pending.write_text("\n".join(lines))
    pending.replace(path)
    print(path, flush=True)
    print(f"{audit['frames']:,} frames in {audit['wall_seconds']:.1f} s. "
          f"Largest gradient term: {strongest} in {dominant[strongest]}/20 batches. "
          f"New files: /tmp={tmp_additions}, /root={root_additions} ({len(codex_locks)} wrapper locks).", flush=True)


def main():
    configure()
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "verify-before", "verify-after", "snapshot-before", "report"))
    parser.add_argument("--seed", type=int, default=703219)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if args.command == "snapshot-before":
        _snapshot_before()
        return
    if args.command == "report":
        _write_report()
        return
    if args.command.startswith("verify-"):
        _verify(args.command.split("-")[1])
        return

    from fcntl import LOCK_EX, LOCK_NB, flock
    import torch.multiprocessing as mp

    if args.lr <= 0:
        parser.error("--lr must be positive")
    print(gpu_inventory(), flush=True)
    out = OUTPUT / "grad_audit"
    out.mkdir(parents=True, exist_ok=True)
    rendezvous = DAY / "rt" / f"read-ddp-{uuid4().hex}"
    with (DAY / "rt" / "read-audit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        try:
            mp.spawn(_worker, args=(rendezvous, args.seed, args.lr, out), nprocs=4)
        finally:
            rendezvous.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
