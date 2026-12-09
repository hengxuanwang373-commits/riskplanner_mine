"""Stage 2 entry points. All commands apply the Stage 1 Landlock boundary."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, sleep

from navsim.agents.read_plug_and_play.config import DAY, FROZEN_CACHE, OUTPUT
from navsim.agents.read_plug_and_play.runtime import configure, verify_frozen, write_json

REPORTS = OUTPUT / "codex_reports"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-before", "warm-train", "train", "train-shared", "metric-cache", "predictions",
                                           "baseline", "health", "verify-after", "report"))
    args = parser.parse_args()
    smoke_batches = 0
    output = OUTPUT
    if args.command in ("train", "train-shared") and ("READ_SMOKE_BATCHES" in os.environ or "READ_SMOKE_OUT" in os.environ):
        try:
            smoke_batches = int(os.environ["READ_SMOKE_BATCHES"])
            output = Path(os.environ["READ_SMOKE_OUT"]).resolve()
        except (KeyError, ValueError):
            parser.error("Set both READ_SMOKE_BATCHES and READ_SMOKE_OUT for smoke training")
        if args.command != "train" or smoke_batches < 1 or DAY / "rt" not in output.parents:
            parser.error("Smoke training requires train, positive READ_SMOKE_BATCHES and READ_SMOKE_OUT under logs/1209/rt")
    configure(runtime_dir=output if smoke_batches else None)
    if args.command.startswith("verify-"):
        hashes = verify_frozen()
        write_json(REPORTS / f"stage2_{args.command}.json", hashes)
        print(hashes, flush=True)
    elif args.command == "warm-train":
        warm_train()
    elif args.command == "train":
        wait_for_gpus(output)
        from navsim.agents.read_plug_and_play.stage2_training import MODELS, run
        run(tuple(MODELS), output=output, smoke_batches=smoke_batches)
    elif args.command == "train-shared":
        from navsim.agents.read_plug_and_play.stage2_training import MODELS, prepare_shared_train, run
        descriptor, shared = prepare_shared_train()
        try:
            wait_for_gpus()
            run(tuple(MODELS), shared)
        finally:
            os.close(descriptor)
    elif args.command in ("metric-cache", "predictions", "baseline"):
        from navsim.agents.read_plug_and_play import stage2_baseline
        getattr(stage2_baseline, args.command.replace("-", "_"))()
    else:
        from navsim.agents.read_plug_and_play import stage2_health
        getattr(stage2_health, args.command)()


def wait_for_gpus(output=OUTPUT):
    min_free_mib = int(os.environ.get("READ_MIN_FREE_MIB", str(14 * 1024)))
    forced = os.environ.get("READ_FORCE_GPUS")
    if forced is not None:
        forced = [gpu.strip() for gpu in forced.split(",")]
        if len(forced) != 4 or len(set(forced)) != 4 or not all(forced):
            raise ValueError("READ_FORCE_GPUS requires four distinct GPU indices or UUIDs")
    last_status = None
    while True:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True)
        gpus = [tuple(item.strip() for item in line.split(",")) for line in inventory.splitlines()]
        eligible = [row for row in gpus if int(row[2]) >= min_free_mib]
        if forced is None:
            chosen = sorted(eligible, key=lambda row: (int(row[3]), -int(row[2]), int(row[0])))[:4]
        else:
            by_id = {key: row for row in gpus for key in row[:2]}
            if any(gpu not in by_id for gpu in forced) or len({by_id[gpu] for gpu in forced}) != 4:
                raise ValueError("READ_FORCE_GPUS must identify four distinct GPUs in nvidia-smi")
            chosen = [by_id[gpu] for gpu in forced if by_id[gpu] in eligible]
        if len(chosen) == 4:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu[0] for gpu in chosen)
            write_json(output / "codex_reports" / "stage2_gpu_inventory.json",
                       {"selected": chosen, "inventory": gpus, "min_free_mib": min_free_mib}, root=output)
            print(f"Stage 2 GPUs {os.environ['CUDA_VISIBLE_DEVICES']} verified at ≥{min_free_mib} MiB free", flush=True)
            return
        status = tuple((row[0], row[2]) for row in gpus)
        if status != last_status:
            print(f"Waiting for four GPUs with ≥{min_free_mib} MiB free. Current memory in MiB {status}", flush=True)
            last_status = status
        sleep(30)


def warm_train():
    import ctypes
    import mmap

    import torch

    from navsim.agents.read_plug_and_play.aux_cache import read_shard
    from navsim.agents.read_plug_and_play.dataset import FEATURES, TARGETS

    root = FROZEN_CACHE / "train"
    manifest = json.loads((root / "manifest.json").read_text())
    names = sorted(manifest["shard_sizes"])
    if len(names) != 282:
        raise ValueError(f"Unexpected frozen train shard count {len(names)}")
    torch.set_num_threads(1)
    page_size = mmap.PAGESIZE
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise.restype = ctypes.c_int
    total = 0
    started = perf_counter()
    before = Path("/proc/self/io").read_text()
    hint_size = 1024 * 1024
    window_size = 4
    for start in range(0, len(names), window_size):
        sources = names[start:start + window_size]
        warm_tensors = []
        for name in sources:
            path = (root / name).resolve()
            if root not in path.parents or path.stat().st_size != manifest["shard_sizes"][name]:
                raise ValueError(f"Unexpected frozen cache path or size {name}")
            shard = read_shard(path)
            for key in FEATURES + TARGETS:
                tensor = shard[key]
                if not tensor.is_contiguous():
                    raise ValueError(f"Non-contiguous frozen training tensor {name}/{key}")
                raw = tensor.view(torch.uint8).flatten()
                base = raw.data_ptr() // page_size * page_size
                span = ((raw.data_ptr() + raw.numel() - base + page_size - 1) // page_size) * page_size
                for offset in range(0, span, hint_size):
                    if libc.madvise(base + offset, min(hint_size, span - offset), mmap.MADV_WILLNEED):
                        info = ctypes.get_errno()
                        raise OSError(info, os.strerror(info), str(path))
                warm_tensors.append(raw)
        # Touch each requested page after queueing readahead. The read stays
        # mmap-backed, so fields unused by READ remain outside the warmup.
        for raw in warm_tensors:
            raw[::page_size].sum()
            raw[-1].item()
            total += raw.numel()
        done = start + len(sources)
        if done == window_size or done % 20 == 0 or done == len(names):
            print(f"Warmed {done}/{len(names)} shards, {total / 10**9:.2f} GB, "
                  f"{perf_counter() - started:.1f}s", flush=True)
    after = Path("/proc/self/io").read_text()

    def disk_reads(snapshot):
        return int(dict(line.split(": ") for line in snapshot.splitlines())["read_bytes"])

    write_json(REPORTS / "stage2_train_warmup.json", {
        "source": "frozen_mmap", "shards": len(names), "tensor_bytes_warmed": total,
        "physical_read_bytes": disk_reads(after) - disk_reads(before),
        "wall_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
