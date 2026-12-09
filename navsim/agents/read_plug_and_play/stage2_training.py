"""Paired Stage 2 DDP training over disjoint mmap shard windows."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import timedelta
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from math import ceil, cos, pi
import os
import mmap
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .aux_cache import MAP_KEYS, read_shard, save_shard
from .config import DAY, FRAMES, FROZEN_CACHE, GRID, LOSS_WEIGHTS, OUTPUT, STEPS
from .dataset import FEATURES, TARGETS, READCacheDataset, load_residual_scales
from .gaussian_field import GaussianRiskField
from .losses import read_loss_sums, total_loss
from .runtime import configure, write_json
from .uncertainty_priors import Calibration, uncertainty_priors

SEED = 703219
EPOCHS = 10
WORLD = 4
BATCH = 32
WINDOW = 4
LR = 3e-4
MIN_LR = 1e-5
MODELS = {"read_field_calibrated": True, "read_field_uncalibrated": False}


class ShardLocalDataset(READCacheDataset):
    def __init__(self, split, shared=None):
        super().__init__(split)
        self.opens = Counter()
        self.shared_mapping = None
        self.shared = None
        if shared is not None:
            descriptor, size, schema = shared
            self.shared_mapping = mmap.mmap(descriptor, size, access=mmap.ACCESS_COPY)
            self.shared = shared_views(self.shared_mapping, schema, len(self))
            starts = np.cumsum([0, *(len(tokens) for tokens in self.groups.values())])
            self.slices = {name: slice(start, stop) for name, start, stop in
                           zip(self.groups, starts[:-1], starts[1:])}

    def _feature_shard(self, name):
        if name not in self._features:
            self.opens[name] += 1
        if self.shared is None:
            return super()._feature_shard(name)

        def load():
            pred = read_shard(self.map_root / name)
            if pred["tokens"] != self.groups[name] or pred["identity"] != self.identity:
                raise ValueError(f"Misaligned READ map source shard {name}")
            return {**{key: value[self.slices[name]] for key, value in self.shared.items()},
                    **{key: pred[key] for key in MAP_KEYS}}

        return self._cached(self._features, name, load, limit=WINDOW)

    def start_epoch(self):
        self._features.clear()
        self.opens.clear()

    def verify_opens(self, assigned):
        if self.opens != Counter(assigned):
            raise RuntimeError(f"{self.split} mmap opens disagree with assigned shards")


def physical_reads():
    return int(dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())["read_bytes"])


def shared_views(mapping, schema, frames):
    return {key: torch.frombuffer(mapping, dtype=dtype, count=frames * elements, offset=offset)
            .reshape(frames, *shape) for key, (offset, dtype, elements, shape) in schema.items()}


def open_shared_cache():
    # Some Python builds lack the os wrapper even on Linux kernels with memfd.
    libc = ctypes.CDLL(None, use_errno=True)
    create = libc.memfd_create
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    descriptor = create(b"stage2-read-frozen-train", 1)  # MFD_CLOEXEC
    if descriptor < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return descriptor


def prepare_shared_train():
    """Retain frozen training tensors in volatile, shared Linux memory."""
    train = READCacheDataset("train")
    torch.set_num_threads(1)
    root = FROZEN_CACHE / "train"
    names = sorted(train.groups)
    sample = read_shard(root / names[0])
    schema, size = {}, 0
    for key in FEATURES + TARGETS:
        value = sample[key]
        elements = value[0].numel()
        size = (size + 63) // 64 * 64
        schema[key] = (size, value.dtype, elements, value.shape[1:])
        size += len(train) * elements * value.element_size()
    del sample
    starts = np.cumsum([0, *(len(tokens) for tokens in train.groups.values())])
    slices = {name: slice(start, stop) for name, start, stop in zip(train.groups, starts[:-1], starts[1:])}
    started = perf_counter()
    before = physical_reads()
    descriptor = open_shared_cache()
    try:
        os.ftruncate(descriptor, size)
        with mmap.mmap(descriptor, size, access=mmap.ACCESS_WRITE) as mapping:
            views = shared_views(mapping, schema, len(train))
            try:
                for done, name in enumerate(names, 1):
                    path = root / name
                    source = read_shard(path)
                    if source["token"] != train.groups[name] or path.stat().st_size != train.manifest["shard_sizes"][name]:
                        raise ValueError(f"Unexpected frozen training shard {name}")
                    for key, values in views.items():
                        destination = values[slices[name]]
                        data = source[key]
                        if destination.shape != data.shape or destination.dtype != data.dtype:
                            raise ValueError(f"Unexpected frozen training tensor {name}/{key}")
                        destination.copy_(data)
                    del source, data, destination, values
                    if done == 4 or done % 20 == 0 or done == len(names):
                        print(f"Staged {done}/{len(names)} training shards in shared memory "
                              f"in {perf_counter() - started:.1f}s", flush=True)
            finally:
                views.clear()
        write_json(OUTPUT / "codex_reports" / "stage2_train_warmup.json", {
            "source": "shared_memory", "shards": len(names), "tensor_bytes_warmed": size,
            "physical_read_bytes": physical_reads() - before, "wall_seconds": perf_counter() - started,
        })
        return descriptor, (f"/proc/{os.getpid()}/fd/{descriptor}", size, schema)
    except BaseException:
        os.close(descriptor)
        raise


def shard_plan(dataset, seed=None):
    names = list(dataset.groups)
    lengths = [len(dataset.groups[name]) for name in names]
    offsets = np.cumsum([0, *lengths])
    rng = np.random.default_rng(seed)
    permutation = range(len(names)) if seed is None else rng.permutation(len(names))
    members = [[] for _ in range(WORLD)]
    loads = [0] * WORLD
    for shard in sorted(permutation, key=lambda i: -lengths[i]):
        rank = min(range(WORLD), key=loads.__getitem__)
        members[rank].append(shard)
        loads[rank] += lengths[shard]
    owners = {shard: rank for rank, shards in enumerate(members) for shard in shards}
    assert len(owners) == len(names) == sum(map(len, members))
    for shards in members:
        shards.clear()
    for shard in permutation:
        members[owners[shard]].append(shard)
    orders = []
    audit = []
    for shards in members:
        order = []
        for start in range(0, len(shards), WINDOW):
            window = np.concatenate([np.arange(offsets[i], offsets[i + 1], dtype=np.int64)
                                     for i in shards[start:start + WINDOW]])
            order.append(window if seed is None else rng.permutation(window))
        order = np.concatenate(order)
        orders.append(order)
        assigned = [names[i] for i in shards]
        audit.append({"shards": assigned, "frames_read": len(order),
                      "source_bytes": sum(dataset.manifest["shard_sizes"][name] for name in assigned)})
    flat = np.concatenate(orders)
    if len(flat) != len(dataset) or not np.array_equal(np.sort(flat), np.arange(len(dataset))):
        raise ValueError("Shard plan must read each sample exactly once")
    digest = sha256(b"".join(order.astype("<i8").tobytes() for order in orders)).hexdigest()
    return orders, audit, digest


def collate_rows(dataset, rows, *, pin=True, drivable=False):
    """Gather mmap rows by shard, preserving the requested shuffled positions."""
    features, masks = {}, {}
    manifest = dataset.manifest
    for position, index in enumerate(rows):
        shard, offset = manifest["index"][index]
        features.setdefault(shard, []).append((position, offset))
        token = manifest["tokens"][index]
        mask, offset = dataset.masks[token]
        masks.setdefault(mask, []).append((position, offset, token))
    result = {}

    def scatter(key, destination, value):
        if key not in result:
            result[key] = torch.empty((len(rows), *value.shape[1:]), dtype=value.dtype, pin_memory=pin)
        result[key].index_copy_(0, destination, value)

    for name, group in features.items():
        destination, offsets = map(torch.tensor, zip(*group))
        for key, values in dataset._feature_shard(name).items():
            scatter(key, destination, values.index_select(0, offsets))
        if drivable:
            from .aux_cache import read_shard
            from .config import FROZEN_CACHE

            packed = read_shard(FROZEN_CACHE / dataset.split / name)["gt_drivable_packed"][offsets]
            road = np.unpackbits(packed.numpy().reshape(len(offsets), -1), axis=1)
            clear_road = road.reshape(-1, GRID, 4, GRID, 4).all(axis=(2, 4))
            scatter("drivable_mask", destination, torch.from_numpy(clear_road))

    for name, group in masks.items():
        destination, offsets, tokens = zip(*group)
        arrays = dataset._mask_shard(name)
        if any(arrays["tokens"][offset] != token for offset, token in zip(offsets, tokens)):
            raise ValueError(f"Misaligned masks in {name}")
        destination = torch.tensor(destination)
        offsets = list(offsets)
        for key, shape in (("static", (GRID, GRID)), ("dynamic", (STEPS, GRID, GRID))):
            packed = arrays[key + "_packed"][offsets].numpy().reshape(len(offsets), -1)
            mask = np.unpackbits(packed, axis=1).reshape(-1, *shape).astype(bool)
            scatter(key + "_mask", destination, torch.from_numpy(mask))
    return result


def prefetch(dataset, blocks, *, drivable=False):
    blocks = iter(blocks)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = deque(pool.submit(collate_rows, dataset, block, drivable=drivable)
                        for block in (next(blocks, None) for _ in range(3)) if block is not None)
        while pending:
            ready = pending.popleft()
            following = next(blocks, None)
            if following is not None:
                pending.append(pool.submit(collate_rows, dataset, following, drivable=drivable))
            yield ready.result()


def batches(rows):
    return (rows[start:start + BATCH] for start in range(0, len(rows), BATCH))


def place(batch, device):
    return {key: tensor.to(device, non_blocking=True) for key, tensor in batch.items()}


def redistributed_tail(dataset, orders, prefix, rank, device):
    """Send only surplus, already owned rows to ranks with remaining slots."""
    lengths = [len(rows) - prefix for rows in orders]
    total = sum(lengths)
    targets = [total // WORLD + (i < total % WORLD) for i in range(WORLD)]
    own = [min(length, target) for length, target in zip(lengths, targets)]
    matrix = np.diag(own)
    deficits = [target - local for target, local in zip(targets, own)]
    for sender, (length, local) in enumerate(zip(lengths, own)):
        surplus = length - local
        for receiver, deficit in enumerate(deficits):
            if surplus and deficit:
                count = min(surplus, deficit)
                matrix[sender, receiver] += count
                surplus -= count
                deficits[receiver] -= count
    assert matrix.sum(axis=0).tolist() == targets
    assert matrix.sum(axis=1).tolist() == lengths
    assert min(targets) > 0 and min(lengths) > 0
    tail = orders[rank][prefix:]
    outbound = []
    cursor = own[rank]
    for peer, count in enumerate(matrix[rank]):
        outbound.append(tail[:own[rank]] if peer == rank else tail[cursor:cursor + count])
        if peer != rank:
            cursor += count
    batch = place(collate_rows(dataset, np.concatenate(outbound)), device)
    received = {}
    for key, value in batch.items():
        # NCCL supports byte transport for bool tensors and preserves the cache dtype.
        buffer = value.new_empty((targets[rank], *value.shape[1:]))
        dist.all_to_all_single(buffer.view(torch.uint8), value.contiguous().view(torch.uint8),
                               matrix[:, rank].tolist(), matrix[rank].tolist())
        received[key] = buffer
    return received, int(matrix.sum() - matrix.trace())


def forward(model, batch, calibration, *, bev=None):
    if bev is None:
        bev = batch["bev_feature"].float()
    priors = uncertainty_priors(batch, calibration)
    features = torch.cat((bev, priors), dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(features, batch["ego_status"])


def add_sums(accumulator, sums):
    accumulator[0].add_(torch.stack([value.detach() for value, _ in sums.values()]))
    accumulator[1].add_(torch.stack([count for _, count in sums.values()]))


def reduced(accumulator, partition):
    dist.all_reduce(accumulator)
    numerators, counts = accumulator.cpu().tolist()
    values = {name: numerator / max(count, 1)
              for name, numerator, count in zip(LOSS_WEIGHTS, numerators, counts)}
    return {f"{partition}_{name}": value for name, value in
            {"total": total_loss(values), **values}.items()}


def learning_rate(step, epoch_steps):
    if step < epoch_steps:
        return LR * (step + 1) / epoch_steps
    fraction = min(1.0, (step - epoch_steps + 1) / ((EPOCHS - 1) * epoch_steps))
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + cos(pi * fraction))


def train_worker(rank, rendezvous, names, shared, output, smoke_batches):
    descriptor = None
    if shared is not None:
        location, size, schema = shared
        # The worker already inherited the parent's Landlock rules. Open the
        # parent's shared mapping before entering a second Landlock domain.
        descriptor = os.open(location, os.O_RDONLY)
        shared = (descriptor, size, schema)
    configure(runtime_dir=output if smoke_batches else None)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=rendezvous.as_uri(), rank=rank,
                            world_size=WORLD, timeout=timedelta(minutes=15))
    try:
        train = ShardLocalDataset("train", shared)
        val = ShardLocalDataset("val")
        val_orders, val_audit, _ = shard_plan(val)
        assert len(train.groups) == 282 and len(train) == FRAMES["train"]
        scales = load_residual_scales().to(device)
        train_models(rank, device, names, train, val, val_orders, val_audit, scales, output, smoke_batches)
    finally:
        dist.destroy_process_group()
        if descriptor is not None:
            os.close(descriptor)


def model_sha256(model):
    digest = sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class TrainingModel:
    def __init__(self, rank, device, name, output, settings):
        self.name = name
        self.out = output / "checkpoints" / name
        self.calibrated = MODELS[name]
        self.calibration = Calibration.load(calibrated=self.calibrated)
        torch.manual_seed(SEED)
        self.model = GaussianRiskField()
        initial_sha = model_sha256(self.model)
        parameters = sum(p.numel() for p in self.model.parameters())
        assert parameters == 3_104_472
        self.model.to(device, memory_format=torch.channels_last)
        self.network = DistributedDataParallel(self.model, device_ids=[rank], broadcast_buffers=False,
                                               gradient_as_bucket_view=True)
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=LR, weight_decay=1e-2, fused=True)
        self.settings = {**settings, "calibrated": self.calibrated, "parameters": parameters,
                         "initial_model_sha256": initial_sha}
        self.history = []
        self.best = float("inf")

    def restore(self, path, device):
        saved = torch.load(path, map_location=device, weights_only=True)
        settings = {**saved["settings"], "cuda_visible_devices": self.settings["cuda_visible_devices"]}
        if settings != self.settings:
            raise ValueError(f"Incompatible resume checkpoint at {path}")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.settings = saved["settings"]
        self.history, self.best = saved["history"], saved["best_val_total"]

    def checkpoint(self):
        row = self.history[-1]
        return {"model": self.model.state_dict(), "calibrated": self.calibrated, "epoch": row["epoch"],
                "loss_weights": LOSS_WEIGHTS, "val_total": row["val_total"], "settings": self.settings}

    def resume_checkpoint(self):
        return {**self.checkpoint(), "optimizer": self.optimizer.state_dict(),
                "best_val_total": self.best, "history": self.history}

    def publish(self, output):
        best = min(self.history, key=lambda row: row["val_total"])
        if best["epoch"] == self.history[-1]["epoch"]:
            save_shard(self.out / "best.pt", self.checkpoint())
        save_shard(self.out / "last.pt", self.resume_checkpoint())
        write_json(self.out / "history.json", {"settings": self.settings, "epochs": self.history}, root=output)

    def step(self, batch, bev, scales, check_grad):
        self.optimizer.zero_grad(set_to_none=True)
        sums = read_loss_sums(forward(self.network, batch, self.calibration, bev=bev), batch, scales)
        denominator = torch.stack([count for _, count in sums.values()])
        dist.all_reduce(denominator)
        losses = {key: value * WORLD / count.clamp_min(1)
                  for (key, (value, _)), count in zip(sums.items(), denominator)}
        total_loss(losses).backward()
        norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        if check_grad and not torch.isfinite(norm).item():
            raise FloatingPointError(f"Nonfinite gradient in {self.name}")
        self.optimizer.step()
        self.scheduler.step()
        add_sums(self.train_sum, sums)


def restore_models(models, max_epochs, device):
    # A paired epoch is durable once both epoch files exist. Publish the latest
    # common epoch again if a previous run stopped while updating best/last/history.
    filenames = [f"epoch{epoch:02d}.pt" for epoch in range(max_epochs, 0, -1)]
    common = "last.pt"
    for filename in filenames:
        if all((item.out / filename).is_file() for item in models):
            common = filename
            break
    paths = [item.out / common for item in models]
    if not any(path.is_file() for path in paths):
        return 0
    if not all(path.is_file() for path in paths):
        raise ValueError("Resume requires matching checkpoints for the paired models")
    for item, path in zip(models, paths):
        item.restore(path, device)
    orders = [[(row["epoch"], row["order_sha256"]) for row in item.history] for item in models]
    if any(order != orders[0] for order in orders[1:]):
        raise ValueError("Paired checkpoints disagree on completed epochs or batch order")
    return len(orders[0])


def train_models(rank, device, names, train, val, val_orders, val_audit, scales, output, smoke_batches):
    epoch_steps = ceil(len(train) / (BATCH * WORLD))
    if smoke_batches >= epoch_steps:
        raise ValueError(f"READ_SMOKE_BATCHES must be smaller than {epoch_steps}")
    steps = smoke_batches or epoch_steps
    max_epochs = 1 if smoke_batches else EPOCHS
    settings = {"seed": SEED, "epochs": EPOCHS, "loss_weights": LOSS_WEIGHTS, "optimizer": "AdamW",
                "weight_decay": 1e-2, "max_lr": LR, "min_lr": MIN_LR, "warmup_epochs": 1, "gradient_clip": 1.0,
                "train_frames": len(train), "val_frames": len(val), "train_steps": epoch_steps,
                "batch_per_rank": BATCH, "window_shards": WINDOW, "world_size": WORLD,
                "train_cache": "shared_memory" if train.shared is not None else "frozen_mmap",
                "val_shards_by_rank": val_audit, "train_identity": train.identity, "val_identity": val.identity,
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}
    if smoke_batches:
        settings["smoke_batches"] = smoke_batches
    models = [TrainingModel(rank, device, name, output, settings) for name in names]
    initial_sha = models[0].settings["initial_model_sha256"]
    assert all(item.settings["initial_model_sha256"] == initial_sha for item in models)
    completed = restore_models(models, max_epochs, device)
    if rank == 0 and completed:
        for item in models:
            item.publish(output)
    for item in models:
        item.optimizer.param_groups[0]["initial_lr"] = LR
        item.scheduler = torch.optim.lr_scheduler.LambdaLR(
            item.optimizer, lr_lambda=lambda step: learning_rate(step, epoch_steps) / LR,
            last_epoch=completed * epoch_steps - 1)
    if rank == 0:
        print(f"Training {', '.join(names)} from {settings['train_cache']} with initial SHA-256 {initial_sha}",
              flush=True)

    for epoch_index in range(completed, max_epochs):
        epoch = epoch_index + 1
        train.start_epoch()
        val.start_epoch()
        orders, audit, order_sha = shard_plan(train, SEED + epoch_index)
        prefix = (min(map(len, orders)) - 1) // BATCH * BATCH
        counts = torch.zeros(2, dtype=torch.int64, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        for item in models:
            item.train_sum = torch.zeros((2, len(LOSS_WEIGHTS)), device=device, dtype=torch.float64)
            item.val_sum = torch.zeros_like(item.train_sum)
            item.network.train()
        dist.barrier()
        started = perf_counter()
        disk_before = physical_reads()

        def epoch_batches():
            stop = smoke_batches * BATCH if smoke_batches else prefix
            for batch in prefetch(train, batches(orders[rank][:stop])):
                yield place(batch, device)
            if smoke_batches:
                return
            tail, transferred = redistributed_tail(train, orders, prefix, rank, device)
            if rank == 0:
                audit[0]["transferred_rows_global"] = transferred
            for start in range(0, len(tail["bev_feature"]), BATCH):
                yield {key: tensor[start:start + BATCH] for key, tensor in tail.items()}

        step = 0
        for step, batch in enumerate(epoch_batches(), start=1):
            bev = batch["bev_feature"].float()
            lr = models[0].optimizer.param_groups[0]["lr"]
            log_step = smoke_batches or step == 1 or step % 50 == 0 or step == steps
            for item in models:
                item.step(batch, bev, scales, check_grad=log_step)
            counts[0] += len(bev)
            del batch, bev
            if rank == 0 and log_step:
                print(f"Epoch {epoch:02d} paired train {step}/{steps} "
                      f"{perf_counter() - started:.1f}s lr={lr:.7f}", flush=True)
        assert step == steps
        train.verify_opens(audit[rank]["shards"] if not smoke_batches else
                           {train.manifest["index"][i][0] for i in orders[rank][:steps * BATCH]})
        disk_bytes = torch.tensor(physical_reads() - disk_before, device=device)
        dist.all_reduce(disk_bytes)
        train_metrics = [reduced(item.train_sum, "train") for item in models]
        train_seconds = perf_counter() - started

        for item in models:
            item.model.eval()
        val_rows = val_orders[rank][:BATCH] if smoke_batches else val_orders[rank]
        with torch.inference_mode():
            for batch in prefetch(val, batches(val_rows)):
                batch = place(batch, device)
                bev = batch["bev_feature"].float()
                for item in models:
                    field = forward(item.model, batch, item.calibration, bev=bev)
                    add_sums(item.val_sum, read_loss_sums(field, batch, scales))
                counts[1] += len(bev)
                del batch, bev, field
        val.verify_opens(val_audit[rank]["shards"] if not smoke_batches else
                         {val.manifest["index"][i][0] for i in val_rows})
        val_metrics = [reduced(item.val_sum, "val") for item in models]
        dist.all_reduce(counts)
        train_frames, val_frames = counts.tolist()
        expected = ([steps * BATCH * WORLD, sum(min(BATCH, len(rows)) for rows in val_orders)]
                    if smoke_batches else [len(train), len(val)])
        assert [train_frames, val_frames] == expected
        peak = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)],
                            device=device)
        peaks = [torch.empty_like(peak) for _ in range(WORLD)]
        dist.all_gather(peaks, peak)
        if rank == 0:
            allocated, reserved = zip(*(value.tolist() for value in peaks))
            elapsed = perf_counter() - started
            shared_metrics = {"epoch": epoch, "shard_seed": SEED + epoch_index, "order_sha256": order_sha,
                              "shards_by_rank": audit, "train_frames": train_frames, "val_frames": val_frames,
                              "end_lr": lr, "train_seconds": train_seconds, "val_seconds": elapsed - train_seconds,
                              "train_physical_read_bytes": disk_bytes.item(),
                              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                              "peak_gpu_allocated_bytes": max(allocated),
                              "peak_gpu_allocated_bytes_by_rank": list(allocated),
                              "peak_gpu_reserved_bytes_by_rank": list(reserved)}
            for item, trained, validated in zip(models, train_metrics, val_metrics):
                item.history.append({**shared_metrics, **trained, **validated})
                item.best = min(item.best, validated["val_total"])
                save_shard(item.out / f"epoch{epoch:02d}.pt", item.resume_checkpoint())
            for item, trained, validated in zip(models, train_metrics, val_metrics):
                item.publish(output)
                print(f"{item.name} epoch {epoch:02d} finished in {elapsed:.1f}s, best={item.best:.7f} "
                      f"train={trained} val={validated}", flush=True)
        dist.barrier()


def run(names, shared=None, *, output=OUTPUT, smoke_batches=0):
    rendezvous = (output if smoke_batches else DAY / "tmp") / f"read2-{uuid4().hex}.store"
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(checkpoints, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(descriptor, LOCK_EX | LOCK_NB)
        torch.multiprocessing.spawn(train_worker, args=(rendezvous, names, shared, output, smoke_batches),
                                    nprocs=WORLD, join=True)
    finally:
        rendezvous.unlink(missing_ok=True)
        os.close(descriptor)
