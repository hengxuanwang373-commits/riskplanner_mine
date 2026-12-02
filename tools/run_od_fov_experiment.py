"""Evaluate and train OD heads on the calibrated camera view, reusing cached inputs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import struct
import time

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, Dataset

from navsim.agents.meanfuser.meanfuser_agent import MeanfuserAgent
from navsim.agents.meanfuser.od_fov_metrics import evaluate_boxes
from navsim.planning.training.dataset import load_feature_target_from_pickle
from prepare_od_fov_index import CALIBRATION


class CachedCameras(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return load_feature_target_from_pickle(Path(self.paths[index]))["camera_feature"][-1]


def read_index(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def config_for_od(laplace, view_only):
    config_path = Path("navsim/planning/script/config/common/agent/meanfuser_agent.yaml")
    config = instantiate(OmegaConf.load(config_path).config)
    config.use_od = config.train_od_only = True
    config.use_road_boundary = config.train_road_boundary_only = config.train_perception_only = False
    config.image_pretrained = False
    config.use_od_center_laplace = laplace
    config.od_train_camera_fov_only = view_only
    return config


def camera_loader(paths, args):
    return DataLoader(CachedCameras(paths), batch_size=args.batch, num_workers=args.workers,
                      pin_memory=str(args.device).startswith("cuda"), shuffle=False)


@torch.inference_mode()
def camera_to_bev(model, camera, device):
    return model._encode_bev({"camera_feature": camera.to(device, non_blocking=True)})[0]


def cache_bev(model, index, path, args):
    if path.is_file():
        data = np.load(path, mmap_mode="r")
        if len(data) != len(index["tokens"]) or data.dtype != np.float32:
            raise ValueError(f"Incompatible BEV cache {path}")
        return data
    temp = path.with_suffix(".tmp.npy")
    data = None
    start = time.monotonic()
    end = 0
    for images in camera_loader(index["features"], args):
        features = camera_to_bev(model, images, args.device).cpu().numpy()
        if data is None:
            data = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32,
                                               shape=(len(index["tokens"]), *features.shape[1:]))
        data[end:end + len(features)] = features
        end += len(features)
        if end % (args.batch * 100) == 0:
            print(f"{path.stem}: {end}/{len(data)} BEV frames in {time.monotonic() - start:.1f} s", flush=True)
    data.flush()
    del data
    os.replace(temp, path)
    print(f"{path.stem}: cached {end} frozen FP32 BEV frames in {time.monotonic() - start:.1f} s", flush=True)
    return np.load(path, mmap_mode="r")


@torch.inference_mode()
def predict(head, bev, device, batch):
    boxes, scores = [], []
    for start in range(0, len(bev), batch):
        features = torch.as_tensor(np.array(bev[start:start + batch]), device=device)
        output = head(features)
        boxes.append(output["od_boxes"].cpu().numpy())
        scores.append(output["od_exist_logits"].float().sigmoid().cpu().numpy())
    return np.concatenate(boxes), np.concatenate(scores)


def evaluate(model, index, bev, args, *, sweep=False):
    boxes, scores = predict(model._od_head, bev, args.device, args.batch)
    options = {} if sweep else {"thresholds": (0.5,), "partitions": ("in_view",), "by_distance": False}
    metrics = evaluate_boxes(boxes, scores, index["boxes"], index["valid"], index["in_view"],
                             tuple(index[key] for key in CALIBRATION), model._config.bev_bounds, **options)
    return metrics, boxes, scores


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def save_evaluation(path, model, index, bev, args, checkpoint):
    metrics, boxes, scores = evaluate(model, index, bev, args, sweep=True)
    save_json(path, {
        "checkpoint": str(checkpoint), "frames": len(index["tokens"]),
        "gt_in_view": int(index["in_view"].sum()), "gt_total": int(index["valid"].sum()),
        "metrics": metrics,
    })
    np.savez_compressed(path.with_suffix(".npz"), tokens=index["tokens"], boxes=boxes, scores=scores)
    print(f"Saved {path}", flush=True)


def train_batch(agent, optimizer, batch_bev, index, rows, device):
    features = torch.as_tensor(batch_bev, device=device)
    targets = {
        "agent_states": torch.as_tensor(index["boxes"][rows], device=device),
        "agent_labels": torch.as_tensor(index["valid"][rows], device=device),
        "agent_fov_mask": torch.as_tensor(index["in_view"][rows], device=device),
    }
    optimizer.zero_grad(set_to_none=True)
    predictions = agent.meanfuser_model._od_head(features)
    loss = agent.compute_loss({}, targets, predictions)["loss"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.meanfuser_model._od_head.parameters(), 1.0)
    optimizer.step()
    return loss.detach()


def choose_overfit_rows(train):
    close = np.linalg.norm(train["boxes"][..., :2], axis=-1) < 10
    candidates = np.flatnonzero((close & train["in_view"]).any(axis=-1))
    random = np.random.default_rng(0)
    rows, logs = [], set()
    for row in random.permutation(candidates):
        log = train["logs"][row]
        if log not in logs:
            rows.append(row)
            logs.add(log)
        if len(rows) == 8:
            return rows
    raise RuntimeError("Need eight training logs with nearby in-view vehicles")


def overfit(agent, train, args):
    rows = choose_overfit_rows(train)
    subset = {key: value[rows].copy() for key, value in train.items()}
    model = agent.meanfuser_model
    bev = np.concatenate([camera_to_bev(model, images, args.device).cpu().numpy()
                          for images in camera_loader(subset["features"], args)])
    optimization = agent.get_optimizers()
    optimizer, scheduler = optimization["optimizer"], optimization["lr_scheduler"]["optimizer"]
    snapshots = []
    local_rows = np.arange(len(rows))
    for step in range(args.overfit_steps + 1):
        if step % 50 == 0:
            boxes, scores = predict(model._od_head, bev, args.device, args.batch)
            near = (np.linalg.norm(subset["boxes"][..., :2], axis=-1) < 10) & subset["valid"]
            # Match against all eligible GT first, then report the near group.
            result = evaluate_boxes(boxes, scores, subset["boxes"], subset["valid"], subset["in_view"],
                                    tuple(subset[key] for key in CALIBRATION), model._config.bev_bounds,
                                    thresholds=(0.5,), partitions=("in_view",))
            snapshot = {"step": step, "near_in_view_gt": int((near & subset["in_view"]).sum()),
                        "metrics": result["in_view"]["0.5"]}
            snapshots.append(snapshot)
            point = snapshot["metrics"]["2.0"]["[0,10)"]
            print(f"Overfit step {step}: near at 2 m {point}", flush=True)
            if step >= 100 and (point["recall"] or 0) >= 0.90 and (point["mean_center_error_m"] or 0) <= 1:
                save_json(args.run / "overfit.json", {"passed": True, "tokens": subset["tokens"].tolist(),
                                                     "snapshots": snapshots})
                return
        if step < args.overfit_steps:
            train_batch(agent, optimizer, bev, subset, local_rows, args.device)
    save_json(args.run / "overfit.json", {"passed": False, "tokens": subset["tokens"].tolist(),
                                         "snapshots": snapshots})
    raise RuntimeError("Small-batch overfit did not meet the near localization criterion")


def batches_in_blocks(bev, batch, random):
    block_size = batch * 32
    for start in random.permutation(np.arange(0, len(bev), block_size)):
        block = np.array(bev[start:start + block_size])
        permutation = random.permutation(len(block))
        for offset in range(0, len(block), batch):
            rows = permutation[offset:offset + batch]
            yield block[rows], start + rows


def order_train_cache(index, run):
    """Read the existing image cache in disk order on the training server."""
    order_path = run / "train_cache_order.npy"
    if order_path.is_file():
        order = np.load(order_path)
    else:
        locations = []
        try:
            for path in index["features"]:
                with open(path, "rb") as stream:
                    request = bytearray(88)
                    struct.pack_into("=QQIIII", request, 0, 0, 2**64 - 1, 0, 0, 1, 0)
                    # Linux FIEMAP, one extent. Its physical offset starts at byte 40.
                    fcntl.ioctl(stream, 0xC020660B, request)
                    locations.append(struct.unpack_from("=Q", request, 40)[0])
            order = np.argsort(locations, kind="stable")
            print("Ordered source cache reads by file extent", flush=True)
        except OSError as error:
            print(f"File extents unavailable, using original order: {error}", flush=True)
            order = np.arange(len(index["tokens"]))
        np.save(order_path, order)
    return {key: value[order] for key, value in index.items()}


def save_checkpoint(path, agent, optimizer, epoch, steps, metrics):
    temp = path.with_suffix(".tmp")
    torch.save({"state_dict": {f"agent.{key}": value for key, value in agent.state_dict().items()},
                "optimizer_states": [optimizer.state_dict()], "epoch": epoch - 1,
                "global_step": steps, "validation": metrics}, temp)
    os.replace(temp, path)


def normal_train(train, val, val_bev, args):
    torch.manual_seed(0)
    agent = MeanfuserAgent(config_for_od(False, True), lr=args.lr, max_epochs=args.epochs,
                          checkpoint_path=str(args.baseline)).to(args.device)
    model = agent.meanfuser_model
    agent.train()
    if model._backbone.training or any(p.requires_grad for p in model._backbone.parameters()):
        raise RuntimeError("Expected frozen backbone in evaluation mode")
    train = order_train_cache(train, args.run)
    train_bev = cache_bev(model, train, args.run / "train_bev.npy", args)
    optimizer = agent.get_optimizers()
    random = np.random.default_rng(0)
    best_key = (-1.0, -1.0, float("-inf"))
    history = []
    steps = 0
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        losses = []
        agent.train()
        for batch_bev, rows in batches_in_blocks(train_bev, args.batch, random):
            losses.append(train_batch(agent, optimizer, batch_bev, train, rows, args.device))
            steps += 1
            if steps % 250 == 0:
                print(f"Epoch {epoch}: step {steps}, recent loss {torch.stack(losses[-100:]).mean().item():.4f}",
                      flush=True)
        scheduler.step()
        agent.eval()
        metrics, _, _ = evaluate(model, val, val_bev, args)
        at_one = metrics["in_view"]["0.5"]["1.0"]["all"]
        at_two = metrics["in_view"]["0.5"]["2.0"]["all"]
        f1_one, f1_two = at_one["f1"] or 0, at_two["f1"] or 0
        score = (f1_one + f1_two) / 2
        entry = {"epoch": epoch, "steps": steps, "train_loss": torch.stack(losses).mean().item(),
                 "selection_mean_f1": score, "val_at_1m": at_one, "val_at_2m": at_two,
                 "seconds": time.monotonic() - start}
        history.append(entry)
        save_json(args.run / "epoch_metrics.json", history)
        print(json.dumps(entry), flush=True)
        mean_error = at_two["mean_center_error_m"]
        key = (score, f1_one, -mean_error if mean_error is not None else float("-inf"))
        if key > best_key:
            best_key = key
            save_checkpoint(args.run / "best.ckpt", agent, optimizer, epoch, steps, entry)
        save_checkpoint(args.run / "last.ckpt", agent, optimizer, epoch, steps, entry)
    best = MeanfuserAgent(config_for_od(False, True), lr=args.lr,
                          checkpoint_path=str(args.run / "best.ckpt")).to(args.device).eval()
    save_evaluation(args.run / "deterministic_validation.json", best.meanfuser_model, val, val_bev, args,
                    args.run / "best.ckpt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("old", "train"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt"))
    parser.add_argument("--old", type=Path, default=Path("test/road_od_joint20.Zs70Tv/training/last.ckpt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--overfit-steps", type=int, default=1200)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    val = read_index(args.run / "index/val.npz")
    if args.stage == "old":
        args.old = args.old.resolve()
        old = MeanfuserAgent(config_for_od(True, False), lr=args.lr, checkpoint_path=str(args.old))
        reference = torch.load(args.baseline, map_location="cpu", weights_only=False)["state_dict"]
        prefix = "meanfuser_model._backbone."
        for name, tensor in old.state_dict().items():
            if name.startswith(prefix):
                torch.testing.assert_close(tensor, reference[f"agent.{name}"], rtol=0, atol=0)
        del reference
        model = old.to(args.device).eval().meanfuser_model
        val_bev = cache_bev(model, val, args.run / "val_bev.npy", args)
        save_evaluation(args.run / "joint_laplace_validation.json", model, val, val_bev, args, args.old)
    else:
        val_bev = np.load(args.run / "val_bev.npy", mmap_mode="r")
        train = read_index(args.run / "index/train.npz")
        agent = MeanfuserAgent(config_for_od(False, True), lr=args.lr,
                              checkpoint_path=str(args.baseline)).to(args.device).train()
        overfit(agent, train, args)
        del agent
        normal_train(train, val, val_bev, args)


if __name__ == "__main__":
    main()
