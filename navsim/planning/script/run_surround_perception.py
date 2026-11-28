"""Train and validate independent current-frame surround perception."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from time import perf_counter

import hydra
import numpy as np
from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader

from navsim.agents.surround_perception.dataset import SurroundDataset
from navsim.agents.surround_perception.metrics import PerceptionMetrics
from navsim.agents.surround_perception.surround_perception_agent import SurroundPerceptionAgent
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


class PerceptionTraining(pl.LightningModule):
    def __init__(self, agent, output):
        super().__init__()
        self.agent = agent
        self.output = output
        self.step_start = None
        self.elapsed = []
        self.counts = {"train": [], "val": []}
        self.collect_validation_counts = True

    def configure_optimizers(self):
        return self.agent.get_optimizers(self.trainer.estimated_stepping_batches)

    def _step(self, batch, stage):
        features, targets = batch
        outputs = self.agent(features)
        losses = self.agent.compute_loss(features, targets, outputs)
        loss = sum(value for key, value in losses.items() if not key.endswith("_mae"))
        self.log_dict({f"{stage}/{key}": value for key, value in {**losses, "loss": loss}.items()},
                      on_step=stage == "train", on_epoch=True, sync_dist=True,
                      batch_size=len(features["images"]))
        if (stage == "train" and self.current_epoch == 0) or (
            stage == "val" and self.collect_validation_counts and not self.trainer.sanity_checking
        ):
            self.counts[stage].extend(targets["target_counts"].cpu().tolist())
        return loss, outputs

    def on_train_batch_start(self, batch, batch_idx):
        self.step_start = perf_counter()

    def training_step(self, batch, batch_idx):
        loss, _ = self._step(batch, "train")
        if batch_idx == 0 and self.current_epoch == 0 and self.trainer.is_global_zero:
            report = self.agent.model.shape_report
            print(json.dumps(report, indent=2))
            save_json(self.output / "shapes.json", report)
        return loss

    def on_before_optimizer_step(self, optimizer):
        model = self.agent.model
        for name, module in (("image", model.backbone.image_encoder), ("fusion", model.backbone.fusion),
                             ("od", model.od_head), ("map", model.map_head)):
            if module is None:
                continue
            gradients = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
            if gradients:
                self.log(f"grad/{name}", torch.stack(gradients).norm(), sync_dist=True)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.elapsed.append(perf_counter() - self.step_start)

    def on_validation_epoch_start(self):
        self.metrics = PerceptionMetrics(map_positive_weight=self.agent.config.road_boundary_exist_pos_weight)

    def validation_step(self, batch, batch_idx):
        _, outputs = self._step(batch, "val")
        self.metrics.update(*batch, outputs)

    def _gather_objects(self, value):
        if torch.distributed.is_initialized():
            results = [None] * self.trainer.world_size
            torch.distributed.all_gather_object(results, value)
            return results
        return [value]

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        self.collect_validation_counts = False
        collections = (self.metrics.stats, self.metrics.calibration)
        ranks = self._gather_objects([{key: dict(value) for key, value in stats.items()} for stats in collections])
        if self.trainer.is_global_zero:
            for index, collection in enumerate(collections):
                collection.clear()
                for rank in ranks:
                    for key, stats in rank[index].items():
                        for name, value in stats.items():
                            collection[key][name] += value
            save_json(self.output / f"validation_epoch_{self.current_epoch:03}.json", self.metrics.report())

    def on_train_end(self):
        counts = self._gather_objects(self.counts)
        if not self.trainer.is_global_zero:
            return
        result = {}
        for stage in self.counts:
            frames = np.array([sample for rank in counts for sample in rank[stage]])
            if len(frames):
                result[stage] = {
                    name: dict(zip(("p50", "p95", "p99", "max"),
                                   np.percentile(values, [50, 95, 99, 100]).tolist()))
                    for name, values in zip(("od_full", "od_visible", "map_full", "map_visible"), frames.T)
                }
        save_json(self.output / "target_counts.json", result)
        save_json(self.output / "performance.json", {
            "median_batch_compute_seconds": float(np.median(self.elapsed[1:] or self.elapsed)) if self.elapsed else None,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20
            if self.device.type == "cuda" else None,
        })
        torch.save({"state_dict": self.agent.model.state_dict(), "config": asdict(self.agent.config)},
                   self.output / "perception.ckpt")


def log_splits(log_root, train_names, val_names):
    paths = sorted(log_root.glob("*.pkl"))
    if train_names is None and val_names is None and log_root.name == "mini":
        train = [path for index, path in enumerate(paths) if index % 5]
        val = [path for index, path in enumerate(paths) if index % 5 == 0]
    elif train_names is not None and val_names is not None:
        train = [log_root / f"{name}.pkl" for name in train_names]
        val = [log_root / f"{name}.pkl" for name in val_names]
    else:
        raise ValueError("Provide disjoint train_logs and val_logs for this split")
    if not train or not val or set(train) & set(val):
        raise ValueError("Training and validation require nonempty, disjoint logs")
    return train, val


@hydra.main(config_path="config/training", config_name="surround_perception", version_base=None)
def main(cfg):
    pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    root = Path(cfg.dataset_root)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    overrides = OmegaConf.to_container(cfg.model, resolve=True)
    if cfg.mode == "validate" and cfg.checkpoint:
        saved = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)["config"]
        overrides = {**saved, **overrides}
    config = replace(SurroundPerceptionConfig(), **overrides)
    agent = SurroundPerceptionAgent(config, cfg.checkpoint)
    agent.initialize()
    log_root = root / "navsim_logs" / cfg.split
    if cfg.mode == "train":
        train_logs, val_logs = log_splits(log_root, cfg.train_logs, cfg.val_logs)
        splits = {"train": (train_logs, cfg.train_limit), "val": (val_logs, cfg.val_limit)}
    elif cfg.mode == "validate" and cfg.checkpoint:
        if cfg.val_logs is None:
            _, val_logs = log_splits(log_root, None, None)
        else:
            val_logs = [log_root / f"{name}.pkl" for name in cfg.val_logs]
        splits = {"val": (val_logs, cfg.val_limit)}
    else:
        raise ValueError("Use mode=train, or mode=validate with a standalone checkpoint")

    selected, loaders = {}, {}
    for stage, (paths, limit) in splits.items():
        dataset = SurroundDataset(paths, root / "sensor_blobs" / cfg.split, config, limit=limit,
                                  stride=cfg.frame_stride, cache=cfg.cache_in_memory,
                                  readable_only=cfg.readable_only)
        print(f"{stage}: {len(dataset)} current frames, {dataset.skipped_missing} skipped for missing images")
        selected[stage] = [dict(log=frame["log_name"], token=frame["token"]) for frame in dataset.frames]
        loaders[stage] = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=stage == "train",
                                    num_workers=cfg.num_workers, pin_memory=True,
                                    persistent_workers=cfg.num_workers > 0)
    if int(os.environ.get("RANK", "0")) == 0:
        save_json(output / "frames.json", selected)
        save_json(output / "model_config.json", asdict(config))
    trainer = pl.Trainer(default_root_dir=output, logger=CSVLogger(str(output), name="logs"), **cfg.trainer)
    module = PerceptionTraining(agent, output)
    if cfg.mode == "train":
        trainer.fit(module, loaders["train"], loaders["val"], ckpt_path=cfg.resume_checkpoint)
    else:
        trainer.validate(module, loaders["val"])


if __name__ == "__main__":
    main()
