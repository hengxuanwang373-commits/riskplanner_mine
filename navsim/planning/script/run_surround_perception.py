"""Train and validate independent current-frame surround perception."""

import csv
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from time import perf_counter

import hydra
import numpy as np
from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
import torch
from torch.utils.data import DataLoader

from navsim.agents.meanfuser.perception_training import nll_warmup_multiplier
from navsim.agents.surround_perception.dataset import ScaleReferenceDataset, SurroundDataset
from navsim.agents.surround_perception.heatmap_training import (
    THRESHOLDS, apply_training_stage, joint_heatmap_optimizer, od_nll_multiplier, planning_counts,
    staged_optimizer,
)
from navsim.agents.surround_perception.metrics import PerceptionMetrics, od_detection_counts
from navsim.agents.surround_perception.surround_perception_agent import (
    SurroundPerceptionAgent,
    read_perception_checkpoint,
)
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


class PerceptionTraining(pl.LightningModule):
    def __init__(self, agent, output, scale_anchor_weight=0.):
        super().__init__()
        self.agent = agent
        self.output = output
        self.scale_anchor_weight = scale_anchor_weight
        self.step_start = None
        self.elapsed = []
        self.counts = {"train": [], "val": []}
        self.collect_validation_counts = True

    def configure_optimizers(self):
        total_steps = self.trainer.estimated_stepping_batches
        steps_per_epoch = math.ceil(self.trainer.num_training_batches / self.trainer.accumulate_grad_batches)
        return self.agent.get_optimizers(total_steps, steps_per_epoch)

    def loss_weights(self, stage, batch_idx, multiplier):
        return self.agent.objective_weights(multiplier)

    def record_step(self, stage, batch_idx, losses, objective, loss):
        pass

    def _step(self, batch, stage, batch_idx):
        features, targets = batch
        anchor_weight = self.scale_anchor_weight
        outputs = self.agent(features, calibrate_od=False, predict_bev_semantic=True)
        supervision = {}
        losses = self.agent.compute_loss(features, targets, outputs,
                                         supervision_stats=supervision, compare_map_bce_gate=stage == "val",
                                         scale_anchor_weight=anchor_weight)
        config = self.agent.config
        progress = self.current_epoch
        if stage == "train":
            num_batches = self.trainer.num_training_batches
            if config.use_focal_existence:
                num_batches = max(num_batches - 1, 1)
            progress += batch_idx / num_batches
        multiplier = nll_warmup_multiplier(
            config.nll_warmup and stage == "train", progress, config.nll_warmup_epochs,
        )
        supervision["nll_multiplier"] = multiplier
        weights = self.loss_weights(stage, batch_idx, multiplier)
        objective = {key: value * weights.get(key, 1.) for key, value in losses.items()}
        loss = sum(objective.values())
        legacy_map_bce = supervision.pop("map_exist_loss_legacy", None)
        if anchor_weight:
            common_loss = sum(value for key, value in objective.items() if not key.endswith("_scale_anchor_loss"))
            supervision["loss_common"] = common_loss
            if legacy_map_bce is not None:
                supervision["map_exist_loss_legacy"] = legacy_map_bce
                supervision["loss_legacy"] = common_loss + legacy_map_bce - losses["map_exist_loss"]
        elif legacy_map_bce is not None:
            supervision["loss_train_objective"] = loss
            supervision["map_exist_loss_gated"] = losses["map_exist_loss"]
            losses["map_exist_loss"] = legacy_map_bce
            loss = loss + legacy_map_bce - objective["map_exist_loss"]
        logged = {**losses, **supervision, "loss": loss}
        self.record_step(stage, batch_idx, losses, objective, loss)
        batch_size = len(features["images"])
        if stage == "train" and "map_dir_loss" in logged:
            self.log("train/map_dir_loss", logged.pop("map_dir_loss"), on_step=False, on_epoch=True,
                     sync_dist=True, batch_size=batch_size)
        self.log_dict({f"{stage}/{key}": value for key, value in logged.items()},
                      on_step=stage == "train", on_epoch=True, sync_dist=True, batch_size=batch_size)
        if (stage == "train" and self.current_epoch == 0) or (
            stage == "val" and self.collect_validation_counts and not self.trainer.sanity_checking
        ):
            self.counts[stage].extend(targets["target_counts"].cpu().tolist())
        return loss, outputs

    def on_train_batch_start(self, batch, batch_idx):
        self.step_start = perf_counter()

    def training_step(self, batch, batch_idx):
        loss, outputs = self._step(batch, "train", batch_idx)
        if batch_idx == 0 and self.current_epoch == 0 and self.trainer.is_global_zero:
            report = self.agent.model.shape_report
            print(json.dumps(report, indent=2))
            save_json(self.output / "shapes.json", report)
            initial = self.agent.existence_warm_start_stats(outputs)
            if initial:
                print(f"Legacy BCE bias correction on rank 0's first real batch: {json.dumps(initial)}", flush=True)
                save_json(self.output / "warm_start_predictions.json", initial)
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
        self.od_counts = torch.zeros(4, dtype=torch.long, device=self.device)
        self.bev_overlap = torch.zeros(2, 2, dtype=torch.long, device=self.device)
        config = self.agent.config
        if config.use_heatmap_od:
            self.planning = torch.zeros((len(THRESHOLDS), 5), dtype=torch.long, device=self.device)
        self.metrics = PerceptionMetrics(map_positive_weight=config.road_boundary_exist_pos_weight,
                                         od_scale_calibration=config.od_scale_calibration,
                                         scale_bounds=(config.min_scale, config.max_scale),
                                         report_map_geometry=config.road_boundary_bce_positive_max_distance is not None,
                                         focal_config=config if config.use_focal_existence else None)

    def validation_step(self, batch, batch_idx):
        _, outputs = self._step(batch, "val", batch_idx)
        self.metrics.update(*batch, outputs)
        if "od_boxes" in outputs and self.agent.config.use_focal_existence:
            self.od_counts += self.od_counts.new_tensor(od_detection_counts(batch[1], outputs))
        if self.agent.config.use_heatmap_od:
            self.planning += planning_counts(batch[1], outputs, self.agent.config).to(self.device)
        if "bev_semantic_logits" in outputs:
            prediction = outputs["bev_semantic_logits"].argmax(dim=1)
            target = batch[1]["bev_semantic_map"]
            for index, label in enumerate((1, 5)):  # Road and vehicle
                predicted, expected = prediction == label, target == label
                self.bev_overlap[index, 0] += (predicted & expected).sum()
                self.bev_overlap[index, 1] += (predicted | expected).sum()
        return outputs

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
        if self.agent.config.use_bev_semantic:
            intersection, union = self.trainer.strategy.reduce(self.bev_overlap, reduce_op="sum").unbind(dim=1)
            iou = intersection / union.clamp_min(1)
            self.log_dict({"val/bev_road_iou": iou[0], "val/bev_vehicle_iou": iou[1],
                           "val/bev_foreground_miou": iou.sum() / (union > 0).sum().clamp_min(1)})
        if self.agent.model.od_head is not None and self.agent.config.use_focal_existence:
            frames, predicted, gt, matched = self.trainer.strategy.reduce(self.od_counts, reduce_op="sum")
            self.log_dict({
                "val/od_pred_count": predicted / frames.clamp_min(1),
                "val/od_gt_count": gt / frames.clamp_min(1),
                "val/od_precision": matched / predicted.clamp_min(1),
                "val/od_recall": matched / gt.clamp_min(1),
                "val/od_f1": 2 * matched / (predicted + gt).clamp_min(1),
            })
        if self.agent.config.use_heatmap_od:
            counts = self.trainer.strategy.reduce(self.planning, reduce_op="sum")
            metrics = {}
            for threshold, (frames, predicted, gt, matched, fp) in zip(THRESHOLDS, counts):
                suffix = f"{round(threshold * 100):03}"
                metrics.update({
                    f"val/od_corridor_precision_{suffix}": matched / predicted.clamp_min(1),
                    f"val/od_corridor_recall_{suffix}": matched / gt.clamp_min(1),
                    f"val/od_corridor_f1_{suffix}": 2 * matched / (predicted + gt).clamp_min(1),
                    f"val/od_road_fp_per_frame_{suffix}": fp / frames.clamp_min(1),
                })
            self.log_dict(metrics)
        collections = (self.metrics.stats, self.metrics.calibration, self.metrics.od_scale_comparison,
                       self.metrics.map_geometry_counts, self.metrics.map_ap_counts)
        ranks = self._gather_objects([{key: dict(value) for key, value in stats.items()} for stats in collections])
        if self.trainer.is_global_zero:
            for index, collection in enumerate(collections):
                collection.clear()
                for rank in ranks:
                    for key, stats in rank[index].items():
                        for name, value in stats.items():
                            collection[key][name] += value
            save_json(self.output / f"validation_epoch_{self.current_epoch:03}.json", self.metrics.report())
            if self.agent.config.od_scale_calibration is not None:
                save_json(self.output / f"od_scale_validation_epoch_{self.current_epoch:03}.json", dict(
                    calibration=self.agent.config.od_scale_calibration,
                    results=self.metrics.od_scale_report()))
            if self.metrics.report_map_geometry:
                save_json(self.output / f"map_geometry_epoch_{self.current_epoch:03}.json",
                          self.metrics.map_geometry_report())

    def on_save_checkpoint(self, checkpoint):
        checkpoint["config"] = asdict(self.agent.config)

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


class HeatmapPerceptionTraining(PerceptionTraining):
    def configure_optimizers(self):
        total = self.trainer.estimated_stepping_batches
        steps = math.ceil(self.trainer.num_training_batches / self.trainer.accumulate_grad_batches)
        return staged_optimizer(self.agent.model, steps, total, self.agent.config)

    def on_train_epoch_start(self):
        apply_training_stage(self.agent.model, self.optimizers(use_pl_optimizer=False), self.current_epoch)

    def loss_weights(self, stage, batch_idx, multiplier):
        weights = super().loss_weights(stage, batch_idx, multiplier)
        if stage == "train":
            weights["od_center_nll"] = self.agent.config.od_center_nll_weight * od_nll_multiplier(
                self.current_epoch, batch_idx, self.trainer.num_training_batches)
        return weights

    def record_step(self, stage, batch_idx, losses, objective, loss):
        if stage != "train" or self.current_epoch != 0 or batch_idx != 0:
            return
        names = list(losses)
        values = torch.stack([losses[key].detach().float() for key in names] + [loss.detach().float()])
        if not self.trainer.strategy.reduce(torch.isfinite(values).all().int(), reduce_op="min").item():
            raise RuntimeError(f"Nonfinite initial heatmap fine-tune loss: {dict(zip(names, values.tolist()))}")
        means = self.trainer.strategy.reduce(values, reduce_op="mean")
        if self.trainer.is_global_zero:
            report = dict(zip([*names, "total"], means.tolist()))
            report["weighted_od_center_nll_rank0"] = float(objective["od_center_nll"].detach())
            print(f"Initial real-batch losses (rank mean): {json.dumps(report)}", flush=True)
            save_json(self.output / "initial_losses.json", report)

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        if self.global_step == 0 or self._stage_reported_epoch != self.current_epoch:
            self._stage_reported_epoch = self.current_epoch
            bn = [module for module in self.agent.model.backbone.image_encoder.modules()
                  if isinstance(module, torch.nn.BatchNorm2d)]
            groups = {
                group["name"]: dict(lr=group["lr"],
                                    parameters=len(group["params"]),
                                    trainable=sum(p.requires_grad for p in group["params"]),
                                    with_gradient=sum(p.grad is not None for p in group["params"]))
                for group in optimizer.param_groups
            }
            report = dict(epoch=self.current_epoch, global_step=self.global_step,
                          resnet_bn_training=sum(module.training for module in bn), resnet_bn_total=len(bn),
                          groups=groups)
            reports = self._gather_objects(report)
            if self.trainer.is_global_zero:
                save_json(self.output / f"stages_epoch_{self.current_epoch:03}.json", reports)

    def on_train_start(self):
        self._stage_reported_epoch = None


class JointHeatmapPerceptionTraining(PerceptionTraining):
    SUMMARY_METRICS = (
        "val/od_f1", "val/od_corridor_f1_040", "val/od_corridor_f1_050",
        "val/od_road_fp_per_frame_040", "val/od_road_fp_per_frame_050",
        "val/od_center_l1", "val/od_center_nll",
        "val/bev_foreground_miou", "val/bev_vehicle_iou", "val/bev_road_iou",
    )

    def configure_optimizers(self):
        total = self.trainer.estimated_stepping_batches
        steps = math.ceil(self.trainer.num_training_batches / self.trainer.accumulate_grad_batches)
        return joint_heatmap_optimizer(self.agent.model, steps, total, self.agent.config)

    def on_validation_end(self):
        if self.trainer.sanity_checking or not self.trainer.is_global_zero:
            return
        # Lightning has already finalized the synchronized epoch metrics.
        metrics = self.trainer.callback_metrics
        csv_path = self.output / "epoch_summary.csv"
        columns = ("epoch", "step", *self.SUMMARY_METRICS)
        row = (self.current_epoch, self.global_step, *(float(metrics[name]) for name in self.SUMMARY_METRICS))
        with csv_path.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(columns)
            writer.writerow(row)

        with csv_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = [name.removeprefix("val/") for name in columns]
        table = ["| " + " | ".join(labels) + " |", "| " + " | ".join(["---:"] * len(columns)) + " |"]
        for entry in rows:
            values = [entry["epoch"], entry["step"], *(f"{float(entry[name]):.6f}" for name in self.SUMMARY_METRICS)]
            table.append("| " + " | ".join(values) + " |")
        (self.output / "epoch_summary.md").write_text(
            "# Perception validation by epoch\n\n"
            "Match the zero-based epoch and step to `checkpoints/epoch{epoch:02d}-step{step}.ckpt`.\n\n"
            + "\n".join(table) + "\n"
        )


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
    trainval = cfg.split in ("trainval", "full_trainval")
    data_subset = "trainval" if trainval else cfg.split
    output = Path(cfg.output_dir)
    staged = cfg.get("staged_heatmap_finetune", False)
    if staged:
        if cfg.mode != "train" or not cfg.warm_start_checkpoint or cfg.checkpoint or cfg.resume_checkpoint:
            raise ValueError("Heatmap fine-tune starts from model weights only; set warm_start_checkpoint")
        if cfg.trainer.strategy != "ddp_find_unused_parameters_true":
            raise ValueError("Dynamic freezing requires DDP unused-parameter detection")
    output.mkdir(parents=True, exist_ok=True)
    overrides = OmegaConf.to_container(cfg.model, resolve=True)
    if cfg.mode == "train" and not cfg.checkpoint and cfg.warm_start_checkpoint:
        overrides = {**OmegaConf.to_container(cfg.warm_start_model, resolve=True), **overrides}
    if cfg.mode == "validate" and cfg.checkpoint:
        state, saved = read_perception_checkpoint(cfg.checkpoint)
        del state
        legacy = {"od_center_min_scale", "road_boundary_min_scale", "warmup_steps", "train_image_from"}
        overrides = {**{key: value for key, value in (saved or {}).items() if key not in legacy}, **overrides}
    config = replace(SurroundPerceptionConfig(), **overrides)
    if staged and not config.use_heatmap_od:
        raise ValueError("Heatmap fine-tune requires use_heatmap_od")
    checkpoint = cfg.checkpoint or (cfg.warm_start_checkpoint if cfg.mode == "train" else None)
    legacy_bce = cfg.get("legacy_bce_warm_start", False) and cfg.mode == "train"
    if legacy_bce and (not cfg.warm_start_checkpoint or cfg.checkpoint or cfg.resume_checkpoint):
        raise ValueError("Set only warm_start_checkpoint for the legacy BCE model initialization")
    agent = SurroundPerceptionAgent(config, checkpoint if not cfg.resume_checkpoint else None,
                                    initialize_image=not cfg.resume_checkpoint, legacy_bce_warm_start=legacy_bce)
    agent.initialize()
    if staged:
        if agent.heatmap_warm_start_report is None:
            raise ValueError("Heatmap fine-tune requires a legacy OD checkpoint for initialization")
        if int(os.environ.get("RANK", "0")) == 0:
            save_json(output / "checkpoint_load.json", agent.heatmap_warm_start_report)
            print(f"Heatmap model initialization: {json.dumps(agent.heatmap_warm_start_report)}", flush=True)
    reference_dir = cfg.get("scale_reference_dir")
    if cfg.mode == "train" and config.scale_anchor_weight and not reference_dir:
        raise ValueError("Set scale_reference_dir to train with scale_anchor_weight")
    anchor_weight = config.scale_anchor_weight if reference_dir else 0.
    log_root = root / "navsim_logs" / data_subset
    default_trainval_splits = None
    if trainval:
        from navsim.agents.riskplanner.cache_builder import _configure_maps, full_trainval_log_splits

        _configure_maps(root)
        if cfg.train_logs is None and cfg.val_logs is None:
            default_trainval_splits = full_trainval_log_splits(root)
    if cfg.mode == "train":
        train_logs, val_logs = default_trainval_splits or log_splits(log_root, cfg.train_logs, cfg.val_logs)
        splits = {"train": (train_logs, cfg.train_limit), "val": (val_logs, cfg.val_limit)}
    elif cfg.mode == "validate" and cfg.checkpoint:
        if cfg.val_logs is None:
            _, val_logs = default_trainval_splits or log_splits(log_root, None, None)
        else:
            val_logs = [log_root / f"{name}.pkl" for name in cfg.val_logs]
        splits = {"val": (val_logs, cfg.val_limit)}
    else:
        raise ValueError("Use mode=train, or mode=validate with a perception checkpoint")

    selected, loaders = {}, {}
    for stage, (paths, limit) in splits.items():
        dataset = SurroundDataset(paths, root / "sensor_blobs" / data_subset, config, limit=limit,
                                  stride=cfg.frame_stride, cache=cfg.cache_in_memory,
                                  readable_only=trainval or cfg.readable_only)
        print(f"{stage}: {len(dataset)} current frames, {dataset.skipped_missing} skipped for missing images")
        selected[stage] = [dict(log=frame["log_name"], token=frame["token"]) for frame in dataset.frames]
        if anchor_weight:
            dataset = ScaleReferenceDataset(dataset, Path(reference_dir) / stage, selected[stage])
        loaders[stage] = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=stage == "train",
                                    num_workers=cfg.num_workers, pin_memory=True,
                                    persistent_workers=cfg.num_workers > 0)
    if int(os.environ.get("RANK", "0")) == 0:
        save_json(output / "frames.json", selected)
        save_json(output / "model_config.json", asdict(config))
    trainer_args = dict(cfg.trainer)
    if cfg.get("save_every_epoch", False):
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=output / "checkpoints", filename="epoch{epoch:02d}-step{step}",
            auto_insert_metric_name=False, save_top_k=-1, save_last=True, every_n_epochs=1)
        trainer_args["callbacks"] = [*(trainer_args.get("callbacks") or []), checkpoint_callback]
    loggers = [CSVLogger(str(output), name="logs")]
    if cfg.get("tensorboard", False):
        loggers.append(TensorBoardLogger(str(output), name="tensorboard"))
    trainer = pl.Trainer(default_root_dir=output, logger=loggers, **trainer_args)
    module_class = PerceptionTraining
    if config.use_heatmap_od:
        module_class = HeatmapPerceptionTraining if staged else JointHeatmapPerceptionTraining
    module = module_class(agent, output, scale_anchor_weight=anchor_weight)
    if cfg.mode == "train":
        trainer.fit(module, loaders["train"], loaders["val"], ckpt_path=cfg.resume_checkpoint)
    else:
        trainer.validate(module, loaders["val"])


if __name__ == "__main__":
    main()
