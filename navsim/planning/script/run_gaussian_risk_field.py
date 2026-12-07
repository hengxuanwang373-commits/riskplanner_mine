"""Train or validate the frozen-perception Gaussian risk and READ planner."""

from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import hydra
from omegaconf import OmegaConf


def _safe_output(path):
    repo = Path(__file__).resolve().parents[3]
    output = Path(path).resolve()
    allowed = repo / "logs" / "1205"
    if output == allowed or allowed not in output.parents:
        raise ValueError(f"output_dir must be a subdirectory of {allowed}")
    return output


def _save_json(path, data):
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _render_diagnostic(path, sample, config):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    xmin, ymin, xmax, ymax = config.bev_bounds
    field_count = sample["risk_total"].shape[0]
    fields = (sample["risk_static"][0], sample["risk_vehicle"][0],
              sample["risk_total"][field_count // 2], sample["risk_total"][-1])
    titles = ("Static risk", "Vehicle risk at t = 0 s", f"Total risk at t = {config.dt * (field_count // 2):g} s",
              f"Total risk at t = {config.dt * (field_count - 1):g} s")
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for ax, field, title in zip(axes.flat, fields, titles):
        image = ax.imshow(field, extent=(ymin, ymax, xmin, xmax), origin="lower", cmap="magma",
                          norm=Normalize(0, 1), interpolation="nearest")
        for name, label, color in (("traj_init", "Initial", "#63cdff"),
                                   ("traj_refined", "Refined", "#73f4ae"),
                                   ("truth", "Expert", "white")):
            line = sample[name]
            ax.plot(line[:, 1], line[:, 0], color=color, linewidth=1.5, marker=".", markersize=3, label=label)
        ax.plot(0, 0, "+", color="white")
        ax.set(xlabel="Ego y (m, left)", ylabel="Ego x (m, forward)", title=title,
               xlim=(ymin, ymax), ylim=(xmin, xmax))
    axes[0, 0].legend(loc="upper right", fontsize="small")
    fig.colorbar(image, ax=axes, label="Risk", shrink=0.8)
    fig.savefig(path, dpi=135)
    plt.close(fig)


@hydra.main(config_path="config/training", config_name="gaussian_risk_field_cam6", version_base=None)
def main(cfg):
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
    from torch.utils.data import DataLoader

    from navsim.agents.gaussian_risk_field import FrozenPerceptionGaussianRiskModel, GaussianRiskFieldConfig
    from navsim.agents.gaussian_risk_field.risk_dataset import GaussianRiskDataset
    from navsim.agents.gaussian_risk_field.risk_losses_and_metrics import GaussianRiskLoss, GaussianRiskMetrics
    from navsim.planning.script.run_surround_perception import log_splits

    if cfg.mode not in ("train", "validate"):
        raise ValueError("mode must be train or validate")
    if cfg.mode == "validate" and not cfg.checkpoint:
        raise ValueError("mode=validate requires a trained risk checkpoint")
    if cfg.mode == "train" and cfg.checkpoint:
        raise ValueError("Use resume_checkpoint to resume training")
    output = _safe_output(cfg.output_dir)
    config = GaussianRiskFieldConfig(**OmegaConf.to_container(cfg.risk, resolve=True))
    pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    risk_model = FrozenPerceptionGaussianRiskModel(config)
    initial_hash = risk_model.perception_checksum()

    root = Path(cfg.dataset_root)
    log_root = root / "navsim_logs" / cfg.split
    if cfg.mode == "validate" and cfg.val_logs is not None:
        val_logs = [log_root / f"{name}.pkl" for name in cfg.val_logs]
    else:
        train_logs, val_logs = log_splits(log_root, cfg.train_logs, cfg.val_logs)
    splits = {"val": (val_logs, cfg.val_limit)}
    if cfg.mode == "train":
        splits["train"] = (train_logs, cfg.train_limit)
    loaders, summaries = {}, {}
    for stage, (paths, limit) in splits.items():
        dataset = GaussianRiskDataset(
            paths, root / "sensor_blobs" / cfg.split, risk_model.perception.config,
            config, limit=limit, stride=cfg.frame_stride, readable_only=cfg.readable_only,
        )
        summaries[stage] = {"logs": len(paths), "frames": len(dataset), "full_horizon": dataset.full_horizon_count,
                            "skipped_incomplete": dataset.skipped_incomplete, "skipped_missing": dataset.skipped_missing}
        loaders[stage] = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=stage == "train",
                                    num_workers=cfg.num_workers, pin_memory=cfg.trainer.accelerator == "gpu",
                                    persistent_workers=cfg.num_workers > 0)

    class RiskTraining(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = risk_model
            self.objective = GaussianRiskLoss(config)
            self.metrics = GaussianRiskMetrics(config)
            self.visualization = None

        def configure_optimizers(self):
            optimizer = torch.optim.AdamW((p for p in self.parameters() if p.requires_grad),
                                          lr=config.lr, weight_decay=config.weight_decay)
            steps = int(self.trainer.estimated_stepping_batches)
            warmup = round(steps * config.warmup_epochs / self.trainer.max_epochs)
            warmup = min(warmup, max(0, steps - 1))

            def multiplier(step):
                if step < warmup:
                    return (step + 1) / warmup
                progress = min(1., (step - warmup) / max(1, steps - warmup - 1))
                minimum = config.min_lr / config.lr
                return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

        def training_step(self, batch, batch_idx):
            features, target = batch
            loss, components = self.objective(self.model(features), target)
            self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=len(target["gt_trajectory"]),
                     sync_dist=True)
            self.log_dict({f"train/{name}": value for name, value in components.items()},
                          on_step=False, on_epoch=True, batch_size=len(target["gt_trajectory"]), sync_dist=True)
            return loss

        def on_validation_epoch_start(self):
            self.metrics.reset(self.device)
            self.visualization = None

        def validation_step(self, batch, batch_idx):
            features, target = batch
            outputs = self.model(features)
            # Lightning's unshuffled DistributedSampler pads the final shard by repeating early frames.
            # Exclude those repeats from aggregate metrics while keeping all ranks on equal batch counts.
            offset = batch_idx * cfg.batch_size + torch.arange(len(target["gt_trajectory"]), device=self.device)
            target["sample_valid"] = offset * self.trainer.world_size + self.global_rank < len(loaders["val"].dataset)
            risk_targets = self.objective.make_targets(target)
            self.metrics.update(outputs, target, risk_targets)
            if self.trainer.is_global_zero and self.visualization is None:
                index = int(risk_targets["time_valid"].sum(dim=-1).argmax())
                keys = ("risk_static", "risk_vehicle", "risk_total", "traj_init", "traj_refined")
                self.visualization = {key: outputs[key][index].detach().cpu().numpy() for key in keys}
                mask = target["gt_trajectory_mask"][index]
                self.visualization["truth"] = target["gt_trajectory"][index, mask].cpu().numpy()

        def on_validation_epoch_end(self):
            metrics = self.metrics.compute()
            if self.trainer.is_global_zero and not self.trainer.sanity_checking:
                self.log_dict(metrics, batch_size=1, rank_zero_only=True)
                epoch = self.current_epoch
                _save_json(output / f"validation_epoch_{epoch:03d}.json", metrics)
                if self.visualization is not None:
                    _render_diagnostic(output / f"risk_field_vis_epoch_{epoch:03d}.png", self.visualization, config)

        def on_save_checkpoint(self, checkpoint):
            checkpoint["state_dict"] = {name: tensor for name, tensor in checkpoint["state_dict"].items()
                                        if not name.startswith("model.perception.")}
            checkpoint["frozen_perception_checkpoint"] = str(Path(config.perception_checkpoint).resolve())
            checkpoint["frozen_perception_sha256"] = initial_hash
            checkpoint["risk_config"] = asdict(config)
            checkpoint["od_calibration"] = self.model.explicit_risk_field.calibration

        def on_load_checkpoint(self, checkpoint):
            if checkpoint.get("frozen_perception_sha256") != initial_hash:
                raise ValueError("Risk checkpoint refers to different frozen perception weights")
            if checkpoint.get("od_calibration") != self.model.explicit_risk_field.calibration:
                raise ValueError("Risk checkpoint and active OD calibration differ")
            checkpoint["state_dict"].update({f"model.perception.{name}": tensor
                                             for name, tensor in self.model.perception.state_dict().items()})

        def _verify_perception(self):
            final_hash = self.model.perception_checksum()
            if final_hash != initial_hash:
                raise RuntimeError("Frozen perception parameters or persistent buffers changed")
            if self.trainer.is_global_zero:
                _save_json(output / "perception_checksum.json", {"before": initial_hash, "after": final_hash,
                                                                "unchanged": True})

        def on_fit_end(self):
            self._verify_perception()

        def on_validation_end(self):
            if cfg.mode == "validate":
                self._verify_perception()

    output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        _save_json(output / "data_summary.json", summaries)
        _save_json(output / "risk_config.json", {**asdict(config), "od_resolved": config.od_calibration()})
        print(json.dumps(summaries), flush=True)
    args = OmegaConf.to_container(cfg.trainer, resolve=True)
    if cfg.mode == "train":
        args["callbacks"] = [ModelCheckpoint(dirpath=output / "checkpoints", filename="epoch{epoch:02d}-step{step}",
                                             auto_insert_metric_name=False, save_top_k=-1, save_last=True)]
    else:
        args["enable_checkpointing"] = False
    trainer = pl.Trainer(default_root_dir=output, logger=CSVLogger(str(output), name="logs"), **args)
    module = RiskTraining()
    if cfg.mode == "train":
        trainer.fit(module, loaders["train"], loaders["val"], ckpt_path=cfg.resume_checkpoint)
    else:
        trainer.validate(module, loaders["val"], ckpt_path=cfg.checkpoint)


if __name__ == "__main__":
    main()
