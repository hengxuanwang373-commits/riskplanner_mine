"""Benchmark real high resolution NAVSIM frames on one GPU before the DDP launch."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cv2

import hydra
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from navsim.agents.surround_perception.camera_geometry import project
from navsim.agents.surround_perception.dataset import SurroundDataset
from navsim.agents.surround_perception.surround_perception_agent import SurroundPerceptionAgent
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig
from navsim.planning.script.run_surround_perception import log_splits


def check_resolution(agent, features, targets, outputs, samples):
    images = features["images"]
    size = len(images)
    shapes = agent.model.shape_report
    assert tuple(images.shape) == (size, 6, 3, 288, 480), shapes
    assert [shape[-2:] for shape in shapes["image_features"]] == [
        [72, 120], [36, 60], [18, 30], [9, 15],
    ], shapes
    assert tuple(outputs["bev_feature"].shape) == (size, 64, 64, 64)
    assert tuple(outputs["bev_semantic_logits"].shape) == (size, 7, 256, 256)
    assert tuple(targets["bev_semantic_map"].shape) == (size, 256, 256)

    # Recreate the equivalent 320x192 calibration from the pixel-center resize.
    # Extrinsics and distortion stay identical. Frustum visibility must agree.
    resize = images.new_tensor([[1.5, 0, .25], [0, 1.5, .25], [0, 0, 1]], dtype=torch.float32)
    low_intrinsic = torch.linalg.solve(resize, features["camera_intrinsics"])
    low = dict(features, images=images[..., :192, :320], camera_intrinsics=low_intrinsic)
    report = {}
    for index, stride in enumerate((4, 8, 16, 32)):
        reference = getattr(agent.model.backbone, f"reference_{index}").expand(size, -1, -1)
        pixels, visible = project(reference, features)
        low_pixels, low_visible = project(reference, low)
        assert torch.equal(visible, low_visible)
        pixel_error = (pixels[visible] - (1.5 * low_pixels[visible] + .25)).abs().max().item()
        assert pixel_error < 1e-3
        grid, height, width = samples[-index - 1]
        scaled = ((grid.reshape_as(pixels) + 1) * pixels.new_tensor((width, height)) / 2 - .5) * stride
        grid_error = (scaled[visible] - pixels[visible]).abs().max().item()
        assert grid_error < 1e-3 and grid.dtype == torch.float32
        # Independently project several valid points from each camera with OpenCV.
        cv_error = 0.
        for camera, mask in enumerate(visible[0]):
            indices = mask.nonzero().flatten()[::max(1, int(mask.sum()) // 32)]
            if not len(indices):
                continue
            transform = features["camera_extrinsics"][0, camera].double().cpu().numpy()
            rotation, _ = cv2.Rodrigues(transform[:3, :3])
            uv, _ = cv2.projectPoints(
                reference[0, indices].double().cpu().numpy(), rotation, transform[:3, 3],
                features["camera_intrinsics"][0, camera].double().cpu().numpy(),
                features["camera_distortion"][0, camera].double().cpu().numpy(),
            )
            cv_error = max(cv_error, (pixels[0, camera, indices].cpu().double() - uv[:, 0]).abs().max().item())
        assert cv_error < 1e-3
        report[f"layer{index + 1}"] = {
            "max_resize_error_pixels": pixel_error, "max_grid_error_pixels": grid_error,
            "max_opencv_error_pixels": cv_error, "feature_stride": stride,
        }
    return report


@torch.no_grad()
def inspect_initial(agent, features, targets):
    agent.eval()
    samples = []
    grid_sample = F.grid_sample

    def record_grid(image, grid, **kwargs):
        assert kwargs["align_corners"] is False
        samples.append((grid, *image.shape[-2:]))
        return grid_sample(image, grid, **kwargs)

    with patch.object(F, "grid_sample", side_effect=record_grid):
        after = agent(features, predict_bev_semantic=True, calibrate_od=False)
    spatial = check_resolution(agent, features, targets, after, samples)
    before = dict(after)
    for key, head in (("od_exist_logits", agent.model.od_head), ("road_boundary_exist_logits", agent.model.map_head)):
        bias = head.exist.bias.clone()
        try:
            head.exist.bias.add_(agent.legacy_bias_shifts[key])
            before[key] = head(after["bev_feature"])[key]
        finally:
            head.exist.bias.copy_(bias)
    predictions = {}
    for key in agent.legacy_bias_shifts:
        predictions[key] = {
            stage: {"mean_probability": out[key].sigmoid().mean().item(),
                    "predictions_per_frame": (out[key] >= 0).sum(dim=-1).float().mean().item()}
            for stage, out in (("before", before), ("after", after))
        }
    losses = {}
    for stage, out in (("before", before), ("after", after)):
        values = agent.compute_loss(features, targets, out)
        assert all(torch.isfinite(value) for value in values.values()), values
        losses[stage] = {key: value.item() for key, value in values.items()}
    return dict(predictions=predictions, losses=losses, projection=spatial, shapes=agent.model.shape_report)


def benchmark(cfg, args):
    device = torch.device("cuda:0")
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    config = replace(SurroundPerceptionConfig(), **OmegaConf.to_container(cfg.model, resolve=True))
    root = Path(cfg.dataset_root)
    train, _ = log_splits(root / "navsim_logs" / cfg.split, cfg.train_logs, cfg.val_logs)
    dataset = SurroundDataset(train, root / "sensor_blobs" / cfg.split, config, limit=args.batch_size,
                              stride=max(19, cfg.frame_stride), readable_only=True)
    if len(dataset) < args.batch_size:
        raise ValueError(f"Need {args.batch_size} readable six-camera training frames, found {len(dataset)}")
    agent = SurroundPerceptionAgent(config, cfg.warm_start_checkpoint, legacy_bce_warm_start=True)
    agent.initialize()
    agent.to(device)
    features, targets = ({key: value.to(device) for key, value in obj.items()}
                         for obj in next(iter(DataLoader(dataset, batch_size=args.batch_size))))
    initial = inspect_initial(agent, features, targets) if args.inspect_initial else None
    if initial:
        print(json.dumps(initial, indent=2), flush=True)
    agent.train()
    optimizer = agent.get_optimizers()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    active_seconds = []
    weights = agent.objective_weights(nll_multiplier=0.)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(args.accumulation):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = agent(features, predict_bev_semantic=True, calibrate_od=False)
                losses = agent.compute_loss(features, targets, output)
                # Match epoch one of the fine-tune. Include zero-weight NLL in the graph.
                loss = sum(value * weights.get(key, 1.) for key, value in losses.items()) / args.accumulation
            loss.backward()
            del output, losses, loss
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        active_seconds.append(perf_counter() - start)

    return dict(status="ok", device=torch.cuda.get_device_name(device), batch_size=args.batch_size,
                accum=args.accumulation, backbone_grad_checkpointing=config.backbone_grad_checkpointing,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                optimizer_step_seconds=median(active_seconds[1:]),
                microstep_seconds=median(active_seconds[1:]) / args.accumulation,
                initial=initial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", required=True, type=int, choices=(8, 16))
    parser.add_argument("--accumulation", required=True, type=int, choices=(1, 2))
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--inspect-initial", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1] / "navsim/planning/script/config/training"
    with hydra.initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = hydra.compose(config_name="surround_perception_cam6_highres", overrides=args.overrides)
    try:
        report = benchmark(cfg, args)
    except torch.OutOfMemoryError as error:
        report = dict(status="oom", device=torch.cuda.get_device_name(), batch_size=args.batch_size,
                      accum=args.accumulation, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                      error=str(error))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "initial"}), flush=True)


if __name__ == "__main__":
    main()
