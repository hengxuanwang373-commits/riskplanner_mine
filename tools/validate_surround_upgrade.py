"""Verify ego-grid alignment and benchmark a real mini batch on one CUDA device."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from shapely import Point, contains_xy
from nuplan.common.actor_state.state_representation import StateSE2
import torch
from torch.utils.data import default_collate
from torchvision.models import ResNet34_Weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from navsim.agents.surround_perception.dataset import SurroundDataset, map_for_location
from navsim.agents.surround_perception.surround_perception_agent import SurroundPerceptionAgent
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig
from navsim.common.dataclasses import Scene


def check_alignment(dataset, index, targets):
    frame = dataset.frames[index]
    config = dataset.features.config
    origin = np.asarray(config.bev_bounds[:2])
    shape = np.asarray(config.bev_semantic_frame)
    cell_size = (np.asarray(config.bev_bounds[2:]) - origin) / shape
    semantics = targets["bev_semantic_map"].numpy()
    assert semantics.shape == tuple(shape)

    def indices(points):
        return np.minimum(np.floor((points - origin) / cell_size).astype(int), shape - 1)

    vehicles = targets["agent_states"][targets["agent_labels"], :2].numpy()
    vehicle_cells = indices(vehicles)
    assert len(vehicles) and np.all(semantics[tuple(vehicle_cells.T)] == 5)

    points = targets["road_boundary_points"][targets["road_boundary_valid_mask"]].numpy().reshape(-1, 2)
    assert len(points)
    pose = StateSE2(*Scene._build_ego_status(frame).ego_pose)
    raster = dataset.targets.bev
    road = raster._drivable_area(map_for_location(frame["map_location"]), pose)
    local_road = raster._geometry_local_coords(road, pose)
    road_mask = raster.drivable_mask(road, pose)
    x, y = np.meshgrid(*(start + (np.arange(size) + .5) * step
                        for start, size, step in zip(origin, shape, cell_size)), indexing="ij")
    exact = contains_xy(local_road, x, y)
    away_from_edge = ~contains_xy(local_road.boundary.buffer(float(np.linalg.norm(cell_size))), x, y)
    assert np.array_equal(road_mask, exact)
    assert np.all(road_mask[semantics == 1])
    vector_error = max(local_road.boundary.distance(Point(xy)) for xy in points)
    assert vector_error < 1e-4

    # Rasterize the vector outline explicitly. Sub-pixel holes can disappear
    # from a filled road class and cannot be recovered by eroding the fill.
    half_cell_diagonal = .5 * float(np.linalg.norm(cell_size))
    outline = contains_xy(local_road.boundary.buffer(half_cell_diagonal + 1e-4), x, y)
    point_cells = tuple(indices(points).T)
    assert np.all(outline[point_cells])
    centers = np.stack((x[point_cells], y[point_cells]), axis=-1)
    max_quantization = float(np.linalg.norm(points - centers, axis=-1).max())
    assert max_quantization <= half_cell_diagonal + 1e-4

    fill_interface = binary_dilation(road_mask) ^ binary_erosion(road_mask, border_value=1)
    fill_interface_distance = distance_transform_edt(~fill_interface, sampling=cell_size)
    return {"token": frame["token"], "vehicle_centers_in_vehicle_mask": len(vehicles),
            "map_gt_points_in_outline_mask": len(points), "max_vector_to_road_edge_m": vector_error,
            "max_point_to_its_cell_center_m": max_quantization,
            "max_distance_to_filled_road_interface_m": float(fill_interface_distance[point_cells].max()),
            "away_from_edge_cells_checked": int(away_from_edge.sum()),
            "road_raster_agreement_all_cells": float((road_mask == exact).mean())}


def check_scaled_intrinsics(dataset, index, features, config):
    frame = dataset.frames[index]
    larger = replace(config, image_width=480, image_height=288)
    cameras = dataset.load_cameras(frame, config.camera_names)
    high = type(dataset.features)(larger).from_cameras(cameras, np.asarray(frame["lidar2ego"]))
    resize = torch.tensor([[1.5, 0., .25], [0., 1.5, .25], [0., 0., 1.]])
    torch.testing.assert_close(high["camera_intrinsics"], resize @ features["camera_intrinsics"])
    torch.testing.assert_close(high["camera_extrinsics"], features["camera_extrinsics"])
    assert high["images"].shape == (6, 3, 288, 480)
    assert type(dataset.features)(larger).get_unique_name() != dataset.features.get_unique_name()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", default="mini")
    parser.add_argument("--log", default="2021.10.01.19.16.42_veh-28_02011_02410")
    parser.add_argument("--token", default="47153ce7f21554ff")
    parser.add_argument("--batch-size", type=int, choices=(1, 8, 16), required=True)
    parser.add_argument("--memory-limit-gib", type=float, default=24.)
    parser.add_argument("--verify-gradients", action="store_true")
    parser.add_argument("--backbone-grad-checkpointing", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(123)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    total_memory = torch.cuda.get_device_properties(device).total_memory
    gib = 2**30
    torch.cuda.set_per_process_memory_fraction(min(1., args.memory_limit_gib * gib / total_memory), device)
    config = replace(SurroundPerceptionConfig(), backbone_grad_checkpointing=args.backbone_grad_checkpointing)
    dataset = SurroundDataset([args.dataset / "navsim_logs" / args.split / f"{args.log}.pkl"],
                              args.dataset / "sensor_blobs" / args.split, config, readable_only=True)
    index = next(i for i, frame in enumerate(dataset.frames) if frame["token"] == args.token)
    samples = [dataset[(index + 4 * i) % len(dataset)] for i in range(args.batch_size)]
    report = {"alignment": check_alignment(dataset, index, samples[0][1])}
    check_scaled_intrinsics(dataset, index, samples[0][0], config)
    report["intrinsics_480x288"] = "pass"
    print(json.dumps(report, indent=2), flush=True)

    batch = tuple({key: value.to(device) for key, value in values.items()} for values in default_collate(samples))
    agent = SurroundPerceptionAgent(config)
    encoder = agent.model.backbone.image_encoder
    weights = ResNet34_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)
    encoder_state = encoder.state_dict()
    assert all(torch.equal(value, encoder_state[key]) for key, value in weights.items() if not key.startswith("fc."))
    del weights, encoder_state
    agent.to(device).train()
    bn = [module for module in encoder.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    counters = [module.num_batches_tracked.item() for module in bn]
    assert all(module.training for module in bn)
    optimizer = agent.get_optimizers()
    optimizer.zero_grad(set_to_none=True)
    features, targets = batch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = agent(features, calibrate_od=False)
        losses = agent.compute_loss(features, targets, outputs)
        total = sum(losses.values())
    if args.verify_gradients:
        params = tuple(agent.parameters())
        scale_params = {*agent.model.od_head.center_scale.parameters(), *agent.model.map_head.scale.parameters()}
        nll_grads = torch.autograd.grad(losses["od_center_nll"] + losses["map_point_nll"], params,
                                        allow_unused=True, retain_graph=True)
        assert all(grad is None for param, grad in zip(params, nll_grads) if param not in scale_params)
        for scale_head in (agent.model.od_head.center_scale, agent.model.map_head.scale):
            head_params = set(scale_head.parameters())
            assert any(grad is not None and torch.count_nonzero(grad).item()
                       for param, grad in zip(params, nll_grads) if param in head_params)
        report["nll_gradients"] = "OD and Map scale MLPs only"
        del nll_grads
    total.backward()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    assert all(module.num_batches_tracked.item() == counter + 1 for module, counter in zip(bn, counters))
    for name, param in encoder.named_parameters():
        assert param.requires_grad and param.grad is not None, name
        if args.verify_gradients:
            assert torch.isfinite(param.grad).all() and torch.count_nonzero(param.grad).item() > 0, name
    fwd_bwd_peak = torch.cuda.max_memory_allocated() / gib
    torch.nn.utils.clip_grad_norm_(agent.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    report.update(batch_size=args.batch_size, loss=float(total.detach()), semantic_logits=list(outputs["bev_semantic_logits"].shape),
                  backbone_parameter_tensors=sum(1 for _ in encoder.parameters()), bn_layers=len(bn),
                  backbone_grad_checkpointing=config.backbone_grad_checkpointing,
                  device=torch.cuda.get_device_name(device), enforced_memory_limit_gib=args.memory_limit_gib,
                  fwd_bwd_seconds=seconds, samples_per_second=args.batch_size / seconds,
                  fwd_bwd_peak_allocated_gib=fwd_bwd_peak,
                  with_optimizer_peak_allocated_gib=torch.cuda.max_memory_allocated() / gib,
                  with_optimizer_peak_reserved_gib=torch.cuda.max_memory_reserved() / gib)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
