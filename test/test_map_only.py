import math
from pathlib import Path

import numpy as np
import pytest
import torch

from navsim.agents.surround_perception.map_bev_geometry import (
    bev_transform, boundary_heatmap, sample_bev, transform_map_inputs,
)
from navsim.agents.surround_perception.map_matching import (
    equivalent_boundary_distances, map_only_losses, match_map_boundaries,
)
from navsim.agents.surround_perception.metrics import map_detection_counts
from navsim.agents.surround_perception.surround_perception_agent import SurroundPerceptionAgent
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig
from tools.calibrate_surround_perception import Samples, calibration_report, split_logs


def grid_centers():
    rows, cols = torch.meshgrid(torch.arange(64) - 31.5, torch.arange(64) - 31.5, indexing="ij")
    return torch.stack((rows, cols), dim=-1)


def matrix(flip=False, quarter=0, degrees=0):
    return bev_transform(torch.tensor([flip]), torch.tensor([quarter]), torch.tensor([math.radians(degrees)]))


@pytest.mark.parametrize("flip,quarter", [(True, 0), (False, 1), (False, 2), (False, 3), (True, 1)])
def test_discrete_geometry_and_heatmap_align_exactly(flip, quarter):
    points = torch.tensor([[[[-15.5, 7.5], [-8.5, 7.5], [-8.5, 12.5]]]])
    visible = torch.ones(points.shape[:-1], dtype=torch.bool)
    bev = grid_centers().permute(2, 0, 1).unsqueeze(0)
    sem = bev[:, :1] * 3 + bev[:, 1:] + 10
    bev_aug, sem_aug, points_aug, mask = transform_map_inputs(bev, sem, points, visible, matrix(flip, quarter))

    def expected(value):
        return (value.flip(-1) if flip else value).rot90(quarter, (-2, -1))

    assert torch.equal(bev_aug, expected(bev))
    assert torch.equal(sem_aug, expected(sem))
    assert torch.equal(mask, visible)
    assert torch.equal(sample_bev(bev_aug, points_aug).squeeze(2).transpose(1, 2), points[:, 0])
    assert torch.equal(boundary_heatmap(points_aug, mask), expected(boundary_heatmap(points, visible)))


def test_small_rotation_clipping_and_heatmap_against_analytic_segments():
    points = torch.tensor([[[[-9.5, 7.5], [-2.5, 7.5], [12.5, 7.5]],
                            [[25., 24.], [28., 25.], [31., 31.]],
                            [[28., 3.], [28., 30.], [30., 31.]],
                            [[-19., -19.], [-18., -18.], [-17., -17.]]]])
    visible = torch.ones(points.shape[:-1], dtype=torch.bool)
    visible[0, 3, :2] = False
    grid = grid_centers()
    bev = grid.permute(2, 0, 1).unsqueeze(0)
    sem = (2 * bev[:, :1] - bev[:, 1:]) / 128 + .5
    angle = math.pi / 12
    expected_matrix = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    bev_aug, sem_aug, points_aug, mask = transform_map_inputs(bev, sem, points, visible, matrix(degrees=15))
    source = grid @ expected_matrix
    inner = (source.abs() < 30).all(-1)
    torch.testing.assert_close(bev_aug[0, :, inner].T, source[inner], atol=1e-5, rtol=0)
    torch.testing.assert_close(sem_aug[0, 0, inner], (2 * source[..., 0] - source[..., 1])[inner] / 128 + .5)
    torch.testing.assert_close(points_aug, (points @ expected_matrix.T).clamp(-32, 32))
    assert mask.tolist() == [[[True, True, True], [True, True, False], [False, False, False],
                              [False, False, False]]]
    heat = boundary_heatmap(points_aug, mask)[0, 0]
    segments = torch.stack((points_aug[0, 0, :2], points_aug[0, 0, 1:],
                            points_aug[0, 1, :2]))
    a, b = segments.unbind(dim=1)
    direction = b - a
    delta = grid.unsqueeze(-2) - a
    fraction = ((delta * direction).sum(-1) / direction.square().sum(-1)).clamp(0, 1)
    distance_sq = (delta - fraction[..., None] * direction).square().sum(-1).amin(-1)
    torch.testing.assert_close(heat, (1. - distance_sq).clamp_min(0).square(), atol=6e-6, rtol=0)


def test_local_sampling_has_no_axis_swap_or_flip():
    grid = grid_centers()
    raster = torch.arange(4096, dtype=torch.float32).reshape(1, 1, 64, 64)
    assert torch.equal(sample_bev(raster, grid.unsqueeze(0)), raster)
    impulses = torch.tensor([[[[10.5, -2.5], [-13.5, 25.5], [0., 0.], [40., 0.]]]])
    actual = sample_bev(raster, impulses).flatten()
    expected = torch.tensor([raster[0, 0, 42, 29], raster[0, 0, 18, 57], 2047.5, 0.])
    assert torch.equal(actual, expected)


def test_open_and_closed_order_equivalence_with_visibility():
    opened = torch.tensor([[8., 1.], [10., 2.], [11., 5.], [14., 8.], [17., 8.]])
    ring = torch.tensor([[-7., 0.], [-3., 0.], [-3., 4.], [-7., 4.], [-7., 0.]])
    near_closed = torch.tensor([[0., -8.], [5., -8.], [5., -4.], [0., -4.], [0., -7.]])
    unique = ring[:-1].roll(2, dims=0).flip(0)
    closed_pred = torch.cat((unique, unique[:1]))
    pred = torch.stack((opened.flip(0), closed_pred, near_closed.roll(2, dims=0).flip(0),
                        opened.roll(2, dims=0)))
    gt = torch.stack((opened, ring, near_closed))
    mask = torch.ones(3, 5, dtype=torch.bool)
    mask[0, 1] = False
    pred[0, 3] = -100  # Unobserved after matching in the reverse order.
    distance, orders = equivalent_boundary_distances(pred, gt, mask)
    assert torch.equal(distance.diag(), torch.zeros(3))
    assert distance[3, 0] > 0
    assert orders[0, 0].tolist() == [4, 3, 2, 1, 0]
    assert torch.equal(gt[1, orders[1, 1]], closed_pred)
    assert torch.equal(gt[2, orders[2, 2]], pred[2])
    query, aligned, aligned_mask = match_map_boundaries(
        pred, gt, mask, torch.zeros(len(pred)), SurroundPerceptionConfig())
    assert query.tolist() == [0, 1, 2]
    assert torch.equal(aligned[aligned_mask], pred[query][aligned_mask])


def test_map_eval_one_to_one_duplicate_counts():
    points = torch.tensor([[[-5., 0.], [0., 0.], [5., 0.]]])
    outputs = {"road_boundary_mu": torch.stack((points[0], points[0] + 1, points[0] + 4))[None],
               "road_boundary_exist_logits": torch.logit(torch.tensor([[.6, .53, .7]]))}
    targets = {"road_boundary_points": points[None], "road_boundary_valid_mask": torch.tensor([[True]])}
    assert map_detection_counts(targets, outputs, 1).tolist() == [[3, 1, 1, 1], [2, 1, 1, 0]]
    assert map_detection_counts(targets, outputs, 0).sum().item() == 0


def test_optimization_keeps_all_frozen_weights_and_bn_bitwise_unchanged():
    config = SurroundPerceptionConfig(map_only=True, use_heatmap_od=True, use_focal_existence=True)
    agent = SurroundPerceptionAgent(config, initialize_image=False)
    model = agent.model
    agent.train()
    frozen = {name: value.clone() for name, value in model.state_dict().items()
              if not name.startswith("map_head.")}
    resnet_bn = [mod for mod in model.backbone.image_encoder.modules() if isinstance(mod, torch.nn.BatchNorm2d)]
    assert len(resnet_bn) == 36
    assert all(not mod.training for mod in resnet_bn)
    features = {
        "images": torch.randint(256, (1, 6, 3, 64, 64), dtype=torch.uint8),
        "camera_valid_mask": torch.ones(1, 6, dtype=torch.bool),
        "camera_intrinsics": torch.eye(3).expand(1, 6, -1, -1),
        "camera_extrinsics": torch.eye(4).expand(1, 6, -1, -1),
        "camera_distortion": torch.zeros(1, 6, 5),
        "camera_ray_radius": torch.ones(1, 6) * 10,
    }
    points = torch.stack((torch.linspace(-10, 10, 20), torch.full((20,), 5.)), dim=-1)[None, None]
    targets = {"road_boundary_points": points, "road_boundary_valid_mask": torch.ones(1, 1, dtype=torch.bool),
               "road_boundary_point_visible_mask": torch.ones(1, 1, 20, dtype=torch.bool)}
    # Simulate an external caller setting a frozen submodule back to train.
    model.backbone.train()
    outputs = agent(features, map_targets=targets)
    assert outputs["bev_feature"].shape == (1, 64, 64, 64)
    assert outputs["bev_semantic_logits"].shape == (1, 7, 256, 256)
    assert outputs["road_boundary_mu"].shape == (1, 32, 20, 2)
    assert outputs["map_boundary_heatmap_logits"].shape == (1, 1, 64, 64)
    assert not any(value.requires_grad for key, value in outputs.items() if key.startswith(("od_", "bev_")))
    losses = map_only_losses(outputs, config)
    assert all(torch.isfinite(value) for value in losses.values())
    scale_params = tuple(model.map_head.scale.parameters())
    assert all(gradient is not None for gradient in torch.autograd.grad(
        losses["map_point_nll"], scale_params, retain_graph=True))
    assert all(gradient is None for gradient in torch.autograd.grad(
        losses["map_point_nll"], (model.map_head.references, model.map_head.adapter.skip.weight),
        allow_unused=True, retain_graph=True))

    optimizer = agent.get_optimizers()
    assert {id(param) for group in optimizer.param_groups for param in group["params"]} == {
        id(param) for param in model.map_head.parameters()
    }
    before = model.map_head.adapter.skip.weight.detach().clone()
    sum(losses.values()).backward()
    optimizer.step()
    assert not torch.equal(model.map_head.adapter.skip.weight, before)
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in frozen.items())
    assert all(not param.requires_grad and param.grad is None for module in model.frozen_modules()
               for param in module.parameters())
    assert all(not mod.training for mod in resnet_bn)


def test_fit_and_evaluation_reuse_one_platt_and_scale_fit():
    logs = [Path(f"scene{i}.pkl") for i in range(6)]
    folds = split_logs(logs, .5, 123)
    assert folds == split_logs(logs[::-1], .5, 123)
    assert len(folds["fit"]) == len(folds["evaluation"]) == 3
    assert not set(folds["fit"]) & set(folds["evaluation"])
    fit, evaluation = Samples(), Samples()
    for samples, error in ((fit, 2.), (evaluation, 7.)):
        samples.add(torch.tensor([-3., -2., -1., -.5]), torch.tensor([1, 2, 3]),
                    torch.tensor([[error, 0.], [21. + error, 0.], [15. + error, 0.]]),
                    torch.tensor([[0., 0.], [21., 0.], [15., 0.]]), torch.ones(3, 2))
    report = calibration_report(fit, evaluation, 10)
    assert report["platt"]["b"] > 0.
    for fold in ("fit", "evaluation"):
        laplace = report[fold]["laplace"]
        assert laplace["global"]["alpha"] == 1.
        assert laplace["distance_bins"]["le_15m"]["coordinate_count"] == 4
        assert laplace["distance_bins"]["gt_15m"]["alpha"] == 1.
    assert np.isfinite(report["evaluation"]["existence"]["after"]["nll"])
