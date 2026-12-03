import math

import torch

from navsim.agents.surround_perception.heatmap_od import (
    HeatmapODHead, cell_to_xy, drivable_at, heatmap_targets, xy_to_cell,
)
from navsim.agents.surround_perception.heatmap_training import od_nll_multiplier, scheduled_lr
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig


BOUNDS = (-32., -32., 32., 32.)


def test_64_grid_centers_round_trip_matches_backbone_axes():
    indices = torch.arange(64)
    rows, cols = torch.meshgrid(indices, indices, indexing="ij")
    cells = torch.stack((rows, cols), dim=-1)
    xy = torch.stack((rows - 31.5, cols - 31.5), dim=-1)
    torch.testing.assert_close(cell_to_xy(cells, (64, 64), BOUNDS), xy, atol=0, rtol=0)
    actual, valid = xy_to_cell(xy, (64, 64), BOUNDS)
    assert valid.all() and torch.equal(actual, cells)
    actual, valid = xy_to_cell(torch.tensor([[-32., 32.], [32., -32.], [32.01, 0.]]), (64, 64), BOUNDS)
    assert actual.tolist() == [[0, 63], [63, 0], [63, 32]]
    assert valid.tolist() == [True, True, False]


def test_drivable_projection_checks_road_and_centerline_without_axis_flip():
    semantic = torch.zeros(2, 256, 256, dtype=torch.uint8)
    semantic[0, 160, 100] = 1
    semantic[0, 94, 193] = 3
    semantic[0, 70, 52] = 5
    semantic[1, 160, 100] = 2
    semantic[:, 255, 255] = 1
    xy = torch.tensor([[8.125, -6.875], [-8.375, 16.375], [-14.375, -18.875],
                       [-6.875, 8.125], [-8.125, 6.875], [32., 32.], [32.01, 32.]])
    result = drivable_at(semantic, xy.expand(2, -1, -1), BOUNDS)
    assert result.tolist() == [[True, True, False, False, False, True, False],
                               [False, False, False, False, False, True, False]]


def test_visible_heatmap_targets_and_corridor_positive_weight():
    xy = torch.tensor([[[3.2, -8.2], [12.1, 18.1], [-22.0, 4.0]]])
    heat, weight = heatmap_targets(xy, torch.tensor([[True, True, False]]), (64, 64), BOUNDS,
                                   (-10., 32., 12.), 1.75)
    assert heat.eq(1).sum() == 2
    assert heat[0, 35, 23] == 1 and weight[0, 35, 23] == 1.75
    assert heat[0, 44, 50] == 1 and weight[0, 44, 50] == 1
    assert heat[0, 10, 36] == 0
    torch.testing.assert_close(heat[0, 36, 23], torch.tensor(math.exp(-1 / (2 * 1.2 ** 2))))


def test_zero_initialized_centers_use_heatmap_reference_and_dropout():
    config = SurroundPerceptionConfig(use_heatmap_od=True, use_focal_existence=True)
    model = HeatmapODHead(config).eval()
    with torch.inference_mode():
        output = model(torch.randn(1, 64, 64, 64))
    assert output["od_heatmap_logits"].shape == (1, 1, 64, 64)
    assert torch.equal(output["od_boxes"][..., :2], output["od_reference_xy"])
    assert output["od_reference_xy"][0].unique(dim=0).shape[0] == 64
    assert model.decoder.layers[0].self_attn.dropout == .15
    assert model.decoder.layers[1].multihead_attn.dropout == .15
    torch.testing.assert_close(model.heatmap[-1].bias, torch.tensor([-2.19]))


def test_schedule_switches_at_epoch_two():
    assert scheduled_lr(0, 10, 100, 1.5e-5, False) == 0.
    assert scheduled_lr(19, 10, 100, 1.5e-5, False) == 0.
    assert math.isclose(scheduled_lr(20, 10, 100, 1.5e-5, False), 1.5e-5)
    assert math.isclose(scheduled_lr(20, 10, 100, 3e-5, True), 3e-5)
    assert math.isclose(scheduled_lr(99, 10, 100, 3e-5, True), 5e-6)
    assert math.isclose(scheduled_lr(0, 10, 100, 1e-4, True), 2e-5)
    assert math.isclose(scheduled_lr(4, 10, 100, 1e-4, True), 1e-4)
    assert [od_nll_multiplier(0, step, 3) for step in range(3)] == [0., 0., 0.]
    assert [od_nll_multiplier(1, step, 3) for step in range(3)] == [0., .5, 1.]
