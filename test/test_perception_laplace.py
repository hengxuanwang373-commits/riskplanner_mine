"""Regression checks for faithful Laplace regression on joint six-camera perception."""

from dataclasses import replace

import torch

from navsim.agents.meanfuser.od_head import od_losses
from navsim.agents.meanfuser.perception_training import nll_warmup_multiplier
from navsim.agents.meanfuser.vector_map_head import road_boundary_losses
from navsim.agents.surround_perception.losses import perception_losses
from navsim.agents.surround_perception.metrics import PerceptionMetrics
from navsim.agents.surround_perception.surround_perception_agent import SurroundPerceptionAgent
from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig


def make_batch(config):
    batch, cameras = 2, len(config.camera_names)
    height, width = config.image_height, config.image_width
    extrinsics = torch.eye(4).repeat(batch, cameras, 1, 1)
    extrinsics[..., 2, 3] = 40
    features = {
        "images": torch.randint(256, (batch, cameras, 3, height, width), dtype=torch.uint8),
        "camera_intrinsics": torch.tensor([[16., 0., width / 2], [0., 16., height / 2], [0., 0., 1.]])
        .repeat(batch, cameras, 1, 1),
        "camera_extrinsics": extrinsics,
        "camera_ray_radius": torch.full((batch, cameras), 5.0),
        "camera_distortion": torch.zeros(batch, cameras, 5),
        "camera_valid_mask": torch.ones(batch, cameras, dtype=torch.bool),
    }
    labels = torch.zeros(batch, config.num_bounding_boxes, dtype=torch.bool)
    labels[0, 0] = True
    boxes = torch.zeros(*labels.shape, 5)
    boxes[0, 0] = torch.tensor([11., -7., .4, 4.8, 1.9])
    boundaries = torch.zeros(batch, config.road_boundary_max_instances, dtype=torch.bool)
    boundaries[0, 0] = True
    points = torch.zeros(*boundaries.shape, config.road_boundary_num_points, 2)
    points[0, 0, :, 0] = torch.linspace(8., 12., config.road_boundary_num_points)
    points[0, 0, :, 1] = -10.
    return features, {
        "agent_states": boxes,
        "agent_labels": labels,
        "agent_visible_mask": labels.clone(),
        "road_boundary_points": points,
        "road_boundary_valid_mask": boundaries,
        "road_boundary_point_visible_mask": boundaries[..., None].expand_as(points[..., 0]).clone(),
    }


def has_grad(tensor):
    return tensor.grad is not None and torch.count_nonzero(tensor.grad).item() > 0


def check_scales(predictions, config):
    od = predictions["od_center_scale"]
    road = predictions["road_boundary_scale"]
    assert od.shape == (2, config.od_num_queries, 2)
    assert predictions["road_boundary_mu"].shape == road.shape
    assert road.shape == (2, config.road_boundary_num_queries, config.road_boundary_num_points, 2)
    for scales in (od, road):
        assert scales.dtype == torch.float32
        assert torch.all(scales >= config.min_scale) and torch.all(scales <= config.max_scale)


def check_gradients(agent, batch):
    model = agent.model
    features, targets = batch
    scale_heads = (model.od_head.center_scale, model.map_head.scale)
    scale_params = {parameter for head in scale_heads for parameter in head.parameters()}
    for reduction in (agent.config.map_use_meanfuser_settings, not agent.config.map_use_meanfuser_settings):
        model.zero_grad(set_to_none=True)
        outputs = agent(features)
        check_scales(outputs, agent.config)
        outputs["od_boxes"].retain_grad()
        outputs["road_boundary_mu"].retain_grad()
        losses = perception_losses(features, targets, outputs, map_use_meanfuser_settings=reduction)
        (losses["od_center_nll"] + losses["map_point_nll"]).backward()
        assert not has_grad(outputs["od_boxes"]) and not has_grad(outputs["road_boundary_mu"])
        assert all(not has_grad(p) for p in model.parameters() if p not in scale_params)
        assert all(any(has_grad(p) for p in head.parameters()) for head in scale_heads)

        model.zero_grad(set_to_none=True)
        outputs = agent(features)
        losses = perception_losses(features, targets, outputs, map_use_meanfuser_settings=reduction)
        (losses["od_center_l1"] + losses["map_point_l1"]).backward()
        assert all(not has_grad(p) for p in scale_params)
        for module in (model.backbone.image_encoder, model.backbone.fusion, model.od_head.center, model.map_head.location):
            assert any(has_grad(p) for p in module.parameters())

    with torch.no_grad():
        for head in scale_heads:
            assert torch.equal(head[-1].bias, torch.zeros_like(head[-1].bias))
            head[-1].bias.copy_(torch.tensor([-100., 100.]))
        outputs = agent(features)
        check_scales(outputs, agent.config)
        for name in ("od_center_scale", "road_boundary_scale"):
            scale = outputs[name]
            torch.testing.assert_close(scale[..., 0], torch.full_like(scale[..., 0], agent.config.min_scale),
                                       rtol=0, atol=0)
            torch.testing.assert_close(scale[..., 1], torch.full_like(scale[..., 1], agent.config.max_scale),
                                       rtol=0, atol=0)
        for head in scale_heads:
            head[-1].bias.zero_()


def check_empty_and_validation(agent, batch):
    features, targets = batch
    empty = {key: torch.zeros_like(value) for key, value in targets.items()}
    agent.zero_grad(set_to_none=True)
    predictions = agent(features)
    _, _, map_nll = road_boundary_losses(predictions, empty)
    od_nll = od_losses(predictions, empty)["od_center_nll"]
    assert od_nll.item() == map_nll.item() == 0.0
    (od_nll + map_nll).backward()
    for head in (agent.model.od_head.center_scale, agent.model.map_head.scale):
        assert all(p.grad is not None and not has_grad(p) for p in head.parameters())
    agent.zero_grad(set_to_none=True)
    native = perception_losses(features, empty, agent(features))
    assert native["od_center_nll"].item() == native["map_point_nll"].item() == 0.0
    (native["od_center_nll"] + native["map_point_nll"]).backward()

    optimizer = agent.get_optimizers()
    optimizer.zero_grad(set_to_none=True)
    loss = sum(agent.compute_loss(features, targets, agent(features)).values())
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
    optimizer.step()
    agent.eval()
    with torch.inference_mode():
        predictions = agent(features)
        metrics = PerceptionMetrics(map_positive_weight=agent.config.road_boundary_exist_pos_weight)
        metrics.update(features, targets, predictions)
        assert metrics.report()
    agent.train()


def check_schedule(agent):
    setup = agent.get_optimizers(total_steps=10, steps_per_epoch=2)
    optimizer = setup["optimizer"]
    scheduler = setup["lr_scheduler"]["scheduler"]
    config = agent.config
    scale_params = {*agent.model.od_head.center_scale.parameters(), *agent.model.map_head.scale.parameters()}
    group = optimizer.param_groups[1]
    assert set(group["params"]) == scale_params and group["weight_decay"] == config.scale_weight_decay
    assert scheduler.base_lrs == [config.lr, config.scale_lr, config.image_lr]
    torch.testing.assert_close(torch.tensor(scheduler.get_last_lr()), torch.tensor(scheduler.base_lrs) / 4)
    for step in range(1, 10):
        optimizer.step()
        scheduler.step()
        if step == 3:
            assert scheduler.get_last_lr() == scheduler.base_lrs
    torch.testing.assert_close(torch.tensor(scheduler.get_last_lr()), torch.full((3,), config.min_lr))
    assert [nll_warmup_multiplier(True, epoch) for epoch in (0., 1.9, 2., 2.5, 3.)] == [0., 0., 0., .5, 1.]
    assert nll_warmup_multiplier(False, 0.) == 1.


def test_perception_laplace():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    config = replace(SurroundPerceptionConfig(), image_height=64, image_width=96,
                     od_num_queries=4, num_bounding_boxes=4,
                     road_boundary_num_points=4, road_boundary_max_instances=3, road_boundary_num_queries=3,
                     map_use_meanfuser_settings=True, image_init_mode="random", use_bev_semantic=False)
    agent = SurroundPerceptionAgent(config)
    batch = make_batch(config)
    check_gradients(agent, batch)
    print("PASS shape, scale bounds, and two-way gradient isolation")
    check_empty_and_validation(agent, batch)
    print("PASS empty GT, backward, optimizer step, and validation metrics")
    check_schedule(agent)
    print("PASS scale optimizer group, LR schedule, and NLL warmup")


if __name__ == "__main__":
    test_perception_laplace()
