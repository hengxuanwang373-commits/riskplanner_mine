"""CPU coverage for nested initialization, supervision, and stop-gradient training."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from navsim.agents.gaussian_risk_field.read_risk_head import query_trajectory_risk
from navsim.agents.riskplanner import RiskPlannerConfig, RiskPlannerLoss, RiskPlannerMeanFuserModel
from navsim.planning.script.run_riskplanner_ablation import RUN_ROOT, _optimizer, _train, _train_epoch


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("M0", "M1", "M2", "M3")
_GUARD_WRITES = False
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _audit_writes(event, args):
    if not _GUARD_WRITES:
        return
    if event == "open" and args[2] & _WRITE_FLAGS:
        paths = args[:1]
    elif event in ("os.mkdir", "os.remove", "os.rmdir"):
        paths = args[:1]
    elif event == "os.rename":
        paths = args[:2]
    else:
        return
    for value in paths:
        if not isinstance(value, (str, bytes, os.PathLike)):
            continue
        path = Path(os.fsdecode(value)).resolve()
        if any(path == blocked or blocked in path.parents for blocked in (Path("/tmp"), Path("/root"))):
            raise AssertionError(f"Write outside workspace runtime during ablation tests: {path}")


def setUpModule():
    global _GUARD_WRITES
    sys.addaudithook(_audit_writes)
    _GUARD_WRITES = True
    torch.set_num_threads(2)


def tearDownModule():
    global _GUARD_WRITES
    _GUARD_WRITES = False


def _batch(empty=False):
    generator = torch.Generator().manual_seed(30)
    step = torch.arange(1, 9, dtype=torch.float32)
    axis = torch.linspace(-31.75, 31.75, 128)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    static = (0.12 + 0.35 * (y / 12).sigmoid() + 0.2 * (x / 12).sigmoid())[None, None]
    od = torch.zeros(1, 64, 5)
    od[0, :2] = torch.tensor(((7.5, 0.1, 0., 4.4, 2.), (14., -5., 0.2, 4., 2.)))
    scores = torch.full((1, 64), -100.)
    if not empty:
        scores[:, :2] = 10.
    present_valid = torch.zeros(1, 64, dtype=torch.bool)
    present_valid[:, :2] = not empty
    future = torch.zeros(1, 8, 128, 5)
    future[:, :, :2] = od[:, None, :2]
    future[:, :, :2, 0] += step[None, :, None] * 0.25
    future_valid = torch.zeros(1, 8, 128, dtype=torch.bool)
    future_valid[:, :, :2] = not empty
    track_xy = torch.zeros(1, 64, 8, 2)
    track_xy[:, :2] = future[:, :, :2, :2].transpose(1, 2)
    return {
        "bev_feature": torch.randn((1, 64, 64, 64), generator=generator),
        "ego_status": torch.tensor([[1., 0., 0., 0., 5., 0., 0., 0.]]),
        "od_boxes": od, "od_exist_logits": scores, "od_center_scale": torch.full((1, 64, 2), 0.7),
        "static_prior": static, "vru_prior": torch.zeros_like(static),
        "gt_trajectory": torch.stack((2.5 * step, 1.5 * step.clamp_max(4), 0.02 * step), dim=-1)[None],
        "gt_trajectory_mask": torch.ones(1, 8, dtype=torch.bool), "agent_states": od.clone(),
        "agent_labels": present_valid, "agent_visible_mask": present_valid.clone(),
        "static_gt": torch.zeros_like(static), "clear_drivable_128": torch.ones_like(static, dtype=torch.bool),
        "gt_drivable_mask": torch.ones(1, 256, 256, dtype=torch.bool),
        "future_agent_boxes": future, "future_agent_valid": future_valid,
        "matched_gt_future_xy": track_xy, "matched_gt_future_mask": present_valid[..., None].expand(-1, -1, 8),
    }


def _model(variant, **overrides):
    torch.manual_seed(123)
    return RiskPlannerMeanFuserModel(RiskPlannerConfig.for_variant(variant, **overrides))


class TestRiskPlannerAblation(unittest.TestCase):
    def assert_gradients(self, parameters, require_nonzero=True):
        gradients = [parameter.grad for parameter in parameters if parameter.requires_grad]
        self.assertTrue(gradients)
        self.assertTrue(all(grad is not None and torch.isfinite(grad).all() for grad in gradients))
        if require_nonzero:
            self.assertTrue(any(torch.count_nonzero(gradient) > 0 for gradient in gradients))

    def test_runtime_paths(self):
        for name in ("TMPDIR", "TEMP", "TMP"):
            self.assertEqual(Path(os.environ[name]), RUN_ROOT / "tmp")
            self.assertLess(len(os.environ[name]), 60)
        for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME",
                     "MPLCONFIGDIR", "TORCH_HOME", "CUDA_CACHE_PATH", "PYTHONPYCACHEPREFIX"):
            with self.subTest(name=name):
                self.assertIn(RUN_ROOT / "rt", Path(os.environ[name]).resolve().parents)
        self.assertEqual(os.environ["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertTrue(sys.flags.dont_write_bytecode)
        self.assertEqual(sys.executable, "/root/miniconda3/envs/riskplanner/bin/python")

    def test_config_validation(self):
        for overrides in ({"pretrained_lr": 0}, {"violation_huber_beta": 0}, {"max_grad_norm": 0},
                          {"kinematic_loss_weight": -1}, {"risk_warmup_start_epoch": -1},
                          {"risk_warmup_end_epoch": 0.5}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                RiskPlannerConfig.for_variant("M3", **overrides)
        config = RiskPlannerConfig.for_variant("M3", risk_warmup_end_epoch=1.0)
        loss_fn = RiskPlannerLoss(config)
        self.assertEqual(loss_fn.risk_loss_scale(1.0), 0.0)
        self.assertEqual(loss_fn.risk_loss_scale(1.01), 1.0)

    def test_real_checkpoints(self):
        defaults = RiskPlannerConfig()
        self.assertFalse(defaults.warm_start_read_head)
        self.assertIsNone(defaults.read_risk_pretrained_checkpoint)
        source = torch.load(ROOT / defaults.meanfuser_pretrained_checkpoint, map_location="cpu",
                            weights_only=True)["state_dict"]
        read_path = ROOT / "logs/1205/gaussian_risk_field_cam6_ddp4_10e/checkpoints/epoch09-step12510.ckpt"
        read_source = torch.load(read_path, map_location="cpu", weights_only=True)["state_dict"]
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = _model(variant)
                for module in model.shared_module_names:
                    for key, value in getattr(model, module).state_dict().items():
                        self.assertTrue(torch.equal(value, source[f"agent.meanfuser_model.{module}.{key}"]))
                self.assertEqual(tuple(model._meanflow_head.model.cond_pos_emb.shape), (1, 1055, 128))
                self.assertFalse(model.read_head_warm_started)
                if variant in ("M2", "M3"):
                    self.assertEqual(torch.count_nonzero(model.read_risk_head.velocity.weight), 0)
        explicit = _model("M3", warm_start_read_head=True, read_risk_pretrained_checkpoint=str(read_path))
        self.assertTrue(explicit.read_head_warm_started)
        for key, value in explicit.read_risk_head.state_dict().items():
            self.assertTrue(torch.equal(value, read_source[f"model.read_risk_head.{key}"]))
        for planner in (model, explicit):
            optimizer, _ = _optimizer(planner, planner.config, steps_per_epoch=1, epochs=8)
            rates = {id(parameter): group["lr"]
                     for group in optimizer.param_groups for parameter in group["params"]}
            self.assertEqual(len(planner.shared_module_names), 7)
            pretrained = set(planner.shared_module_names)
            if planner.read_head_warm_started:
                pretrained.add("read_risk_head")
            for name, parameter in planner.named_parameters():
                if parameter.requires_grad:
                    expected = 1e-4 if name.split(".", 1)[0] in pretrained else 2.5e-4
                    self.assertEqual(rates[id(parameter)], expected, name)

    def test_train_epoch_passes_batch_midpoint_progress(self):
        linear = nn.Linear(1, 1)
        model = Mock(wraps=linear, side_effect=lambda batch: linear(batch["ego_status"]))
        loss_fn = Mock(config=RiskPlannerConfig(),
                       side_effect=lambda output, batch, **kwargs: {"loss": output.mean()})
        optimizer = torch.optim.SGD(linear.parameters(), lr=0.001)
        loader = [{"ego_status": torch.ones(1, 1)} for _ in range(2)]
        for epoch, expected in ((0, [0.25, 0.75]), (1, [1.25, 1.75])):
            loss_fn.reset_mock()
            _train_epoch(model, loss_fn, loader, optimizer, Mock(), torch.device("cpu"), False, epoch)
            self.assertEqual([call.kwargs["progress_epochs"] for call in loss_fn.call_args_list], expected)

    def test_full_trainval_guard_checks_both_manifests(self):
        args = SimpleNamespace(cache_dir=RUN_ROOT / "unused", require_full_trainval=True)
        for invalid_split in ("train", "val"):
            manifests = [{"dataset_mode": "mini_trainval" if split == invalid_split else "full_trainval"}
                         for split in ("train", "val")]
            datasets = [SimpleNamespace(manifest=manifest) for manifest in manifests]
            with self.subTest(split=invalid_split), patch(
                "navsim.agents.riskplanner.cache_builder.CachedRiskPlannerDataset", side_effect=datasets,
            ), patch("navsim.agents.riskplanner.cache_builder.load_frozen_perception") as load:
                with self.assertRaisesRegex(ValueError, f"full_trainval {invalid_split} cache"):
                    _train(args, RiskPlannerConfig(), RUN_ROOT / "unused", 1, 1, torch.device("cpu"))
                load.assert_not_called()

    @torch.no_grad()
    def test_step_zero_parity(self):
        batch = _batch()
        reference = None
        m2_state = None
        for variant in VARIANTS:
            model = _model(variant).eval()
            if variant == "M2":
                m2_state = model.state_dict()
            if variant == "M3":
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, m2_state[key]), key)
            bev = batch["bev_feature"]
            self.assertTrue(torch.equal(model.bev_upscale_adapter(bev), bev))
            torch.manual_seed(79)
            outputs = model(batch)
            if reference is None:
                reference = outputs
            for key in ("trajectory", "pred_trajectorys", "diff_trajectory"):
                self.assertTrue(torch.equal(outputs[key], reference[key]), (variant, key))
            for key, shape in (("bev_query", (1, 1024, 128)), ("context_query", (1, 30, 128))):
                self.assertEqual(tuple(outputs["encoder_output"][key].shape), shape)
                torch.testing.assert_close(outputs["encoder_output"][key], reference["encoder_output"][key])

    def test_forward_backward_variants(self):
        batch = _batch()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = _model(variant).train()
                loss_fn = RiskPlannerLoss(model.config)
                losses = loss_fn(model(batch), batch)
                self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
                losses["loss"].backward()
                self.assert_gradients(model._arm_model_head.parameters())
                self.assert_gradients(model._meanflow_head.parameters())
                if variant != "M0":
                    self.assert_gradients((model.unc_gate,))
                    self.assert_gradients(model.uncertainty_agent_encoder.parameters(), require_nonzero=False)
                if variant == "M2":
                    self.assert_gradients(model.bev_risk_encoder[-1].parameters())
                    self.assert_gradients(model.proposal_risk_mlp[-1].parameters())
                if variant == "M3":
                    self.assert_gradients(model.read_risk_head.parameters())
                if variant in ("M1", "M2"):
                    # Zero gates and zero last layers train first, then propagate upstream.
                    torch.optim.SGD(model.parameters(), lr=2e-3).step()
                    model.zero_grad(set_to_none=True)
                    loss_fn(model(batch), batch)["loss"].backward()
                    self.assert_gradients(model.uncertainty_agent_encoder.parameters())
                    self.assert_gradients(model.unc_cross_attn.parameters())
                    if variant == "M2":
                        self.assert_gradients(model.bev_risk_encoder[0].parameters())
                        self.assert_gradients(model.proposal_risk_mlp[0].parameters())
                        self.assert_gradients(model.read_risk_head.static_residual[-1].parameters())

    def test_read_planning_gradients_stop_at_field(self):
        batch = _batch()
        batch["static_prior"].zero_()
        model = _model("M3").train()
        # Activate the spatial conditioning before testing the indirect gradient route.
        with torch.no_grad():
            model.bev_risk_encoder[-1].weight.normal_(std=0.01)
            model.proposal_risk_mlp[-1].weight.normal_(std=0.01)
        outputs = model(batch)
        loss_fn = RiskPlannerLoss(model.config)
        losses = loss_fn(outputs, batch)
        field_params = tuple(model.read_risk_head.parameters())
        geometry = type(outputs["risk_geometry"])(*(value.detach() for value in outputs["risk_geometry"]))
        kwargs = dict(bounds=model.config.bev_bounds, offsets=model.config.ego_circle_offsets_m, geometry=geometry)
        field = outputs["risk_total"].detach()
        expert = query_trajectory_risk(field, batch["gt_trajectory"], **kwargs)
        threshold = (expert + model.config.expert_risk_margin).clamp_min(model.config.risk_clearance_threshold)
        checks = (("arm_risk_loss", "trajectory", model._arm_model_head, model.proposal_risk_mlp),
                  ("mf_risk_loss", "traj_mf_1step", model._meanflow_head, model.bev_risk_encoder))
        for name, path_name, head, adapter in checks:
            path = outputs[path_name]
            self.assertTrue((query_trajectory_risk(field, path.detach(), **kwargs) > threshold).any(), name)
            self.assertGreater(losses[name].item(), 0)
            head_params = tuple(parameter for parameter in head.parameters() if parameter.requires_grad)
            grads = torch.autograd.grad(losses[name], (path, adapter[-1].weight, *head_params, *field_params),
                                        allow_unused=True, retain_graph=True)
            path_grad, adapter_grad, *other_grads = grads
            self.assertGreater(path_grad.abs().sum(), 0)
            self.assertIsNotNone(adapter_grad)
            self.assertTrue(torch.isfinite(adapter_grad).all())
            self.assertGreater(adapter_grad.abs().sum(), 0)
            head_grads = other_grads[:len(head_params)]
            self.assertTrue(all(grad is not None and torch.isfinite(grad).all() for grad in head_grads))
            self.assertTrue(any(torch.count_nonzero(grad) for grad in head_grads))
            self.assertTrue(all(grad is None for grad in other_grads[len(head_params):]))

        supervised = torch.autograd.grad(losses["read_field_loss"], field_params, allow_unused=True)
        self.assertTrue(any(grad is not None and torch.count_nonzero(grad) for grad in supervised))

    def test_safe_cruising_zero_risk_gradient(self):
        batch = _batch(empty=True)
        batch["static_prior"].zero_()
        model = _model("M3").train()
        outputs = model(batch)
        loss_fn = RiskPlannerLoss(model.config)
        with patch("navsim.agents.riskplanner.riskplanner_losses._velocity_residual") as residual:
            losses = loss_fn(outputs, batch)
        residual.assert_not_called()
        for name, path in (("arm_risk_loss", "trajectory"), ("mf_risk_loss", "traj_mf_1step")):
            with self.subTest(loss=name):
                self.assertEqual(losses[name].item(), 0.0)
                grad, = torch.autograd.grad(losses[name], outputs[path])
                self.assertEqual(torch.count_nonzero(grad).item(), 0)

    def test_violation_huber_slope_peak_and_mask(self):
        loss_fn = RiskPlannerLoss(RiskPlannerConfig.for_variant("M3"))
        truth = torch.zeros(1, 8, 3)
        mask = torch.arange(8)[None] < 5
        outputs = dict(risk_total=torch.zeros(1), risk_geometry=(), trajectory=truth, traj_mf_1step=truth)
        expert = torch.tensor([[0.09, 0.09, 0.09, 0.40, 0.09, 0., 0., 0.]])
        predicted = torch.tensor([[0.28, 0.305, 0.38, 0.41, 0.25, 0.68, 0., 0.]], requires_grad=True)
        with patch("navsim.agents.riskplanner.riskplanner_losses.query_trajectory_risk",
                   side_effect=(expert, predicted, predicted)):
            arm, mf = loss_fn.planning_risk_losses(outputs, truth, mask)
        expected = torch.tensor((0.00625 + 0.075) / 5 + 0.5 * 0.075)
        torch.testing.assert_close(arm, expected)
        torch.testing.assert_close(mf, expected)
        grad, = torch.autograd.grad(arm, predicted)
        torch.testing.assert_close(grad, torch.tensor([[0., 0.1, 0.7, 0., 0., 0., 0., 0.]]))

    def test_m3_progressive_warmup_schedule(self):
        batch = _batch()
        model = _model("M3").train()
        loss_fn = RiskPlannerLoss(model.config)
        for progress, scale in ((None, 1.0), (0.0, 0.0), (1.0, 0.0), (1.5, 0.5), (2.0, 1.0), (3.0, 1.0)):
            with self.subTest(progress=progress):
                self.assertEqual(loss_fn.risk_loss_scale(progress), scale)
        outputs = model(batch)
        with torch.no_grad():
            for progress, scale in ((0.5, 0.0), (1.5, 0.5), (2.0, 1.0)):
                losses = loss_fn(outputs, batch, progress_epochs=progress)
                imitation_and_field = (2.0 * losses["arm_loss"] + 7.0 * losses["meanflow_loss"]
                                       + 0.5 * losses["read_field_loss"])
                penalty = 0.05 * losses["arm_risk_loss"] + 0.04 * losses["mf_risk_loss"]
                self.assertGreater(penalty.item(), 0)
                self.assertEqual(losses["risk_warmup_scale"].item(), scale)
                self.assertTrue(torch.equal(losses["loss"], imitation_and_field + scale * penalty))

    def test_empty_detections_and_bfloat16(self):
        batch = _batch(empty=True)
        for variant in ("M1", "M3"):
            with self.subTest(variant=variant):
                model = _model(variant).train()
                with torch.no_grad():
                    model.unc_gate.fill_(0.5)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    outputs = model(batch)
                self.assertFalse(outputs["od_post"]["od_nms_keep_mask"].any())
                self.assertEqual(outputs["trajectory"].dtype, torch.float32)
                self.assertEqual(outputs["pred_diff_traj"].dtype, torch.float32)
                self.assertTrue(torch.isfinite(outputs["trajectory"]).all())
                losses = RiskPlannerLoss(model.config)(outputs, batch)
                self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
                losses["loss"].backward()
                self.assert_gradients(model.unc_cross_attn.parameters(), require_nonzero=False)
                self.assert_gradients(model._arm_model_head.parameters())

    def test_missing_trajectory_steps(self):
        batch = _batch()
        batch["gt_trajectory_mask"][:, 5:] = False
        batch["gt_trajectory"][:, 5:] = torch.nan
        model = _model("M3")
        losses = RiskPlannerLoss(model.config)(model(batch), batch)
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        losses["loss"].backward()
        self.assert_gradients(model._meanflow_head.parameters())

    def test_live_contract_and_frozen_state(self):
        batch = _batch()

        class FrozenPerception(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(()))

            def forward(self, features, *, calibrate_od, predict_bev_semantic):
                if self.training or torch.is_grad_enabled() or calibrate_od or not predict_bev_semantic:
                    raise AssertionError("Live perception must use frozen inference")
                keys = ("bev_feature", "od_boxes", "od_exist_logits", "od_center_scale")
                logits = torch.zeros(1, 7, 256, 256)
                return {**{name: batch[name] * self.weight for name in keys}, "bev_semantic_logits": logits}

        perception = FrozenPerception()
        model = RiskPlannerMeanFuserModel(RiskPlannerConfig.for_variant("M2"), perception=perception).train()
        live = model.extract_live_inputs({"images": torch.zeros(1, 6, 3, 8, 8)}, batch["ego_status"])
        self.assertFalse(perception.training)
        self.assertFalse(perception.weight.requires_grad)
        self.assertEqual(tuple(live["static_prior"].shape), (1, 1, 128, 128))
        self.assertEqual(tuple(live["vru_prior"].shape), (1, 1, 128, 128))
        self.assertTrue(all(not value.requires_grad for value in live.values()))
        self.assertEqual(tuple(model.predict_trajectory(live).shape), (1, 8, 3))
        self.assertFalse(any("perception" in key for key in model.state_dict()))


if __name__ == "__main__":
    unittest.main()
