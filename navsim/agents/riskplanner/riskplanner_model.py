"""MeanFuser planning over a fixed six-camera BEV feature contract."""

from dataclasses import fields
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from navsim.agents.gaussian_risk_field.explicit_risk_field import (
    SemanticRiskSmoothing, bev_cell_centers, box_covariance, query_point_risk, render_gaussians,
)
from navsim.agents.gaussian_risk_field.read_risk_head import (
    READSpatiotemporalRiskHead, query_trajectory_risk,
)
from navsim.agents.gaussian_risk_field.risk_losses_and_metrics import masked_mean
from navsim.agents.meanfuser.arm_model import ARMModel
from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.meanfuser_model import MeanFlowHead
from navsim.agents.meanfuser.utils import ACTION_DIM_DELTA, cumsum_traj, diff_traj
from navsim.agents.surround_perception.od_postprocess import postprocess_od_predictions

from .riskplanner_config import RiskPlannerConfig


def _zero_init(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class BEVResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(8, channels), nn.GELU(),
            _zero_init(nn.Conv2d(channels, channels, 3, padding=1)), nn.GroupNorm(8, channels),
        )

    def forward(self, bev):
        return bev + self.residual(bev)


class _RiskPlannerARM(ARMModel):
    """ARM with the same parameters and an optional proposal conditioning residual."""

    def forward(self, outputs_dict, encoder_outputs, proposal_feature_residual: Optional[Tensor] = None):
        if proposal_feature_residual is None:
            return super().forward(outputs_dict, encoder_outputs)
        proposals = outputs_dict["pred_diff_traj"]
        embedded_vocab = self.traj_encoder(proposals.flatten(2)) + proposal_feature_residual
        attended = self.bev_cross_attn(embedded_vocab, encoder_outputs["context_query"])
        waypoints = self.trajectory_recon((embedded_vocab + self.norm1(attended)).flatten(1))
        waypoints = waypoints.reshape(proposals.shape[0], proposals.shape[2], ACTION_DIM_DELTA)
        return {"trajectory": cumsum_traj(waypoints), "diff_trajectory": waypoints}


class _RiskPlannerMeanFlow(MeanFlowHead):
    """The MeanFuser flow objective with supervision restricted to valid steps."""

    def training_noise(self, trajectories, mask):
        distance = (trajectories[:, None] - self.cluster_trajs[None]).norm(dim=-1)
        closest = torch.where(mask[:, None], distance, 0.).sum(dim=-1).argmin(dim=-1)
        mean = self.gaussian_mean.to(trajectories.device)
        noise = trajectories.new_empty((len(trajectories), *self.cluster_trajs.shape[:2], ACTION_DIM_DELTA)).normal_()
        noise = noise * self.gaussian_std[None, :, None] + mean[None, :, None]
        return noise[torch.arange(len(trajectories), device=trajectories.device), closest]

    def forward(self, outputs, trajectories, mask=None, noise=None):
        if mask is None:
            return super().forward(outputs, trajectories)
        data = diff_traj(trajectories)
        r, t = self.sample_time_steps(len(data), data.device)
        r, t = r[:, None, None], t[:, None, None]
        # Leave unlabelled increments at noise throughout the interpolation.
        data = torch.where(mask[..., None], data, noise)
        direction = noise - data
        noisy_trajectory = (1 - t) * data + t * noise

        def flow(sample, time_r, time_t):
            return self.model(sample, time_r.flatten(), time_t.flatten(), outputs["bev_query"].contiguous(),
                              outputs["context_query"], training=False)

        with sdpa_kernel([SDPBackend.MATH]):
            velocity, derivative = self.jvp_fn(
                flow, (noisy_trajectory, r, t), (direction, torch.zeros_like(r), torch.ones_like(t)),
                create_graph=True,
            )
        return masked_mean((velocity + (t - r) * derivative.detach() - direction).abs(), mask[..., None])


def _load_modules(checkpoint, prefix, modules):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    for name, module in modules.items():
        module_prefix = f"{prefix}{name}."
        module.load_state_dict({key[len(module_prefix):]: value for key, value in state.items()
                                if key.startswith(module_prefix)}, strict=True)


class RiskPlannerMeanFuserModel(nn.Module):
    """Plan from cached features or extract the same inputs with frozen live perception."""

    shared_module_names = ("_status_encoding", "_keyval_embedding", "bev_proj", "_query_embedding",
                           "_tf_decoder", "_meanflow_head", "_arm_model_head")

    def __init__(self, config: RiskPlannerConfig, *, perception=None):
        super().__init__()
        self.config = config
        self.bev_upscale_adapter = BEVResidualBlock(64)
        downsample = []
        for in_channels, out_channels in ((64, 128), (128, 256), (256, 128)):
            downsample.extend((nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
                               nn.GroupNorm(8, out_channels), nn.GELU()))
        self.bev_8x8_encoder = nn.Sequential(*downsample)

        mf_config = MeanfuserConfig(noise_type="multi_gaussian", num_proposals=8, num_sample_steps=1)
        self._status_encoding = nn.Linear(8, 128)
        self._keyval_embedding = nn.Embedding(65, 128)
        self.bev_proj = nn.Sequential(nn.Linear(192, 128), nn.ReLU(inplace=True), nn.LayerNorm(128))
        self._query_embedding = nn.Embedding(31, 128)
        layer = nn.TransformerDecoderLayer(128, 8, 1024, dropout=mf_config.tf_dropout, batch_first=True)
        self._tf_decoder = nn.TransformerDecoder(layer, 3)
        self._meanflow_head = _RiskPlannerMeanFlow(mf_config)
        self._arm_model_head = _RiskPlannerARM(mf_config)
        if config.warm_start_meanfuser:
            _load_modules(config.meanfuser_pretrained_checkpoint, "agent.meanfuser_model.",
                          {name: getattr(self, name) for name in self.shared_module_names})

        if config.use_uncertainty_tokens:
            self.od_calibration = config.od_calibration()
            self.uncertainty_bev_proj = _zero_init(nn.Conv2d(3, 64, 1))
            self.uncertainty_agent_encoder = nn.Sequential(
                nn.Linear(75, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128),
            )
            self.unc_norm = nn.LayerNorm(128)
            self.unc_cross_attn = nn.MultiheadAttention(128, 8, batch_first=True)
            self.unc_gate = nn.Parameter(torch.zeros(()))

        self.read_head_warm_started = False
        if config.use_gaussian_risk_field:
            self.register_buffer("risk_grid", bev_cell_centers(config.risk_grid_shape, config.bev_bounds),
                                 persistent=False)
            self.read_risk_head = READSpatiotemporalRiskHead(config)
            # At initialization predicted motion starts at the calibrated stationary prior.
            _zero_init(self.read_risk_head.velocity)
            self.bev_risk_encoder = nn.Sequential(
                nn.Conv2d(13, 64, 3, padding=1), nn.GELU(), _zero_init(nn.Conv2d(64, 128, 1)),
            )
            self.proposal_risk_mlp = nn.Sequential(
                nn.Linear(28, 128), nn.SiLU(), _zero_init(nn.Linear(128, 128)),
            )
            path = config.read_risk_pretrained_checkpoint
            if config.use_read_loss and config.warm_start_read_head and path and Path(path).is_file():
                _load_modules(path, "model.", {"read_risk_head": self.read_risk_head})
                self.read_head_warm_started = True

        self._semantic_smoothing = SemanticRiskSmoothing(config)
        # Keep the frozen live extractor outside planner checkpoints and DDP parameter broadcasts.
        object.__setattr__(self, "_perception", None if perception is None else perception.requires_grad_(False).eval())

    def _load_perception(self):
        from navsim.agents.surround_perception.surround_perception_agent import (
            SurroundPerceptionAgent, read_perception_checkpoint,
        )
        from navsim.agents.surround_perception.surround_perception_config import SurroundPerceptionConfig

        path = self.config.perception_checkpoint
        _, saved = read_perception_checkpoint(path, mmap=True)
        if saved is None:
            raise ValueError("The perception checkpoint must contain its configuration")
        perception_config = SurroundPerceptionConfig(
            **{field.name: saved[field.name] for field in fields(SurroundPerceptionConfig) if field.name in saved},
        )
        if (len(perception_config.camera_names) != 6 or tuple(perception_config.bev_bounds) != self.config.bev_bounds
                or perception_config.bev_features_channels != 64
                or not perception_config.use_bev_semantic or perception_config.task == "map"):
            raise ValueError("RiskPlanner requires six cameras, an aligned 64-channel BEV, semantics and OD")
        # Lazy construction should not change the planner's GMN sampling stream.
        with torch.random.fork_rng(devices=[]):
            perception = SurroundPerceptionAgent(perception_config, path, initialize_image=False)
            perception.initialize()
        object.__setattr__(self, "_perception", perception.requires_grad_(False).eval())

    @torch.no_grad()
    def extract_live_inputs(self, surround_features, ego_status):
        """Run frozen perception on a batched SurroundFeatureBuilder feature dictionary."""
        if self._perception is None:
            self._load_perception()
        device = self._status_encoding.weight.device
        self._perception.to(device).eval()
        surround_features = {name: value.to(device) for name, value in surround_features.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            outputs = self._perception(surround_features, calibrate_od=False, predict_bev_semantic=True)
        probabilities = outputs["bev_semantic_logits"].float().softmax(dim=1)
        density = (probabilities[:, :1] + probabilities[:, 2:3]
                   + self.config.static_barrier_weight * probabilities[:, 4:5]).clamp(0, 1)
        static, vru = self._semantic_smoothing(density, probabilities[:, 6:7])
        keys = ("bev_feature", "od_boxes", "od_exist_logits", "od_center_scale")
        return {**{name: outputs[name].float() for name in keys}, "static_prior": static, "vru_prior": vru,
                "ego_status": ego_status.to(device=device, dtype=torch.float32)}

    def _uncertainty_map(self, xy, features, active):
        """Bilinearly scatter the calibrated query attributes into ego-x rows and ego-y columns."""
        pixels = xy + 31.5  # One metre per cell, centred at coordinates -31.5 through 31.5.
        lower = pixels.floor().long()
        offsets = lower.new_tensor(((0, 0), (0, 1), (1, 0), (1, 1)))
        neighbors = lower[..., None, :] + offsets
        weights = (1 - (pixels[..., None, :] - neighbors).abs()).clamp_min(0).prod(dim=-1)
        valid = ((neighbors >= 0) & (neighbors < 64)).all(dim=-1) & active[..., None]
        weights = torch.where(valid, weights, 0.).flatten(1)
        row, col = neighbors.clamp(0, 63).unbind(-1)
        indices = (row * 64 + col).flatten(1)
        source = features.repeat_interleave(4, dim=1).transpose(1, 2) * weights[:, None]
        spatial = features.new_zeros(len(xy), 3, 64 * 64)
        spatial.scatter_add_(2, indices[:, None].expand_as(source), source)
        return spatial.unflatten(-1, (64, 64))

    def _uncertainty_inputs(self, batch, bev):
        config = self.config
        od = postprocess_od_predictions(
            batch, self.od_calibration, nms_radius=self.od_calibration["nms_radius_m"],
            score_threshold=config.min_od_prob, use_distance_bins=config.use_distance_bin_scale,
            min_scale=config.min_od_scale, max_scale=config.max_od_scale,
        )
        boxes = od["od_boxes"].float()
        xy, heading = boxes[..., :2], boxes[..., 2]
        probability = od["od_effective_probs"][..., None]
        log_variance = od["od_gaussian_var"].log1p()
        active = (probability.squeeze(-1) >= config.min_od_prob) & od["od_nms_keep_mask"]
        spatial = self._uncertainty_map(xy, torch.cat((probability, log_variance), dim=-1), active)
        local = query_point_risk(bev, xy, config.bev_bounds).transpose(1, 2)
        direction = torch.stack((heading.cos(), heading.sin()), dim=-1)
        features = torch.cat((local, xy / 32, direction, boxes[..., 3:] / 5, probability,
                              od["od_calibrated_scale"], log_variance), dim=-1)
        return od, active, spatial, self.uncertainty_agent_encoder(features)

    def _encode(self, bev, ego_status):
        spatial_tokens = self.bev_8x8_encoder(bev).flatten(2).transpose(1, 2)
        status = self._status_encoding(ego_status).unsqueeze(1)
        memory = torch.cat((spatial_tokens, status), dim=1) + self._keyval_embedding.weight[None]
        coarse = memory[:, :-1].transpose(1, 2).reshape(len(bev), 128, 8, 8)
        coarse = F.interpolate(coarse, size=bev.shape[-2:], mode="bilinear", align_corners=False)
        bev_query = F.interpolate(torch.cat((coarse, bev), dim=1), scale_factor=0.5)
        bev_query = self.bev_proj(bev_query.flatten(2).transpose(1, 2))
        queries = self._query_embedding.weight[None].expand(len(bev), -1, -1)
        trajectory_query, context = self._tf_decoder(queries, memory).split((1, 30), dim=1)
        return {"bev_query": bev_query, "context_query": context,
                "status_query": status, "trajectory_query": trajectory_query}

    def _add_uncertainty_context(self, context, tokens, active):
        has_active = active.any(dim=1, keepdim=True)
        padding = ~active
        padding[:, :1] &= has_active
        tokens = torch.where(active[..., None], tokens, 0.)
        residual, _ = self.unc_cross_attn(self.unc_norm(context), tokens, tokens, key_padding_mask=padding,
                                         need_weights=False)
        return context + self.unc_gate.tanh() * torch.where(has_active[..., None], residual, 0.)

    def _risk_fields(self, batch, bev, od):
        covariance = box_covariance(od["od_boxes"], od["od_calibrated_scale"], self.config)
        od["od_covariance"] = covariance
        dynamic = render_gaussians(self.risk_grid, od["od_boxes"][:, None, :, :2], covariance[:, None],
                                   od["od_effective_probs"][:, None])
        explicit = {"od_post": od, "dynamic_t0": dynamic, "static_prior": batch["static_prior"].float(),
                    "vru_prior": batch["vru_prior"].float()}
        return {**explicit, **self.read_risk_head(bev, explicit, self.risk_grid), "od_covariance": covariance}

    def _spatial_risk_features(self, fields):
        def pool(field):
            return F.avg_pool2d(field, kernel_size=4)

        mean_total = pool(fields["risk_total"]).mean(dim=1, keepdim=True)
        dx, dy = torch.gradient(mean_total, spacing=(2., 2.), dim=(-2, -1))
        return torch.cat((pool(fields["risk_static"]), pool(fields["vru_prior"]), pool(fields["risk_dynamic"]),
                          dx, dy), dim=1)

    @torch.no_grad()
    def _proposal_profiles(self, fields, proposals):
        config = self.config
        geometry = fields["risk_geometry"]
        dynamic_geometry = geometry._replace(static_vru=fields["vru_prior"])
        static = fields["risk_static"].expand_as(fields["risk_total"])
        kwargs = dict(bounds=config.bev_bounds, offsets=config.ego_circle_offsets_m)
        dynamic = query_trajectory_risk(fields["risk_dynamic"], proposals, geometry=dynamic_geometry, **kwargs)
        static = query_trajectory_risk(static, proposals, **kwargs)
        total = query_trajectory_risk(fields["risk_total"], proposals, geometry=geometry, **kwargs)
        profile = torch.stack((dynamic, static, total), dim=-1).flatten(2)
        summary = torch.stack((dynamic.amax(-1), static.amax(-1), total.amax(-1), total.mean(-1)), dim=-1)
        return torch.cat((profile, summary), dim=-1)

    def forward(self, batch):
        compute_loss = self.training and torch.is_grad_enabled() and "gt_trajectory" in batch
        bev = batch["bev_feature"].float()
        upscale = self.bev_upscale_adapter(bev)
        outputs = {}
        if self.config.use_uncertainty_tokens:
            od, active, spatial, tokens = self._uncertainty_inputs(batch, bev)
            outputs["od_post"] = od
            upscale = upscale + self.uncertainty_bev_proj(spatial)
        encoder = self._encode(upscale, batch["ego_status"].float())
        if self.config.use_uncertainty_tokens:
            encoder["context_query"] = self._add_uncertainty_context(encoder["context_query"], tokens, active)

        if self.config.use_gaussian_risk_field:
            outputs.update(self._risk_fields(batch, bev, od))
            risk_features = self._spatial_risk_features(outputs)
            base_bev_query = encoder["bev_query"]
            encoder["bev_query"] = base_bev_query + self.bev_risk_encoder(risk_features).flatten(2).transpose(1, 2)
            if compute_loss and self.config.use_read_loss:
                # The risk penalty must not update the field through MeanFlow's conditioning either.
                detached_residual = self.bev_risk_encoder(risk_features.detach()).flatten(2).transpose(1, 2)
                aligned_bev_query = base_bev_query + detached_residual

        with torch.autocast(device_type=bev.device.type, enabled=False):
            encoder = {name: value.float() for name, value in encoder.items()}
            outputs["encoder_output"] = encoder
            proposals = self._meanflow_head.sample(encoder)
            proposal_residual = None
            if self.config.use_gaussian_risk_field:
                profiles = self._proposal_profiles(outputs, proposals["pred_trajectorys"])
                proposal_residual = self.proposal_risk_mlp(profiles)
            outputs.update(proposals)
            outputs.update(self._arm_model_head(proposals, encoder, proposal_residual))
            if compute_loss:
                mask = batch["gt_trajectory_mask"].bool()
                if "sample_valid" in batch:
                    mask = mask & batch["sample_valid"][:, None].bool()
                truth = torch.where(mask[..., None], batch["gt_trajectory"].float(), 0.)
                noise = self._meanflow_head.training_noise(truth, mask)
                step_mask = mask & F.pad(mask[:, :-1], (1, 0), value=True)
                outputs["meanflow_loss"] = self._meanflow_head(encoder, truth, step_mask, noise)
                if self.config.use_read_loss:
                    time = noise.new_ones(len(noise))
                    velocity = self._meanflow_head.model(noise, torch.zeros_like(time), time,
                                                         aligned_bev_query.float().contiguous(),
                                                         encoder["context_query"], training=False)
                    outputs["traj_mf_1step"] = cumsum_traj(noise - velocity)
        return outputs

    @torch.no_grad()
    def predict_trajectory(self, batch):
        return self(batch)["trajectory"]
