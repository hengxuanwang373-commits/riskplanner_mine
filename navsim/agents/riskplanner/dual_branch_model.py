"""Frozen official planning with trainable residuals from cached perception."""

from dataclasses import asdict
import hashlib

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.gaussian_risk_field.explicit_risk_field import (
    bev_cell_centers, box_covariance, noisy_or, query_point_risk, render_gaussians,
)
from navsim.agents.gaussian_risk_field.read_risk_head import READSpatiotemporalRiskHead, query_trajectory_risk
from navsim.agents.gaussian_risk_field.risk_losses_and_metrics import masked_mean
from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel
from navsim.agents.meanfuser.utils import diff_traj
from navsim.agents.surround_perception.od_postprocess import postprocess_od_predictions

from .dual_branch_config import MEANFUSER_CONFIG, NOISE, PERCEPTION_STATE_SHA256, ROOT
from .riskplanner_losses import _READFieldLoss
from .riskplanner_model import RiskPlannerMeanFuserModel, _RiskPlannerARM, _RiskPlannerMeanFlow, _zero_init


# The frozen checkpoint consumes the full 32x32 BEV. The auxiliary map is pooled to 16x16.
QUERY_SHAPES = {"bev_query": (1024, 128), "context_query": (30, 128),
                "status_query": (1, 128), "trajectory_query": (1, 128)}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_sha256(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(repr((name, tuple(value.shape), str(value.dtype))).encode())
        digest.update(memoryview(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def frozen_manifest(config):
    paths = {"meanfuser_checkpoint": config.meanfuser_checkpoint, "meanfuser_config": MEANFUSER_CONFIG,
             "meanfuser_noise": NOISE, "perception_checkpoint": config.perception_checkpoint,
             "calibration_json": config.calibration_json}
    if config.use_read:
        paths["read_warm_start"] = config.read_checkpoint
    return {**{name: file_sha256(path) for name, path in paths.items()},
            "perception_state": PERCEPTION_STATE_SHA256}


def load_official_meanfuser(checkpoint, *, proposal_adapter=False):
    config = instantiate(OmegaConf.load(MEANFUSER_CONFIG).config)
    config.navtrain_mean_std_path = str(NOISE)
    config.image_pretrained = False  # All tensors come from the official checkpoint.
    if not config.latent or (config.seq_len, config.num_ego_status) != (1, 1):
        raise ValueError("Expected single-frame latent MeanFuser")
    model = MeanfuserModel(config)
    if proposal_adapter:
        model._arm_model_head = _RiskPlannerARM(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    prefix = "agent.meanfuser_model."
    model.load_state_dict({name[len(prefix):]: value for name, value in state.items()
                           if name.startswith(prefix)}, strict=True)
    return model.requires_grad_(False).eval()


class DualBranchRiskPlanner(nn.Module):
    """Apply Option 2A residuals to the official encoder's cached outputs."""

    _uncertainty_map = RiskPlannerMeanFuserModel._uncertainty_map
    _add_uncertainty_context = RiskPlannerMeanFuserModel._add_uncertainty_context

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.meanfuser = load_official_meanfuser(config.meanfuser_checkpoint, proposal_adapter=config.use_risk)
        if config.use_uncertainty:
            self.od_calibration = config.od_calibration()
            self.uncertainty_agent_encoder = nn.Sequential(
                nn.Linear(75, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128),
            )
            self.unc_norm = nn.LayerNorm(128)
            self.unc_cross_attn = nn.MultiheadAttention(128, 8, batch_first=True)
            self.unc_gate = nn.Parameter(torch.zeros(()))
            self.uncertainty_bev_adapter = nn.Sequential(nn.AvgPool2d(4), _zero_init(nn.Conv2d(3, 128, 1)))
        if config.use_risk:
            self.register_buffer("risk_grid", bev_cell_centers(config.risk_grid_shape, config.bev_bounds),
                                 persistent=False)
            self.bev_risk_encoder = nn.Sequential(
                nn.Conv2d(13 if config.use_read else 5, 64, 3, padding=1), nn.GELU(),
                _zero_init(nn.Conv2d(64, 128, 1)),
            )
            self.proposal_risk_mlp = nn.Sequential(nn.Linear(28, 128), nn.SiLU(), _zero_init(nn.Linear(128, 128)))
        if config.use_read:
            self.read_risk_head = READSpatiotemporalRiskHead(config)
            checkpoint = torch.load(config.read_checkpoint, map_location="cpu", weights_only=True, mmap=True)
            saved = checkpoint["riskplanner_config"]
            if (saved["variant"] != "M3" or checkpoint["perception_sha256"] != PERCEPTION_STATE_SHA256
                    or file_sha256(ROOT / saved["calibration_json"]) != file_sha256(config.calibration_json)):
                raise ValueError("READ checkpoint provenance differs from the full-trainval perception and calibration")
            prefix = "read_risk_head."
            weights = {name.removeprefix("model.")[len(prefix):]: value
                       for name, value in checkpoint["state_dict"].items()
                       if name.removeprefix("model.").startswith(prefix)}
            if len(weights) != 18:
                raise ValueError(f"Expected 18 READ warm-start tensors, got {len(weights)}")
            self.read_risk_head.load_state_dict(weights, strict=True)
            self.read_field_loss = _READFieldLoss(config)

    def train(self, mode=True):
        super().train(mode)
        self.meanfuser.eval()
        return self

    @torch.no_grad()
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
        log_variance = od["od_gaussian_var"].log()
        active = (probability.squeeze(-1) >= config.min_od_prob) & od["od_nms_keep_mask"]
        spatial = self._uncertainty_map(xy, torch.cat((probability, log_variance), dim=-1), active)
        local = query_point_risk(bev, xy, config.bev_bounds).transpose(1, 2)
        direction = torch.stack((heading.cos(), heading.sin()), dim=-1)
        attributes = torch.cat((local, xy / 32, direction, boxes[..., 3:] / 5, probability,
                                od["od_calibrated_scale"], log_variance), dim=-1)
        return od, active, spatial, attributes

    def _risk_fields(self, batch, bev, od):
        config = self.config
        covariance = box_covariance(od["od_boxes"], od["od_calibrated_scale"], config)
        od["od_covariance"] = covariance
        dynamic = render_gaussians(self.risk_grid, od["od_boxes"][:, None, :, :2], covariance[:, None],
                                   od["od_effective_probs"][:, None])
        static, vru = batch["static_prior"].detach().float(), batch["vru_prior"].detach().float()
        explicit = {"od_post": od, "dynamic_t0": dynamic, "static_prior": static, "vru_prior": vru}
        if config.use_read:
            return {**explicit, **self.read_risk_head(bev, explicit, self.risk_grid)}
        risk_dynamic = noisy_or(dynamic, vru)
        return {**explicit, "risk_static": static, "risk_dynamic": risk_dynamic,
                "risk_total": noisy_or(static, risk_dynamic)}

    def _spatial_risk_features(self, fields):
        # READ receives auxiliary supervision only. Planning can train this adapter.
        static, vru, dynamic, total = (
            F.avg_pool2d(fields[name].detach(), 4)
            for name in ("risk_static", "vru_prior", "risk_dynamic", "risk_total")
        )
        dx, dy = torch.gradient(total.mean(dim=1, keepdim=True), spacing=(2., 2.), dim=(-2, -1))
        return torch.cat((static, vru, dynamic, dx, dy), dim=1)

    @torch.no_grad()
    def _proposal_profiles(self, fields, proposals):
        if self.config.use_read:
            return RiskPlannerMeanFuserModel._proposal_profiles(self, fields, proposals)
        times = self.config.horizon_steps + 1
        options = {"bounds": self.config.bev_bounds, "offsets": self.config.ego_circle_offsets_m}
        dynamic, static, total = (
            query_trajectory_risk(fields[name].expand(-1, times, -1, -1), proposals, **options)
            for name in ("risk_dynamic", "risk_static", "risk_total")
        )
        profile = torch.stack((dynamic, static, total), dim=-1).flatten(2)
        summary = torch.stack((dynamic.amax(-1), static.amax(-1), total.amax(-1), total.mean(-1)), dim=-1)
        return torch.cat((profile, summary), dim=-1)

    def _planning_loss(self, outputs, batch):
        mask = batch["gt_trajectory_mask"].bool()
        if "sample_valid" in batch:
            mask = mask & batch["sample_valid"][:, None].bool()
        truth = torch.where(mask[..., None], batch["gt_trajectory"].float(), 0.)
        step_mask = mask & F.pad(mask[:, :-1], (1, 0), value=True)
        arm = masked_mean((outputs["diff_trajectory"] - diff_traj(truth)).abs(), step_mask[..., None])
        head = self.meanfuser._meanflow_head
        with torch.enable_grad():  # MeanFlow uses a JVP for evaluation of the validation loss too.
            if mask.all():
                flow = head(outputs["encoder_output"], truth)
            else:
                noise = _RiskPlannerMeanFlow.training_noise(head, truth, mask)
                flow = _RiskPlannerMeanFlow.forward(head, outputs["encoder_output"], truth, step_mask, noise)
        objective = self.config.arm_loss_weight * arm + self.config.meanflow_loss_weight * flow
        result = {"arm_loss": arm, "meanflow_loss": flow}
        if self.config.use_read:
            field, terms = self.read_field_loss(outputs, batch, truth, mask)
            objective = objective + self.config.read_field_loss_weight * field
            result.update(read_field_loss=field, **{f"read_{name}": value for name, value in terms.items()})
        return {**result, "loss": objective}

    def forward(self, batch, *, compute_loss=False):
        encoder = {name: batch["encoder"][name].detach().float() for name in QUERY_SHAPES}
        fields = {}
        if self.config.use_uncertainty:
            bev = batch["bev_feature"].detach().float()
            od, active, spatial, attributes = self._uncertainty_inputs(batch, bev)
            tokens = self.uncertainty_agent_encoder(attributes)
            encoder["context_query"] = self._add_uncertainty_context(encoder["context_query"], tokens, active)
            residual = self.uncertainty_bev_adapter(spatial)
            residual = F.interpolate(residual, size=(32, 32), mode="bilinear", align_corners=False)
            encoder["bev_query"] = encoder["bev_query"] + residual.flatten(2).transpose(1, 2)
            if self.config.use_risk:
                fields = self._risk_fields(batch, bev, od)
                residual = self.bev_risk_encoder(self._spatial_risk_features(fields))
                encoder["bev_query"] = encoder["bev_query"] + residual.flatten(2).transpose(1, 2)

        with torch.autocast(device_type=encoder["bev_query"].device.type, enabled=False):
            encoder = {name: value.float() for name, value in encoder.items()}
            proposals = self.meanfuser._meanflow_head.sample(encoder)
            arm = self.meanfuser._arm_model_head
            if self.config.use_risk:
                profiles = self._proposal_profiles(fields, proposals["pred_trajectorys"])
                planning = arm(proposals, encoder, self.proposal_risk_mlp(profiles))
            else:
                planning = arm(proposals, encoder)
            outputs = {**fields, **proposals, **planning, "encoder_output": encoder}
            if compute_loss:
                outputs.update(self._planning_loss(outputs, batch))
        return outputs

    def adapter_checkpoint(self, frozen, **metadata):
        adapters = {name: parameter.detach().cpu() for name, parameter in self.named_parameters()
                    if parameter.requires_grad}
        return {"version": 1, "config": asdict(self.config), "frozen_sha256": frozen,
                "state_dict": adapters, **metadata}

    def load_adapters(self, checkpoint, frozen):
        if checkpoint["version"] != 1 or checkpoint["config"] != asdict(self.config):
            raise ValueError("Adapter checkpoint configuration differs")
        if checkpoint["frozen_sha256"] != frozen:
            raise ValueError("Adapter checkpoint frozen SHA-256 manifest differs")
        parameters = {name: parameter for name, parameter in self.named_parameters() if parameter.requires_grad}
        weights = checkpoint["state_dict"]
        if weights.keys() != parameters.keys():
            raise ValueError("Adapter checkpoint keys differ")
        with torch.no_grad():
            for name, parameter in parameters.items():
                value = weights[name]
                if value.shape != parameter.shape or value.dtype != parameter.dtype:
                    raise ValueError(f"Adapter checkpoint shape or dtype differs for {name}")
                parameter.copy_(value)
