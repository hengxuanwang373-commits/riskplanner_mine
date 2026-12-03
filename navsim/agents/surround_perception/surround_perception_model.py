from dataclasses import replace

from torch import nn
from torch.nn import functional as F

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.modules import SemanticMapHead
from navsim.agents.meanfuser.od_head import ODHead
from navsim.agents.meanfuser.vector_map_head import VectorMapHead

from .heatmap_od import HeatmapODHead
from .surround_transfuser_backbone import SurroundTransFuserBackbone


class BEVResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )

    def forward(self, features):
        return F.gelu(features + self.layers(features))


class SharedBEVEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fine = BEVResidualBlock(channels)
        self.coarse = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            BEVResidualBlock(channels),
            BEVResidualBlock(channels),
        )
        self.output = BEVResidualBlock(channels)

    def forward(self, features):
        skip = self.fine(features)
        coarse = self.coarse(skip)
        upsampled = F.interpolate(coarse, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(skip + upsampled)


class SurroundPerceptionModel(nn.Module):
    def __init__(self, config, *, initialize_image=True):
        super().__init__()
        self.backbone = SurroundTransFuserBackbone(config, initialize_image=initialize_image)
        self.bev_encoder = SharedBEVEncoder(config.bev_features_channels)
        self.semantic_head = (SemanticMapHead(config, output_size=config.bev_semantic_frame)
                              if config.use_bev_semantic else None)
        head = HeatmapODHead if config.use_heatmap_od else ODHead
        self.od_head = head(config) if config.task != "map" else None
        map_config = config
        if config.map_use_meanfuser_settings and config.task != "od":
            map_config = replace(config, tf_d_model=MeanfuserConfig.tf_d_model,
                                 tf_d_ffn=MeanfuserConfig.tf_d_ffn, tf_num_head=MeanfuserConfig.tf_num_head,
                                 tf_dropout=MeanfuserConfig.tf_dropout)
        self.map_head = VectorMapHead(map_config) if config.task != "od" else None
        self.shape_report = {}

    def forward(self, features, *, predict_bev_semantic=None):
        bev_feature = self.bev_encoder(self.backbone(features))
        if predict_bev_semantic is None:
            predict_bev_semantic = self.training
        od = self.od_head(bev_feature) if self.od_head is not None else {}
        boundaries = self.map_head(bev_feature) if self.map_head is not None else {}
        self.shape_report = dict(self.backbone.shape_report,
                                 od_outputs={key: list(value.shape) for key, value in od.items()},
                                 map_outputs={key: list(value.shape) for key, value in boundaries.items()})
        outputs = {"bev_feature": bev_feature, **od, **boundaries}
        if predict_bev_semantic and self.semantic_head is not None:
            logits = self.semantic_head(bev_feature)
            outputs["bev_semantic_logits"] = logits
            self.shape_report["bev_semantic_logits"] = list(logits.shape)
        return outputs
