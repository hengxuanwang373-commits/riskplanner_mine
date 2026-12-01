from dataclasses import replace

from torch import nn

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.od_head import ODHead
from navsim.agents.meanfuser.vector_map_head import VectorMapHead

from .surround_transfuser_backbone import SurroundTransFuserBackbone


class SurroundPerceptionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = SurroundTransFuserBackbone(config)
        self.od_head = ODHead(config, center_scale_floor=config.od_center_min_scale) if config.task != "map" else None
        map_config = config
        if config.map_use_meanfuser_settings and config.task != "od":
            map_config = replace(config, tf_d_model=MeanfuserConfig.tf_d_model,
                                 tf_d_ffn=MeanfuserConfig.tf_d_ffn, tf_num_head=MeanfuserConfig.tf_num_head,
                                 tf_dropout=MeanfuserConfig.tf_dropout)
        self.map_head = VectorMapHead(map_config) if config.task != "od" else None
        self.shape_report = {}

    def forward(self, features, *, scale_anchor_head_only=False):
        bev_feature = self.backbone(features)
        od = self.od_head(bev_feature, scale_anchor_head_only=scale_anchor_head_only) if self.od_head is not None else {}
        boundaries = (self.map_head(bev_feature, scale_anchor_head_only=scale_anchor_head_only)
                      if self.map_head is not None else {})
        self.shape_report = dict(self.backbone.shape_report,
                                 od_outputs={key: list(value.shape) for key, value in od.items()},
                                 map_outputs={key: list(value.shape) for key, value in boundaries.items()})
        return {"bev_feature": bev_feature, **od, **boundaries}
