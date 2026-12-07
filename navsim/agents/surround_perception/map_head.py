"""Semantic fusion and hierarchical local decoding for the Map-only model."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.meanfuser.laplace import LaplaceScaleHead

from .map_bev_geometry import BEV_HALF_EXTENT, random_bev_transform, sample_bev, transform_map_inputs
from .map_matching import boundary_closure


MAP_STEP_SCALES = (8., 6., 4., 2.)
MAP_LAYER_COUNT = len(MAP_STEP_SCALES)


def conv_bn_relu(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU())


class MapAdapter(nn.Module):
    def __init__(self, in_channels, width):
        super().__init__()
        self.skip = nn.Conv2d(in_channels, width, 1, bias=False)
        self.first = conv_bn_relu(in_channels, width)
        self.second = conv_bn_relu(width, width)
        self.third = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width))

    def forward(self, features):
        residual = self.third(self.second(self.first(features)))
        return F.relu(residual + self.skip(features))


class LocalMapDecoderLayer(nn.Module):
    def __init__(self, width, heads, step_scale, dropout=.15, samples=4):
        super().__init__()
        self.step_scale = step_scale
        self.samples = samples
        self.reference_projection = nn.Linear(2, width)
        self.point_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.instance_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.point_norm = nn.LayerNorm(width)
        self.instance_norm = nn.LayerNorm(width)
        self.sample_offsets = nn.Linear(width, samples * 2)
        self.sample_weights = nn.Linear(width, samples)
        self.sample_projection = nn.Linear(width, width)
        self.sample_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(width * 2, width))
        self.ffn_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.delta = nn.Linear(width, 2)
        self.exist = nn.Linear(width, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.sample_offsets.weight)
        angles = torch.arange(samples) * (2 * math.pi / samples)
        with torch.no_grad():
            self.sample_offsets.bias.copy_(torch.stack((angles.cos(), angles.sin()), dim=-1).flatten() * .35)

    def forward(self, tokens, reference, bev):
        batch, queries, points, width = tokens.shape
        positioned = tokens + self.reference_projection(reference / BEV_HALF_EXTENT).to(tokens.dtype)
        positioned = positioned.flatten(0, 1)
        within = self.point_attention(positioned, positioned, tokens.flatten(0, 1), need_weights=False)[0]
        tokens = self.point_norm(tokens + self.dropout(within.reshape(batch, queries, points, width)))

        pooled = tokens.mean(dim=2)
        centers = self.reference_projection(reference.mean(dim=2) / BEV_HALF_EXTENT).to(pooled.dtype)
        instances = pooled + centers
        across = self.instance_attention(instances, instances, pooled, need_weights=False)[0]
        tokens = self.instance_norm(tokens + self.dropout(across[:, :, None]))

        offsets = self.sample_offsets(tokens).unflatten(-1, (self.samples, 2)).float().tanh() * 3.
        locations = reference.unsqueeze(-2) + offsets
        sampled = sample_bev(bev, locations.flatten(1, 2)).unflatten(2, (queries, points))
        weights = self.sample_weights(tokens).float().softmax(dim=-1).to(sampled.dtype)
        local = (sampled * weights[:, None]).sum(-1).movedim(1, -1)
        tokens = self.sample_norm(tokens + self.dropout(self.sample_projection(local)))
        tokens = self.ffn_norm(tokens + self.dropout(self.ffn(tokens)))
        reference = (reference + self.step_scale * self.delta(tokens).float().tanh()).clamp(
            -BEV_HALF_EXTENT, BEV_HALF_EXTENT)
        return tokens, reference, self.exist(tokens.mean(dim=2)).squeeze(-1)


def initial_map_references(queries, points):
    columns = math.ceil(math.sqrt(2 * queries))
    rows = math.ceil(queries / columns)
    centers = torch.cartesian_prod((torch.arange(rows) + .5) * 64 / rows - 32,
                                   (torch.arange(columns) + .5) * 64 / columns - 32)
    centers = centers[torch.linspace(0, len(centers) - 1, queries).round().long()]
    angle = (torch.arange(queries) % 4) * (math.pi / 4)
    direction = torch.stack((angle.cos(), angle.sin()), dim=-1)
    return (centers[:, None] + direction[:, None] * torch.linspace(-4, 4, points)[None, :, None]).clamp(-32, 32)


class SemanticVectorMapHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.map_embed_dim
        queries, points = config.road_boundary_num_queries, config.road_boundary_num_points
        self.adapter = MapAdapter(config.bev_features_channels + config.num_bev_classes, width)
        self.boundary_heatmap = nn.Sequential(conv_bn_relu(width, 32), nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.boundary_heatmap[-1].bias, -2.19)
        self.instance_queries = nn.Embedding(queries, width)
        self.point_queries = nn.Embedding(points, width)
        self.references = nn.Parameter(initial_map_references(queries, points))
        self.decoder = nn.ModuleList(
            LocalMapDecoderLayer(width, config.tf_num_head, step) for step in MAP_STEP_SCALES
        )
        self.scale = LaplaceScaleHead(width, config.min_scale, config.max_scale)

    def forward(self, bev, semantic_logits, targets=None):
        bev = bev.detach()
        with torch.no_grad():
            probs = F.interpolate(semantic_logits.detach().float().softmax(dim=1), size=bev.shape[-2:],
                                  mode="area").to(bev.dtype)
            if targets is not None:
                matrix = random_bev_transform(len(bev), bev.device) if self.training else None
                visible = targets["road_boundary_point_visible_mask"] & targets["road_boundary_valid_mask"][..., None]
                bev, probs, points, visible = transform_map_inputs(
                    bev, probs, targets["road_boundary_points"], visible, matrix)
        memory = self.adapter(torch.cat((bev, probs), dim=1))
        tokens = self.instance_queries.weight[:, None, :] + self.point_queries.weight[None, :, :]
        tokens = tokens.to(memory.dtype).unsqueeze(0).expand(len(bev), -1, -1, -1)
        reference = self.references.float().clamp(-BEV_HALF_EXTENT, BEV_HALF_EXTENT)
        reference = reference.unsqueeze(0).expand(len(bev), -1, -1, -1)
        layer_logits, layer_points = [], []
        for layer in self.decoder:
            tokens, reference, logits = layer(tokens, reference, memory)
            layer_logits.append(logits)
            layer_points.append(reference)
        result = {
            "road_boundary_exist_logits": logits,
            "road_boundary_mu": reference,
            "road_boundary_scale": self.scale(tokens),
        }
        if targets is not None:
            closure = torch.stack(boundary_closure(targets["road_boundary_points"].float()))
            result.update(map_boundary_heatmap_logits=self.boundary_heatmap(memory),
                          _map_aux_logits=torch.stack(layer_logits[:-1]),
                          _map_aux_points=torch.stack(layer_points[:-1]),
                          _map_target_points=points, _map_target_visible=visible, _map_closure=closure)
        return result
