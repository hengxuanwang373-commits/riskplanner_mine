from contextlib import contextmanager, nullcontext

import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import ResNet34_Weights

from .camera_geometry import project


class GeometricFusion(nn.Module):
    """Attend across calibrated camera/height samples for each BEV cell."""

    def __init__(self, image_channels, width, heads):
        super().__init__()
        self.image_proj = nn.Conv2d(image_channels, width, 1)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.output_norm = nn.LayerNorm(width)
        self.unobserved = nn.Parameter(torch.zeros(1, 1, width))

    def forward(self, image, query, pixels, valid, embedding, stride):
        batch, cameras, cells, heights, _ = pixels.shape
        image = self.image_proj(image)
        height, width = image.shape[-2:]
        size = pixels.new_tensor((width, height))
        # ResNet's symmetric padding keeps the first feature center at input pixel zero.
        grid = 2 * (pixels / stride + .5) / size - 1
        # Keep projected coordinates in FP32 under BF16 mixed precision.
        with torch.autocast(device_type=image.device.type, enabled=False):
            sampled = F.grid_sample(image.float(), grid.flatten(0, 1),
                                    padding_mode="border", align_corners=False).to(image.dtype)
        sampled = sampled.reshape(batch, cameras, -1, cells, heights).permute(0, 3, 1, 4, 2)
        tokens = (sampled + embedding.to(sampled.dtype)).flatten(2, 3).flatten(0, 1)
        mask = valid.permute(0, 2, 1, 3).flatten(2).flatten(0, 1)
        tokens = torch.cat((tokens, self.unobserved.to(tokens.dtype).expand(len(tokens), -1, -1)), dim=1)
        mask = torch.cat((mask, ~mask.any(dim=1, keepdim=True)), dim=1)
        q = query.flatten(0, 1).unsqueeze(1)
        # Each flattened BEV cell attends independently. Split the batch axis
        # to stay below the CUDA attention grid limit at large image batches.
        chunk_size = 32768
        attended = [
            self.attention(queries, values, values, key_padding_mask=~valid, need_weights=False)[0]
            for queries, values, valid in zip(q.split(chunk_size), tokens.split(chunk_size), mask.split(chunk_size))
        ]
        cross = attended[0] if len(attended) == 1 else torch.cat(attended, dim=0)
        fused = self.norm(q + cross)
        return self.output_norm(fused + self.ffn(fused)).reshape(batch, cells, -1)


class SurroundTransFuserBackbone(nn.Module):
    def __init__(self, config, *, initialize_image=True):
        super().__init__()
        self.image_encoder = timm.create_model("resnet34", features_only=True, pretrained=False,
                                               out_indices=(1, 2, 3, 4))
        weights = ResNet34_Weights.IMAGENET1K_V1
        if initialize_image and config.image_init_mode == "imagenet":
            state = weights.get_state_dict(progress=True, check_hash=True)
            for key in ("fc.weight", "fc.bias"):
                state.pop(key)
            self.image_encoder.load_state_dict(state, strict=True)
        normalization = weights.transforms()
        self.backbone_grad_checkpointing = config.backbone_grad_checkpointing
        channels = self.image_encoder.feature_info.channels()
        self.strides = self.image_encoder.feature_info.reduction()
        self.resolutions = (64, 32, 16, 8)
        width = config.bev_features_channels
        heights = torch.tensor((0., .5, 1.5))
        self.camera_embedding = nn.Parameter(torch.randn(len(config.camera_names), 1, width) * .02)
        self.height_embedding = nn.Parameter(torch.randn(len(heights), width) * .02)
        self.latent = nn.ParameterList()
        self.position = nn.ParameterList()
        self.fusion = nn.ModuleList()
        self.smooth = nn.ModuleList()
        self.register_buffer("mean", torch.tensor(normalization.mean)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(normalization.std)[None, :, None, None], persistent=False)
        xmin, ymin, xmax, ymax = config.bev_bounds
        for index, (image_channels, size) in enumerate(zip(channels, self.resolutions)):
            unit = (torch.arange(size) + .5) / size
            x, y, z = torch.meshgrid(xmin + unit * (xmax - xmin), ymin + unit * (ymax - ymin),
                                      heights, indexing="ij")
            self.register_buffer(f"reference_{index}", torch.stack((x, y, z), -1).reshape(-1, 3),
                                 persistent=False)
            self.latent.append(nn.Parameter(torch.randn(1, 1, width) * .02))
            self.position.append(nn.Parameter(torch.randn(1, size * size, width) * .02))
            self.fusion.append(GeometricFusion(image_channels, width, config.fusion_num_heads))
            self.smooth.append(nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width),
                                             nn.GELU()))
        self.shape_report = {}

    @contextmanager
    def _batch_norm_recompute(self):
        # Recompute in training mode with temporary buffers so BN updates only once.
        buffers = []
        for module in self.image_encoder.modules():
            if isinstance(module, nn.BatchNorm2d) and module.training and module.track_running_stats:
                for name in ("running_mean", "running_var", "num_batches_tracked"):
                    original = getattr(module, name)
                    buffers.append((module, name, original))
                    setattr(module, name, original.clone())
        try:
            yield
        finally:
            for module, name, original in buffers:
                setattr(module, name, original)

    def _encode_images(self, image):
        if self.backbone_grad_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(self.image_encoder, image, use_reentrant=False,
                              context_fn=lambda: (nullcontext(), self._batch_norm_recompute()))
        return self.image_encoder(image)

    def forward(self, features):
        images = features["images"]
        batch, cameras = images.shape[:2]
        image = (images.flatten(0, 1).float() / 255 - self.mean) / self.std
        if not features["camera_valid_mask"].all():
            # Exclude missing views from the shared encoder, including BatchNorm statistics.
            mask = features["camera_valid_mask"].flatten()
            stages = [stage.new_zeros((len(mask), *stage.shape[1:])).index_copy(
                0, mask.nonzero().flatten(), stage
            ) for stage in self._encode_images(image[mask])]
        else:
            stages = self._encode_images(image)
        embedding = self.camera_embedding + self.height_embedding
        bev = None
        pyramid = []
        for index in reversed(range(len(stages))):
            size = self.resolutions[index]
            reference = getattr(self, f"reference_{index}")
            pixels, valid = project(reference.unsqueeze(0).expand(batch, -1, -1), features)
            pixels = pixels.unflatten(2, (size * size, -1))
            valid = valid.unflatten(2, (size * size, -1))
            query = (self.latent[index] + self.position[index]).expand(batch, -1, -1)
            if bev is not None:
                upsampled = F.interpolate(bev, (size, size), mode="bilinear", align_corners=False)
                query = query + upsampled.flatten(2).transpose(1, 2)
            fused = self.fusion[index](stages[index], query, pixels, valid, embedding, self.strides[index])
            bev = self.smooth[index](fused.transpose(1, 2).reshape(batch, -1, size, size))
            pyramid.append(list(bev.shape))
        self.shape_report = {
            "camera_input": list(images.shape),
            "image_features": [[batch, cameras, *stage.shape[1:]] for stage in stages],
            "bev_pyramid_coarse_to_fine": pyramid,
            "bev_feature": list(bev.shape),
        }
        return bev
