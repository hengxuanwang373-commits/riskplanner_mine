import timm
import torch
from torch import nn
from torch.nn import functional as F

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
        sampled = F.grid_sample(image, grid.flatten(0, 1).to(image.dtype),
                                padding_mode="border", align_corners=False)
        sampled = sampled.reshape(batch, cameras, -1, cells, heights).permute(0, 3, 1, 4, 2)
        tokens = (sampled + embedding.to(sampled.dtype)).flatten(2, 3).flatten(0, 1)
        mask = valid.permute(0, 2, 1, 3).flatten(2).flatten(0, 1)
        tokens = torch.cat((tokens, self.unobserved.to(tokens.dtype).expand(len(tokens), -1, -1)), dim=1)
        mask = torch.cat((mask, ~mask.any(dim=1, keepdim=True)), dim=1)
        q = query.flatten(0, 1).unsqueeze(1)
        cross, _ = self.attention(q, tokens, tokens, key_padding_mask=~mask, need_weights=False)
        fused = self.norm(q + cross)
        return self.output_norm(fused + self.ffn(fused)).reshape(batch, cells, -1)


class SurroundTransFuserBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_encoder = timm.create_model("resnet34", features_only=True, pretrained=False,
                                               out_indices=(1, 2, 3, 4))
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
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)
        xmin, ymin, xmax, ymax = config.bev_bounds
        for index, (image_channels, size) in enumerate(zip(channels, self.resolutions)):
            unit = (torch.arange(size) + .5) / size
            x, y, z = torch.meshgrid(xmin + unit * (xmax - xmin), ymin + unit * (ymax - ymin),
                                      heights, indexing="ij")
            self.register_buffer(f"reference_{index}", torch.stack((x, y, z), -1).reshape(-1, 3),
                                 persistent=False)
            self.latent.append(nn.Parameter(torch.randn(1, 1, width) * .02))
            self.position.append(nn.Parameter(torch.randn(1, size * size, width) * .02))
            self.fusion.append(GeometricFusion(image_channels, width, config.tf_num_head))
            self.smooth.append(nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width),
                                             nn.GELU()))
        self.shape_report = {}
        stage = config.train_image_from
        for name, module in self.image_encoder.named_children():
            trainable = stage == "all" or (stage in ("layer3", "layer4") and name in ("layer3", "layer4")
                                           and name >= stage)
            module.requires_grad_(trainable)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        for module in self.image_encoder.children():
            if not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()
        return self

    def forward(self, features):
        images = features["images"]
        batch, cameras = images.shape[:2]
        image = (images.flatten(0, 1).float() / 255 - self.mean) / self.std
        if not features["camera_valid_mask"].all():
            # Exclude missing views from the shared encoder, including BatchNorm statistics.
            mask = features["camera_valid_mask"].flatten()
            stages = [stage.new_zeros((len(mask), *stage.shape[1:])).index_copy(
                0, mask.nonzero().flatten(), stage
            ) for stage in self.image_encoder(image[mask])]
        else:
            stages = self.image_encoder(image)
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
