"""Unified continuous-geometry conditioning for the diffusion denoiser.

Only stages 2 and 3 receive explicit geometry. Neither the original shallow
concatenation transforms nor the bottleneck affinity fusion are retained.
The geometry decoder supplies a predicted SDF and its spatial log-variance;
the latter controls the entire geometry update at each selected scale.

This is an opt-in research architecture, not a change to legacy variants.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .gcf import GeometryConditionedFusion


class ReliableGeometryInteraction(nn.Module):
    """F' = F + gamma * sigmoid(-s) * gate(F, H, t) * H.

    H = phi([geometry_feature, resized_predicted_SDF]).
    s is a predicted geometry log-variance, not segmentation MC entropy.
    """

    def __init__(self, channels, *, time_dim=32, gamma_init=0.1):
        super().__init__()
        self.geometry_projection = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(channels, affine=True),
            nn.GELU(),
        )
        self.gate_conv = nn.Conv2d(2 * channels, channels, kernel_size=1)
        self.time_projection = nn.Linear(time_dim, channels)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, denoise_feature, geometry_feature, sdf_and_logvar, time_embedding):
        if denoise_feature.ndim != 4 or geometry_feature.ndim != 4:
            raise ValueError("Expected BCHW denoising and geometry features")
        if sdf_and_logvar.ndim != 4 or sdf_and_logvar.shape[1] != 2:
            raise ValueError("Condition must contain [predicted SDF, predicted log-variance]")
        batch, channels, height, width = denoise_feature.shape
        geometry_feature = GeometryConditionedFusion._expand_batch(
            geometry_feature, batch, "geometry feature"
        )
        sdf_and_logvar = GeometryConditionedFusion._expand_batch(
            sdf_and_logvar, batch, "SDF and log-variance"
        )
        if geometry_feature.shape != denoise_feature.shape:
            raise ValueError("Geometry and denoising feature shapes must match")
        if time_embedding.ndim != 2 or time_embedding.shape[0] != batch:
            raise ValueError("Diffusion time embedding batch mismatch")

        sdf = F.interpolate(sdf_and_logvar[:, :1], size=(height, width),
                            mode="bilinear", align_corners=False)
        logvar = F.interpolate(sdf_and_logvar[:, 1:2], size=(height, width),
                               mode="bilinear", align_corners=False)
        geometry = self.geometry_projection(
            torch.cat((geometry_feature, sdf.to(geometry_feature.dtype)), dim=1)
        )
        time_bias = self.time_projection(time_embedding).unsqueeze(-1).unsqueeze(-1)
        gate = torch.sigmoid(
            self.gate_conv(torch.cat((denoise_feature, geometry), dim=1)) + time_bias
        )
        reliability = torch.sigmoid(-logvar.to(dtype=geometry.dtype))
        return denoise_feature + self.gamma * reliability * gate * geometry


class ReliableGeometryEncoder(nn.Module):
    """Geometry enters denoising only through reliable interactions at two scales.

    Adopt the initialized convolutional stages from the original backbone.
    Deliberately do NOT register its original 1x1 MBA transforms or affinity
    fusion; they would create geometry paths that bypass reliability weighting.
    """

    def __init__(self, original, *, geometry_stages=(2, 3)):
        super().__init__()
        if original.gcf is not None or not original.bta:
            raise ValueError("Expected the initialized legacy BTA encoder without GCF")
        chosen = tuple(geometry_stages)
        if (not chosen or len(set(chosen)) != len(chosen)
                or any(i < 0 or i >= len(original.stages) - 1 for i in chosen)):
            raise ValueError("Geometry stages must be distinct non-bottleneck stages")
        self.stages = original.stages
        self.geometry_stages = chosen
        self.conditioning = nn.ModuleDict({
            str(i): ReliableGeometryInteraction(original.output_channels[i])
            for i in chosen
        })
        self.output_channels = original.output_channels
        self.strides = original.strides
        self.return_skips = original.return_skips

    def forward(self, x, temb, embeddings=None, sdf=None):
        if embeddings is None or sdf is None:
            raise ValueError("Geometry features and predicted SDF/log-variance required")
        if len(embeddings) != len(self.stages):
            raise ValueError("Expected one geometry skip feature for each encoder stage")
        skips = []
        for index, layer in enumerate(self.stages):
            x = layer([x, temb])
            if index in self.geometry_stages:
                x = self.conditioning[str(index)](
                    x, embeddings[index], sdf, temb
                )
            skips.append(x)
        return skips if self.return_skips else skips[-1]
