"""Inference-time interventions for a trained reliable_geometry checkpoint.

No architecture, checkpoint, optimizer or training objective is modified.
Run the full reference with the original forward; intervention hooks are
installed only inside a context and removed even if evaluation fails.
"""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = {
    "full": "Unmodified diffusion-only output",
    "no_cgr": "Zero explicit predicted SDF input to geometry projection; keep features and logvar",
    "no_sgi": "Set interaction gate A=1; keep geometry projection and reliability",
    "no_rgm": "Set reliability R=1; keep SGI and learned gamma",
    "no_time": "Remove entire explicit SGI time projection output including bias",
    "exp_rgm": "Replace sigmoid(-U) with exp(-U), without additional clipping",
    "non_residual": "Return gamma*R*A*H instead of F+gamma*R*A*H",
    "stage2_only": "Keep existing encoder index 2 injection; disable index 3",
    "stage3_only": "Keep existing encoder index 3 injection; disable index 2",
    "no_rgi": "Bypass both existing geometry injection modules",
    "aux_only": "Use trained geometry auxiliary segmentation logits; no DDIM",
    "sdf_only": "Use trained SDF head; foreground iff predicted SDF > 0; no DDIM",
}


def _expand(feature, batch):
    if feature.shape[0] == batch:
        return feature
    if feature.shape[0] <= 0 or batch % feature.shape[0]:
        raise ValueError("Incompatible geometry batch")
    return feature.repeat(batch // feature.shape[0], 1, 1, 1)


def interaction_forward(module, args, variant):
    """Match ReliableGeometryInteraction.forward, changing one operation."""
    x, g, condition, temb = args
    batch, channels, height, width = x.shape
    g = _expand(g, batch)
    condition = _expand(condition, batch)
    if g.shape != x.shape or condition.shape[1] != 2 or temb.shape[0] != batch:
        raise ValueError("Unexpected reliable geometry inputs")
    sdf = F.interpolate(condition[:, :1], size=(height, width),
                        mode="bilinear", align_corners=False)
    logvar = F.interpolate(condition[:, 1:2], size=(height, width),
                           mode="bilinear", align_corners=False)
    if variant == "no_cgr":
        sdf = torch.zeros_like(sdf)
    h = module.geometry_projection(torch.cat((g, sdf.to(g.dtype)), dim=1))
    if variant == "no_sgi":
        gate = torch.ones_like(h)
    else:
        logits = module.gate_conv(torch.cat((x, h), dim=1))
        if variant != "no_time":
            logits = logits + module.time_projection(temb).unsqueeze(-1).unsqueeze(-1)
        gate = torch.sigmoid(logits)
    if variant == "no_rgm":
        reliability = torch.ones_like(logvar, dtype=h.dtype)
    elif variant == "exp_rgm":
        reliability = torch.exp(-logvar.to(dtype=h.dtype))
    else:
        reliability = torch.sigmoid(-logvar.to(dtype=h.dtype))
    update = module.gamma * reliability * gate * h
    return update if variant == "non_residual" else x + update


class PredictionOutlet(nn.Module):
    def __init__(self, model, variant):
        super().__init__()
        self.model = model
        self.variant = variant

    def forward(self, image, ddim=True):
        if self.variant == "aux_only":
            logits, _ = self.model.edge_model(image)
            return logits
        if self.variant == "sdf_only":
            _, _, sdf = self.model.edge_model(image, return_sdf=True)
            # Surrogate logits only for the shared hard argmax evaluation.
            # Do not interpret their softmax as a calibrated probability.
            return torch.cat((-sdf, sdf), dim=1)
        return self.model(image, ddim=ddim)


@contextmanager
def intervention(model, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    from models.DiffUNet3201.diffunet.reliable_geometry import (
        ReliableGeometryEncoder, ReliableGeometryInteraction,
    )
    encoder = model.denoise_model.encoder
    if (not isinstance(encoder, ReliableGeometryEncoder)
            or tuple(encoder.geometry_stages) != (2, 3)
            or set(encoder.conditioning.keys()) != {"2", "3"}
            or not all(isinstance(m, ReliableGeometryInteraction)
                       for m in encoder.conditioning.values())
            or not getattr(model, "diffusion_only_output", False)):
        raise ValueError("Expected trained reliable_geometry_v1 with stages 2 and 3")
    handles = []
    try:
        if variant in ("stage2_only", "stage3_only", "no_rgi"):
            disabled = {"stage2_only": ("3",), "stage3_only": ("2",),
                        "no_rgi": ("2", "3")}[variant]
            for stage in disabled:
                handles.append(encoder.conditioning[stage].register_forward_hook(
                    lambda module, args, output: args[0]))
        elif variant not in ("full", "aux_only", "sdf_only"):
            # Temporarily replace the forward implementation (rather than
            # executing it twice with a forward hook). No parameters change.
            from unittest.mock import patch
            from contextlib import ExitStack
            with ExitStack() as stack:
                for module in encoder.conditioning.values():
                    stack.enter_context(patch.object(
                        module, "forward",
                        lambda *args, _module=module: interaction_forward(_module, args, variant)))
                yield model
            return
        if variant in ("aux_only", "sdf_only"):
            yield PredictionOutlet(model, variant)
        else:
            yield model
    finally:
        for handle in handles:
            handle.remove()
