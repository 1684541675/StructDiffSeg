"""Reuse the five existing comparison architectures under the common protocol.

No model sources or legacy entry points are copied. Diff-UNet is the legacy
baseline (no SDF/GCF) with its two-loss training step. The other four use
their original CE+Dice training objective and direct logits for inference.
"""
import torch

FAMILIES = ("ours", "diffunet", "pmrnet", "spmnet", "unetrpp", "unet")
ARCHITECTURES = {"diffunet": "DiffUNet", "pmrnet": "PMRNet",
                 "spmnet": "SPM5121", "unetrpp": "UNETRPP256", "unet": "UNet"}
DIRECT_MODELS = ("pmrnet", "spmnet", "unetrpp", "unet")


def is_diffusion(family):
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family: {family}")
    return family not in DIRECT_MODELS


def validate_comparison(family, size, base_channels):
    is_diffusion(family)
    if size < 64 or size % 32:
        raise ValueError("Common protocol requires size >= 64 and divisible by 32")
    if family == "spmnet" and ((size // 16) ** 2) % 8:
        raise ValueError("SPM5121 requires (size/16)^2 divisible by 8; use 64, 128, 192, 256...")
    if family == "unet" and base_channels < 1:
        raise ValueError("U-Net base_channels must be positive")


def comparison_config(config, args):
    family = args.model
    if family == "ours":
        return config
    validate_comparison(family, args.size, args.base_channels)
    result = dict(config)
    for key in ("residual_stage", "gamma_init", "geometry_stages", "geometry_fusion",
                "final_prediction", "lambda_sdf", "sdf_radius",
                "lambda_geometry_uncertainty"):
        result.pop(key, None)
    result.update(model_family=family, architecture=ARCHITECTURES[family],
                  implementation="existing_" + family + "_v1",
                  variant="baseline" if family == "diffunet" else family)
    if family == "diffunet":
        result.update(ddim_steps=args.ddim_steps, uncer_samples=args.uncer_samples)
    else:
        result.pop("ddim_steps", None)
        result.pop("uncer_samples", None)
    if family == "unet":
        result["base_channels"] = args.base_channels
    if family == "spmnet":
        result.update(spm_patch_size=16, spm_num_heads=8, spm_hidden_size=768)
    if family == "unetrpp":
        result["model_config"] = {
            "feature_size": 16, "hidden_size": 256, "num_heads": 4,
            "depths": [3, 3, 3, 3], "dims": [32, 64, 128, 256], "do_ds": False,
        }
    return result


def build_comparison(family, size, *, seed=42, ddim_steps=3, base_channels=32):
    validate_comparison(family, size, base_channels)
    if family == "diffunet":
        from train_sdf_2d import build_model
        return build_model("baseline", ddim_steps, shared_seed=seed)
    if family == "pmrnet":
        from models.PMRNet.pmrnet import PMRNet
        return PMRNet(in_channels=3, num_classes=2)
    if family == "spmnet":
        from models.SPM5121.adapter import build_spm5121
        return build_spm5121(size)
    if family == "unetrpp":
        from models.UNETRPP256.adapter import build_unetrpp256
        return build_unetrpp256(size)
    if family == "unet":
        from models.UNet.unet import UNet
        return UNet(in_channels=3, num_classes=2, base_channels=base_channels)
    raise ValueError("Use the existing GCF builder for ours")


def direct_update(batch, model, criterion, optimizer):
    device = next(model.parameters()).device
    images = batch["image"].to(device, dtype=torch.float32)
    labels = batch["label"].to(device, dtype=torch.long)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    if logits.shape != (images.shape[0], 2, *images.shape[2:]):
        raise ValueError("Unexpected direct segmentation output shape")
    loss = criterion(logits, labels)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite segmentation loss")
    loss.backward()
    optimizer.step()
    return {"loss_total": loss.detach().item()}
