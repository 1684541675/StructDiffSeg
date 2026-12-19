"""Adapter for the official King-HAW/GMS checkout; no upstream network code is vendored.

Only load the original trusted VAE checkpoint. Preserve the official scaled
latent means, unscaled posterior std perturbation, three-level deep supervision
and MONAI DiceLoss. Keep VAE parameters frozen while retaining decoder gradients
with respect to the predicted latent. The common checkpoint saves mapping only.
"""
import hashlib
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

LEVELS = ("level2", "level1", "out")
SOURCE_FILES = ("networks/latent_mapping_model.py", "networks/models/autoencoder.py",
                "networks/models/model.py", "networks/models/distributions.py",
                "configs/v2-inference-v-first-stage-VAE.yaml")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gms_assets(root, weights=None):
    root = Path(root).resolve()
    weights = (Path(weights).resolve() if weights else
               root / "SD-VAE-weights" / "768-v-ema-first-stage-VAE.ckpt")
    for rel in SOURCE_FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(root / rel)
    if not weights.is_file():
        raise FileNotFoundError(
            f"Missing official GMS VAE weights: {weights}. See upstream README.")
    return {
        "gms_root": str(root), "vae_weights": str(weights),
        "vae_sha256": sha256_file(weights),
        "gms_source_sha256": {p: sha256_file(root / p) for p in SOURCE_FILES},
    }


def _import_networks(root):
    # A private namespace allows upstream relative imports without changing
    # sys.path or shadowing this repository's modules.
    root = Path(root)
    namespace = "_structdiffseg_gms_" + hashlib.sha256(
        str(root).encode()).hexdigest()[:16]
    if namespace not in sys.modules:
        package = types.ModuleType(namespace)
        package.__path__ = [str(root / "networks")]
        package.__package__ = namespace
        sys.modules[namespace] = package
    mapping = importlib.import_module(namespace + ".latent_mapping_model")
    autoencoder = importlib.import_module(namespace + ".models.autoencoder")
    return mapping.ResAttnUNet_DS, autoencoder.AutoencoderKL


class GMSAdapter(nn.Module):
    is_gms = True

    def __init__(self, mapping, vae, scale_factor, dice_loss):
        super().__init__()
        self.mapping = mapping
        self.vae = vae.requires_grad_(False).eval()
        self.scale_factor = float(scale_factor)
        self.dice_loss = dice_loss

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        return self

    def encode(self, image):
        mean, logvar = self.vae.encode(2.0 * image - 1.0).mu_and_sigma()
        return self.scale_factor * mean, logvar

    def decode(self, latent):
        decoded = self.vae.decode(latent / self.scale_factor)
        return ((decoded.mean(dim=1, keepdim=True) + 1.0) / 2.0).clamp(0, 1)

    def probability(self, image):
        mean, _ = self.encode(image)
        return self.decode(self.mapping(mean)["out"])

    def training_losses(self, image, label, w_rec=1.0, w_dice=1.0):
        target = label[:, None].to(dtype=image.dtype)
        with torch.no_grad():
            img_mean, img_logvar = self.encode(image)
            seg_mean, _ = self.encode(target.repeat(1, 3, 1, 1))
            if np.random.uniform() > 0.5:
                # Match official GMS, including its unscaled posterior std.
                img_mean = img_mean + torch.exp(0.5 * img_logvar) * torch.randn_like(img_mean)
        output = self.mapping(img_mean)
        rec = w_rec * sum(nn.functional.mse_loss(output[k], seg_mean) for k in LEVELS)
        dice = w_dice * sum(self.dice_loss(self.decode(output[k]), target) for k in LEVELS)
        return rec + dice, rec, dice


def build_gms(assets):
    from omegaconf import OmegaConf
    from monai.losses import DiceLoss
    Mapping, VAE = _import_networks(assets["gms_root"])
    config = OmegaConf.load(str(Path(assets["gms_root"]) / SOURCE_FILES[-1]))
    stage = config.first_stage_config
    mapping = Mapping(in_channel=4, out_channels=4, num_res_blocks=2,
                      ch=32, ch_mult=(1, 2, 4, 4))
    vae = VAE(**OmegaConf.to_container(stage.params, resolve=True))
    state = torch.load(assets["vae_weights"], map_location="cpu", weights_only=False)
    vae.load_state_dict(state["state_dict"], strict=True)
    return GMSAdapter(mapping, vae, stage.scale_factor, DiceLoss())


def update_gms(batch, model, optimizer, *, w_rec, w_dice):
    device = next(model.mapping.parameters()).device
    image = batch["image"].to(device, dtype=torch.float32)
    label = batch["label"].to(device, dtype=torch.long)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, rec, dice = model.training_losses(image, label, w_rec, w_dice)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite GMS loss")
    loss.backward()
    optimizer.step()
    return {"loss_total": loss.item(), "loss_rec": rec.item(), "loss_dice": dice.item()}
