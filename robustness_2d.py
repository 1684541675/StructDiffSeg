"""Deterministic image-only perturbations on the normalized evaluation grid."""
import hashlib
import math
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

LEVELS = {
    "blur": (1., 2., 3., 4.),
    "gaussian": (.025, .05, .075, .1),
    "speckle": (.1, .2, .3, .4),
}


def conditions(kinds):
    if not kinds or any(k not in LEVELS for k in kinds):
        raise ValueError("Unknown corruption")
    return [("clean", 0.)] + [(k, s) for k in dict.fromkeys(kinds) for s in LEVELS[k]]


def condition_id(kind, strength):
    return "clean" if kind == "clean" else f"{kind}_{strength:g}"


def perturb(image, kind, strength, seed, case_name):
    """CHW [0,1] float32 input. Blur sigma in grid pixels.

    Gaussian and multiplicative speckle share a noise field across RGB channels
    to preserve grayscale ultrasound. Each case/kind gets one deterministic
    standard-normal field, reused across severity levels and all models.
    No global RNG or label is used. These are synthetic corruptions.
    """
    if image.ndim != 3 or not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Expected finite normalized CHW image")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Invalid corruption strength")
    if kind == "clean":
        if strength != 0:
            raise ValueError("Clean condition must have zero strength")
        return image.clone()
    if kind not in LEVELS:
        raise ValueError("Unknown corruption")
    a = image.detach().cpu().numpy().astype(np.float32, copy=True)
    if kind == "blur":
        a = gaussian_filter(a, sigma=(0, strength, strength), mode="reflect")
    else:
        digest = hashlib.sha256(f"{seed}:{kind}:{case_name}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        z = rng.standard_normal(a.shape[1:], dtype=np.float32)[None, ...]
        if kind == "gaussian":
            a = a + strength * z
        else:
            a = a + strength * a * z
    return torch.from_numpy(np.ascontiguousarray(np.clip(a, 0, 1), dtype=np.float32))


class CorruptedDataset(Dataset):
    def __init__(self, base, kind, strength, seed):
        self.base, self.kind, self.strength, self.seed = base, kind, strength, seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        return {**sample, "image": perturb(sample["image"], self.kind, self.strength,
                                           self.seed, sample["case_name"])}


def paired_retention(full_clean, full_corrupt, off_clean, off_corrupt):
    """Difference in degradation: full change minus disabled-R change.

    HD95 uses only cases defined in all four conditions. Positive Dice/IoU
    advantage and negative HD95 advantage indicate smaller degradation.
    """
    rows = [full_clean, full_corrupt, off_clean, off_corrupt]
    ids = [r["case_name"] for r in full_clean]
    if any([r["case_name"] for r in group] != ids for group in rows):
        raise ValueError("Mismatched paired case order")
    out = {}
    for key in ("dice", "iou", "hd95_px"):
        values = []
        for a,b,c,d in zip(*rows):
            if all(r[key] is not None for r in (a,b,c,d)):
                values.append((b[key]-a[key])-(d[key]-c[key]))
        out[key+"_retention_advantage"] = float(np.mean(values)) if values else None
        out[key+"_paired_cases"] = len(values)
    return out
