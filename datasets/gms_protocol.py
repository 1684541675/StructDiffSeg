"""GMS-inspired 2D preprocessing with code-owned, reproducible splits.

Only root/images and root/masks are read; no split files or PNGs are written.
Spatial augmentation follows King-HAW/GMS data/image_dataset.py. Albumentations
2.x is used with explicit interpolation/border settings. Binary mask handling
is adapted for BUS/BUSI and GlaS instance labels. Optional eager RAM caching
keeps training inputs at original resolution and caches deterministic evaluation
outputs without changing augmentation or SDF semantics.
"""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PROTOCOL = "gms_style_v1"
DATASETS = ("bus", "busi", "glas")


def scan_pairs(root):
    root = Path(root)
    def scan(folder):
        directory = root / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        files = {}
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            if path.stem in files:
                raise ValueError(f"Duplicate sample ID: {path.stem} in {directory}")
            files[path.stem] = path
        if not files:
            raise ValueError(f"No PNG files in {directory}")
        return files
    images, masks = scan("images"), scan("masks")
    if images.keys() != masks.keys():
        raise ValueError(f"Unpaired PNGs: image-only={sorted(images.keys()-masks.keys())[:10]}, "
                         f"mask-only={sorted(masks.keys()-images.keys())[:10]}")
    return {name: (images[name], masks[name]) for name in sorted(images)}


def make_split(pairs, dataset, train_ratio=0.8, val_ratio=0.0, seed=42,
               policy="random"):
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("Require 0 < train_ratio < 1, val_ratio >= 0, sum < 1")
    if not 0 <= seed < 2**32:
        raise ValueError("split seed must fit uint32")
    names = sorted(pairs)
    rng = random.Random(seed)
    if policy == "glas-official":
        if dataset != "glas":
            raise ValueError("glas-official is only valid for GlaS")
        train = [x for x in names if x.lower().startswith("train_")]
        test = [x for x in names if x.lower().startswith(("testa_", "testb_"))]
        if len(train) != 85 or len(test) != 80 or len(names) != 165:
            raise ValueError("Expected official GlaS 85 train_ and 80 testA_/testB_ IDs")
        # val_ratio refers to all cases, carved only from official training.
        rng.shuffle(train)
        n_val = round(len(names) * val_ratio)
        if n_val >= len(train):
            raise ValueError("Too many validation samples")
        val, train = train[:n_val], train[n_val:]
    elif policy == "random":
        rng.shuffle(names)
        n_train = round(len(names) * train_ratio)
        n_val = round(len(names) * val_ratio)
        train = names[:n_train]
        val = names[n_train:n_train+n_val]
        test = names[n_train+n_val:]
    else:
        raise ValueError(f"Unknown split policy: {policy}")
    if not train or not test or (val_ratio > 0 and not val):
        raise ValueError("Empty requested split")
    splits = {"train": train, "val": val, "test": test}
    combined = train + val + test
    if len(combined) != len(set(combined)) or set(combined) != set(pairs):
        raise ValueError("Split overlap or incomplete coverage")
    return splits


def split_hashes(splits):
    return {key: hashlib.sha256(json.dumps(ids, ensure_ascii=False,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()
            for key, ids in splits.items()}


def read_pair(pair, dataset):
    image_path, mask_path = pair
    with Image.open(image_path) as source:
        image = np.array(source.convert("RGB"))
    with Image.open(mask_path) as source:
        raw = np.array(source)
    if raw.ndim == 3 and raw.shape[2] in (3, 4):
        rgb = raw[..., :3]
        if not np.all(rgb == rgb[..., :1]):
            raise ValueError(f"Non-identical RGB mask channels: {mask_path}")
        raw = rgb[..., 0]
    if raw.ndim != 2 or raw.shape != image.shape[:2]:
        raise ValueError(f"Image/mask size or dimensionality mismatch: {pair}")
    if raw.dtype.kind not in "buif" or not np.isfinite(raw).all() or raw.min() < 0:
        raise ValueError(f"Invalid mask values: {mask_path}")
    if dataset == "glas":
        mask = raw > 0  # merge gland instance IDs
    elif raw.max() <= 1:
        mask = raw >= 0.5
    else:
        if raw.max() > 255:
            raise ValueError(f"Unexpected BUS/BUSI mask range: {mask_path}")
        mask = raw >= 128
    return image, mask.astype(np.uint8)


def make_transforms(size, augment):
    import albumentations as A
    import cv2
    if not A.__version__.startswith("2."):
        raise RuntimeError("Install Albumentations 2.x; see requirements-gms-protocol.txt")
    ops = []
    if augment:
        ops.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, p=0.2),
            A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.1, rotate_limit=20,
                               interpolation=cv2.INTER_LINEAR,
                               mask_interpolation=cv2.INTER_NEAREST,
                               border_mode=cv2.BORDER_REFLECT_101, p=0.4),
        ])
    ops.append(A.Resize(size, size, interpolation=cv2.INTER_LINEAR,
                        mask_interpolation=cv2.INTER_NEAREST, p=1.0))
    return A.Compose(ops)


class GMSProtocolDataset(Dataset):
    """Cache raw uint8 training pairs or fully preprocessed evaluation pairs.

    Cache lifetime is one dataset instance. Recreate it when source PNGs change.
    Spawned DataLoader workers may each hold their own cache copy.
    """

    def __init__(self, pairs, names, dataset, size, augment=False, cache_mode="ram"):
        if cache_mode not in ("ram", "none"):
            raise ValueError("cache_mode must be ram or none")
        self.pairs = pairs
        self.names = list(names)
        self.dataset = dataset
        self.augment = bool(augment)
        self.cache_mode = cache_mode
        self.transform = make_transforms(size, self.augment)
        self._cache = None
        self.cache_nbytes = 0
        if cache_mode == "ram":
            cache = []
            for name in self.names:
                image, mask = read_pair(self.pairs[name], self.dataset)
                if not self.augment:
                    image, mask = self._prepare(image, mask)
                image.setflags(write=False)
                mask.setflags(write=False)
                cache.append((image, mask))
                self.cache_nbytes += image.nbytes + mask.nbytes
            self._cache = tuple(cache)

    def __len__(self):
        return len(self.names)

    def _prepare(self, image, mask):
        # Match the uncached preprocessing exactly; train geometry is augmented
        # at original resolution, before resize. Protect cached masks from
        # possible in-place transforms. Normalization makes a fresh RGB array.
        image = image.astype(np.float32) / 255.0
        if self.augment:
            self.transform.set_random_seed(int(np.random.randint(0, 2**32, dtype=np.uint32)))
            mask = mask.copy()
        sample = self.transform(image=image, mask=mask)
        return (
            np.ascontiguousarray(sample["image"].transpose(2, 0, 1), dtype=np.float32),
            np.ascontiguousarray(sample["mask"] > 0, dtype=np.uint8),
        )

    def __getitem__(self, index):
        name = self.names[index]
        if self._cache is None:
            image, mask = self._prepare(*read_pair(self.pairs[name], self.dataset))
        elif self.augment:
            image, mask = self._prepare(*self._cache[index])
        else:
            image, mask = self._cache[index]
        # Return fresh writable tensors, even for deterministic cached samples.
        # Do not quantize normalized evaluation RGB: interpolation is float32.
        return {
            "image": torch.from_numpy(np.array(image, dtype=np.float32, order="C", copy=True)),
            "label": torch.from_numpy(np.array(mask, dtype=np.int64, order="C", copy=True)),
            "case_name": name,
        }
