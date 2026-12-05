"""Data-split identity and overlap checks for 2D experiments.

The existing three-way protocol uses train/val/test lists. A separate
exploratory two-way protocol uses train/test and selects a checkpoint on test.
Both protocols keep raw-list SHA256 fingerprints in checkpoints.
"""
import hashlib
from pathlib import Path


def split_hashes_for_protocol(root, list_dir=None, selection_split="val"):
    if selection_split not in ("val", "test"):
        raise ValueError("selection_split must be 'val' or 'test'")
    directory = Path(list_dir) if list_dir is not None else Path(root)
    splits_to_check = (
        ("train", "val", "test") if selection_split == "val"
        else ("train", "test")
    )
    hashes, ids_by_split = {}, {}
    for split in splits_to_check:
        path = directory / f"{split}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Split file not found: {path}")
        raw = path.read_bytes()
        names = [
            value.strip()
            for value in raw.decode("utf-8-sig").splitlines()
            if value.strip()
        ]
        if not names:
            raise ValueError(f"Empty split: {path}")
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate sample IDs in: {path}")
        for name in names:
            if name in (".", "..") or any(c in name for c in "/\\:"):
                raise ValueError(f"Invalid sample ID {name!r} in {path}")
        hashes[split] = hashlib.sha256(raw).hexdigest()
        ids_by_split[split] = set(names)
    for i, a in enumerate(splits_to_check):
        for b in splits_to_check[i + 1:]:
            overlap = ids_by_split[a] & ids_by_split[b]
            if overlap:
                raise ValueError(
                    f"Overlapping {a}/{b} split IDs: {sorted(overlap)[:5]}"
                )
    return hashes


def checkpoint_split_hashes_match(expected_hashes, root, list_dir=None,
                                  selection_split="val"):
    """Compare against legacy checkpoint hashes, ignoring ONLY line endings.

    Checkpoint files historically store SHA256 of raw train/val/test TXT bytes.
    Windows writes CRLF, Linux usually LF. Preserve those old hashes and
    reject any substantive file-content difference. Duplicate/overlap checks
    are still performed by split_hashes_for_protocol before comparing.
    """
    actual = split_hashes_for_protocol(root, list_dir, selection_split)
    if actual == expected_hashes:
        return True
    if not isinstance(expected_hashes, dict) or actual.keys() != expected_hashes.keys():
        return False

    directory = Path(list_dir) if list_dir is not None else Path(root)
    for split, expected in expected_hashes.items():
        raw = (directory / f"{split}.txt").read_bytes()
        # Normalize only CRLF to LF; retain exact IDs, order, whitespace
        # other than line-ending bytes, BOM and final-newline presence.
        lf = raw.replace(b"\r\n", b"\n")
        crlf = lf.replace(b"\n", b"\r\n")
        possible = {
            hashlib.sha256(lf).hexdigest(),
            hashlib.sha256(crlf).hexdigest(),
        }
        if expected not in possible:
            return False
    return True
