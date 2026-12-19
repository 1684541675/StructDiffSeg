"""Resolve a fixed target evaluation set without using target labels or TXT lists."""
import json
from pathlib import Path

from datasets.gms_protocol import PROTOCOL, make_split, split_hashes


def resolve_target(pairs, dataset, *, scope="test", manifest_path=None,
                   train_ratio=0.8, val_ratio=0.0, seed=42):
    if dataset not in ("bus", "busi") or scope not in ("test", "all"):
        raise ValueError("Expected BUS/BUSI and target scope test/all")
    if not pairs:
        raise ValueError("Empty target dataset")
    if scope == "all":
        if manifest_path is not None:
            raise ValueError("A split manifest is only used with target scope test")
        names = sorted(pairs)
        origin = "all"
        splits = None
        settings = {}
    elif manifest_path is not None:
        path = Path(manifest_path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("dataset") != dataset or manifest.get("protocol") != PROTOCOL:
            raise ValueError("Target manifest dataset/protocol mismatch")
        splits = manifest.get("splits")
        if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
            raise ValueError("Invalid target manifest splits")
        if any(not isinstance(ids, list) or any(not isinstance(x, str) for x in ids)
               for ids in splits.values()):
            raise ValueError("Invalid target manifest IDs")
        ids = splits["train"] + splits["val"] + splits["test"]
        if not splits["train"] or not splits["test"] or len(ids) != len(set(ids)) or set(ids) != set(pairs):
            raise ValueError("Target manifest overlap, empty split, or case mismatch")
        if split_hashes(splits) != manifest.get("split_sha256"):
            raise ValueError("Target manifest hash mismatch")
        names = splits["test"]
        origin = "manifest"
        settings = {"manifest_path": str(path.resolve())}
    else:
        splits = make_split(pairs, dataset, train_ratio, val_ratio, seed, "random")
        names = splits["test"]
        origin = "generated"
        settings = {"train_ratio": train_ratio, "val_ratio": val_ratio, "split_seed": seed}
    record = {
        "protocol": PROTOCOL, "dataset": dataset, "scope": scope, "origin": origin,
        "settings": settings, "evaluation_case_ids": names,
        "evaluation_case_sha256": split_hashes({"evaluation": names})["evaluation"],
        "splits": splits, "split_sha256": split_hashes(splits) if splits is not None else None,
    }
    return names, record
