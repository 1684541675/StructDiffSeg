"""Build reproducible BUS/BUSI 80:20 train/test lists from existing 70:10:20 lists.

The original test list is kept unchanged; old train and val are merged.
No images or masks are copied. This utility never changes the source lists.

Usage:
  python prepare_8020_split.py --data-path "D:/code/Python/MedSeg/bus"\n  python prepare_8020_split.py --data-path "D:/code/Python/MedSeg/busi"
"""
import argparse
from pathlib import Path


def read_ids(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    names = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Empty or duplicated IDs: {path}")
    for name in names:
        if name in (".", "..") or any(c in name for c in "/\\:"):
            raise ValueError(f"Expected plain sample ID, got {name!r} in {path}")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.data_path.resolve()
    old_train = read_ids(root / "train.txt")
    old_val = read_ids(root / "val.txt")
    test = read_ids(root / "test.txt")
    sets = {"train": set(old_train), "val": set(old_val), "test": set(test)}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise ValueError(f"Overlapping original {a}/{b}: {sorted(overlap)[:5]}")
    combined_train = old_train + old_val
    for name in combined_train + test:
        for folder in ("images", "masks"):
            image_file = root / folder / (name + ".png")
            if not image_file.is_file():
                raise FileNotFoundError(image_file)

    out = args.out_dir.resolve() if args.out_dir else root / "splits" / "80_20"
    new_files = {
        out / "train.txt": "\n".join(combined_train) + "\n",
        out / "test.txt": "\n".join(test) + "\n",
    }
    # Existing splits are never overwritten silently.
    for target, content in new_files.items():
        if target.exists() and target.read_text(encoding="utf-8-sig") != content:
            raise FileExistsError(f"Existing different split; refusing to overwrite: {target}")
    out.mkdir(parents=True, exist_ok=True)
    for target, content in new_files.items():
        if not target.exists():
            target.write_text(content, encoding="utf-8")
    print(f"Saved 80:20 split: {out}")
    print(f"Train: {len(combined_train)} (old train {len(old_train)} + val {len(old_val)})")
    print(f"Test: {len(test)} (identical IDs and order to original test.txt)")
    print(f"Total: {len(combined_train) + len(test)}")
    print("No source lists, images or masks were modified.")


if __name__ == "__main__":
    main()
