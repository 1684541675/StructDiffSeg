"""Create a tiny non-overlapping train/test split to smoke-test a training pipeline.

Reads the already prepared splits/80_20 lists. It does NOT alter those lists,
copy images or modify model hyperparameters. NEVER report smoke metrics.
Example:
  python prepare_smoke_8020_split.py --data-path ../bus
  python prepare_smoke_8020_split.py --data-path ../busi
"""
import argparse
from pathlib import Path


def read_ids(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    result = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(result) != len(set(result)) or not result:
        raise ValueError(f"Empty or duplicate sample IDs: {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--train-count", type=int, default=4)
    parser.add_argument("--test-count", type=int, default=2)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.train_count <= 0 or args.test_count <= 0:
        parser.error("train-count and test-count must be positive")
    root = args.data_path.resolve()
    source = args.source_dir.resolve() if args.source_dir else root / "splits" / "80_20"
    destination = args.out_dir.resolve() if args.out_dir else root / "splits" / "smoke_80_20"

    train = read_ids(source / "train.txt")
    test = read_ids(source / "test.txt")
    if set(train) & set(test):
        raise ValueError("Original 80:20 train and test lists overlap")
    if args.train_count > len(train) or args.test_count > len(test):
        raise ValueError("Smoke sample count exceeds source split length")
    chosen = {"train": train[:args.train_count], "test": test[:args.test_count]}
    for ids in chosen.values():
        for name in ids:
            for sub in ("images", "masks"):
                p = root / sub / f"{name}.png"
                if not p.is_file():
                    raise FileNotFoundError(p)

    contents = {destination / f"{key}.txt": "\n".join(items) + "\n"
                for key, items in chosen.items()}
    for path, text in contents.items():
        if path.exists() and path.read_text(encoding="utf-8-sig") != text:
            raise FileExistsError(f"Existing smoke split differs: {path}")
    destination.mkdir(parents=True, exist_ok=True)
    for path, text in contents.items():
        if not path.exists():
            path.write_text(text, encoding="utf-8")
    print(f"Smoke split ready: {destination}")
    print(f"Train {len(chosen['train'])}; Test {len(chosen['test'])}")
    print("Only for pipeline testing; NEVER use smoke metrics for model comparisons.")


if __name__ == "__main__":
    main()
