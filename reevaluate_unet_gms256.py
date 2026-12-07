"""Recalculate saved StructDiffSeg / U-Net masks with GMS 256x256 metrics.

No torch, checkpoint, GPU, or new model inference is needed.

This reproduces the custom gms_test_metrics.py metric definitions:
- Predict and GT binary masks at exactly 256x256 (nearest-neighbor resize).
- DSC=2TP/(2TP+FP+FN), IoU=TP/(TP+FP+FN).
  If both masks are empty, DSC=IoU=1.
- HD95: 8-connected 3x3 erosion boundary, concatenated symmetric Euclidean
  surface-to-surface distances, 95th percentile. Either empty -> NaN.
- Dataset means computed per case; undefined HD95 excluded from its mean.

Examples (working directory: StructDiffSeg):
  python reevaluate_unet_gms256.py --results-dir runs/bus_unet_8020_cached/test_results --dataset bus --data-path ../bus
  python reevaluate_unet_gms256.py --results-dir runs/bus_unet_8020_cached/cross_domain_busi_test --dataset busi --data-path ../busi

--data-path is recommended: use original GT and GMS mask encoding rules.
Without it, the script reads saved *_gt.png produced by U-Net.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

SIZE = (256, 256)
NEAREST = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
EXTRAS = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")


def file_by_stem(directory: Path, name: str) -> Path:
    hits = [directory / (name + ext) for ext in EXTRAS if (directory / (name + ext)).is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one mask for '{name}' in {directory}; found {hits}")
    return hits[0]


def load_binary(path: Path, *, dataset=None, gt=False):
    """GMS-equivalent image-to-binary conversion before 256x256 resize."""
    with Image.open(path) as image:
        if gt and dataset == "glas":
            if image.mode in ("P", "L", "I", "I;16", "1"):
                raw = np.asarray(image)
            else:
                raw = np.asarray(image.convert("L"))
            binary = raw > 0
        else:
            raw = np.asarray(image.convert("L"))
            if gt:
                binary = raw > 0 if raw.max() <= 1 else raw >= 128
            else:
                binary = raw >= 128
    pre_resized = Image.fromarray(binary.astype(np.uint8) * 255, mode="L")
    return np.asarray(pre_resized.resize(SIZE, resample=NEAREST)) > 0


def hd95_gms(pred, gt):
    if not pred.any() or not gt.any():
        return float("nan")
    structure = np.ones((3, 3), dtype=bool)
    pred_surface = pred ^ binary_erosion(pred, structure=structure, border_value=0)
    gt_surface = gt ^ binary_erosion(gt, structure=structure, border_value=0)
    to_gt = distance_transform_edt(~gt_surface)
    to_pred = distance_transform_edt(~pred_surface)
    distances = np.concatenate((to_gt[pred_surface], to_pred[gt_surface]))
    return float(np.percentile(distances, 95))


def case_metrics(pred, gt):
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    den_dsc = 2 * tp + fp + fn
    den_iou = tp + fp + fn
    return {
        "DSC": float(2 * tp / den_dsc if den_dsc else 1.0),
        "IoU": float(tp / den_iou if den_iou else 1.0),
        "HD95_px_256": hd95_gms(pred, gt),
        "GT_fg_pct": float(gt.mean() * 100),
        "Pred_fg_pct": float(pred.mean() * 100),
    }


def names_and_files(directory):
    source_csv = directory / "metrics.csv"
    if source_csv.exists():
        with source_csv.open("r", newline="", encoding="utf-8-sig") as fp:
            records = list(csv.DictReader(fp))
        if not records:
            raise ValueError(f"Empty source CSV: {source_csv}")
        required = {"case_name", "prediction_png", "gt_png"}
        if not required.issubset(records[0]):
            raise ValueError(f"Expected {sorted(required)} in {source_csv}, got {sorted(records[0])}")
        result = [(r["case_name"], directory / r["prediction_png"], directory / r["gt_png"])
                  for r in records]
    else:
        preds = sorted(directory.glob("*_pred.png"))
        result = []
        for pred in preds:
            stem = pred.name[:-len("_pred.png")]
            gt = directory / f"{stem}_gt.png"
            # U-Net stems usually look like 000_benign_1; avoid guessing an
            # ID without metrics.csv, which uniquely maps file to case_name.
            raise FileNotFoundError(
                f"{source_csv} is required to map U-Net's prefixed PNG filenames to case IDs. "
                f"Found {pred.name}; please retain metrics.csv."
            )
        raise FileNotFoundError(f"Missing {source_csv} in {directory}")

    names = [name for name, _, _ in result]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate case_name values in metrics.csv")
    for name, pred, gt in result:
        if not pred.is_file():
            raise FileNotFoundError(f"Prediction PNG missing for {name}: {pred}")
        if not gt.is_file():
            raise FileNotFoundError(f"GT PNG missing for {name}: {gt}")
    return result


def main():
    p = argparse.ArgumentParser(description="Recompute U-Net PNG metrics using the GMS 256 evaluation protocol")
    p.add_argument("--results-dir", type=Path, required=True,
                   help="U-Net result folder containing metrics.csv and *_pred.png")
    p.add_argument("--dataset", choices=("bus", "busi", "glas"), default=None,
                   help="Required when --data-path is given (for GMS GT conversion)")
    p.add_argument("--data-path", type=Path, default=None,
                   help="Original dataset root, e.g. ../busi (recommended)")
    p.add_argument("--test-list", type=Path, default=None,
                   help="Optional test.txt; must match exact evaluated case IDs")
    args = p.parse_args()

    directory = args.results_dir.resolve()
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    if args.data_path and not args.dataset:
        p.error("--dataset is required with --data-path")
    data_dir = args.data_path.resolve() if args.data_path else None
    samples = names_and_files(directory)

    if args.test_list:
        test_path = args.test_list.resolve()
        expected = [Path(line.strip().split()[0].replace("\\", "/")).stem
                    for line in test_path.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
        observed = [name for name, _, _ in samples]
        if set(expected) != set(observed) or len(expected) != len(observed):
            missing = sorted(set(expected) - set(observed))
            extra = sorted(set(observed) - set(expected))
            raise ValueError(f"Result folder differs from test list: missing={missing[:10]}, extra={extra[:10]}")

    new_rows = []
    for name, pred_path, gt_saved_path in samples:
        gt_path = file_by_stem(data_dir / "masks", name) if data_dir else gt_saved_path
        gt = load_binary(gt_path, dataset=args.dataset, gt=True)
        pred = load_binary(pred_path)
        result = {"Name": name, **case_metrics(pred, gt)}
        new_rows.append(result)

    cols = ["DSC", "IoU", "HD95_px_256", "GT_fg_pct", "Pred_fg_pct"]
    averages = {}
    std = {}
    for col in cols:
        values = np.array([r[col] for r in new_rows], dtype=float)
        finite = values[np.isfinite(values)]
        averages[col] = float(finite.mean()) if len(finite) else float("nan")
        std[col] = float(finite.std(ddof=1)) if len(finite) > 1 else float("nan")

    csv_path = directory / "metrics_gms256.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=["Name", *cols])
        writer.writeheader()
        writer.writerows(new_rows)
        writer.writerow({"Name": "Avg", **averages})
        writer.writerow({"Name": "Std", **std})

    valid_hd = int(sum(bool(np.isfinite(r["HD95_px_256"])) for r in new_rows))
    summary = {
        "evaluation_protocol": "GMS custom gms_test_metrics_256",
        "grid": "256x256",
        "gt_source": str(data_dir / "masks") if data_dir else "saved_gt_png",
        "cases": len(new_rows),
        "mean_DSC": averages["DSC"],
        "mean_IoU": averages["IoU"],
        "mean_HD95_defined_only_px": averages["HD95_px_256"] if valid_hd else None,
        "hd95_valid": valid_hd,
        "hd95_undefined": len(new_rows) - valid_hd,
        "hd95": "8-connected (3x3) boundary; pooled bidirectional Euclidean distances, 95th percentile; either foreground empty: undefined",
    }
    summary_path = directory / "summary_gms256.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Cases: {len(new_rows)}  (mask grid: 256x256)")
    print(f"DSC:  {averages['DSC']:.4f}")
    print(f"IoU:  {averages['IoU']:.4f}")
    print(f"HD95: {averages['HD95_px_256']:.4f} px  (defined: {valid_hd}/{len(new_rows)})")
    print(f"Saved: {csv_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
