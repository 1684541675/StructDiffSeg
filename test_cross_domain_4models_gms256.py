"""BUSI <-> BUS cross-domain evaluation of four StructDiffSeg baselines.

Place this script in the StructDiffSeg project root, next to train_sdf_2d.py.
Based on repo branch: 1684541675/StructDiffSeg, exp/bus-unet-8020.

Models: PMRNet (pmrnet), SPM5121 (spmnet), UNETRPP256 (unetrpp),
        Diff-UNet baseline (diffunet).

Trained checkpoints (unchanged):
    runs712/{source}_{model}/best.pt
Target data and test lists:
    ../bus/{images,masks}, ../bus/splits/80_20/test.txt
    ../busi/{images,masks}, ../busi/splits/80_20/test.txt

Examples (PowerShell, within StructDiffSeg directory):
    python test_cross_domain_4models_gms256.py --model all --direction both --device cuda
    python test_cross_domain_4models_gms256.py --model pmrnet --direction busi_to_bus
    python test_cross_domain_4models_gms256.py --model diffunet --direction bus_to_busi

Predictions and metrics are strictly 256x256. DSC, IoU, and HD95 call the
EXACT functions from reevaluate_unet_gms256.py (GMS custom metric protocol),
including 8-neighbor surface extraction and undefined HD95 policy.

This runs INFERENCE ONLY, without optimizer updates or model selection.
Only load trusted checkpoints made by your own training code: torch.load(...,
weights_only=False) deserializes arbitrary Python objects in a checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from datasets.rgb_binary import RGBBinaryDataset
from reevaluate_unet_gms256 import SIZE, case_metrics, load_binary

PROJECT = Path(__file__).resolve().parent
MODELS = ("pmrnet", "spmnet", "unetrpp", "diffunet")
DIRECTIONS = {"busi_to_bus": ("busi", "bus"), "bus_to_busi": ("bus", "busi")}
ARCH_NAMES = {"pmrnet": "PMRNet", "spmnet": "SPM5121", "unetrpp": "UNETRPP256"}
METRIC_KEYS = ("DSC", "IoU", "HD95_px_256", "GT_fg_pct", "Pred_fg_pct")


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=(*MODELS, "all"), default="all")
    p.add_argument("--direction", choices=(*DIRECTIONS, "both"), default="both")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--runs-root", type=Path, default=PROJECT / "runs712")
    p.add_argument("--data-base", type=Path, default=PROJECT.parent,
                   help="Directory containing bus/ and busi/ (default: StructDiffSeg/..)")
    p.add_argument("--list-base", type=Path, default=None,
                   help="Optional shared parent containing bus/ and busi/ split folders; "
                        "normally target dataset splits/80_20 is auto-detected")
    p.add_argument("--output-root", type=Path, default=None,
                   help="If set, save under <output-root>/<source>_to_<target>/<model>/")
    return p.parse_args()


def locate_split_dir(data_dir: Path, target: str, list_base: Path | None) -> Path:
    if list_base is not None:
        # Allows a separate sibling of bus/, busi/ for experiments with custom test lists.
        folder = list_base / target
        if not (folder / "test.txt").is_file():
            raise FileNotFoundError(f"Missing target test.txt: {folder / 'test.txt'}")
        return folder

    preferred = data_dir / "splits" / "80_20"
    if (preferred / "test.txt").is_file():
        return preferred
    fallback = data_dir
    if (fallback / "test.txt").is_file():
        print(f"NOTE: no {preferred / 'test.txt'}; using {fallback / 'test.txt'}", flush=True)
        return fallback
    raise FileNotFoundError(
        f"Target test split missing: {preferred / 'test.txt'} or {fallback / 'test.txt'}"
    )


def build_checkpoint_model(kind: str, config: dict, device: str):
    """Use the SAME constructors as each model's original official test script."""
    size = int(config["size"])
    if kind == "pmrnet":
        from models.PMRNet.pmrnet import PMRNet
        model = PMRNet(in_channels=3, num_classes=2)
    elif kind == "spmnet":
        from models.SPM5121.adapter import build_spm5121
        model = build_spm5121(size)
    elif kind == "unetrpp":
        from models.UNETRPP256.adapter import build_unetrpp256
        model = build_unetrpp256(size)
    elif kind == "diffunet":
        from train_sdf_2d import build_model
        variant = config["variant"]
        if variant != "baseline":
            raise ValueError(f"Expected plain Diff-UNet ('baseline'), checkpoint has variant={variant!r}")
        model = build_model(variant, int(config["ddim_steps"]))
    else:
        raise ValueError(f"Unknown model: {kind}")
    return model.to(device)


def read_checkpoint(checkpoint: Path, source: str, kind: str, device: str):
    if checkpoint.name != "best.pt" or not checkpoint.is_file():
        raise FileNotFoundError(f"Expected a trusted source-domain best.pt: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or "config" not in saved or "model" not in saved:
        raise ValueError(f"Not a StructDiffSeg trainer checkpoint: {checkpoint}")
    config = saved["config"]
    if config.get("dataset") != source:
        raise ValueError(f"Source mismatch: checkpoint reports dataset={config.get('dataset')!r}; expected {source!r}")
    if config.get("mode") != "train":
        raise ValueError(f"Only train-mode checkpoints supported, got mode={config.get('mode')!r}")
    if kind != "diffunet" and config.get("architecture") != ARCH_NAMES[kind]:
        raise ValueError(f"Architecture mismatch for {kind}: {config.get('architecture')!r}")
    if int(config["size"]) != 256:
        raise ValueError(f"Checkpoint trained at {config['size']}px, but this protocol requires 256x256. "
                         "Do not change the model input size silently.")

    model = build_checkpoint_model(kind, config, device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return saved, config, model


def save_case(folder: Path, stem: str, image_tensor: torch.Tensor, gt, pred):
    """Match StructDiffSeg *_image.png, *_gt.png, *_pred.png naming convention."""
    rgb = np.clip(np.rint(image_tensor.permute(1, 2, 0).cpu().numpy() * 255), 0, 255).astype(np.uint8)
    if rgb.shape != (256, 256, 3) or gt.shape != (256, 256) or pred.shape != (256, 256):
        raise ValueError(f"Not 256x256: image={rgb.shape}, gt={gt.shape}, pred={pred.shape}")
    paths = {"image_png": stem + "_image.png", "gt_png": stem + "_gt.png", "prediction_png": stem + "_pred.png"}
    Image.fromarray(rgb, mode="RGB").save(folder / paths["image_png"])
    Image.fromarray(gt.astype(np.uint8) * 255, mode="L").save(folder / paths["gt_png"])
    Image.fromarray(pred.astype(np.uint8) * 255, mode="L").save(folder / paths["prediction_png"])
    return paths


def aggregate(rows: list[dict]):
    avg, std = {}, {}
    for key in METRIC_KEYS:
        arr = np.asarray([r[key] for r in rows], dtype=float)
        arr = arr[np.isfinite(arr)]
        avg[key] = float(arr.mean()) if len(arr) else float("nan")
        std[key] = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    return avg, std


def save_reports(folder: Path, case_rows: list[dict], source: str, target: str,
                 kind: str, checkpoint: Path, saved: dict, config: dict, list_dir: Path):
    if not case_rows:
        raise ValueError("Empty evaluation list")
    # Existing tools can read metrics.csv and matching PNG file names.
    base_fields = ["case_name", "dice", "iou", "hd95_px", "tp", "fp", "fn",
                   "image_png", "gt_png", "prediction_png"]
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=base_fields)
        writer.writeheader()
        for r in case_rows:
            writer.writerow({"case_name": r["Name"], "dice": r["DSC"], "iou": r["IoU"],
                             "hd95_px": r["HD95_px_256"], "tp": r["tp"], "fp": r["fp"],
                             "fn": r["fn"], "image_png": r["image_png"],
                             "gt_png": r["gt_png"], "prediction_png": r["prediction_png"]})

    avg, std = aggregate(case_rows)
    with (folder / "metrics_gms256.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=["Name", *METRIC_KEYS])
        writer.writeheader()
        for r in case_rows:
            writer.writerow({k: r[k] for k in ("Name", *METRIC_KEYS)})
        writer.writerow({"Name": "Avg", **avg})
        writer.writerow({"Name": "Std", **std})

    hd_valid = int(sum(bool(np.isfinite(r["HD95_px_256"])) for r in case_rows))
    summary = {
        "evaluation_protocol": "GMS-custom-256x256: 8-neighbor surface, pooled symmetric HD95",
        "source_dataset": source,
        "target_dataset": target,
        "split": "test",
        "target_split_file": str(list_dir / "test.txt"),
        "architecture": kind,
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": int(saved["epoch"]),
        "checkpoint_selection_split": config.get("selection_split", "val"),
        "checkpoint_selected_on_source_val": config.get("selection_split", "val") == "val",
        "grid": "256x256",
        "cases": len(case_rows),
        "mean_DSC": avg["DSC"],
        "mean_IoU": avg["IoU"],
        "mean_HD95_defined_only_px": avg["HD95_px_256"] if hd_valid else None,
        "hd95_valid": hd_valid,
        "hd95_undefined": len(case_rows) - hd_valid,
        "hd95_note": "Undefined if prediction OR GT has no foreground; NaNs excluded in mean",
        "gms_metric_reference": "reevaluate_unet_gms256.py",
        "data_overlap_note": "Verify source/target datasets are disjoint; target test was not used for training/selection",
    }
    with (folder / "summary_gms256.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2, allow_nan=False)
    with (folder / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump({**summary,
                   "mean_dice": summary["mean_DSC"],
                   "mean_iou": summary["mean_IoU"],
                   "mean_hd95_px": avg["HD95_px_256"] if hd_valid == len(case_rows) else None},
                  fp, ensure_ascii=False, indent=2, allow_nan=False)
    return avg, hd_valid


def run_one(kind: str, direction: str, args):
    source, target = DIRECTIONS[direction]
    data_dir = (args.data_base / target).resolve()
    list_dir = locate_split_dir(data_dir, target, args.list_base)
    checkpoint = (args.runs_root / f"{source}_{kind}" / "best.pt").resolve()
    out = ((args.output_root / direction / kind)
           if args.output_root is not None else checkpoint.parent / f"cross_domain_{target}_test_gms256")
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder must be empty to protect previous results: {out}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    saved, config, model = read_checkpoint(checkpoint, source, kind, args.device)
    dataset = RGBBinaryDataset(data_dir, split="test", list_dir=list_dir,
                               output_size=(256, 256), augment=False)
    print(f"\n[{kind.upper()}] {source.upper()} -> {target.upper()} | N={len(dataset)} "
          f"| device={args.device}\n  checkpoint={checkpoint}\n  test={list_dir / 'test.txt'}\n  output={out}", flush=True)
    out.mkdir(parents=True, exist_ok=True)

    cuda_devices = [torch.cuda.current_device()] if args.device == "cuda" else []
    case_rows = []
    with torch.inference_mode():
        for idx in range(len(dataset)):
            item = dataset[idx]
            image = item["image"].unsqueeze(0).to(device=args.device, dtype=torch.float32)
            if kind == "diffunet":
                # Exact DDIM invocation / per-case RNG from test_sdf_2d.py.
                with torch.random.fork_rng(devices=cuda_devices):
                    torch.manual_seed(int(config["seed"]) + 100000 + idx)
                    logits = model(image, ddim=True)
            else:
                logits = model(image)
            if logits.shape != (1, 2, 256, 256):
                raise ValueError(f"Unexpected {kind} output shape: {tuple(logits.shape)}")
            pred = logits.argmax(dim=1)[0].cpu().numpy().astype(bool)
            name = item["case_name"]
            # Ground truth is reloaded from ORIGINAL label using the same rules
            # as GMS's 256x256 reevaluation helper, not the model's training loss.
            mask_file = data_dir / "masks" / (name + ".png")
            if not mask_file.is_file():
                raise FileNotFoundError(f"Target GT missing: {mask_file}")
            gt = load_binary(mask_file, dataset=target, gt=True)
            result = case_metrics(pred, gt)
            tp = int((pred & gt).sum())
            fp = int((pred & ~gt).sum())
            fn = int((~pred & gt).sum())
            pngs = save_case(out, f"{idx:03d}_{name}", item["image"], gt, pred)
            row = {"Name": name, **result, "tp": tp, "fp": fp, "fn": fn, **pngs}
            case_rows.append(row)
            print(f"  [{idx+1:>3}/{len(dataset)}] {name}: "
                  f"DSC={result['DSC']:.4f}, IoU={result['IoU']:.4f}, "
                  f"HD95={result['HD95_px_256']:.2f}px", flush=True)

    avg, valid = save_reports(out, case_rows, source, target, kind, checkpoint,
                              saved, config, list_dir)
    print(f"  RESULT | DSC={avg['DSC']:.4f}, IoU={avg['IoU']:.4f}, "
          f"HD95={avg['HD95_px_256']:.4f}px | HD95 valid={valid}/{len(dataset)}", flush=True)
    del model, saved, dataset
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return {"model": kind, "direction": direction, "n": len(case_rows),
            "dsc": avg["DSC"], "iou": avg["IoU"],
            "hd95_defined_only_px": avg["HD95_px_256"] if valid else None,
            "hd95_undefined": len(case_rows) - valid, "output": str(out)}


def main():
    args = arguments()
    args.runs_root = args.runs_root.resolve()
    args.data_base = args.data_base.resolve()
    if args.list_base is not None:
        args.list_base = args.list_base.resolve()
    if args.output_root is not None:
        args.output_root = args.output_root.resolve()

    models = list(MODELS) if args.model == "all" else [args.model]
    directions = list(DIRECTIONS) if args.direction == "both" else [args.direction]
    tasks = [(kind, direction) for kind in models for direction in directions]
    # Preflight paths before any inference to minimize partial batch executions.
    for kind, direction in tasks:
        source, target = DIRECTIONS[direction]
        checkpoint = args.runs_root / f"{source}_{kind}" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
        locate_split_dir(args.data_base / target, target, args.list_base)

    print("GMS256 cross-domain protocol | input/export/metric grid=256x256", flush=True)
    reports = []
    for kind, direction in tasks:
        reports.append(run_one(kind, direction, args))
    print("\n===== ALL COMPLETED =====")
    print(json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
