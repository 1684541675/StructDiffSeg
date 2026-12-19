"""Evaluate a GMS-protocol checkpoint using its saved case IDs (no TXT/PKL).

Only load trusted local training checkpoints: they contain Python RNG states.
This command never trains or selects a checkpoint. If test was used during
training for selection, the evaluation is explicitly marked exploratory.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from datasets.gms_protocol import PROTOCOL, GMSProtocolDataset, scan_pairs, split_hashes
from evaluation_gms_2d import evaluate_diffusion
from metrics_2d import METRIC_PROTOCOL


def checked_test_ids(config, manifest, pairs):
    if config.get("mode") != "train":
        raise ValueError("Expected a training checkpoint")
    if config.get("protocol") != PROTOCOL or manifest.get("protocol") != PROTOCOL:
        raise ValueError("Expected a GMS-protocol checkpoint and manifest")
    if config.get("metric_protocol") != METRIC_PROTOCOL:
        raise ValueError("Checkpoint metric protocol differs")
    if config.get("dataset") != manifest.get("dataset"):
        raise ValueError("Checkpoint and manifest dataset differ")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
        raise ValueError("Invalid split manifest")
    for ids in splits.values():
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
            raise ValueError("Split IDs must be lists of strings")
    hashes = split_hashes(splits)
    if hashes != manifest.get("split_sha256") or hashes != config.get("split_sha256"):
        raise ValueError("Split manifest does not match checkpoint hashes")
    all_ids = splits["train"] + splits["val"] + splits["test"]
    if not splits["train"] or not splits["test"] or len(all_ids) != len(set(all_ids)):
        raise ValueError("Empty train/test split or duplicated case IDs")
    if set(all_ids) != set(pairs):
        raise ValueError("Dataset case IDs differ from saved split manifest")
    if config.get("selection_split", "val") not in ("val", "test"):
        raise ValueError("Invalid checkpoint selection split")
    if config.get("selection_split", "val") == "val" and not splits["val"]:
        raise ValueError("Checkpoint selected on an empty validation set")
    return splits["test"]


def save_case(directory, index, batch, pred, gt, metrics):
    name = batch["case_name"][0]
    # Index-based filenames avoid path/OS issues; the CSV retains exact IDs.
    stem = f"{index:04d}"
    image_path = f"images/{stem}.png"
    gt_path = f"ground_truth/{stem}.png"
    prediction_path = f"predictions/{stem}.png"
    rgb = np.clip(np.rint(batch["image"][0].permute(1, 2, 0).numpy() * 255),
                  0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(directory / image_path)
    Image.fromarray(gt.astype(np.uint8) * 255).save(directory / gt_path)
    Image.fromarray(pred.astype(np.uint8) * 255).save(directory / prediction_path)
    return {"case_name": name, **metrics, "image_png": image_path,
            "gt_png": gt_path, "prediction_png": prediction_path}


def run_test(checkpoint, *, data_path=None, output_dir=None, device="cuda",
             cache_mode="ram", num_workers=0):
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if device not in ("cpu", "cuda") or num_workers < 0:
        raise ValueError("Invalid device or worker count")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    manifest_path = checkpoint.parent / "split.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(data_path if data_path is not None else config["data_path"]).resolve()
    pairs = scan_pairs(root)
    names = checked_test_ids(config, manifest, pairs)
    size = int(config["size"])
    if config.get("evaluation_grid") != [size, size]:
        raise ValueError("Checkpoint evaluation grid mismatch")

    import albumentations as A
    import cv2
    for key, actual in (("albumentations_version", A.__version__),
                        ("opencv_version", cv2.__version__)):
        if manifest.get(key) != actual or config.get(key) != actual:
            raise ValueError(f"{key} differs from training environment: {actual}")

    from models.DiffUNet3201.diffunet.gcf_residual import build_model
    model = build_model(config["variant"], config["ddim_steps"],
                        shared_seed=int(config["seed"]))
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    dataset = GMSProtocolDataset(pairs, names, config["dataset"], size,
                                 augment=False, cache_mode=cache_mode)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False,
                        num_workers=num_workers, pin_memory=device == "cuda")

    directory = (Path(output_dir).resolve() if output_dir is not None
                 else checkpoint.parent / "test_results")
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Nonempty evaluation directory: {directory}")
    # Never put evaluation artifacts in the original dataset directory.
    if directory == root or root in directory.parents:
        raise ValueError("Evaluation output must be outside the dataset directory")
    directory.mkdir(parents=True, exist_ok=True)
    for folder in ("images", "ground_truth", "predictions"):
        (directory / folder).mkdir()

    selection_split = config.get("selection_split", "val")
    independent = selection_split == "val"
    if not independent:
        print("WARNING: test selected the checkpoint; this is exploratory, "
              "not independent held-out evaluation.", flush=True)
    rows = []
    def collect(index, batch, pred, gt, metrics):
        row = save_case(directory, index, batch, pred, gt, metrics)
        rows.append(row)
        hd = row["hd95_px"]
        hd_text = "undefined" if hd is None else f"{hd:.4f}px"
        print(f"TEST [{index+1}/{len(names)}] {row['case_name']}: "
              f"DSC={row['dice']:.4f} IoU={row['iou']:.4f} HD95={hd_text}",
              flush=True)

    seed = int(config["seed"]) + 100000
    summary = evaluate_diffusion(model, loader, device, seed=seed, on_case=collect)
    if [row["case_name"] for row in rows] != names:
        raise RuntimeError("Evaluated case order differs from saved manifest")
    summary.update({
        "split": "test", "dataset": config["dataset"], "variant": config["variant"],
        "checkpoint": str(checkpoint), "checkpoint_epoch": int(state["epoch"]),
        "selection_split": selection_split, "independent_test_split": independent,
        "selection_metric": state.get("selection_metric", config.get("selection_metric", "mean_dice")),
        "checkpoint_selection_score": float(state.get("best_selection_score", state["best_dice"])),
        "checkpoint_selected_hard_dice": float(state["best_dice"]),
        "metric_protocol": METRIC_PROTOCOL, "evaluation_grid": [size, size],
        "hd95_unit": "pixel", "ddim_steps": int(config["ddim_steps"]),
        "evaluation_seed": seed, "test_split_sha256": config["split_sha256"]["test"],
        "data_path": str(root), "output_dir": str(directory),
    })
    with (directory / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cache-mode", choices=("ram", "none"), default="ram")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    result = run_test(**vars(args))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
