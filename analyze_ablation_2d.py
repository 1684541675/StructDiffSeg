"""Run paired inference-time ablations on a saved Ours checkpoint.

Uses the exact test manifest, grid, metric implementation, and per-case DDIM
seed from the shared protocol. No training or checkpoint selection occurs.
Only load trusted local checkpoints.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from datasets.gms_protocol import GMSProtocolDataset, scan_pairs, split_hashes
from evaluation_gms_2d import evaluate_diffusion
from inference_ablation_2d import VARIANTS, intervention
from metrics_2d import METRIC_PROTOCOL
from test_gms_protocol_2d import checked_test_ids


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def paired_delta(reference, current):
    if [r["case_name"] for r in reference] != [r["case_name"] for r in current]:
        raise ValueError("Case order differs from reference")
    dsc = [b["dice"] - a["dice"] for a, b in zip(reference, current)]
    iou = [b["iou"] - a["iou"] for a, b in zip(reference, current)]
    hd = [b["hd95_px"] - a["hd95_px"] for a, b in zip(reference, current)
          if a["hd95_px"] is not None and b["hd95_px"] is not None]
    return {
        "delta_dice": float(np.mean(dsc)),
        "delta_iou": float(np.mean(iou)),
        "delta_hd95_px_paired_defined_only": float(np.mean(hd)) if hd else None,
        "hd95_paired_defined_cases": len(hd),
    }


def run(args):
    checkpoint = Path(args.checkpoint).resolve()
    root = Path(args.data_path).resolve()
    directory = Path(args.output_dir).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    for protected in (root, checkpoint.parent):
        if directory == protected or protected in directory.parents:
            raise ValueError("Use an output directory outside datasets and the source run")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Output already exists: {directory}")

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    if (config.get("variant") != "reliable_geometry"
            or config.get("model_family", "ours") != "ours"
            or config.get("implementation") != "reliable_geometry_v1"
            or config.get("geometry_stages") != [2, 3]):
        raise ValueError("Only the trained Ours reliable_geometry_v1 is supported")
    manifest = json.loads((checkpoint.parent / "split.json").read_text(encoding="utf-8"))
    pairs = scan_pairs(root)
    test_ids = checked_test_ids(config, manifest, pairs)
    names = test_ids[:args.limit] if args.limit is not None else test_ids
    size = int(config["size"])
    if config.get("evaluation_grid") != [size, size]:
        raise ValueError("Evaluation grid mismatch")
    import albumentations as A
    import cv2
    for key, actual in (("albumentations_version", A.__version__),
                        ("opencv_version", cv2.__version__)):
        if config.get(key) != actual or manifest.get(key) != actual:
            raise ValueError(f"{key} differs from training: {actual}")

    from models.DiffUNet3201.diffunet.gcf_residual import build_model
    model = build_model(config["variant"], config["ddim_steps"],
                        shared_seed=int(config["seed"]))
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False).to(args.device).eval()
    dataset = GMSProtocolDataset(pairs, names, config["dataset"], size,
                                 augment=False, cache_mode="ram")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                        pin_memory=args.device == "cuda")

    # Always include the actual, unmodified full reference in this run.
    variants = list(dict.fromkeys(["full", *args.variants]))
    seed = int(config["seed"]) + 100000
    metadata = {
        "experiment_type": "inference_time_ablation",
        "retrained": False,
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_epoch": int(state["epoch"]), "dataset": config["dataset"],
        "data_path": str(root), "selection_split": config.get("selection_split", "val"),
        "independent_test_split": config.get("selection_split", "val") == "val",
        "evaluation_grid": [size, size], "metric_protocol": METRIC_PROTOCOL,
        "ddim_steps": int(config["ddim_steps"]), "evaluation_seed": seed,
        "test_split_sha256": config["split_sha256"]["test"],
        "evaluated_ids": names, "evaluated_ids_sha256": split_hashes({"test": names})["test"],
        "partial_test": len(names) != len(test_ids),
        "variants": {v: VARIANTS[v] for v in variants},
    }
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "experiment.json", metadata)
    reference = None
    summaries = []
    for variant in variants:
        folder = directory / variant
        folder.mkdir()
        if args.save_predictions:
            (folder / "predictions").mkdir()
        rows = []

        def collect(index, batch, pred, gt, metrics):
            row = {"case_name": batch["case_name"][0], **metrics}
            # SDF surrogate logits are only for the >0 hard threshold.
            if variant == "sdf_only":
                row["soft_dice"] = None
            if args.save_predictions:
                relative = f"predictions/{index:04d}.png"
                Image.fromarray(pred.astype(np.uint8) * 255).save(folder / relative)
                row["prediction_png"] = relative
            rows.append(row)

        with intervention(model, variant) as predictor:
            summary = evaluate_diffusion(predictor, loader, args.device,
                                         seed=seed, on_case=collect)
        if [r["case_name"] for r in rows] != names:
            raise RuntimeError("Case order mismatch")
        if variant == "sdf_only":
            summary["mean_soft_dice"] = None
        if variant == "full":
            reference = rows
        summary.update(paired_delta(reference, rows))
        summary = {"variant": variant, "description": VARIANTS[variant], **summary,
                   "ddim_steps": None if variant in ("aux_only", "sdf_only")
                   else metadata["ddim_steps"]}
        write_csv(folder / "metrics.csv", rows)
        write_json(folder / "summary.json", summary)
        summaries.append(summary)
        write_csv(directory / "comparison.csv", summaries)
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)

    # Compare the new full reference with the saved evaluation only when the
    # recorded configuration identifies the same source checkpoint and grid.
    old = checkpoint.parent / "test_results" / "summary.json"
    if not metadata["partial_test"] and old.is_file():
        previous = json.loads(old.read_text(encoding="utf-8"))
        matching = all(previous.get(k) == metadata[k] for k in (
            "checkpoint_epoch", "dataset", "evaluation_grid", "metric_protocol",
            "ddim_steps", "evaluation_seed", "test_split_sha256"))
        same_filename = str(previous.get("checkpoint", "")).replace(
            chr(92), "/").split("/")[-1] == checkpoint.name
        if matching and same_filename:
            fields = ("mean_dice", "mean_iou", "mean_hd95_px")
            write_json(directory / "reference_check.json", {
                "saved_summary": str(old),
                "note": "Metadata match; historical checkpoint bytes are not independently verified",
                "previous": {k: previous.get(k) for k in fields},
                "current": {k: summaries[0][k] for k in fields},
                "delta": {k: (summaries[0][k] - previous[k]
                              if summaries[0][k] is not None and previous.get(k) is not None
                              else None) for k in fields},
            })
    write_json(directory / "comparison.json", summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS),
                        default=list(VARIANTS))
    parser.add_argument("--limit", type=int, default=None,
                        help="Smoke test only: use first N saved test IDs")
    parser.add_argument("--save-predictions", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
