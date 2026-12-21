"""Extract geometry maps, reliability/error statistics and DDIM gate traces.

No model training, no source-run writes. Only load trusted local checkpoints.
All figures and statistics use actual outputs, never illustrative values.
"""
import argparse
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

from analyze_ablation_2d import write_csv, write_json, file_sha256
from datasets.gms_protocol import scan_pairs, GMSProtocolDataset, split_hashes
from evaluation_gms_2d import evaluate_diffusion
from geometry_analysis_2d import GeometryRecorder, region_statistics, describe, paired_signed_rank
from metrics_2d import METRIC_PROTOCOL, binary_case_metrics
from test_gms_protocol_2d import checked_test_ids
from models.DiffUNet3201.diffunet.sdf_target import binary_sdf_target


def render_panel(path, maps, title, stage_maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [
        ("Image", maps["image"], None, None, None),
        ("GT", maps["gt"], "gray", 0, 1),
        ("Prediction", maps["prediction"], "gray", 0, 1),
        ("Aux prediction", maps["aux"], "gray", 0, 1),
        ("GT SDF", maps["target_sdf"], "coolwarm", -1, 1),
        ("Predicted SDF", maps["sdf"], "coolwarm", -1, 1),
        ("SDF absolute error", maps["error"], "magma", 0, 2),
        ("Log-variance U", maps["logvar"], "viridis", -4, 4),
        ("Reliability R", maps["reliability"], "viridis", 0, 1),
    ]
    # Show mean |update| across real DDIM steps at the two native scales.
    update_max = max(float(a.max()) for a in stage_maps.values()) or 1.0
    for stage, update in sorted(stage_maps.items()):
        panels.append((f"Stage {stage} mean |update|", update, "magma", 0, update_max))
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.5), constrained_layout=True)
    for ax, (label, data, cmap, vmin, vmax) in zip(axes.flat, panels):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(label, fontsize=9)
        ax.axis("off")
        if vmin is not None and label not in ("GT", "Prediction", "Aux prediction"):
            fig.colorbar(im, ax=ax, fraction=.05, pad=.02)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_summary(directory, quantiles, gate_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for region in ("all", "boundary"):
        rows = [r for r in quantiles if r["region"] == region]
        axes[0].plot([r["quintile"] for r in rows],
                     [np.nan if r["mean_r"] is None else r["mean_r"] for r in rows],
                     "o-", label=region)
    axes[0].set(xlabel="Within-image SDF error quintile", ylabel="Mean reliability", ylim=(0, 1))
    axes[0].set_xticks(range(1, 6))
    axes[0].legend()
    for stage in (2, 3):
        rows = [r for r in gate_summary if r["stage"] == stage]
        axes[1].plot([r["t"] for r in rows], [r["gate_mean"] for r in rows],
                     "o-", label=f"Stage {stage}")
    axes[1].invert_xaxis()
    axes[1].set(xlabel="Diffusion time t (early to late)", ylabel="Mean gate", ylim=(0, 1))
    axes[1].legend()
    fig.savefig(directory / "mechanism_summary.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    for stage in (2, 3):
        rows = [r for r in gate_summary if r["stage"] == stage]
        ax.plot([r["t"] for r in rows], [r["update_l2_ratio"] for r in rows],
                "o-", label=f"Stage {stage}")
    ax.invert_xaxis()
    ax.set(xlabel="Diffusion time t (early to late)", ylabel="||update||₂ / ||F||₂")
    ax.legend()
    fig.savefig(directory / "injection_strength.png", dpi=180)
    plt.close(fig)


def run(args):
    ckpt = Path(args.checkpoint).resolve()
    root = Path(args.data_path).resolve()
    directory = Path(args.output_dir).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    if args.ddim_steps is not None and args.ddim_steps < 1:
        raise ValueError("ddim-steps must be positive")
    if not math.isfinite(args.boundary_px) or args.boundary_px <= 0:
        raise ValueError("boundary-px must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    for protected in (root, ckpt.parent):
        if directory == protected or protected in directory.parents:
            raise ValueError("Output must be outside dataset and source run")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(directory)
    if args.plots:
        import matplotlib  # fail early if optional plotting dependency missing

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    config = state["config"]
    if (config.get("variant") != "reliable_geometry"
            or config.get("model_family", "ours") != "ours"
            or config.get("implementation") != "reliable_geometry_v1"
            or config.get("geometry_stages") != [2, 3]):
        raise ValueError("Expected reliable_geometry_v1 Ours checkpoint")
    manifest = json.loads((ckpt.parent / "split.json").read_text(encoding="utf-8"))
    pairs = scan_pairs(root)
    target = getattr(args, "target_dataset", None)
    target_manifest = getattr(args, "target_split_manifest", None)
    if target is None:
        if target_manifest is not None:
            raise ValueError("Target manifest requires target dataset")
        test_ids = checked_test_ids(config, manifest, pairs)
        evaluation_dataset = config["dataset"]
        evaluation_hash = config["split_sha256"]["test"]
    else:
        from cross_domain_protocol_2d import resolve_target
        if {target, config["dataset"]} != {"bus", "busi"}:
            raise ValueError("Cross geometry supports BUS <-> BUSI only")
        if target_manifest is None:
            raise ValueError("Explicit target split manifest required")
        source_ids = [x for ids in manifest["splits"].values() for x in ids]
        checked_test_ids(config, manifest, set(source_ids))
        if root == Path(config["data_path"]).resolve():
            raise ValueError("Target path equals recorded source path")
        test_ids, target_record = resolve_target(pairs, target, scope="test",
                                                manifest_path=target_manifest)
        evaluation_dataset = target
        evaluation_hash = target_record["split_sha256"]["test"]
    names = test_ids[:args.limit] if args.limit else test_ids
    size = int(config["size"])
    radius = float(config["sdf_radius"])
    if not 0 < args.boundary_px < radius:
        raise ValueError("boundary-px must be smaller than checkpoint SDF clipping radius")
    if config.get("evaluation_grid") != [size, size]:
        raise ValueError("Evaluation grid mismatch")
    import albumentations as A
    import cv2
    for key, actual in (("albumentations_version", A.__version__),
                        ("opencv_version", cv2.__version__)):
        if config.get(key) != actual or manifest.get(key) != actual:
            raise ValueError(f"{key} differs from training: {actual}")

    from models.DiffUNet3201.diffunet.gcf_residual import build_model
    steps = args.ddim_steps or int(config["ddim_steps"])
    model = build_model(config["variant"], steps, shared_seed=int(config["seed"]))
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False).to(args.device).eval()
    data = GMSProtocolDataset(pairs, names, evaluation_dataset, size,
                              augment=False, cache_mode="ram")
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=0,
                        pin_memory=args.device == "cuda")
    seed = int(config["seed"]) + 100000
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "maps").mkdir()
    if args.plots:
        (directory / "panels").mkdir()
    metadata = {
        "experiment_type": "frozen_checkpoint_geometry_analysis", "retrained": False,
        "checkpoint": str(ckpt), "checkpoint_sha256": file_sha256(ckpt),
        "checkpoint_epoch": int(state["epoch"]), "dataset": evaluation_dataset,
        "data_path": str(root), "evaluation_grid": [size, size],
        "metric_protocol": METRIC_PROTOCOL, "sdf_radius_px": radius,
        "boundary_band_px": args.boundary_px, "evaluation_seed": seed,
        "checkpoint_ddim_steps": int(config["ddim_steps"]), "ddim_steps": steps,
        "test_split_sha256": evaluation_hash,
        "evaluated_ids": names, "evaluated_ids_sha256": split_hashes({"test": names})["test"],
        "partial_test": len(names) != len(test_ids),
        "selection_split": config.get("selection_split", "val"),
        "independent_test_split": config.get("selection_split", "val") == "val",
        "quantiles": "within image and region; tied error values not split; macro mean over defined images",
    }
    if target is not None:
        metadata.update({
            "experiment_type": "frozen_checkpoint_cross_geometry_analysis",
            "source_dataset": config["dataset"], "target_dataset": target,
            "source_test_split_sha256": config["split_sha256"]["test"],
            "source_selection_split": config.get("selection_split", "val"),
            "source_independent_test_split": config.get("selection_split", "val") == "val",
            "independent_test_split": None,
            "target_used_for_training_by_this_script": False,
            "target_used_for_selection_by_this_script": False,
        })
        write_json(directory / "target_split.json", target_record)
    write_json(directory / "experiment.json", metadata)
    recorder = GeometryRecorder(model)
    cases, regions, bins, traces = [], [], [], []

    def collect(index, batch, pred, gt, metrics):
        name = batch["case_name"][0]
        if recorder.geometry is None:
            raise RuntimeError("Missing geometry outputs")
        aux, sdf, logvar = recorder.geometry
        aux_mask = aux.argmax(dim=1)[0].numpy()
        sdf = sdf[0, 0].float().numpy()
        u = logvar[0, 0].float().numpy()
        r = torch.sigmoid(-logvar[0, 0].float()).numpy()
        target = binary_sdf_target(batch["label"], radius=radius)[0, 0].numpy()
        error = np.abs(sdf - target)
        if not all(np.isfinite(a).all() for a in (sdf, u, r, error)):
            raise FloatingPointError("Nonfinite geometry output")
        region_masks = {"all": np.ones(gt.shape, dtype=bool),
                        "boundary": np.abs(target) <= args.boundary_px / radius}
        # Geometry target is for analysis ONLY, never passed to the model.
        row = {"case_name": name, **metrics,
               "aux_dice": binary_case_metrics(aux_mask, gt)["dice"],
               "sdf_dice": binary_case_metrics(sdf > 0, gt)["dice"],
               "mean_u": float(u.mean())}
        for region, region_mask in region_masks.items():
            stats, q = region_statistics(error, r, region_mask)
            regions.append({"case_name": name, "region": region, **stats})
            bins.extend({"case_name": name, "region": region, **b} for b in q)
            row.update({f"{region}_{k}": v for k, v in stats.items()})
        traces.extend({"case_name": name, **v} for v in recorder.sampling_rows())
        maps = {"image": batch["image"][0].permute(1, 2, 0).numpy(),
                "gt": gt.astype(np.uint8), "prediction": pred.astype(np.uint8),
                "aux": aux_mask.astype(np.uint8), "sdf_mask": (sdf > 0).astype(np.uint8),
                "target_sdf": target, "sdf": sdf, "logvar": u, "reliability": r,
                "error": error, "boundary": region_masks["boundary"].astype(np.uint8)}
        stage_means = {}
        for stage in (2, 3):
            for key in ("gate", "reliability", "update_abs"):
                values = np.stack([recorder.maps[(stage, i)][key] for i in range(steps)])
                # Store native-resolution maps at every actual DDIM step.
                maps[f"stage{stage}_{key}"] = values
                if key == "update_abs":
                    stage_means[stage] = values.mean(axis=0)
        stem = f"{index:04d}"
        np.savez_compressed(directory / "maps" / f"{stem}.npz", **maps)
        row["map_file"] = f"maps/{stem}.npz"
        if args.plots:
            render_panel(directory / "panels" / f"{stem}.png", maps,
                         f"{name} | DSC={metrics['dice']:.3f}", stage_means)
        cases.append(row)
        print(f"[{index+1}/{len(names)}] {name}: DSC={metrics['dice']:.4f} "
              f"SDF MAE={row['all_sdf_mae']:.4f} R={row['all_mean_r']:.4f}", flush=True)
        recorder.reset()

    with recorder.attached():
        segmentation = evaluate_diffusion(model, loader, args.device, seed=seed, on_case=collect)
    if [c["case_name"] for c in cases] != names:
        raise RuntimeError("Case order mismatch")
    write_csv(directory / "case_metrics.csv", cases)
    write_csv(directory / "reliability_per_case.csv", regions)
    write_csv(directory / "reliability_quintiles_per_case.csv", bins)
    write_csv(directory / "gate_per_case_step.csv", traces)

    region_summary = {}
    quantiles = []
    for region in ("all", "boundary"):
        rr = [r for r in regions if r["region"] == region]
        region_summary[region] = {
            k: describe([r[k] for r in rr])
            for k in ("sdf_mae", "mean_r", "spearman", "high_minus_low_r")
        }
        region_summary[region]["high_vs_low_wilcoxon_p_two_sided"] = paired_signed_rank(
            [r["high_minus_low_r"] for r in rr])
        for q in range(1, 6):
            selected = [b for b in bins if b["region"] == region and b["quintile"] == q]
            a = describe([b["mean_r"] for b in selected])
            e = describe([b["mean_error"] for b in selected])
            quantiles.append({"region": region, "quintile": q, "images_defined": a["n"],
                              "mean_r": a["mean"], "std_r": a["std"],
                              "mean_error": e["mean"]})
    write_csv(directory / "reliability_quintiles_summary.csv", quantiles)

    groups = defaultdict(list)
    for row in traces:
        groups[(row["stage"], row["step"])].append(row)
    gate_summary = []
    for (stage, step), rr in sorted(groups.items()):
        out = {"stage": stage, "step": step, "t": rr[0]["t"],
               "t_next": rr[0]["t_next"], "log_snr": rr[0]["log_snr"], "images": len(rr)}
        for k in ("gate_mean", "reliability_mean", "update_abs_mean", "update_l2_ratio"):
            stat = describe([r[k] for r in rr])
            out[k], out[k+"_std_across_images"] = stat["mean"], stat["std"]
        gate_summary.append(out)
    write_csv(directory / "gate_summary.csv", gate_summary)
    summary = {**metadata, "segmentation": segmentation, "reliability": region_summary}
    write_json(directory / "summary.json", summary)
    if args.plots:
        render_summary(directory, quantiles, gate_summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--target-dataset", choices=("bus", "busi"), default=None)
    parser.add_argument("--target-split-manifest", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ddim-steps", type=int, default=None)
    parser.add_argument("--boundary-px", type=float, default=3.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
