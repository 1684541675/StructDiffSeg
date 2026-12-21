"""Compare four saved geometry summaries; no model inference or training.

Validate same checkpoint, evaluation settings and matched target test IDs
before comparing source-internal and source-external geometry behavior.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_ablation_2d import write_csv, write_json


SETTINGS = ("checkpoint_sha256", "checkpoint_epoch", "evaluation_grid",
            "metric_protocol", "sdf_radius_px", "boundary_band_px",
            "evaluation_seed", "ddim_steps", "checkpoint_ddim_steps",
            "selection_split")
TARGET_SETTINGS = ("test_split_sha256", "evaluated_ids_sha256", "evaluated_ids",
                   "evaluation_grid", "metric_protocol", "sdf_radius_px",
                   "boundary_band_px", "ddim_steps")


def validate_summaries(bus, busi, bus_to_busi, busi_to_bus):
    for source, target, same, cross in (
        ("bus", "busi", bus, bus_to_busi),
        ("busi", "bus", busi, busi_to_bus),
    ):
        if same.get("experiment_type") != "frozen_checkpoint_geometry_analysis":
            raise ValueError("Expected same-domain geometry summary")
        if cross.get("experiment_type") != "frozen_checkpoint_cross_geometry_analysis":
            raise ValueError("Expected cross-domain geometry summary")
        if (same.get("dataset") != source or cross.get("source_dataset") != source
                or cross.get("target_dataset") != target or cross.get("dataset") != target):
            raise ValueError("Incorrect source/target directions")
        for item in (same, cross):
            if item.get("partial_test") is not False or item.get("retrained") is not False:
                raise ValueError("Expected complete frozen-checkpoint evaluation")
            if not item.get("evaluated_ids"):
                raise ValueError("Missing evaluated IDs")
            if item["segmentation"]["cases_evaluated"] != len(item["evaluated_ids"]):
                raise ValueError("Case count mismatch")
        for key in SETTINGS:
            if same.get(key) is None or same[key] != cross.get(key):
                raise ValueError(f"{source}: incompatible {key}")
        if cross.get("source_test_split_sha256") != same.get("test_split_sha256"):
            raise ValueError("Source split mismatch")
    for same, cross in ((bus, busi_to_bus), (busi, bus_to_busi)):
        for key in TARGET_SETTINGS:
            if same.get(key) is None or same[key] != cross.get(key):
                raise ValueError(f"Target dataset {same['dataset']}: incompatible {key}")


def result_row(source, target, summary):
    seg = summary["segmentation"]
    row = {
        "source_dataset": source, "target_dataset": target,
        "domain": "in_domain" if source == target else "cross_domain",
        "cases": seg["cases_evaluated"], "mean_dice": seg["mean_dice"],
        "mean_iou": seg["mean_iou"], "mean_hd95_px": seg["mean_hd95_px"],
        "mean_hd95_defined_only_px": seg["mean_hd95_defined_only_px"],
        "hd95_defined_cases": seg["hd95_defined_cases"],
        "source_selection_split": summary["selection_split"],
    }
    for region in ("all", "boundary"):
        for key in ("sdf_mae", "mean_r", "spearman", "high_minus_low_r"):
            stat = summary["reliability"][region][key]
            for field in ("mean", "std", "n"):
                row[f"{region}_{key}_{field}"] = stat[field]
    return row


def differences(rows):
    out = []
    for source in ("bus", "busi"):
        a, b = [r for r in rows if r["source_dataset"] == source]
        delta = {"source_dataset": source, "in_domain_cases": a["cases"],
                 "cross_domain_cases": b["cases"]}
        for key in ("mean_dice", "mean_iou", "mean_hd95_px",
                    "all_sdf_mae_mean", "all_mean_r_mean", "all_spearman_mean",
                    "boundary_sdf_mae_mean", "boundary_mean_r_mean", "boundary_spearman_mean"):
            delta["delta_"+key] = b[key]-a[key] if a[key] is not None and b[key] is not None else None
        out.append(delta)
    return out


def render(directory, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for ax, region, metric in zip(axes.flat, ("all","all","boundary","boundary"),
                                  ("sdf_mae","mean_r","sdf_mae","mean_r")):
        for i, source in enumerate(("bus","busi")):
            selected = [r for r in rows if r["source_dataset"] == source]
            x = np.array([0,1]) + i*0.12
            y = [r[f"{region}_{metric}_mean"] for r in selected]
            ax.plot(x, [np.nan if v is None else v for v in y], "o-", label=source.upper())
        ax.set_xticks([.06,1.06], ["In-domain","Cross-domain"])
        ax.set_ylabel("SDF MAE" if metric=="sdf_mae" else "Mean reliability")
        ax.set_title("All pixels" if region=="all" else "Boundary band")
        if metric=="mean_r":
            ax.set_ylim(0,1)
    axes[0,0].legend(title="Source weights")
    fig.savefig(directory/"cross_geometry.png",dpi=180)
    plt.close(fig)


def run(args):
    inputs = [Path(p).resolve() for p in
              (args.bus, args.busi, args.bus_to_busi, args.busi_to_bus)]
    directory = Path(args.output_dir).resolve()
    if any(directory == p.parent or p.parent in directory.parents for p in inputs):
        raise ValueError("Output must not be inside input analysis directories")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(directory)
    bus, busi, bt, it = [json.loads(p.read_text(encoding="utf-8")) for p in inputs]
    validate_summaries(bus,busi,bt,it)
    rows = [result_row("bus","bus",bus), result_row("bus","busi",bt),
            result_row("busi","busi",busi), result_row("busi","bus",it)]
    delta = differences(rows)
    if args.plots:
        import matplotlib
    directory.mkdir(parents=True,exist_ok=True)
    write_csv(directory/"comparison.csv",rows)
    write_csv(directory/"domain_shift.csv",delta)
    write_json(directory/"summary.json",{
        "experiment_type":"cross_geometry_comparison", "retrained":False,
        "inputs":[str(p) for p in inputs], "rows":rows, "cross_minus_in_domain":delta,
        "interpretation":"Descriptive differences between distinct image sets; not paired by patient. No causal or clinical generalization claim.",
        "checkpoint_sha256":{"bus":bus["checkpoint_sha256"],"busi":busi["checkpoint_sha256"]},
    })
    if args.plots:
        render(directory,rows)
    print(json.dumps(delta,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("bus","busi","bus-to-busi","busi-to-bus","output-dir"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--plots",action="store_true")
    run(p.parse_args())
