"""Create fair, GMS-style contour comparisons from existing StructDiffSeg runs712 results.

Uses the VERIFIED original output layout (no model inference, no editing source files):
  runs712/{bus,busi,glas}_{unet,pmrnet,spmnet,unetrpp,diffunet,gms}/test_results/
      004_000088_image.png, 004_000088_gt.png, 004_000088_pred.png
  runs712/ours/evaluation_256/{bus,busi,glas}/test/predicted_masks/
      000088.png, benign_16.png, 1.png

Unlike ranking by Ours-minus-best DSC, this script excludes severe baseline failures.
The default fair-case eligibility rules are:
  - EVERY baseline DSC >= 0.50 (no DSC=0)
  - Ours DSC >= 0.85
  - -0.02 <= (Ours DSC - best baseline DSC) <= 0.30
Selected eligible cases are sampled along the baseline-quality distribution,
not ranked by largest advantage. Thresholds are tunable via CLI. If there
aren't enough eligible cases, it reports this clearly; it NEVER silently
relaxes the conditions and picks failed predictions.

Visuals mimic paper contour comparisons:
  each column shows the SAME input image at 256x256;
  Ground Truth column: GT boundary in GREEN;
  model columns: GT boundary GREEN + prediction boundary YELLOW;
  optional per-case DSC captions (off by default).

Run in the StructDiffSeg project root:
  python build_paper_contour_comparison.py --dataset bus --count 5
  python build_paper_contour_comparison.py --dataset all --count 4
  python build_paper_contour_comparison.py --dataset bus --cases 000029 000057
  python build_paper_contour_comparison.py --dataset bus --min-baseline-dsc 0.40 --count 5

Outputs are ONLY under runs712/paper_contour_comparison/<dataset>/ by default.
Requires: Pillow, numpy, scipy and your existing reevaluate_unet_gms256.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, binary_dilation

from reevaluate_unet_gms256 import case_metrics

ROOT = Path(__file__).resolve().parent
DATASETS = ("bus", "busi", "glas")
BASELINES = ("unet", "pmrnet", "spmnet", "unetrpp", "diffunet", "gms")
MODELS = (*BASELINES, "ours")
DISPLAY = {"unet": "U-Net", "pmrnet": "PMRNet", "spmnet": "SPMNet",
           "unetrpp": "UNETR++", "diffunet": "Diff-UNet", "gms": "GMS", "ours": "Ours"}
SIZE = (256, 256)
PATTERN = re.compile(r"^(\d{3})_(.+)_(image|gt|pred)\.png$", re.IGNORECASE)
NEAREST = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
GREEN = np.array((0, 255, 0), dtype=np.float32)
YELLOW = np.array((255, 235, 0), dtype=np.float32)


def font(size=16, bold=False):
    candidates = [
        "C:/Windows/Fonts/timesbd.ttf" if bold else "C:/Windows/Fonts/times.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def read_baseline(runs, dataset, model):
    folder = runs / f"{dataset}_{model}" / "test_results"
    if not folder.is_dir():
        raise FileNotFoundError(f"No baseline result directory: {folder}")
    cases = {}
    for path in folder.glob("*.png"):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        _, case_id, role = match.groups()
        fields = cases.setdefault(case_id, {})
        if role in fields:
            raise ValueError(f"Duplicate {model} {case_id} {role}: {fields[role]}, {path}")
        fields[role] = path
    if not cases:
        raise ValueError(f"No recognized PNG triplets in {folder}")
    incomplete = {k: sorted({"image", "gt", "pred"} - set(v)) for k, v in cases.items()
                  if set(v) != {"image", "gt", "pred"}}
    if incomplete:
        raise ValueError(f"Incomplete PNG groups in {folder}: {list(incomplete.items())[:5]}")
    return cases


def read_ours(runs, dataset):
    folder = runs / "ours" / "evaluation_256" / dataset / "test" / "predicted_masks"
    if not folder.is_dir():
        raise FileNotFoundError(f"No Ours predictions directory: {folder}")
    files = {p.stem: p for p in folder.glob("*.png")}
    if not files:
        raise ValueError(f"No Ours PNG in {folder}")
    return files


def mask(path):
    with Image.open(path) as im:
        if im.size != SIZE:
            raise ValueError(f"Mask is not 256x256: {path} ({im.size})")
        a = np.asarray(im.convert("L"))
    unique = np.unique(a)
    if not np.isin(unique, [0, 1, 255]).all():
        raise ValueError(f"Non-binary mask values: {path}: {unique[:12]}")
    return a > 0


def rgb_image(path):
    with Image.open(path) as im:
        if im.size != SIZE:
            raise ValueError(f"Image is not 256x256: {path} ({im.size})")
        return np.asarray(im.convert("RGB")).copy()


def selection_reason(row, args):
    faults = []
    if row["min_baseline_DSC"] < args.min_baseline_dsc:
        faults.append("baseline_DSC_too_low")
    if row["ours_DSC"] < args.min_ours_dsc:
        faults.append("ours_DSC_too_low")
    if row["ours_minus_best_DSC"] < args.min_gain:
        faults.append("ours_gain_too_low")
    if row["ours_minus_best_DSC"] > args.max_gain:
        faults.append("gap_too_extreme")
    return ";".join(faults)


def annotate_boundary(img: np.ndarray, gt, pred=None, thickness=2):
    """GT contour green, predicted contour yellow, both on the same image.

    GT is a slightly wider outline, prediction a thin outline, so coincident
    boundaries retain some green next to yellow instead of obscuring it.
    """
    structure = np.ones((3, 3), dtype=bool)
    gt_border = gt & ~binary_erosion(gt, structure=structure, border_value=0)
    if thickness > 1:
        gt_border = binary_dilation(gt_border, structure=structure, iterations=thickness - 1)
    output = img.astype(np.float32).copy()
    output[gt_border] = GREEN
    if pred is not None:
        pred_border = pred & ~binary_erosion(pred, structure=structure, border_value=0)
        output[pred_border] = YELLOW
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8), "RGB")


def draw_row(case_id, image, gt, preds, metrics, *, tile=220, show_dsc=False):
    cols = [("Ground Truth", None)] + [(DISPLAY[m], m) for m in MODELS]
    left = 110
    gap = 7
    header_h = 39
    metrics_h = 25 if show_dsc else 0
    right = 16
    w = left + len(cols) * (tile + gap) + right
    h = header_h + tile + metrics_h + 12
    canvas = Image.new("RGB", (w, h), "white")
    drawer = ImageDraw.Draw(canvas)
    label_font = font(17, bold=True)
    smaller_font = font(15)
    drawer.text((10, header_h + tile/2), str(case_id), fill="black", font=label_font, anchor="lm")
    for i, (title, model) in enumerate(cols):
        xx = left + i * (tile + gap)
        drawer.text((xx + tile/2, 6), title, fill="black", font=label_font, anchor="mt")
        picture = annotate_boundary(image, gt, None if model is None else preds[model])
        picture = picture.resize((tile, tile), resample=BILINEAR)
        canvas.paste(picture, (xx, header_h))
        if show_dsc and model is not None:
            drawer.text((xx + tile/2, header_h + tile + 3),
                        f"DSC {metrics[model]['DSC']:.3f}", fill="black", font=smaller_font, anchor="mt")
    return canvas


def montage(rows, cases, target, *, tile=200, show_dsc=False):
    if not rows:
        return
    rendered = [draw_row(k, *cases[k], tile=tile, show_dsc=show_dsc) for k in rows]
    gap = 9
    out = Image.new("RGB", (max(r.width for r in rendered),
                            sum(r.height for r in rendered) + gap*(len(rendered)-1) + 24), "white")
    y = 0
    for r in rendered:
        out.paste(r, (0, y))
        y += r.height + gap
    ImageDraw.Draw(out).text((20, out.height-19), "Green: Ground Truth    Yellow: Prediction",
                             fill="black", font=font(14))
    out.save(target)


def choose_evenly_spaced(rows, count):
    """Draw across baseline performance quantiles, not biggest Ours gains."""
    ordered = sorted(rows, key=lambda r: (r["mean_baseline_DSC"], r["case_id"]))
    if len(ordered) <= count:
        return [x["case_id"] for x in ordered]
    positions = np.linspace(0.1*(len(ordered)-1), 0.9*(len(ordered)-1), count)
    available = set(range(len(ordered)))
    chosen = []
    for position in positions:
        index = min(available, key=lambda j: (abs(j-position), j))
        available.remove(index)
        chosen.append(ordered[index]["case_id"])
    return chosen


def export_csv(file, rows):
    if not rows:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def process(runs, output, dataset, args):
    ours = read_ours(runs, dataset)
    baseline = {m: read_baseline(runs, dataset, m) for m in BASELINES}
    ids = {"ours": set(ours), **{m: set(baseline[m]) for m in BASELINES}}
    common = set.intersection(*ids.values())
    all_ids = set.union(*ids.values())
    if common != all_ids:
        report = {m: sorted(all_ids - xs)[:12] for m, xs in ids.items()}
        raise ValueError(f"{dataset}: not all models have same cases! Missing examples: {report}")
    if not common:
        raise ValueError(f"No matching cases found for {dataset}")
    out = output/dataset
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    case_data = {}
    source_manifest = []
    for case_id in sorted(common):
        gt_file = baseline["unet"][case_id]["gt"]
        gt = mask(gt_file)
        image = rgb_image(baseline["unet"][case_id]["image"])
        for m in BASELINES:
            if not np.array_equal(gt, mask(baseline[m][case_id]["gt"])):
                raise ValueError(f"GT mismatch for dataset={dataset}, case={case_id}, model={m}")
        pred = {m: mask(baseline[m][case_id]["pred"]) for m in BASELINES}
        pred["ours"] = mask(ours[case_id])
        metrics = {m: case_metrics(pred[m], gt) for m in MODELS}
        baseline_dsc = np.array([metrics[m]["DSC"] for m in BASELINES])
        ours_dsc = metrics["ours"]["DSC"]
        margin = ours_dsc - float(baseline_dsc.max())
        row = {"case_id": case_id, "min_baseline_DSC": float(baseline_dsc.min()),
               "mean_baseline_DSC": float(baseline_dsc.mean()),
               "best_baseline_DSC": float(baseline_dsc.max()),
               "ours_minus_best_DSC": float(margin)}
        for m in MODELS:
            row.update({f"{m}_DSC": float(metrics[m]["DSC"]),
                        f"{m}_IoU": float(metrics[m]["IoU"]),
                        f"{m}_HD95_px_256": float(metrics[m]["HD95_px_256"])})
        row["excluded_because"] = selection_reason(row, args)
        row["eligible"] = not bool(row["excluded_because"])
        rows.append(row)
        case_data[case_id] = (image, gt, pred, metrics)
        source_manifest.append({"case_id": case_id,
                                "image": str(baseline["unet"][case_id]["image"]),
                                "gt": str(gt_file),
                                **{m: str(baseline[m][case_id]["pred"]) for m in BASELINES},
                                "ours": str(ours[case_id])})

    export_csv(out/"all_case_metrics.csv", rows)
    export_csv(out/"source_manifest.csv", source_manifest)
    eligible = [r for r in rows if r["eligible"]]
    export_csv(out/"eligible_candidates.csv", eligible)
    if args.cases:
        unknown = set(args.cases) - set(common)
        if unknown:
            raise ValueError(f"Cases not in all 7 models on {dataset}: {sorted(unknown)}")
        selected = list(dict.fromkeys(args.cases))
        print(f"[{dataset}] Manually selected {len(selected)} cases; eligibility filters not applied to --cases.")
    else:
        selected = choose_evenly_spaced(eligible, args.count)

    for case_id in selected:
        folder = out/"cases"/case_id
        folder.mkdir(parents=True, exist_ok=True)
        case = case_data[case_id]
        draw_row(case_id, *case, tile=args.tile, show_dsc=args.show_dsc).save(folder/"contours.png")
    montage(selected, case_data, out/"paper_contour_overview.png", tile=args.tile, show_dsc=args.show_dsc)
    stats = {"dataset": dataset, "matched_cases": len(common), "eligible_cases": len(eligible),
             "selected_cases": selected,
             "criteria": {"min_baseline_DSC_each": args.min_baseline_dsc,
                          "min_ours_DSC": args.min_ours_dsc,
                          "min_ours_minus_best_DSC": args.min_gain,
                          "max_ours_minus_best_DSC": args.max_gain},
             "selection": "Evenly distributed quantiles of mean baseline DSC among eligible cases; NOT top Ours margin",
             "warning": "Qualitative candidates, not a substitute for aggregate test-set performance."}
    (out/"selection_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{dataset}] {len(common)} matched, {len(eligible)} eligible, {len(selected)} selected")
    print(f"  Selected: {selected}")
    if not eligible and not args.cases:
        print("  NO ELIGIBLE CASES under current rules. See all_case_metrics.csv and lower")
        print("  --min-baseline-dsc or --min-ours-dsc explicitly if justified; no failures were selected.")
    elif len(eligible) < args.count and not args.cases:
        print(f"  Only {len(eligible)} pass; requested {args.count}. Criteria were not weakened.")
    print(f"  Output: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", choices=(*DATASETS, "all"), default="bus")
    p.add_argument("--runs-dir", type=Path, default=Path("runs712"))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--min-baseline-dsc", type=float, default=0.50,
                   help="Every baseline must have at least this DSC (no DSC=0)")
    p.add_argument("--min-ours-dsc", type=float, default=0.85)
    p.add_argument("--min-gain", type=float, default=-0.02,
                   help="Minimum Ours DSC - BEST baseline DSC")
    p.add_argument("--max-gain", type=float, default=0.30,
                   help="Maximum Ours DSC - BEST baseline DSC; avoids extreme margins")
    p.add_argument("--cases", nargs="+", default=None,
                   help="Manually select exact case IDs; bypass fairness criteria")
    p.add_argument("--tile", type=int, default=210)
    p.add_argument("--show-dsc", action="store_true", help="Include DSC captions below images")
    args = p.parse_args()
    if args.count < 1 or not 128 <= args.tile <= 512:
        p.error("--count must be >= 1 and --tile within [128, 512]")
    if not (0 <= args.min_baseline_dsc <= 1 and 0 <= args.min_ours_dsc <= 1):
        p.error("DSC thresholds must be in [0, 1]")
    if args.min_gain > args.max_gain:
        p.error("--min-gain must be <= --max-gain")
    runs = (ROOT / args.runs_dir).resolve()
    output = ((ROOT / args.output_dir).resolve() if args.output_dir
              else runs / "paper_contour_comparison")
    for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
        process(runs, output, dataset, args)


if __name__ == "__main__":
    main()
