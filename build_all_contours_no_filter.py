"""GMS-style contour comparisons for ALL saved GlaS/BUS/BUSI test cases.

With --no-filter every matched case is displayed, even when Ours has a lower
Dice score than one or more baselines. Without it, the original eligibility
criterion (Ours DSC >= best of six baselines) is preserved.
With --show-dsc, DSC is displayed under each predicted model image.

Examples (run from StructDiffSeg project root):
  python build_all_contours_no_filter.py --dataset glas --no-filter --show-dsc --sort case
  python build_all_contours_no_filter.py --dataset all --no-filter --show-dsc

Requires Pillow, numpy, scipy and reevaluate_unet_gms256.py.
All inputs under runs712 are read-only. Outputs use separate folder by default.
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


def selection_reason(row):
    """Only eligibility rule: Ours DSC >= max(DSC of all six baselines)."""
    if row["ours_DSC"] < row["best_baseline_DSC"]:
        return "ours_DSC_lower_than_at_least_one_baseline"
    return ""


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


def export_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def natural_sort_key(value):
    return tuple((0, int(bit)) if bit.isdigit() else (1, bit.casefold())
                 for bit in re.split(r"(\d+)", value))


def process(runs, output, dataset, args):
    ours = read_ours(runs, dataset)
    baseline = {m: read_baseline(runs, dataset, m) for m in BASELINES}
    ids = {"ours": set(ours), **{m: set(baseline[m]) for m in BASELINES}}
    common = set.intersection(*ids.values())
    all_ids = set.union(*ids.values())
    if common != all_ids:
        report = {m: sorted(all_ids - xs, key=natural_sort_key)[:12] for m, xs in ids.items()}
        raise ValueError(f"{dataset}: models have different case sets. Missing: {report}")
    if not common:
        raise ValueError(f"{dataset}: no matching cases")

    out = output / dataset
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{dataset}] Checking {len(common)} cases, six baselines + Ours...", flush=True)
    rows, manifest = [], []
    for n, case_id in enumerate(sorted(common, key=natural_sort_key), 1):
        gt_file = baseline["unet"][case_id]["gt"]
        gt = mask(gt_file)
        for model in BASELINES:
            if not np.array_equal(gt, mask(baseline[model][case_id]["gt"])):
                raise ValueError(f"GT mismatch: {dataset} / {case_id} / {model}")
        preds = {model: mask(baseline[model][case_id]["pred"]) for model in BASELINES}
        preds["ours"] = mask(ours[case_id])
        scores = {model: case_metrics(preds[model], gt) for model in MODELS}
        baseline_scores = [scores[m]["DSC"] for m in BASELINES]
        ours_dsc = float(scores["ours"]["DSC"])
        best = float(max(baseline_scores))
        row = {
            "case_id": case_id,
            "ours_DSC": ours_dsc,
            "best_baseline_DSC": best,
            "ours_minus_best_DSC": ours_dsc - best,
            "min_baseline_DSC": float(min(baseline_scores)),
            "mean_baseline_DSC": float(np.mean(baseline_scores)),
        }
        for model in MODELS:
            row.update({
                f"{model}_DSC": float(scores[model]["DSC"]),
                f"{model}_IoU": float(scores[model]["IoU"]),
                f"{model}_HD95_px_256": float(scores[model]["HD95_px_256"]),
            })
        row["excluded_because"] = selection_reason(row)
        row["eligible"] = (row["excluded_because"] == "")
        rows.append(row)
        manifest.append({
            "case_id": case_id,
            "image": str(baseline["unet"][case_id]["image"]),
            "gt": str(gt_file),
            **{m: str(baseline[m][case_id]["pred"]) for m in BASELINES},
            "ours": str(ours[case_id]),
        })
        if n % 25 == 0 or n == len(common):
            print(f"[{dataset}] Measured {n}/{len(common)}", flush=True)

    # Keep the DSC-rule result as a separate informational classification.
    # --no-filter changes ONLY the gallery population; it does not rewrite
    # a failed comparison as "eligible" in the metrics tables.
    eligible = [row for row in rows if row["eligible"]]
    excluded = [row for row in rows if not row["eligible"]]
    gallery = list(rows) if args.no_filter else list(eligible)
    row_fields = list(rows[0])
    manifest_fields = list(manifest[0])
    export_csv(out / "all_case_metrics.csv", rows, row_fields)
    export_csv(out / "eligible_cases.csv", eligible, row_fields)
    export_csv(out / "excluded_cases.csv", excluded, row_fields)
    export_csv(out / "gallery_cases.csv", gallery, row_fields)
    export_csv(out / "source_manifest.csv", manifest, manifest_fields)

    # Sorting affects viewing order only, never which cases are displayed.
    if args.sort == "baseline_quality":
        gallery.sort(key=lambda r: (-r["min_baseline_DSC"], -r["mean_baseline_DSC"], natural_sort_key(r["case_id"])))
    elif args.sort == "gain":
        gallery.sort(key=lambda r: (-r["ours_minus_best_DSC"], natural_sort_key(r["case_id"])))
    else:
        gallery.sort(key=lambda r: natural_sort_key(r["case_id"]))

    # Unique subdirectory to avoid touching previous manuscript comparison outputs.
    case_dir = out / "cases"
    pages_dir = out / "pages"
    case_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    # Re-running this specific script clears only its own recognized generated PNGs.
    for old in case_dir.glob("*_contours.png"):
        old.unlink()
    for old in pages_dir.glob("page_*.png"):
        old.unlink()

    lookup = {item["case_id"]: item for item in manifest}
    page_manifest = []
    page_rows = []
    page_index = 1
    for idx, row in enumerate(gallery):
        case_id = row["case_id"]
        paths = lookup[case_id]
        image = rgb_image(Path(paths["image"]))
        gt = mask(Path(paths["gt"]))
        preds = {m: mask(Path(paths[m])) for m in MODELS}
        scores = {m: {"DSC": row[f"{m}_DSC"]} for m in MODELS}
        picture = draw_row(case_id, image, gt, preds, scores,
                           tile=args.tile, show_dsc=args.show_dsc)
        case_file = case_dir / f"{case_id}_contours.png"
        picture.save(case_file)
        page_rows.append(picture)
        page_manifest.append({"case_id": case_id,
                              "page": f"page_{page_index:03d}.png",
                              "case_png": str(case_file.relative_to(out)),
                              "ours_DSC": row["ours_DSC"],
                              "best_baseline_DSC": row["best_baseline_DSC"],
                              "min_baseline_DSC": row["min_baseline_DSC"]})
        if len(page_rows) == args.page_size or idx == len(gallery) - 1:
            gap = 10
            page_width = max(p.width for p in page_rows)
            page_height = sum(p.height for p in page_rows) + gap * (len(page_rows) - 1) + 30
            sheet = Image.new("RGB", (page_width, page_height), "white")
            y = 0
            for panel in page_rows:
                sheet.paste(panel, (0, y))
                y += panel.height + gap
            ImageDraw.Draw(sheet).text((16, page_height - 24),
                "Green: Ground Truth    Yellow: Prediction",
                fill="black", font=font(15))
            sheet.save(pages_dir / f"page_{page_index:03d}.png")
            page_index += 1
            page_rows = []

    export_csv(out / "gallery_index.csv", page_manifest,
               ["case_id", "page", "case_png", "ours_DSC", "best_baseline_DSC", "min_baseline_DSC"])

    summary = {
        "dataset": dataset,
        "matched_cases": len(common),
        "eligible_cases_under_dsc_rule": len(eligible),
        "excluded_cases_under_dsc_rule": len(excluded),
        "gallery_cases": len(gallery),
        "no_filter": bool(args.no_filter),
        "rule": "all matched test cases (no filter)" if args.no_filter else
                "Ours DSC >= max(DSC of U-Net, PMRNet, SPMNet, UNETR++, Diff-UNet, GMS)",
        "other_thresholds": "none",
        "ordering_for_visual_review_only": args.sort,
        "pages": page_index - 1,
        "page_size": args.page_size,
        "evaluation": "256x256 binary masks, case_metrics from reevaluate_unet_gms256.py",
        "note": "Visual selection only; quantitative experiment must report the full test set.",
    }
    (out / "filter_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{dataset}] Matched {len(common)}, gallery {len(gallery)}, "
          f"DSC-rule qualified {len(eligible)}, DSC-rule excluded {len(excluded)}, "
          f"gallery pages {page_index-1}", flush=True)
    print(f"[{dataset}] Saved in: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs712"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--page-size", type=int, default=8,
                        help="Rows per overview page; every qualified case is included")
    parser.add_argument("--sort", choices=("baseline_quality", "case", "gain"),
                        default="baseline_quality", help="Browsing order only")
    parser.add_argument("--tile", type=int, default=220,
                        help="Visual tile size (underlying masks are always 256x256)")
    parser.add_argument("--show-dsc", action="store_true",
                        help="Display individual DSC values below the contour images")
    parser.add_argument("--no-filter", action="store_true",
                        help="Include ALL cases in the gallery regardless of Ours DSC")
    args = parser.parse_args()
    if args.page_size < 1 or not 128 <= args.tile <= 512:
        parser.error("--page-size must be >= 1, --tile must be 128..512")
    runs = (ROOT / args.runs_dir).resolve()
    output = ((ROOT / args.output_dir).resolve() if args.output_dir
              else runs / ("paper_contour_all_cases" if args.no_filter else "paper_contour_all_dsc_filter"))
    for dataset in (DATASETS if args.dataset == "all" else (args.dataset,)):
        process(runs, output, dataset, args)


if __name__ == "__main__":
    main()
