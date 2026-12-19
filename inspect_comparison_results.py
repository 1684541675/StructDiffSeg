"""Read-only inspection of the actual local 18 baseline results and Ours outputs.

Put this file in D:/code/Python/MedSeg/StructDiffSeg and run:
    python inspect_comparison_results.py

Optional:
    python inspect_comparison_results.py --project-root "D:/code/Python/MedSeg/StructDiffSeg"

It does not load models, change files, move masks, or calculate/rewrite metrics.
Produces a small ZIP report containing discovered paths, filenames,
CSV columns and sample rows, PNG sizes/modes/pixel values, and ID overlaps.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

DATASETS = ("bus", "busi", "glas")
MODELS = ("diffunet", "gms", "pmrnet", "spmnet", "unet", "unetrpp")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path)


def csv_details(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"name": path.name, "bytes": path.stat().st_size}
    try:
        with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as fp:
            preview = [fp.readline() for _ in range(5)]
        content = "".join(preview)
        if not content:
            info["error"] = "CSV is empty"
            return info
        delimiter = ";" if ";" in preview[0] and "," not in preview[0] else ","
        parsed = list(csv.reader(content.splitlines(), delimiter=delimiter))
        info["delimiter"] = delimiter
        info["first_line_raw"] = preview[0].rstrip("\r\n")[:450]
        info["fields_as_read"] = parsed[0][:35] if parsed else []
        info["first_data_rows"] = [r[:35] for r in parsed[1:4]]
        # No assumption that the first line is a header: show it verbatim above.
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def image_details(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"name": path.name, "bytes": path.stat().st_size}
    try:
        from PIL import Image
        with Image.open(path) as im:
            info["width"], info["height"] = im.size
            info["mode"] = im.mode
            info["format"] = im.format
            # getextrema avoids numpy and is cheap for most images.
            info["channel_ranges"] = im.getextrema()
            colors = im.getcolors(maxcolors=12)
            if colors is None:
                info["pixel_values"] = "more than 12 distinct color values"
            else:
                info["pixel_values"] = [
                    {"count": int(count), "value": val}
                    for count, val in sorted(colors, key=lambda kv: kv[0], reverse=True)
                ]
    except ImportError:
        info["warning"] = "Pillow not available; install Pillow to inspect image size and pixels"
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def group_pngs(files: list[Path]) -> dict[str, Any]:
    roles: dict[str, dict[str, str]] = {"image": {}, "gt": {}, "pred": {}}
    other = []
    collisions = []
    for file in files:
        if file.suffix.lower() not in IMAGE_EXTS:
            continue
        match = re.fullmatch(r"(.+)_(image|gt|pred)", file.stem)
        if not match:
            other.append(file.name)
            continue
        prefix, role = match.groups()
        # For baseline names, 004_000088_pred.png -> 000088.
        # Preserve the actual prefix as well; never silently use it as an ID.
        stripped = re.sub(r"^\d{3}_", "", prefix)
        if stripped in roles[role]:
            collisions.append(f"{role}:{stripped}: {roles[role][stripped]} vs {file.name}")
        else:
            roles[role][stripped] = file.name
    all_ids = set().union(*(set(v) for v in roles.values()))
    complete = set(roles["pred"]) & set(roles["gt"]) & set(roles["image"])
    return {
        "role_counts": {k: len(v) for k, v in roles.items()},
        "recognized_case_ids": {k: sorted(v) for k, v in roles.items()},
        "example_mapping": [
            {"case_id": case, **{role: roles[role].get(case) for role in roles}}
            for case in sorted(all_ids)[:8]
        ],
        "complete_triplet_count": len(complete),
        "missing_roles": {
            k: sorted(all_ids - set(v))[:12] for k, v in roles.items()
        },
        "unclassified_image_files_count": len(other),
        "unclassified_image_files_sample": sorted(other)[:12],
        "duplicate_id_collisions": collisions[:20],
    }


def inspect_folder(folder: Path, root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"path": rel(folder, root), "exists": folder.is_dir()}
    if not folder.is_dir():
        return info
    entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
    files = [x for x in entries if x.is_file()]
    images = [x for x in files if x.suffix.lower() in IMAGE_EXTS]
    csvs = [x for x in files if x.suffix.lower() == ".csv"]
    info.update({
        "subdirectories": [x.name for x in entries if x.is_dir()][:40],
        "file_count": len(files),
        "first_20_files": [x.name for x in files[:20]],
        "extensions": dict(Counter(x.suffix.lower() for x in files)),
        "csvs": [csv_details(x) for x in csvs[:6]],
        "images_count": len(images),
        "example_images": [image_details(x) for x in images[:3]],
        "png_role_analysis": group_pngs(images),
    })
    return info


def discover_folders(base: Path, root: Path) -> list[dict[str, Any]]:
    """Inspect actual directory contents, not just a hardcoded test_results folder."""
    if not base.is_dir():
        return [{"path": rel(base, root), "exists": False}]
    found = []
    folders = [base]
    # Include immediate children and grandchildren, no deep scan of checkpoints.
    for child in sorted(base.iterdir()):
        if child.is_dir():
            folders.append(child)
            for grandchild in sorted(child.iterdir()):
                if grandchild.is_dir():
                    folders.append(grandchild)
    for folder in folders:
        if folder == base:
            found.append(inspect_folder(folder, root))
            continue
        if any(f.is_file() and (f.suffix.lower() in IMAGE_EXTS or f.suffix.lower() == ".csv")
               for f in folder.iterdir()):
            found.append(inspect_folder(folder, root))
    return found


def collect_ours(root: Path, dataset: str) -> dict[str, Any]:
    base = root / "runs712" / "ours" / "evaluation_256" / dataset / "test"
    predictions = base / "predicted_masks"
    result = {
        "test_folder": inspect_folder(base, root),
        "prediction_folder": inspect_folder(predictions, root),
    }
    if predictions.is_dir():
        images = [f for f in predictions.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        result["prediction_ids"] = sorted(f.stem for f in images)
        result["prediction_count"] = len(images)
    return result


def overlap_report(baseline: dict[str, Any], ours_ids: set[str]) -> dict[str, Any]:
    all_candidates = []
    for folder in baseline.get("folders", []):
        grouped = folder.get("png_role_analysis", {})
        predictions = grouped.get("recognized_case_ids", {}).get("pred", [])
        if predictions:
            matches = set(predictions) & ours_ids
            all_candidates.append({
                "folder": folder["path"],
                "baseline_pred_count": len(predictions),
                "overlap_count": len(matches),
                "overlap_sample": sorted(matches)[:10],
                "missing_in_ours_sample": sorted(set(predictions) - ours_ids)[:10],
                "missing_in_baseline_sample": sorted(ours_ids - set(predictions))[:10],
            })
    return {"candidates": all_candidates}


def format_text(report: dict[str, Any]) -> str:
    lines = [
        "STRUCTDIFFSEG LOCAL RESULTS INSPECTION", "=" * 62,
        f"Project root: {report['project_root']}",
        "READ ONLY. No original result files were modified.",
        "",
    ]
    for dataset, block in report["datasets"].items():
        lines += [f"{'=' * 22} {dataset.upper()} {'=' * 22}"]
        ours = block["ours"]
        lines.append(f"OURS folder: {ours['prediction_folder']['path']}")
        lines.append(f"OURS exists: {ours['prediction_folder']['exists']}; files={ours.get('prediction_count', 0)}")
        lines.append("OURS sample filenames: " + ", ".join(ours['prediction_folder'].get('first_20_files', [])[:10]))
        lines.append("OURS result CSVs: " + str([c.get('fields_as_read') for c in ours['test_folder'].get('csvs', [])]))
        lines.append("OURS image examples: " + str(ours['prediction_folder'].get('example_images', [])[:2]))
        lines.append("")
        for name, item in block["models"].items():
            lines.append(f"-- {name.upper()} --")
            for folder in item["folders"]:
                if not folder.get("exists"):
                    lines.append(f"MISSING: {folder['path']}")
                    continue
                lines.append(f"Folder: {folder['path']} | image_files={folder.get('images_count')} | all_files={folder.get('file_count')}")
                lines.append(f"Direct subfolders: {folder.get('subdirectories')}")
                if folder.get("images_count"):
                    group = folder.get("png_role_analysis", {})
                    lines.append(f"Roles counts: {group.get('role_counts')}; complete triples={group.get('complete_triplet_count')}")
                    lines.append(f"Filename examples: {folder.get('first_20_files', [])[:9]}")
                    lines.append(f"Case ID mapping examples: {group.get('example_mapping', [])[:3]}")
                    lines.append(f"Image details: {folder.get('example_images', [])[:2]}")
                for csv_info in folder.get("csvs", []):
                    lines.append(f"CSV {csv_info['name']} | FIRST RAW LINE: {csv_info.get('first_line_raw')}")
                    lines.append(f"CSV parsed first rows: {csv_info.get('first_data_rows', [])[:2]}")
            for pair in item.get("overlap", {}).get("candidates", []):
                lines.append(f"Ours overlap: {pair['overlap_count']}/{pair['baseline_pred_count']} | folder={pair['folder']}")
                lines.append(f"Only baseline examples: {pair['missing_in_ours_sample']}")
                lines.append(f"Only Ours examples: {pair['missing_in_baseline_sample']}")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.project_root.resolve()
    runs = root / "runs712"
    if not runs.is_dir():
        raise SystemExit(f"Cannot find runs712 at: {runs}\nPlace script in StructDiffSeg or pass --project-root")

    report: dict[str, Any] = {"project_root": str(root), "datasets": {}}
    for dataset in DATASETS:
        ours = collect_ours(root, dataset)
        ours_ids = set(ours.get("prediction_ids", []))
        block: dict[str, Any] = {"ours": ours, "models": {}}
        for model in MODELS:
            model_root = runs / f"{dataset}_{model}"
            baseline = {"folders": discover_folders(model_root, root)}
            baseline["overlap"] = overlap_report(baseline, ours_ids)
            block["models"][model] = baseline
        report["datasets"][dataset] = block

    out = runs / "_comparison_structure_audit"
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "audit.json"
    text_path = out / "audit.txt"
    zip_path = out / "audit_for_chatgpt.zip"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    text_path.write_text(format_text(report), encoding="utf-8")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, arcname="audit.json")
        archive.write(text_path, arcname="audit.txt")

    print("\n==== LOCAL COMPARISON FILE INSPECTION ====\n")
    for dataset, block in report["datasets"].items():
        print(f"{dataset}: Ours={block['ours'].get('prediction_count', 0)} PNGs")
        for model, item in block["models"].items():
            folders = [f for f in item["folders"] if f.get("images_count", 0)]
            overview = ", ".join(f"{f['path']} ({f['images_count']} images)" for f in folders)
            overlaps = item["overlap"]["candidates"]
            common = ", ".join(f"{x['overlap_count']}/{x['baseline_pred_count']}" for x in overlaps)
            print(f"  {model:8}: {overview or '(no image folder found)'} | overlap={common or 'N/A'}")
    print("\nREAD-ONLY: no originals moved, renamed, or changed.")
    print("Upload this one ZIP here so the file-matching code can be based on actual data:")
    print(zip_path)


if __name__ == "__main__":
    main()
