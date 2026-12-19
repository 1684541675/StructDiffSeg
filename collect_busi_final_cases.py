"""Copy six hand-picked BUSI cases to runs712/final/busi/<short_case_id>/.

Nine unmodified PNG files per case:
    <index>_<case_id>_image.png
    <index>_<case_id>_gt.png
    <index>_<case_id>_pred_{unet,pmrnet,spmnet,unetr++,diffunet,gms,ours}.png

The index is taken from U-Net for CONSISTENT DESTINATION FILENAMES only.
Sources from every model are matched by exact CASE ID, never by index.
All source files are read-only. Existing identical destination files are skipped;
existing different files cause an error unless --overwrite is explicitly given.

Run this file from the StructDiffSeg project root:
    python collect_busi_final_cases.py
    python collect_busi_final_cases.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import filecmp
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

# User-confirmed final BUSI case list, in the requested display order.
SELECTED = (
    ("b109", "benign_109"),
    ("b183", "benign_183"),
    ("b230", "benign_230"),
    ("m85", "malignant_85"),
    ("b343", "benign_343"),
    ("b163", "benign_163"),
)

BASELINES = ("unet", "pmrnet", "spmnet", "unetrpp", "diffunet", "gms")
MODELS = (*BASELINES, "ours")
DEST_MODEL = {"unetrpp": "unetr++"}
FILE_PATTERN = re.compile(
    r"^(?P<index>\d+)_(?P<case_id>(?:benign|malignant)_\d+)_(?P<role>image|gt|pred)\.png$",
    re.IGNORECASE,
)


def scan_baseline(result_dir: Path, wanted: set[str]) -> dict[str, dict]:
    """Discover exact IDs and triplets in the actual test_results directory."""
    if not result_dir.is_dir():
        raise FileNotFoundError(f"缺少结果目录：{result_dir}")
    found: dict[str, dict] = {}
    for file in result_dir.glob("*.png"):
        match = FILE_PATTERN.fullmatch(file.name)
        if match is None:
            continue
        case_id = match.group("case_id").lower()
        if case_id not in wanted:
            continue
        role = match.group("role").lower()
        entry = found.setdefault(case_id, {"index": match.group("index")})
        if role in entry:
            raise ValueError(f"同一病例的 {role} 存在重复文件：{result_dir} / {case_id}")
        if entry["index"] != match.group("index"):
            raise ValueError(f"同一模型内，同一病例的测试序号不一致：{result_dir} / {case_id}")
        entry[role] = file

    for case_id in wanted:
        entry = found.get(case_id)
        if entry is None:
            raise FileNotFoundError(f"未找到病例：{result_dir} / {case_id}")
        missing = {"image", "gt", "pred"} - entry.keys()
        if missing:
            raise FileNotFoundError(f"病例缺少 {sorted(missing)}：{result_dir} / {case_id}")
    return found


def read_png(path: Path, *, mask: bool) -> np.ndarray:
    """Check size, and for masks reject nonbinary pixel values."""
    with Image.open(path) as im:
        if im.format != "PNG":
            raise ValueError(f"不是 PNG：{path}")
        if im.size != (256, 256):
            raise ValueError(f"图片尺寸不是 256×256：{path}，实际 {im.size}")
        arr = np.asarray(im.convert("L") if mask else im.convert("RGB"))
    if mask:
        values = np.unique(arr)
        if not np.isin(values, [0, 1, 255]).all():
            raise ValueError(f"掩码不是二值图：{path}，检测到像素值 {values[:15].tolist()}")
        return arr > 0
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent,
                        help="StructDiffSeg 根目录；默认与本脚本同级")
    parser.add_argument("--dry-run", action="store_true", help="只检查并显示来源，不执行复制")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖目标目录内同名但内容不同的图片")
    args = parser.parse_args()

    root = args.project_root.expanduser().resolve()
    runs = root / "runs712"
    output = runs / "final" / "busi"
    wanted = {case_id for _, case_id in SELECTED}

    # First collect and verify ALL 54 files, before copying anything.
    sources = {model: scan_baseline(runs / f"busi_{model}" / "test_results", wanted)
               for model in BASELINES}
    ours_dir = runs / "ours" / "evaluation_256" / "busi" / "test" / "predicted_masks"
    if not ours_dir.is_dir():
        raise FileNotFoundError(f"未找到 Ours 目录：{ours_dir}")

    jobs: list[dict[str, object]] = []
    for short_id, case_id in SELECTED:
        # Canonical index for the 9 output filenames; model lookup never uses it.
        index = str(sources["unet"][case_id]["index"])
        dest_dir = output / short_id
        image_src = Path(sources["unet"][case_id]["image"])
        gt_src = Path(sources["unet"][case_id]["gt"])
        read_png(image_src, mask=False)
        reference_gt = read_png(gt_src, mask=True)

        # Validate GT for every baseline, to catch case-ID mismatches.
        for model in BASELINES:
            base = sources[model][case_id]
            other_gt = read_png(Path(base["gt"]), mask=True)
            if not np.array_equal(reference_gt, other_gt):
                raise ValueError(f"GT 像素不一致：{case_id}，U-Net 与 {model}。终止复制。")
            read_png(Path(base["pred"]), mask=True)

        ours_src = ours_dir / f"{case_id}.png"
        if not ours_src.is_file():
            raise FileNotFoundError(f"缺少 Ours 预测：{ours_src}")
        read_png(ours_src, mask=True)

        # Order matches the 9 screenshots: GT, Image, Diff-UNet, GMS, Ours,
        # PMRNet, SPMNet, U-Net, UNETR++ (Explorer displays alphabetically).
        names: dict[str, Path] = {
            "gt": gt_src,
            "image": image_src,
            "pred_diffunet": Path(sources["diffunet"][case_id]["pred"]),
            "pred_gms": Path(sources["gms"][case_id]["pred"]),
            "pred_ours": ours_src,
            "pred_pmrnet": Path(sources["pmrnet"][case_id]["pred"]),
            "pred_spmnet": Path(sources["spmnet"][case_id]["pred"]),
            "pred_unet": Path(sources["unet"][case_id]["pred"]),
            "pred_unetr++": Path(sources["unetrpp"][case_id]["pred"]),
        }
        assert len(names) == 9
        for role, src in names.items():
            dest = dest_dir / f"{index}_{case_id}_{role}.png"
            jobs.append({
                "folder": short_id, "case_id": case_id, "role": role,
                "source": src, "destination": dest,
            })

    # Verify destination collisions for all files before making changes.
    for job in jobs:
        src = Path(job["source"])
        dst = Path(job["destination"])
        if dst.exists() and not filecmp.cmp(src, dst, shallow=False) and not args.overwrite:
            raise FileExistsError(
                f"目标已存在不同内容，出于安全考虑不覆盖：{dst}\n"
                f"如果确认需要替换，可添加 --overwrite。"
            )

    print("BUSI 提取计划：")
    print(f"  来源：{runs}")
    print(f"  目标：{output}")
    print("  病例：" + ", ".join(f"{short}={case}" for short, case in SELECTED))
    print(f"  合计：{len(SELECTED)} 个病例 × 9 张 = {len(jobs)} 张 PNG")
    print("  所有病例匹配、尺寸、二值掩码、六个基线 GT 一致性检查通过。")

    if args.dry_run:
        print("\n仅检查（--dry-run），没有复制文件。")
        for job in jobs:
            print(f"  {job['source']} -> {job['destination']}")
        return

    copied = skipped = 0
    for job in jobs:
        src = Path(job["source"])
        dst = Path(job["destination"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and filecmp.cmp(src, dst, shallow=False):
            skipped += 1
            status = "已有相同文件"
        else:
            shutil.copy2(src, dst)
            copied += 1
            status = "已复制"
        # Copy correctness check by content, not just the filename.
        if not filecmp.cmp(src, dst, shallow=False):
            raise IOError(f"复制后文件内容校验失败：{src} -> {dst}")
        print(f"[{job['folder']}] {status}：{dst.name}")

    for short_id, _ in SELECTED:
        actual = sorted((output / short_id).glob("*.png"))
        if len(actual) != 9:
            raise RuntimeError(
                f"{output / short_id} 中存在 {len(actual)} 张 PNG，应为 9 张。"
                "可能有先前遗留的文件，请检查。"
            )

    report_path = output / "copy_manifest.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["folder", "case_id", "role", "source", "destination"])
        writer.writeheader()
        writer.writerows({k: str(v) for k, v in row.items()} for row in jobs)

    print(f"\n完成：复制 {copied} 张，跳过已存在且内容相同的 {skipped} 张。")
    print(f"6 个病例文件夹各 9 张 PNG；已生成来源清单：{report_path}")
    print("BUS、GlaS 原文件夹以及全部训练和预测结果均未修改。")


if __name__ == "__main__":
    main()
