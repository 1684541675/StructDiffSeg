"""Batch test-time module interventions on trained reliable_geometry models.

Run from repository root. Uses one existing checkpoint per dataset, with no
training or parameter edits. This is NOT a retrained ablation experiment.

Example (use your actual local paths):
    python visualize_module_toggle.py --job bus runs/bus_ours/best.pt ../bus --job busi runs/busi_ours/best.pt ../busi --job glas runs/glas_ours/best.pt ../glas --output-dir runs/module_toggle

Each --job takes NAME CHECKPOINT DATA_ROOT. Use '-' for DATA_ROOT to reuse the
checkpoint data_path. Optional --list-dir NAME PATH overrides split-list paths.
By default every case in the checkpoint-matched test.txt is evaluated.
Only load trusted trainer checkpoints.
"""
import argparse
import csv
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from datasets.rgb_binary import RGBBinaryDataset
from datasets.split_protocol import checkpoint_split_hashes_match
from models.DiffUNet3201.diffunet.gcf_residual import build_model
from models.DiffUNet3201.diffunet.reliable_geometry import ReliableGeometryInteraction

MODES = ("full", "no_cgr", "no_sgi", "no_rgm")
LABELS = ("Ours", "w/o CGR", "w/o SGI", "w/o RGM")
RULES = {
    "full": "original interaction",
    "no_cgr": "H=0: bypass the entire explicit geometric update",
    "no_sgi": "A=1: bypass state/timestep gate, keep geometry and reliability",
    "no_rgm": "R=1: bypass reliability, keep geometry and state/timestep gate",
}


@contextmanager
def intervention(model, mode):
    """Transient output hooks on both real interaction blocks.
    
    The no_cgr mode removes all geometry injection, not just the SDF channel.
    The other two modes retain the original learned condition and gamma.
    """
    if mode not in MODES:
        raise ValueError(mode)
    encoder = model.denoise_model.encoder
    blocks = list(encoder.conditioning.values())
    if len(blocks) != 2 or tuple(encoder.geometry_stages) != (2, 3):
        raise RuntimeError("Expected reliable_geometry stages S3 and S4")
    if not all(isinstance(b, ReliableGeometryInteraction) for b in blocks):
        raise TypeError("Unexpected interaction block type")

    handles = []
    counts = [0] * len(blocks)
    try:
        for i, block in enumerate(blocks):
            cache = {}

            def capture(name, storage):
                def hook(_module, _args, output):
                    storage[name] = output
                return hook

            if mode in ("no_sgi", "no_rgm"):
                handles.append(block.geometry_projection.register_forward_hook(
                    capture("h", cache)))
            if mode == "no_rgm":
                handles.append(block.gate_conv.register_forward_hook(
                    capture("gate_logits", cache)))
                handles.append(block.time_projection.register_forward_hook(
                    capture("time_bias", cache)))

            def replace(module, inputs, output, i=i, cache=cache):
                counts[i] += 1
                feature, _, sdf_logvar, _ = inputs
                if mode == "full":
                    return None
                if mode == "no_cgr":
                    return feature
                h = cache["h"]
                if mode == "no_sgi":
                    logvar = F.interpolate(
                        sdf_logvar[:, 1:2], size=h.shape[-2:],
                        mode="bilinear", align_corners=False)
                    # Broadcast over random trajectories and feature channels.
                    r = torch.sigmoid(-logvar.to(dtype=h.dtype))
                    result = feature + module.gamma * r * h
                else:
                    a = torch.sigmoid(cache["gate_logits"]
                                      + cache["time_bias"][:, :, None, None])
                    result = feature + module.gamma * a * h
                cache.clear()
                return result

            handles.append(block.register_forward_hook(replace))
        yield counts
    finally:
        for handle in reversed(handles):
            handle.remove()


@torch.inference_mode()
def predict(model, image, mode, seed, device):
    denoiser = model.denoise_model
    steps, initial = [], []
    def encoder_pre(_module, args):
        if not initial:
            initial.append(args[0][:, -denoiser.num_classes:].detach().cpu().clone())

    def decoder_post(_module, _args, output):
        # Average logits over random trajectories at THIS step only, then argmax.
        # Matches repository layout (randsteps, batch, classes, height, width).
        b = image.shape[0]
        if output.ndim != 4 or output.shape[0] != denoiser.randsteps * b:
            raise RuntimeError("Unexpected decoder output shape")
        logits = output.reshape(denoiser.randsteps, b, *output.shape[1:]).mean(0)
        steps.append(logits.detach().cpu())

    hooks = []
    try:
        hooks.append(denoiser.encoder.register_forward_pre_hook(encoder_pre))
        hooks.append(denoiser.decoder.register_forward_hook(decoder_post))
        cuda_devices = [torch.cuda.current_device()] if device == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            with intervention(model, mode) as counts:
                final = model(image, ddim=True)
        if not initial or len(steps) != denoiser.timesteps:
            raise RuntimeError("Unexpected number of actual DDIM steps")
        if counts != [len(steps), len(steps)]:
            raise RuntimeError("Not all selected geometry blocks were visited")
        final = final.detach().cpu()
        if getattr(model, "diffusion_only_output", False) and denoiser.accumulation:
            torch.testing.assert_close(final, torch.stack(steps).mean(0),
                                       rtol=1e-4, atol=1e-5)
        return (initial[0], [s[0].argmax(0).numpy() for s in steps],
                final[0].argmax(0).numpy())
    finally:
        for h in reversed(hooks):
            h.remove()


def save_mask(path, mask):
    Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).save(path)


def mask_image(mask):
    return Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).convert("RGB")


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def comparison_sheet(path, rows, headings, row_labels=None, tile=192):
    gap, header = 8, 26
    left = 92 if row_labels else gap
    w = left + len(headings) * (tile + gap)
    h = header + len(rows) * (tile + gap)
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    f = font(15)
    for j, label in enumerate(headings):
        draw.text((left+j*(tile+gap)+tile//2, header//2),
                  label, fill="black", font=f, anchor="mm")
    for i, row in enumerate(rows):
        y = header+i*(tile+gap)
        if row_labels:
            draw.text((left-7, y+tile//2), row_labels[i],
                      fill="black", font=f, anchor="rm")
        for j, im in enumerate(row):
            canvas.paste(im.convert("RGB").resize((tile, tile),
                         Image.Resampling.NEAREST), (left+j*(tile+gap), y))
    canvas.save(path)


def dice(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    n = int(p.sum()+g.sum())
    return 2*int((p & g).sum())/n if n else 1.0


@torch.inference_mode()
def run_job(name, checkpoint, data_root, list_dir, args):
    checkpoint = Path(checkpoint).resolve()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    if cfg["variant"] != "reliable_geometry":
        raise ValueError(f"{name}: expected full reliable_geometry, got {cfg['variant']}")
    if cfg.get("dataset", "").lower() in ("bus", "busi", "glas") and cfg["dataset"].lower() != name.lower():
        raise ValueError(f"{name}: checkpoint dataset is {cfg['dataset']}")
    root = Path(cfg["data_path"] if data_root == "-" else data_root).resolve()
    lists = list_dir if list_dir is not None else cfg.get("list_dir")
    selection = cfg.get("selection_split", "val")
    if not checkpoint_split_hashes_match(cfg["split_sha256"], root, lists, selection):
        raise ValueError(f"{name}: split lists do not match checkpoint; check --list-dir")
    size = int(cfg["size"])
    dataset = RGBBinaryDataset(root, split="test", list_dir=lists,
                               output_size=(size, size), augment=False)
    model = build_model(cfg["variant"], int(cfg["ddim_steps"]))
    model.load_state_dict(state["model"], strict=True)
    epoch = int(state["epoch"]) if "epoch" in state else None
    del state
    model = model.to(args.device).eval()
    out = Path(args.output_dir).resolve() / name.lower()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}; choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    count = len(dataset) if args.limit is None else min(len(dataset), args.limit)
    records = []
    meta = {
        "dataset": name, "checkpoint": str(checkpoint), "epoch": epoch,
        "data_root": str(root), "list_dir": str(lists) if lists is not None else None,
        "selection_split": selection, "split": "test", "test_case_count": len(dataset),
        "planned_case_count": count, "ddim_steps": model.denoise_model.timesteps,
        "random_trajectories": model.denoise_model.randsteps, "rules": RULES,
        "seed_rule": "checkpoint seed + 100000 + original test index (or --seed + index)",
        "step_masks": "argmax of mean trajectory logits at the respective DDIM step",
        "final_masks": "argmax of actual model return (accumulated logits)",
        "note": "Inference interventions only; not independently retrained ablation. GT used only for display and diagnostic Dice. If selection_split=test, checkpoint selection used test data.",
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for index in range(count):
        item = dataset[index]
        case = item["case_name"]
        image = item["image"][None].to(args.device)
        gt = item["label"].numpy()
        rgb = np.rint(item["image"].permute(1, 2, 0).numpy()*255).clip(0,255).astype(np.uint8)
        seed = (int(cfg["seed"])+100000 if args.seed is None else args.seed)+index
        folder = out / f"{index:03d}_{case}"
        folder.mkdir()
        Image.fromarray(rgb).save(folder / "image.png")
        save_mask(folder / "gt.png", gt)
        final_masks, step_masks = {}, {}
        common_noise = None
        for mode in MODES:
            initial, steps, final = predict(model, image, mode, seed, args.device)
            if common_noise is None:
                common_noise = initial
            elif not torch.equal(initial, common_noise):
                raise RuntimeError("Modes did not share identical initial noise")
            final_masks[mode], step_masks[mode] = final, steps
            save_mask(folder / f"pred_{mode}.png", final)
            if not args.final_only:
                step_dir = folder / mode
                step_dir.mkdir()
                for j, step in enumerate(steps):
                    save_mask(step_dir / f"step{j:02d}_pred.png", step)
        comparison_sheet(folder / "comparison.png",
                         [[Image.fromarray(rgb), mask_image(gt)] +
                          [mask_image(final_masks[m]) for m in MODES]],
                         ["Image", "GT", *LABELS], tile=args.tile)
        if not args.final_only:
            comparison_sheet(folder / "denoising_comparison.png",
                             [[mask_image(x) for x in step_masks[m]] +
                              [mask_image(final_masks[m])] for m in MODES],
                             [f"Step {i+1}" for i in range(len(step_masks["full"]))] +
                             ["Final"], LABELS, args.tile)
        row = {"index": index, "case_name": case, "seed": seed,
               "folder": folder.name, "shared_initial_noise_verified": True}
        for mode in MODES:
            row[f"dice_{mode}"] = dice(final_masks[mode], gt)
            if mode != "full":
                row[f"changed_pixels_{mode}"] = int(np.count_nonzero(
                    final_masks[mode] != final_masks["full"]))
        records.append(row)
        # Write after each case, so a partial run remains inspectable.
        with (out / "cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"[{name} {index+1}/{count}] {case}  "
              + " ".join(f"{m}={row['dice_'+m]:.4f}" for m in MODES), flush=True)
    # Sort by largest change against full, for efficient visual browsing.
    ranked = sorted(records, key=lambda r: max(r[f"changed_pixels_{m}"]
                    for m in MODES[1:]), reverse=True)
    with (out / "ranked_by_change.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(ranked[0]))
        writer.writeheader()
        writer.writerows(ranked)
    # Contact sheets for ALL cases, in original test order, 10 cases per page.
    page_size = 10
    for start in range(0, len(records), page_size):
        rows = []
        for record in records[start:start+page_size]:
            folder = out / record["folder"]
            names = ["image.png", "gt.png"] + [f"pred_{m}.png" for m in MODES]
            images = []
            for filename in names:
                with Image.open(folder / filename) as im:
                    images.append(im.convert("RGB"))
            rows.append(images)
        comparison_sheet(out / f"overview_{start//page_size+1:03d}.png",
                         rows, ["Image", "GT", *LABELS],
                         [str(r["index"]) for r in records[start:start+page_size]],
                         tile=min(args.tile, 144))
    meta["completed_case_count"] = len(records)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    print(f"Saved {name}: {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", nargs=3, action="append", required=True,
                   metavar=("NAME", "CHECKPOINT", "DATA_ROOT"))
    p.add_argument("--list-dir", nargs=2, action="append", default=[],
                   metavar=("NAME", "PATH"))
    p.add_argument("--output-dir", default="runs/module_toggle")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="Optional smoke test: first N cases per dataset")
    p.add_argument("--final-only", action="store_true",
                   help="Skip saving per-step PNGs, retain final comparisons")
    p.add_argument("--tile", type=int, default=192)
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    if args.tile < 64:
        p.error("--tile must be at least 64")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available")
    names = [job[0].lower() for job in args.job]
    if any(n not in ("bus", "busi", "glas") for n in names) or len(set(names)) != len(names):
        p.error("Each job must have a unique name from bus, busi, glas")
    lists = {name.lower(): path for name, path in args.list_dir}
    if set(lists) - set(names):
        p.error("--list-dir must refer to a provided job")
    for name, checkpoint, root in args.job:
        run_job(name.lower(), checkpoint, root, lists.get(name.lower()), args)


if __name__ == "__main__":
    main()
