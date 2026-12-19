"""Batch test-time module interventions on trained reliable_geometry models.

Run from repository root. Uses one existing checkpoint per dataset, with no
training or parameter edits. This is NOT a retrained ablation experiment.

Example (use your actual local paths):
    python visualize_module_toggle.py --job bus runs/bus_ours/best.pt ../bus --job busi runs/busi_ours/best.pt ../busi --job glas runs/glas_ours/best.pt ../glas --output-dir runs/module_toggle

Each --job takes NAME CHECKPOINT DATA_ROOT. Use '-' for DATA_ROOT to reuse the
checkpoint data_path. Optional --list-dir NAME PATH overrides split-list paths.
By default every case in the checkpoint-matched test.txt is evaluated.
New: foreground probabilities, signed differences, error-change overlays,
actual interaction weights, and separate per-module candidate contact sheets.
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
from matplotlib import colormaps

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
def intervention(model, mode, trace):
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

            handles.append(block.geometry_projection.register_forward_hook(
                capture("h", cache)))
            handles.append(block.gate_conv.register_forward_hook(
                capture("gate_logits", cache)))
            handles.append(block.time_projection.register_forward_hook(
                capture("time_bias", cache)))

            def replace(module, inputs, output, i=i, cache=cache):
                step = counts[i]
                counts[i] += 1
                feature, _, sdf_logvar, _ = inputs
                h = cache["h"]
                a = torch.sigmoid(cache["gate_logits"]
                                  + cache["time_bias"][:, :, None, None])
                logvar = F.interpolate(
                    sdf_logvar[:, 1:2], size=h.shape[-2:],
                    mode="bilinear", align_corners=False)
                r = torch.sigmoid(-logvar.to(dtype=h.dtype))
                # Use the actual gate/reliability of the intervention, not
                # merely the learned gate values before the intervention.
                if mode == "full":
                    result = output
                elif mode == "no_cgr":
                    result = feature
                elif mode == "no_sgi":
                    a = torch.ones_like(a)
                    result = feature + module.gamma * r * h
                else:
                    r = torch.ones_like(r)
                    result = feature + module.gamma * a * h
                effective = a * r
                if mode == "no_cgr":
                    effective = torch.zeros_like(effective)
                delta = (result - feature).float()
                def map2d(t):
                    return t.detach().float().mean(dim=(0, 1)).cpu().numpy()
                maps = {
                    "effective_weight": map2d(effective),
                    "update_rms": delta.square().mean(dim=(0, 1)).sqrt().cpu().numpy(),
                }
                if mode != "no_cgr":
                    maps["sgi_gate"] = map2d(a)
                    maps["rgm_reliability"] = map2d(r)
                trace[(step, encoder.geometry_stages[i]+1)] = maps
                cache.clear()
                return None if mode == "full" else result

            handles.append(block.register_forward_hook(replace))
        yield counts
    finally:
        for handle in reversed(handles):
            handle.remove()


@torch.inference_mode()
def predict(model, image, mode, seed, device):
    denoiser = model.denoise_model
    steps, initial = [], []
    trace = {}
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
            with intervention(model, mode, trace) as counts:
                final, sdf, logvar = model(image, ddim=True, return_sdf=True,
                                           return_geometry_logvar=True)
        if not initial or len(steps) != denoiser.timesteps:
            raise RuntimeError("Unexpected number of actual DDIM steps")
        if counts != [len(steps), len(steps)]:
            raise RuntimeError("Not all selected geometry blocks were visited")
        final = final.detach().cpu()
        if getattr(model, "diffusion_only_output", False) and denoiser.accumulation:
            torch.testing.assert_close(final, torch.stack(steps).mean(0),
                                       rtol=1e-4, atol=1e-5)
        logits = [s[0].float() for s in steps]
        final_logits = final[0].float()
        return {
            "noise": initial[0],
            "steps": [s.argmax(0).numpy() for s in logits],
            "final": final_logits.argmax(0).numpy(),
            "prob": final_logits.softmax(0)[1].numpy(),
            "step_probs": [s.softmax(0)[1].numpy() for s in logits],
            "margin": (final_logits[1] - final_logits[0]).numpy(),
            "sdf": sdf[0, 0].float().cpu().numpy(),
            "logvar": logvar[0, 0].float().cpu().numpy(),
            "trace": trace,
        }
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


def heat_image(values, cmap, lo, hi):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite 2D heatmap")
    scaled = np.clip((values-lo)/(hi-lo), 0, 1)
    return Image.fromarray(colormaps[cmap](scaled, bytes=True)[..., :3])


def save_heat(folder, name, values, cmap, lo, hi, raw=False):
    folder.mkdir(parents=True, exist_ok=True)
    im = heat_image(values, cmap, lo, hi)
    im.save(folder / (name+".png"))
    if raw:
        np.save(folder / (name+".npy"), np.asarray(values, dtype=np.float32))
    return im


def error_image(pred, gt):
    # Black: correct; red: false positive; cyan-blue: false negative.
    p, g = pred.astype(bool), gt.astype(bool)
    rgb = np.zeros((*g.shape, 3), dtype=np.uint8)
    rgb[p & ~g] = (235, 64, 52)
    rgb[~p & g] = (45, 155, 255)
    return Image.fromarray(rgb)


def error_change_image(full, off, gt, rgb):
    # Green: full corrects an off-mode error. Magenta: full introduces an error.
    # Unchanged correctness is shown as dimmed input context.
    g = gt.astype(bool)
    f_error = full.astype(bool) != g
    o_error = off.astype(bool) != g
    overlay = (rgb.astype(np.float32)*0.55).astype(np.uint8)
    overlay[o_error & ~f_error] = (41, 205, 102)
    overlay[f_error & ~o_error] = (230, 54, 170)
    return Image.fromarray(overlay)


def export_heatmaps(folder, results, gt, rgb, args):
    """Export true model maps; all cross-mode color scales are identical."""
    base = folder / "heatmaps"
    base.mkdir()
    full = results["full"]
    save_heat(base, "pred_sdf", full["sdf"], "RdBu_r", -1, 1, args.save_arrays)
    u = full["logvar"]
    save_heat(base, "log_variance", u, "magma", -4, 4, args.save_arrays)
    save_heat(base, "reliability", 1/(1+np.exp(u)), "viridis", 0, 1, args.save_arrays)
    # Common RMS limit across modes per step and stage; not independently normalized.
    rms_max = {k: max(float(results[m]["trace"][k]["update_rms"].max())
                      for m in MODES) for k in full["trace"]}
    rms_scales = {f"step{k[0]:02d}_S{k[1]}": max(v, 1e-8)
                  for k, v in rms_max.items()}
    (base / "rms_scales.json").write_text(json.dumps(rms_scales, indent=2), encoding="utf-8")
    scores = {}
    probability_row, error_row = [], []
    for mode in MODES:
        res = results[mode]
        out = base / mode
        probability_row.append(save_heat(out, "foreground_probability", res["prob"],
                                         "viridis", 0, 1, args.save_arrays))
        err = error_image(res["final"], gt)
        err.save(out / "error.png")
        error_row.append(err)
        if not args.final_only:
            for j, prob in enumerate(res["step_probs"]):
                save_heat(out, f"step{j:02d}_probability", prob, "viridis", 0, 1,
                          args.save_arrays)
        for (step, stage), maps in res["trace"].items():
            if args.final_only and step != max(k[0] for k in res["trace"]):
                continue
            prefix = f"step{step:02d}_S{stage}"
            for key, value in maps.items():
                hi = rms_scales[prefix] if key == "update_rms" else 1
                save_heat(out, f"{prefix}_{key}", value, "viridis", 0, hi,
                          args.save_arrays)
        if mode == "full":
            continue
        # Positive difference: including the module increases foreground probability.
        diff = full["prob"] - res["prob"]
        signed = save_heat(out, "prob_diff_full_minus_off", diff, "RdBu_r",
                           -1, 1, args.save_arrays)
        detail = save_heat(out, "prob_diff_detail", diff, "RdBu_r",
                           -args.diff_range, args.diff_range)
        margin = full["margin"] - res["margin"]
        save_heat(out, "logit_margin_diff", margin, "RdBu_r", -2, 2, args.save_arrays)
        change = error_change_image(full["final"], res["final"], gt, rgb)
        change.save(out / "error_change.png")
        if not args.final_only:
            for j, (pf, po) in enumerate(zip(full["step_probs"], res["step_probs"])):
                save_heat(out, f"step{j:02d}_prob_diff", pf-po, "RdBu_r",
                          -args.diff_range, args.diff_range, args.save_arrays)
        # Screen within the union of GT and both masks so small lesions are not
        # drowned out by a large unchanged background. Also retain the direction
        # of actual error change; selection does not assert a universal benefit.
        g, f, o = gt.astype(bool), full["final"].astype(bool), res["final"].astype(bool)
        roi = g | f | o
        if not roi.any():
            roi = np.ones_like(g)
        corrected = int(((o != g) & (f == g)).sum())
        worsened = int(((f != g) & (o == g)).sum())
        scores[f"prob_change_{mode}"] = float(np.abs(diff[roi]).mean())
        scores[f"net_corrected_roi_{mode}"] = (corrected-worsened)/int(roi.sum())
        scores[f"corrected_pixels_{mode}"] = corrected
        scores[f"worsened_pixels_{mode}"] = worsened
        comparison_sheet(out / "module_comparison.png", [[
            Image.fromarray(rgb), mask_image(gt), mask_image(full["final"]),
            mask_image(res["final"]), detail, change]],
            ["Image", "GT", "Ours", LABELS[MODES.index(mode)],
             f"dP (+/-{args.diff_range:g})", "Error change"], tile=args.tile)
    comparison_sheet(base / "probability_comparison.png", [probability_row, error_row],
                     LABELS, ["Probability", "Error"], args.tile)
    return scores


def candidate_sheets(out, records, args):
    """Separate lists for sensitivity and net correction, for every module."""
    root = out / "candidates"
    root.mkdir()
    for mode in MODES[1:]:
        dst = root / mode
        dst.mkdir()
        for kind, key in (("sensitivity", f"prob_change_{mode}"),
                          ("net_correction", f"net_corrected_roi_{mode}")):
            ranked = sorted(records, key=lambda r: r[key], reverse=True)
            with (dst / f"{kind}_ranking.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(ranked[0]))
                writer.writeheader()
                writer.writerows(ranked)
            # Keep sensitivity ranking neutral; only positive net corrections
            # enter the second visual shortlist. No forced favorable examples.
            candidates = [r for r in ranked if r[key] > 0][:args.top_k]
            for start in range(0, len(candidates), 8):
                chunk = candidates[start:start+8]
                rows = []
                for record in chunk:
                    folder = out / record["folder"]
                    names = ["image.png", "gt.png", "pred_full.png", f"pred_{mode}.png",
                             f"heatmaps/{mode}/prob_diff_detail.png",
                             f"heatmaps/{mode}/error_change.png"]
                    images = []
                    for name in names:
                        with Image.open(folder / name) as im:
                            images.append(im.convert("RGB"))
                    rows.append(images)
                comparison_sheet(dst / f"{kind}_{start//8+1:02d}.png", rows,
                                 ["Image", "GT", "Ours", LABELS[MODES.index(mode)],
                                  f"dP (+/-{args.diff_range:g})", "Error change"],
                                 [str(r["index"]) for r in chunk],
                                 tile=min(args.tile, 160))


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
        "heatmap_scales": {"SDF": [-1, 1], "log_variance": [-4, 4], "probability_and_weights": [0, 1], "prob_diff": [-1, 1], "prob_diff_detail": [-args.diff_range, args.diff_range], "logit_margin_diff": [-2, 2]},
        "probability_definition": "foreground softmax of actual accumulated logits; per-step softmax after averaging trajectory logits",
        "difference_sign": "full minus off; red increases with module, blue decreases; detail colors clipped at shared range",
        "error_colors": "red false positive, blue false negative; black correct",
        "error_change_colors": "green full corrects an off-mode error; magenta full introduces an error; dim input otherwise",
        "weight_maps": "mean over batch/trajectories and channels; applied gate/reliability; no_cgr has zero effective update and no gate/reliability panel",
        "update_rms": "RMS of actual residual output minus input over trajectories and channels; same max across four modes at each case/step/stage (see rms_scales.json)",
        "candidate_note": "screening only, not formal performance metrics; sensitivity ranking includes favorable and unfavorable changes",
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
        final_masks, step_masks, results = {}, {}, {}
        common_noise = None
        for mode in MODES:
            result = predict(model, image, mode, seed, args.device)
            results[mode] = result
            initial, steps, final = result["noise"], result["steps"], result["final"]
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
        row.update(export_heatmaps(folder, results, gt, rgb, args))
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
    candidate_sheets(out, records, args)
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
    p.add_argument("--output-dir", default="runs/module_toggle_heatmaps")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="Optional smoke test: first N cases per dataset")
    p.add_argument("--final-only", action="store_true",
                   help="Keep final predictions and final-step interaction heatmaps only")
    p.add_argument("--tile", type=int, default=192)
    p.add_argument("--top-k", type=int, default=12, help="Candidates per module and ranking")
    p.add_argument("--diff-range", type=float, default=0.25,
                   help="Shared symmetric color limit for detailed probability difference PNGs")
    p.add_argument("--save-arrays", action="store_true", help="Also save raw 2D heatmap arrays (larger output)")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    if args.top_k <= 0 or not 0 < args.diff_range <= 1:
        p.error("--top-k must be positive and --diff-range in (0, 1]")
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
