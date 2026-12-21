"""Frozen-checkpoint robustness test: full, R=1 intervention, Diff-UNet.

All models receive identical synthetic image corruptions and the same saved
test cases. No training, weight selection, source-run or dataset writes.
Only load trusted local checkpoints.
"""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from analyze_ablation_2d import write_csv, write_json, file_sha256, paired_delta
from datasets.gms_protocol import GMSProtocolDataset, scan_pairs, split_hashes
from evaluation_gms_2d import evaluate_diffusion
from inference_ablation_2d import intervention
from metrics_2d import METRIC_PROTOCOL
from models.DiffUNet3201.diffunet.sdf_target import binary_sdf_target
from robustness_2d import conditions, condition_id, CorruptedDataset, paired_retention
from test_gms_protocol_2d import checked_test_ids


def load_state(path, pairs):
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"]
    manifest = json.loads((path.parent / "split.json").read_text(encoding="utf-8"))
    ids = checked_test_ids(config, manifest, pairs)
    size = int(config["size"])
    if config.get("evaluation_grid") != [size, size]:
        raise ValueError("Evaluation grid mismatch")
    import albumentations as A
    import cv2
    for key, value in (("albumentations_version", A.__version__),
                       ("opencv_version", cv2.__version__)):
        if config.get(key) != value or manifest.get(key) != value:
            raise ValueError(f"{key} differs from checkpoint")
    return state, config, ids


def mean_optional(rows, key):
    x = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(x)) if x else None


def save_image(path, image):
    array = image.detach().cpu().permute(1,2,0).numpy()
    Image.fromarray(np.clip(np.rint(array*255),0,255).astype(np.uint8)).save(path)


def render(directory, summaries, kinds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for kind in kinds:
        fig, axes = plt.subplots(1, 3, figsize=(12,3.6), constrained_layout=True)
        for method in ("full", "no_rgm", "diffunet"):
            rows = [r for r in summaries if r["method"] == method and r["corruption"] in ("clean",kind)]
            rows.sort(key=lambda r:r["strength"])
            if not rows:
                continue
            for ax, key, label in zip(axes, ("mean_dice","mean_hd95_px","delta_dice"),
                                      ("DSC","HD95 (px)","DSC change from clean")):
                y = [np.nan if r[key] is None else r[key] for r in rows]
                ax.plot([r["strength"] for r in rows], y, "o-", label=method)
                ax.set(xlabel=f"{kind} strength", ylabel=label)
        axes[0].legend()
        fig.savefig(directory / f"{kind}_robustness.png", dpi=180)
        plt.close(fig)
        rows = [r for r in summaries if r["method"] == "full" and r["corruption"] in ("clean",kind)]
        rows.sort(key=lambda r:r["strength"])
        fig, axes = plt.subplots(1,2,figsize=(8,3.4),constrained_layout=True)
        for region in ("all","boundary"):
            for ax, suffix, label in zip(axes, ("sdf_mae","mean_r"), ("SDF MAE","Reliability R")):
                ax.plot([r["strength"] for r in rows],
                        [np.nan if r[f"{region}_{suffix}"] is None else r[f"{region}_{suffix}"] for r in rows],
                        "o-", label=region)
                ax.set(xlabel=f"{kind} strength",ylabel=label)
        axes[1].set_ylim(0,1)
        axes[0].legend()
        fig.savefig(directory / f"{kind}_geometry.png", dpi=180)
        plt.close(fig)


def run(args):
    root = Path(args.data_path).resolve()
    ours_path = Path(args.checkpoint).resolve()
    diff_path = Path(args.diffunet_checkpoint).resolve() if args.diffunet_checkpoint else None
    directory = Path(args.output_dir).resolve()
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    protected = [root, ours_path.parent] + ([diff_path.parent] if diff_path else [])
    if any(directory == p or p in directory.parents for p in protected):
        raise ValueError("Output must be outside dataset and source runs")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(directory)
    if args.plots:
        import matplotlib
    kinds = list(dict.fromkeys(args.corruptions))
    schedule = conditions(kinds)
    pairs = scan_pairs(root)
    state, config, ids = load_state(ours_path, pairs)
    if (config.get("variant") != "reliable_geometry"
            or config.get("model_family","ours") != "ours"
            or config.get("implementation") != "reliable_geometry_v1"
            or config.get("geometry_stages") != [2,3]):
        raise ValueError("Expected reliable_geometry_v1 checkpoint")
    size = int(config["size"])
    radius = float(config["sdf_radius"])
    if not 0 < args.boundary_px < radius:
        raise ValueError("boundary-px must be positive and less than SDF radius")
    names = ids[:args.limit] if args.limit else ids
    diff_state = diff_config = None
    if diff_path:
        diff_state, diff_config, diff_ids = load_state(diff_path, pairs)
        if diff_config.get("model_family") != "diffunet" or diff_config.get("variant") != "baseline":
            raise ValueError("Expected shared-protocol Diff-UNet checkpoint")
        for key in ("dataset","evaluation_grid","metric_protocol","ddim_steps","seed"):
            if diff_config[key] != config[key]:
                raise ValueError(f"Diff-UNet and Ours differ in {key}")
        if diff_ids != ids:
            raise ValueError("Diff-UNet and Ours test IDs/order differ")

    seed = int(config["seed"])+100000
    data = GMSProtocolDataset(pairs,names,config["dataset"],size,augment=False,cache_mode="ram")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "experiment_type":"frozen_checkpoint_corruption_robustness", "retrained":False,
        "dataset":config["dataset"],"evaluation_grid":[size,size],
        "metric_protocol":METRIC_PROTOCOL, "ddim_steps":int(config["ddim_steps"]),
        "evaluation_seed":seed,"corruption_seed":args.corruption_seed,
        "corruption_space":"after resize and normalization, [0,1], no GT changes",
        "noise":"shared RGB standard-normal field per case/kind, reused across strengths",
        "blur":"Gaussian sigma in resized pixels, reflect padding",
        "sdf_radius_px":radius,"boundary_band_px":args.boundary_px,
        "evaluated_ids":names,"partial_test":len(names)!=len(ids),
        "test_split_sha256":config["split_sha256"]["test"],
        "evaluated_ids_sha256":split_hashes({"test":names})["test"],
        "conditions":[{"kind":k,"strength":s} for k,s in schedule],
        "ours":{"checkpoint":str(ours_path),"sha256":file_sha256(ours_path),
                "epoch":int(state["epoch"]),"selection_split":config["selection_split"]},
        "diffunet":None if diff_path is None else {
                "checkpoint":str(diff_path),"sha256":file_sha256(diff_path),
                "epoch":int(diff_state["epoch"]),"selection_split":diff_config["selection_split"]},
        "no_rgm":"same trained Ours weights, R=1 only during inference",
    }
    write_json(directory/"experiment.json",metadata)
    summaries = []
    clean = {}
    all_rows = {}
    from models.DiffUNet3201.diffunet.gcf_residual import build_model
    model = build_model(config["variant"],config["ddim_steps"],shared_seed=int(config["seed"]))
    model.load_state_dict(state["model"],strict=True)
    model.requires_grad_(False).to(args.device).eval()
    del state

    def evaluate_method(method, model):
        method_dir = directory / method
        method_dir.mkdir()
        geometry = []
        def capture(module, inp, out):
            if len(out) != 4:
                raise RuntimeError("Expected auxiliary, features, SDF and logvar")
            geometry.append((out[2].detach().cpu(),out[3].detach().cpu()))
        handle = model.edge_model.register_forward_hook(capture) if method=="full" else None
        try:
            for kind,strength in schedule:
                cid = condition_id(kind,strength)
                folder = method_dir/cid
                folder.mkdir()
                corrupted = CorruptedDataset(data,kind,strength,args.corruption_seed)
                loader = DataLoader(corrupted,batch_size=1,shuffle=False,num_workers=0,
                                    pin_memory=args.device=="cuda")
                if args.save_predictions:
                    (folder/"predictions").mkdir()
                    if method=="full":
                        (folder/"images").mkdir()
                        (folder/"ground_truth").mkdir()
                rows=[]
                def collect(index,batch,pred,gt,metrics):
                    row={"case_name":batch["case_name"][0],**metrics,
                         "all_sdf_mae":None,"all_mean_r":None,
                         "boundary_sdf_mae":None,"boundary_mean_r":None}
                    if method=="full":
                        if len(geometry)!=1:
                            raise RuntimeError("Expected one geometry prediction per case")
                        sdf,u=geometry.pop()
                        target=binary_sdf_target(batch["label"],radius=radius)[0,0]
                        error=(sdf[0,0].float()-target).abs().numpy()
                        r=torch.sigmoid(-u[0,0].float()).numpy()
                        if not np.isfinite(error).all() or not np.isfinite(r).all():
                            raise FloatingPointError("Nonfinite geometry output")
                        band=np.abs(target.numpy())<=args.boundary_px/radius
                        for region,mask in (("all",np.ones(gt.shape,dtype=bool)),("boundary",band)):
                            if mask.any():
                                row[f"{region}_sdf_mae"]=float(error[mask].mean())
                                row[f"{region}_mean_r"]=float(r[mask].mean())
                    if args.save_predictions:
                        stem=f"{index:04d}.png"
                        Image.fromarray(pred.astype(np.uint8)*255).save(folder/"predictions"/stem)
                        row["prediction_png"]=f"predictions/{stem}"
                        if method=="full":
                            save_image(folder/"images"/stem,batch["image"][0])
                            Image.fromarray(gt.astype(np.uint8)*255).save(folder/"ground_truth"/stem)
                    rows.append(row)
                ctx=intervention(model,"no_rgm") if method=="no_rgm" else nullcontext(model)
                with ctx as predictor:
                    summary=evaluate_diffusion(predictor,loader,args.device,seed=seed,on_case=collect)
                if [r["case_name"] for r in rows]!=names:
                    raise RuntimeError("Case order mismatch")
                if kind=="clean":
                    clean[method]=rows
                summary.update(paired_delta(clean[method],rows))
                for key in ("all_sdf_mae","all_mean_r","boundary_sdf_mae","boundary_mean_r"):
                    summary[key]=mean_optional(rows,key)
                summary={"method":method,"corruption":kind,"strength":strength,**summary}
                summaries.append(summary)
                all_rows[(method,cid)]=rows
                write_csv(folder/"metrics.csv",rows)
                write_json(folder/"summary.json",summary)
                write_csv(directory/"comparison.csv",summaries)
                print(json.dumps(summary,ensure_ascii=False,allow_nan=False),flush=True)
        finally:
            if handle is not None:
                handle.remove()

    evaluate_method("full",model)
    evaluate_method("no_rgm",model)
    del model
    if args.device=="cuda":
        torch.cuda.empty_cache()
    if diff_state is not None:
        from comparison_models_2d import build_comparison
        baseline=build_comparison("diffunet",size,seed=int(diff_config["seed"]),
                                  ddim_steps=int(diff_config["ddim_steps"]))
        baseline.load_state_dict(diff_state["model"],strict=True)
        baseline.requires_grad_(False).to(args.device).eval()
        del diff_state
        evaluate_method("diffunet",baseline)
        del baseline

    advantages=[]
    for kind,strength in schedule:
        cid=condition_id(kind,strength)
        advantages.append({"corruption":kind,"strength":strength,**paired_retention(
            clean["full"],all_rows[("full",cid)],clean["no_rgm"],all_rows[("no_rgm",cid)])})
    write_csv(directory/"rgm_retention_advantage.csv",advantages)
    write_json(directory/"comparison.json",summaries)
    if args.plots:
        render(directory,summaries,kinds)
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--diffunet-checkpoint",default=None)
    parser.add_argument("--data-path",required=True)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--corruptions",nargs="+",choices=("blur","gaussian","speckle"),
                        default=["blur","gaussian","speckle"])
    parser.add_argument("--corruption-seed",type=int,default=42)
    parser.add_argument("--boundary-px",type=float,default=3.)
    parser.add_argument("--limit",type=int,default=None)
    parser.add_argument("--save-predictions",action="store_true")
    parser.add_argument("--plots",action="store_true")
    run(parser.parse_args())


if __name__=="__main__":
    main()
