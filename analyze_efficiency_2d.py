"""DDIM step sweep and complete inference complexity on existing checkpoints."""
import argparse
import json
import platform
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analyze_ablation_2d import write_csv, write_json, file_sha256
from analyze_robustness_2d import load_state
from comparison_models_2d import build_comparison
from datasets.gms_protocol import GMSProtocolDataset, scan_pairs, split_hashes
from efficiency_2d import (sampling_steps,use_steps,parameter_count,benchmark,
                           latency_summary,count_forward_flops)
from evaluation_gms_2d import evaluate_diffusion
from metrics_2d import METRIC_PROTOCOL


def render(directory, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for method in ("ours","diffunet"):
        rows=sorted((r for r in summaries if r["model"]==method),key=lambda r:r["ddim_steps"])
        if not rows:
            continue
        for ax,key,label in zip(axes,("mean_dice","mean_hd95_px","latency_mean_ms"),
                                ("DSC","HD95 (px)","Latency (ms)")):
            ax.plot([r["ddim_steps"] for r in rows],
                    [np.nan if r[key] is None else r[key] for r in rows],"o-",label=method)
            ax.set(xlabel="DDIM steps",ylabel=label)
    axes[0].legend()
    fig.savefig(directory/"sampling_steps.png",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.5,4),constrained_layout=True)
    for method in ("ours","diffunet","unet"):
        rows=[r for r in summaries if r["model"]==method]
        if not rows:
            continue
        ax.plot([r["latency_mean_ms"] for r in rows],[r["mean_dice"] for r in rows],
                "o-",label=method)
        for r in rows:
            if r["ddim_steps"] is not None:
                ax.annotate(str(r["ddim_steps"]),(r["latency_mean_ms"],r["mean_dice"]),
                            xytext=(3,3),textcoords="offset points",fontsize=8)
    ax.set(xlabel="Latency (ms)",ylabel="DSC")
    ax.legend()
    fig.savefig(directory/"accuracy_latency.png",dpi=180)
    plt.close(fig)


def run(args):
    root=Path(args.data_path).resolve()
    directory=Path(args.output_dir).resolve()
    paths={"ours":Path(args.checkpoint).resolve()}
    if args.diffunet_checkpoint:
        paths["diffunet"]=Path(args.diffunet_checkpoint).resolve()
    if args.unet_checkpoint:
        paths["unet"]=Path(args.unet_checkpoint).resolve()
    if args.limit is not None and args.limit<1:
        raise ValueError("limit must be positive")
    if args.timing_cases<1 or args.repeats<1 or args.warmup<0:
        raise ValueError("Invalid timing settings")
    if any(s<1 for s in args.steps):
        raise ValueError("Steps must be positive")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if any(directory==p or p in directory.parents for p in [root,*[p.parent for p in paths.values()]]):
        raise ValueError("Output must be outside dataset and source runs")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(directory)
    if args.plots:
        import matplotlib
    if not args.skip_flops:
        from torch.utils.flop_counter import FlopCounterMode
    pairs=scan_pairs(root)
    configs={}
    assets={}
    # Validate every model before creating outputs; keep only one checkpoint
    # in memory at a time.
    ids=None
    for family,path in paths.items():
        state,cfg,case_ids=load_state(path,pairs)
        if cfg.get("model_family","ours")!=family:
            raise ValueError(f"Expected {family} checkpoint: {path}")
        if family=="ours" and (cfg.get("variant")!="reliable_geometry"
                               or cfg.get("implementation")!="reliable_geometry_v1"):
            raise ValueError("Expected reliable_geometry_v1")
        if family=="diffunet" and cfg.get("variant")!="baseline":
            raise ValueError("Expected baseline Diff-UNet")
        if ids is None:
            ids=case_ids
        else:
            if case_ids!=ids:
                raise ValueError("Test IDs/order differ across models")
            for k in ("dataset","evaluation_grid","metric_protocol","seed"):
                if cfg[k]!=configs["ours"][k]:
                    raise ValueError(f"Models differ in {k}")
        configs[family]=cfg
        assets[family]={"path":str(path),"sha256":file_sha256(path),
                        "epoch":int(state["epoch"]),"selection_split":cfg["selection_split"],
                        "native_ddim_steps":cfg.get("ddim_steps")}
        del state
    cfg=configs["ours"]
    names=ids[:args.limit] if args.limit is not None else ids
    size=int(cfg["size"])
    seed=int(cfg["seed"])+100000
    device=torch.device(args.device)
    data=GMSProtocolDataset(pairs,names,cfg["dataset"],size,augment=False,cache_mode="ram")
    loader=DataLoader(data,batch_size=1,shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
    samples=[]
    # Equally spaced fixed IDs, identical across every model/configuration.
    for i in np.linspace(0,len(names)-1,min(len(names),args.timing_cases),dtype=int):
        item=data[int(i)]
        samples.append((item["case_name"],item["image"][None].to(device,dtype=torch.float32)))
    directory.mkdir(parents=True,exist_ok=True)
    metadata={
        "experiment_type":"frozen_checkpoint_steps_efficiency","retrained":False,
        "dataset":cfg["dataset"],"evaluation_grid":[size,size],"metric_protocol":METRIC_PROTOCOL,
        "evaluation_seed":seed,"test_split_sha256":cfg["split_sha256"]["test"],
        "evaluated_ids":names,"evaluated_ids_sha256":split_hashes({"test":names})["test"],
        "partial_test":len(names)!=len(ids),"checkpoints":assets,
        "requested_steps":args.steps,"diffunet_native_only":args.diffunet_native_only,
        "timing_case_ids":[n for n,_ in samples],"timing_seed":seed,
        "warmup":args.warmup,"repeats":args.repeats,"batch_size":1,
        "precision":"float32 inputs, no autocast","device":str(device),
        "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        "platform":platform.platform(),"torch_version":str(torch.__version__),
        "cuda_version":torch.version.cuda,"cpu_threads":torch.get_num_threads(),
        "cudnn_benchmark":torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
        "timing_scope":"synchronized complete model forward to logits; excludes transfer, preprocessing, argmax and metrics",
        "flop_method":"PyTorch FlopCounterMode supported operators only; multiply-add=2; full forward",
        "skip_flops":args.skip_flops,
    }
    write_json(directory/"experiment.json",metadata)
    summaries=[]
    from models.DiffUNet3201.diffunet.gcf_residual import build_model
    for family,path in paths.items():
        c=configs[family]
        state=torch.load(path,map_location="cpu",weights_only=False)
        diffusion=family!="unet"
        native=int(c["ddim_steps"]) if diffusion else None
        if family=="ours":
            model=build_model(c["variant"],native,shared_seed=int(c["seed"]))
        else:
            model=build_comparison(family,size,seed=int(c["seed"]),
                                   ddim_steps=native or 3,base_channels=c.get("base_channels",32))
        model.load_state_dict(state["model"],strict=True)
        del state
        model.requires_grad_(False).to(device).eval()
        params=parameter_count(model)
        settings=(sampling_steps(args.steps,native) if diffusion else [None])
        if family=="diffunet" and args.diffunet_native_only:
            settings=[native]
        for steps in settings:
            folder=directory/family/(f"steps_{steps}" if diffusion else "direct")
            folder.mkdir(parents=True)
            rows=[]
            def collect(index,batch,pred,gt,metrics):
                rows.append({"case_name":batch["case_name"][0],**metrics})
            with (use_steps(model,steps) if diffusion else nullcontext(model)):
                summary=evaluate_diffusion(model,loader,device,seed=seed,on_case=collect,diffusion=diffusion)
                if [r["case_name"] for r in rows]!=names:
                    raise RuntimeError("Case order mismatch")
                timings=benchmark(model,samples,device,diffusion,seed,
                                  warmup=args.warmup,repeats=args.repeats)
                total=None
                flop_status="skipped" if args.skip_flops else "ok_supported_ops_only"
                if not args.skip_flops:
                    try:
                        total,ops=count_forward_flops(model,samples[0][1],device,diffusion,seed)
                        write_json(folder/"flop_ops.json",ops)
                    except Exception as error:
                        flop_status=f"failed: {type(error).__name__}: {error}"
                        print("FLOP COUNT WARNING:",flop_status,flush=True)
            summary={"model":family,"ddim_steps":steps,"native_setting":steps==native,
                     "params":params,"params_m":params/1e6,
                     "counted_flops":total,"counted_gflops":None if total is None else total/1e9,
                     "flop_status":flop_status,**summary,**latency_summary(timings)}
            write_csv(folder/"metrics.csv",rows)
            write_csv(folder/"latency.csv",timings)
            write_json(folder/"summary.json",summary)
            summaries.append(summary)
            write_csv(directory/"comparison.csv",summaries)
            print(json.dumps(summary,ensure_ascii=False,allow_nan=False),flush=True)
        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()
    write_json(directory/"comparison.json",summaries)
    write_csv(directory/"native_comparison.csv",[r for r in summaries if r["native_setting"]])
    if args.plots:
        render(directory,summaries)
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--diffunet-checkpoint")
    p.add_argument("--unet-checkpoint")
    p.add_argument("--data-path",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--steps",nargs="+",type=int,default=[3,5,10,20,50])
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--timing-cases",type=int,default=10)
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--limit",type=int)
    p.add_argument("--diffunet-native-only",action="store_true")
    p.add_argument("--skip-flops",action="store_true")
    p.add_argument("--plots",action="store_true")
    run(p.parse_args())


if __name__=="__main__":
    main()
