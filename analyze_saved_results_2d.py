"""Offline difficult-case, convergence and mask measurement analysis.

No torch, model inference, checkpoint loading, training or input writes.
Use trusted local outputs produced by the shared protocol.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from metrics_2d import METRIC_PROTOCOL, binary_case_metrics
from offline_analysis_2d import (boundary_gradient,low_gradient_ids,
    high_error_reliability,failure_groups,measurement,describe)

MODELS=("ours","diffunet","pmrnet","spmnet","unetrpp","unet")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def write_csv(path,rows,fields=None):
    if fields is None:
        fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def unique_index(rows):
    result={r["case_name"]:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError("Duplicate case IDs")
    return result


def number(value):
    return None if value is None or value=="" else float(value)


def same_value(a,b):
    return (a is None and b is None) or (a is not None and b is not None
            and np.isclose(a,b,rtol=1e-6,atol=1e-7))


def local_file(root,relative):
    p=(root/relative).resolve()
    if root.resolve() not in p.parents or not p.is_file():
        raise ValueError(f"Invalid saved result path: {p}")
    return p


def read_mask(root,relative):
    with Image.open(local_file(root,relative)) as im:
        a=np.asarray(im)
    if a.ndim!=2 or not np.isin(a,(0,255)).all():
        raise ValueError("Expected saved binary 0/255 grayscale mask")
    return (a>0).astype(np.uint8)


def load_history(path,selection):
    rows=[]
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                row=json.loads(line)
                if row.get("selection_split")!=selection:
                    raise ValueError(f"History selection split mismatch: {path}")
                rows.append(row)
    if not rows or any(b["epoch"]<=a["epoch"] for a,b in zip(rows,rows[1:])):
        raise ValueError(f"Empty or nonmonotonic training history: {path}")
    return rows


def plot_history(directory, histories, selection):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for model,rows in histories.items():
        evaluated=[r for r in rows if r.get("did_validate",False)]
        for ax,key,label in zip(axes,("mean_dice","mean_hd95_px"),("DSC","HD95 (px)")):
            ax.plot([r["epoch"] for r in evaluated],
                    [np.nan if r.get(key) is None else r[key] for r in evaluated],
                    label=model)
            ax.set(xlabel="Epoch",ylabel=f"{selection} {label}")
    axes[0].legend(fontsize=8)
    fig.savefig(directory/"convergence.png",dpi=180)
    plt.close(fig)
    # Different model families have different losses: separate panels.
    fig,axes=plt.subplots(len(histories),1,figsize=(7,2.2*len(histories)),
                          squeeze=False,constrained_layout=True)
    for ax,(model,rows) in zip(axes.flat,histories.items()):
        ax.plot([r["epoch"] for r in rows],[r["train_loss"] for r in rows])
        ax.set(xlabel="Epoch",ylabel="Training loss",title=model)
    fig.savefig(directory/"training_loss.png",dpi=180)
    plt.close(fig)


def render_cases(path,geometry,items,diff_root,diff_rows):
    import matplotlib.pyplot as plt
    if not items:
        return
    fig,axes=plt.subplots(len(items),7,figsize=(14,2.5*len(items)),
                          squeeze=False,constrained_layout=True)
    for i,row in enumerate(items):
        name=row["case_name"]
        with np.load(local_file(geometry,row["map_file"]),allow_pickle=False) as z:
            base=read_mask(diff_root,diff_rows[name]["prediction_png"])
            panels=[("Image",z["image"],None,None,None),
                    ("GT",z["gt"],"gray",0,1),
                    ("Diff-UNet",base,"gray",0,1),
                    ("Ours",z["prediction"],"gray",0,1),
                    ("Predicted SDF",z["sdf"],"coolwarm",-1,1),
                    ("SDF error",z["error"],"magma",0,2),
                    ("Reliability",z["reliability"],"viridis",0,1)]
            for ax,(title,data,cmap,vmin,vmax) in zip(axes[i],panels):
                im=ax.imshow(data,cmap=cmap,vmin=vmin,vmax=vmax,interpolation="nearest")
                ax.set_title(title,fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
                if title in ("Predicted SDF","SDF error","Reliability"):
                    fig.colorbar(im,ax=ax,fraction=.05,pad=.02)
            axes[i,0].set_ylabel(f"{name}\nDSC {row['ours_dice']:.3f}",fontsize=8)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def run(args):
    runs=Path(args.runs_dir).resolve()
    geometry=Path(args.geometry_dir).resolve()
    directory=Path(args.output_dir).resolve()
    if any(directory==p or p in directory.parents for p in (runs,geometry)):
        raise ValueError("Output must be outside input runs and geometry directory")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(directory)
    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
    g=read_json(geometry/"summary.json")
    if (g.get("experiment_type")!="frozen_checkpoint_geometry_analysis"
            or g.get("dataset")!=args.dataset or g.get("partial_test") is not False
            or g.get("metric_protocol")!=METRIC_PROTOCOL
            or g.get("ddim_steps")!=g.get("checkpoint_ddim_steps")):
        raise ValueError("Expected complete native-setting in-domain geometry analysis")
    ids=g["evaluated_ids"]
    geo=unique_index(read_csv(geometry/"case_metrics.csv"))
    if list(geo)!=ids or not ids:
        raise ValueError("Geometry IDs/order mismatch")
    if g["segmentation"]["cases_evaluated"]!=len(ids):
        raise ValueError("Geometry case count mismatch")
    grid=tuple(g["evaluation_grid"])
    roots,indices,summaries,histories={},{},{},{}
    for model in args.models:
        run_dir=runs/f"{args.dataset}_{model}"
        root=run_dir/"test_results"
        summary=read_json(root/"summary.json")
        config=read_json(run_dir/"config.json")
        manifest=read_json(run_dir/"split.json")
        for key in ("dataset","metric_protocol","evaluation_grid"):
            if summary.get(key)!=g.get(key) or config.get(key)!=g.get(key):
                raise ValueError(f"{model}: {key} mismatch")
        if (summary.get("model_family","ours")!=model
                or config.get("model_family","ours")!=model
                or summary.get("split")!="test"
                or summary.get("test_split_sha256")!=g["test_split_sha256"]
                or config["split_sha256"]["test"]!=g["test_split_sha256"]
                or manifest["split_sha256"]["test"]!=g["test_split_sha256"]
                or manifest["splits"]["test"]!=ids):
            raise ValueError(f"{model}: inconsistent saved test protocol")
        if summary.get("selection_split")!=g["selection_split"] or config.get("selection_split")!=g["selection_split"]:
            raise ValueError(f"{model}: selection split mismatch")
        if model in ("ours","diffunet") and (summary.get("ddim_steps")!=g["ddim_steps"]
                or summary.get("evaluation_seed")!=g["evaluation_seed"]):
            raise ValueError(f"{model}: DDIM or seed mismatch")
        if model=="ours" and summary.get("checkpoint_epoch")!=g["checkpoint_epoch"]:
            raise ValueError("Ours checkpoint epoch mismatch")
        idx=unique_index(read_csv(root/"metrics.csv"))
        if list(idx)!=ids or summary["cases_evaluated"]!=len(ids):
            raise ValueError(f"{model}: cases differ")
        roots[model],indices[model],summaries[model]=root,idx,summary
        histories[model]=load_history(run_dir/"history.jsonl",g["selection_split"])

    cases=[]; measurements=[]; disagreement=0
    for name in ids:
        row=geo[name]
        with np.load(local_file(geometry,row["map_file"]),allow_pickle=False) as z:
            gt=z["gt"]; pred=z["prediction"]
            if gt.shape!=grid or pred.shape!=grid:
                raise ValueError("Geometry map grid mismatch")
            ours=binary_case_metrics(pred,gt)
            for key in ("dice","iou","hd95_px"):
                if not same_value(ours[key],number(row[key])):
                    raise ValueError("Geometry metrics do not match saved masks")
            case={"case_name":name,"map_file":row["map_file"],
                  "boundary_gradient":boundary_gradient(z["image"],z["boundary"]),
                  "boundary_sdf_mae":number(row["boundary_sdf_mae"]),
                  "boundary_mean_r":number(row["boundary_mean_r"]),
                  "high_error_r":high_error_reliability(z["error"],z["reliability"],z["boundary"]),
                  "ours_dice":ours["dice"],"ours_iou":ours["iou"],
                  "ours_hd95_px":ours["hd95_px"]}
            for model in args.models:
                saved=indices[model][name]
                actual_gt=read_mask(roots[model],saved["gt_png"])
                actual=read_mask(roots[model],saved["prediction_png"])
                if not np.array_equal(gt,actual_gt) or actual.shape!=grid:
                    raise ValueError(f"{model}/{name}: GT or grid mismatch")
                metrics=binary_case_metrics(actual,gt)
                for key in ("dice","iou","hd95_px"):
                    if not same_value(metrics[key],number(saved[key])):
                        raise ValueError(f"{model}/{name}: saved metrics mismatch")
                if model=="ours" and not np.array_equal(actual,pred):
                    disagreement+=1
                if model=="diffunet":
                    case.update(diffunet_dice=metrics["dice"],diffunet_iou=metrics["iou"],
                                diffunet_hd95_px=metrics["hd95_px"])
                measurements.append({"case_name":name,"model":model,**measurement(actual,gt)})
            cases.append(case)
    low=low_gradient_ids(cases,args.low_fraction)
    groups,thresholds=failure_groups(cases)
    for row in cases:
        name=row["case_name"]
        row["low_gradient_subset"]=name in low
        row["failure_candidate"]=groups.get(name,"")
    subsets=[]
    for label,selected in (("all",cases),("low_gradient",[r for r in cases if r["low_gradient_subset"]]),
                           ("other_defined_gradient",[r for r in cases if not r["low_gradient_subset"]
                                                       and r["boundary_gradient"] is not None])):
        for model in ("ours","diffunet"):
            out={"subset":label,"model":model,"cases":len(selected)}
            for metric in ("dice","iou","hd95_px"):
                stats=describe([r[f"{model}_{metric}"] for r in selected])
                for key,val in stats.items():
                    out[f"{metric}_{key}"]=val
                if metric=="hd95_px":
                    out["hd95_full_set_mean"]=stats["mean"] if stats["n"]==len(selected) else None
            subsets.append(out)
        out={"subset":label,"model":"ours_minus_diffunet","cases":len(selected)}
        for metric in ("dice","iou","hd95_px"):
            vals=[r[f"ours_{metric}"]-r[f"diffunet_{metric}"] for r in selected
                  if r[f"ours_{metric}"] is not None and r[f"diffunet_{metric}"] is not None]
            for key,val in describe(vals).items():
                out[f"{metric}_{key}"]=val
            if metric=="hd95_px":
                out["hd95_full_set_mean"]=out["hd95_px_mean"] if len(vals)==len(selected) else None
        subsets.append(out)
    measurement_summary=[]
    for model in args.models:
        rr=[r for r in measurements if r["model"]==model]
        out={"model":model,"cases":len(rr),"empty_predictions":sum(r["empty_prediction"] for r in rr)}
        for key in ("area_abs_error_px2","diameter_abs_error_px",
                    "area_relative_error_pct","diameter_relative_error_pct"):
            out.update({f"{key}_{k}":v for k,v in describe([r[key] for r in rr]).items()})
        measurement_summary.append(out)
    history_rows=[]; history_summary=[]
    for model,rr in histories.items():
        history_rows.extend({"model":model,**r} for r in rr)
        evaluated=[r for r in rr if r.get("did_validate",False)]
        history_summary.append({"model":model,"epochs_logged":len(rr),"last_epoch":rr[-1]["epoch"],
                                "evaluation_epochs":len(evaluated),"selection_split":g["selection_split"],
                                "saved_checkpoint_epoch":summaries[model]["checkpoint_epoch"]})
    ranked=sorted(cases,key=lambda r:(r["ours_dice"],r["case_name"]))
    worst=ranked[:args.examples]
    group_examples={label:[r for r in ranked if r["failure_candidate"]==label][:args.examples]
                    for label in ("high_error_high_r","high_error_low_r")}
    low_examples=sorted((r for r in cases if r["low_gradient_subset"]),
                        key=lambda r:(r["boundary_gradient"],r["case_name"]))[:args.examples]
    directory.mkdir(parents=True,exist_ok=True)
    write_csv(directory/"case_analysis.csv",cases)
    write_csv(directory/"boundary_subset_comparison.csv",subsets)
    write_csv(directory/"measurement_per_case.csv",measurements)
    write_csv(directory/"measurement_summary.csv",measurement_summary)
    write_csv(directory/"history.csv",history_rows)
    write_csv(directory/"history_summary.csv",history_summary)
    write_json(directory/"summary.json",{
        "dataset":args.dataset,"evaluation_grid":list(grid),"test_ids":ids,
        "test_split_sha256":g["test_split_sha256"],"selection_split":g["selection_split"],
        "retrained":False,"model_inference":False,"geometry_dir":str(geometry),
        "runs_dir":str(runs),"models":args.models,"geometry_checkpoint_sha256":g["checkpoint_sha256"],
        "saved_ours_mask_disagreements":disagreement,
        "case_analysis_ours_source":"geometry NPZ; measurement uses original test PNGs",
        "boundary_proxy":"mean grayscale Sobel gradient in saved GT boundary band; not validated clinical blur",
        "low_fraction":args.low_fraction,"low_gradient_cases":len(low),
        "failure_thresholds":thresholds,
        "failure_candidate_counts":{k:sum(v==k for v in groups.values()) for k in group_examples},
        "selected_cases":{"worst":[r["case_name"] for r in worst],
                          "low_gradient":[r["case_name"] for r in low_examples],
                          **{k:[r["case_name"] for r in v] for k,v in group_examples.items()}},
        "measurement":"resized-grid foreground union area and maximum pixel-center distance; no physical spacing",
        "glas_note":"For GlaS this is whole foreground union extent, not individual gland diameter or clinical lesion measurement.",
        "history_note":"Actual existing training logs only; no retrained ablation histories, no across-seed stability inference.",
        "subsets":subsets,"measurement_summary":measurement_summary,
    })
    if args.plots:
        plot_history(directory,histories,g["selection_split"])
        for name,items in [("worst",worst),("low_gradient",low_examples),*group_examples.items()]:
            render_cases(directory/f"{name}.png",geometry,items,roots["diffunet"],indices["diffunet"])
    print(f"{args.dataset}: {len(ids)} cases, {len(low)} low-gradient cases, "
          f"{disagreement} Ours saved-mask differences; output: {directory}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("bus","busi","glas"),required=True)
    p.add_argument("--runs-dir",default="runs")
    p.add_argument("--geometry-dir",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--low-fraction",type=float,default=1/3)
    p.add_argument("--examples",type=int,default=3)
    p.add_argument("--plots",action="store_true")
    args=p.parse_args()
    if len(set(args.models))!=len(args.models) or not {"ours","diffunet"}<=set(args.models):
        p.error("Models must be unique and include ours and diffunet")
    if not 0<args.low_fraction<=1 or args.examples<1:
        p.error("Invalid subset fraction or example count")
    run(args)


if __name__=="__main__":
    main()
