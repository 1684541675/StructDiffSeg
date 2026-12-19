"""Find paper-ready candidate cases from existing StructDiffSeg runs712 results.

Grounded in audit_for_chatgpt.zip's actual folder structure (2026-12-07):
  runs712/{bus,busi,glas}_{unet,pmrnet,spmnet,unetrpp,diffunet,gms}/test_results/
      004_000088_image.png, 004_000088_gt.png, 004_000088_pred.png, ...
  runs712/ours/evaluation_256/{bus,busi,glas}/test/predicted_masks/
      000088.png, benign_16.png, 1.png, ...

The CSVs for several baselines have NO header, so this script uses ONLY PNG
filenames for pairing, not any baseline metrics CSV. It computes all 7 models'
DSC/IoU/HD95 using reevaluate_unet_gms256.case_metrics (8-neighbor boundary,
pooled symmetric HD95, undefined for either-empty foreground).

This is a read-only source workflow: it writes only under
  runs712/compare_workspace_verified/<dataset>/
No weights, existing results, original PNGs, or CSV files are changed.

Usage (from StructDiffSeg project root):
  python build_comparison_from_audit.py --dataset bus --top 6 --bottom 3
  python build_comparison_from_audit.py --dataset all --top 6 --bottom 3 --hd95-top 4
  python build_comparison_from_audit.py --dataset glas --cases 1 28 148
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reevaluate_unet_gms256 import case_metrics

ROOT = Path(__file__).resolve().parent
DATASETS = ('bus', 'busi', 'glas')
BASELINES = ('unet', 'pmrnet', 'spmnet', 'unetrpp', 'diffunet', 'gms')
MODELS = (*BASELINES, 'ours')
LABELS = {'unet':'U-Net','pmrnet':'PMRNet','spmnet':'SPMNet','unetrpp':'UNETR++',
          'diffunet':'Diff-UNet','gms':'GMS','ours':'Ours'}
SIZE = (256, 256)
NEAREST = Image.Resampling.NEAREST if hasattr(Image, 'Resampling') else Image.NEAREST
BILINEAR = Image.Resampling.BILINEAR if hasattr(Image,'Resampling') else Image.BILINEAR
PAT = re.compile(r'^(\d{3})_(.+)_(image|gt|pred)\.png$', re.IGNORECASE)


def font(size=18, bold=False):
    paths = (['C:/Windows/Fonts/timesbd.ttf'] if bold else ['C:/Windows/Fonts/times.ttf'])
    paths += ['/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf' if bold else
              '/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for path in paths:
        try: return ImageFont.truetype(path, size)
        except OSError: pass
    return ImageFont.load_default()


def discover_ours(runs, dataset):
    folder = runs / 'ours' / 'evaluation_256' / dataset / 'test' / 'predicted_masks'
    if not folder.is_dir(): raise FileNotFoundError(f'Ours predictions folder is missing: {folder}')
    paths = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower()=='.png':
            if p.stem in paths: raise ValueError(f'Duplicate Ours ID {p.stem!r}')
            paths[p.stem] = p
    if not paths: raise ValueError(f'No Ours PNG in {folder}')
    return paths


def discover_baseline(runs, dataset, model):
    folder = runs / f'{dataset}_{model}' / 'test_results'
    if not folder.is_dir(): raise FileNotFoundError(f'{dataset}/{model} not found: {folder}')
    found = {}
    unexpected=[]
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() != '.png': continue
        hit = PAT.fullmatch(p.name)
        if not hit:
            unexpected.append(p.name)
            continue
        index, case_id, role = hit.groups()
        parts=found.setdefault(case_id,{})
        if role in parts:
            raise ValueError(f'Duplicate {dataset}/{model}/{case_id}/{role}: {parts[role]} and {p}')
        parts[role]=p
    if unexpected: print(f'[warning] {folder}: ignored unexpected PNG names: {unexpected[:5]}')
    if not found: raise ValueError(f'No recognizable PNG triplets in {folder}')
    bad=[(id,sorted(set(("image","gt","pred"))-set(v))) for id,v in found.items()
         if set(v)!={'image','gt','pred'}]
    if bad: raise ValueError(f'Incomplete PNG triplets in {folder}, examples: {bad[:6]}')
    return found


def load_binary(path):
    with Image.open(path) as f:
        if f.size!=SIZE: raise ValueError(f'Expected 256x256, got {f.size}: {path}')
        a=np.asarray(f.convert('L'))
    vals=np.unique(a)
    if not np.isin(vals,[0,1,255]).all():
        raise ValueError(f'Not a binary mask, values {vals[:20].tolist()}: {path}')
    return a>0


def load_image(path):
    with Image.open(path) as f:
        if f.size!=SIZE: raise ValueError(f'Expected 256x256, got {f.size}: {path}')
        return f.convert('RGB').copy()


def mask_image(mask):
    return Image.fromarray(np.asarray(mask, dtype=np.uint8)*255, 'L')


def comparison_row(cid, image, gt, preds, metrics, *, tile=175):
    headings=['Image','GT'] + [LABELS[m] for m in MODELS]
    tiles=[image,mask_image(gt)] + [mask_image(preds[m]) for m in MODELS]
    title_h=38; score_h=33; gutter=6; id_w=112
    width=id_w+len(tiles)*(tile+gutter)
    out=Image.new('RGB',(width,title_h+tile+score_h),'white')
    draw=ImageDraw.Draw(out)
    ff=font(17,True); fs=font(15)
    draw.text((8,title_h+tile//2),str(cid),fill='black',font=ff,anchor='lm')
    for j,(head,im) in enumerate(zip(headings,tiles)):
        xx=id_w+j*(tile+gutter)
        draw.text((xx+tile//2,10),head,fill='black',font=ff,anchor='mt')
        out.paste(im.convert('RGB').resize((tile,tile),BILINEAR if j==0 else NEAREST), (xx,title_h))
        draw.rectangle([xx,title_h,xx+tile-1,title_h+tile-1],outline='#dddddd')
        if j>=2:
            m=MODELS[j-2]
            draw.text((xx+tile//2,title_h+tile+5), f"DSC {metrics[m]['DSC']:.3f}",fill='black',font=fs,anchor='mt')
    return out


def montage(folder,filename,ids,cases):
    if not ids:return
    imgs=[]
    for k in ids:
        c=cases[k]
        imgs.append(comparison_row(k,c['image'],c['gt'],c['preds'],c['metrics'],tile=170))
    gap=8
    result=Image.new('RGB',(max(x.width for x in imgs),sum(x.height for x in imgs)+gap*(len(imgs)-1)),'white')
    y=0
    for im in imgs:result.paste(im,(0,y));y+=im.height+gap
    result.save(folder/filename)


def finite(x): return bool(np.isfinite(x))


def work_dataset(runs, out_base, dataset, top, bottom, hd95_top, requested):
    ours=discover_ours(runs,dataset)
    maps={m:discover_baseline(runs,dataset,m) for m in BASELINES}
    groups={'ours':set(ours),**{m:set(x) for m,x in maps.items()}}
    union=set.union(*(x for x in groups.values()))
    intersection=set.intersection(*(x for x in groups.values()))
    out=out_base/dataset
    out.mkdir(parents=True,exist_ok=True)
    report={'dataset':dataset, 'input_root':str(runs), 'expected_common':len(ours),
            'common_cases':len(intersection), 'counts':{m:len(x) for m,x in groups.items()},
            'missing_by_model':{m:sorted(union-x) for m,x in groups.items()}}
    (out/'matching_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    if union != intersection:
        raise ValueError(f'Inconsistent case IDs in {dataset}; see {out/"matching_report.json"}. '
                         'No case ranking was generated.')
    if not intersection: raise ValueError(f'No overlapping cases for {dataset}')
    print(f'[{dataset}] ALL {len(intersection)} case IDs matched across 7 models')

    cases={}; rows=[]; manifest=[]
    for cid in sorted(intersection):
        ref=maps['unet'][cid]
        gt=load_binary(ref['gt'])
        rgb=load_image(ref['image'])
        # Guard against accidentally combining results from different GT conventions.
        for m in BASELINES:
            other=load_binary(maps[m][cid]['gt'])
            if not np.array_equal(other,gt):
                raise ValueError(f'GT pixel mismatch on {dataset}/{cid}: U-Net vs {m}. Stop to inspect before combining.')
        preds={m:load_binary(maps[m][cid]['pred']) for m in BASELINES}
        preds['ours']=load_binary(ours[cid])
        metric={m:case_metrics(preds[m],gt) for m in MODELS}
        best=max(metric[m]['DSC'] for m in BASELINES)
        mean=float(np.mean([metric[m]['DSC'] for m in BASELINES]))
        best_model=max(BASELINES,key=lambda m:metric[m]['DSC'])
        base_hd=[metric[m]['HD95_px_256'] for m in BASELINES]
        ours_hd=metric['ours']['HD95_px_256']
        gap_hd=(min(base_hd)-ours_hd) if finite(ours_hd) and all(finite(x) for x in base_hd) else float('nan')
        row={'case_id':cid,
             'ours_minus_best_DSC':metric['ours']['DSC']-best,
             'ours_minus_mean_DSC':metric['ours']['DSC']-mean,
             'best_baseline':LABELS[best_model],
             'best_baseline_DSC':best,
             'best_baseline_HD95_px_256':min((x for x in base_hd if finite(x)),default=float('nan')),
             'ours_minus_best_HD95_advantage_px_256':gap_hd}
        for m in MODELS:
            row.update({f'{m}_DSC':metric[m]['DSC'],f'{m}_IoU':metric[m]['IoU'],
                        f'{m}_HD95_px_256':metric[m]['HD95_px_256']})
        rows.append(row)
        manifest.append({'case_id':cid,'image_source':str(ref['image']),'gt_source':str(ref['gt']),
                         **{f'{m}_prediction_source':str(maps[m][cid]['pred']) for m in BASELINES},
                         'ours_prediction_source':str(ours[cid])})
        cases[cid]={'image':rgb,'gt':gt,'preds':preds,'metrics':metric}

    rows.sort(key=lambda r:(-r['ours_minus_best_DSC'],r['case_id']))
    with (out/'all_case_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    with (out/'source_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(manifest[0]));wr.writeheader();wr.writerows(manifest)

    by_hd=[r for r in rows if finite(r['ours_minus_best_HD95_advantage_px_256'])]
    by_hd.sort(key=lambda r:(-r['ours_minus_best_HD95_advantage_px_256'],r['case_id']))
    positive=[r['case_id'] for r in rows[:top]]
    negative=[r['case_id'] for r in rows[-bottom:]][::-1] if bottom else []
    boundary=[r['case_id'] for r in by_hd[:hd95_top]]
    if requested:
        missing=sorted(set(requested)-intersection)
        if missing: raise ValueError(f'Unknown {dataset} case IDs: {missing}')
        selected=list(dict.fromkeys(requested))
        positive,negative,boundary=selected,[],[]
    else:
        selected=list(dict.fromkeys(positive+negative+boundary))
    # Only copy selected candidates into a separate workspace, never touch original files.
    for cid in selected:
        d=out/'cases'/cid; d.mkdir(parents=True,exist_ok=True)
        case=cases[cid]
        case['image'].save(d/'image.png')
        mask_image(case['gt']).save(d/'gt.png')
        for m in MODELS:mask_image(case['preds'][m]).save(d/f'{m}.png')
        comparison_row(cid,case['image'],case['gt'],case['preds'],case['metrics'],tile=256).save(d/'comparison.png')
    montage(out,'top_dsc_overview.png',positive,cases)
    montage(out,'bottom_dsc_overview.png',negative,cases)
    montage(out,'top_hd95_overview.png',boundary,cases)
    summary={'dataset':dataset,'matched_cases':len(intersection),
             'selected_candidates':selected,'top_dsc':positive,'bottom_dsc':negative,
             'top_hd95':boundary,
             'ours_beats_all_six_by_dsc_count':sum(r['ours_minus_best_DSC']>0 for r in rows),
             'note':'Top cases are screening candidates, not a substitute for balanced reporting.'}
    (out/'selection_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'  Ours DSC beats each baseline: {summary["ours_beats_all_six_by_dsc_count"]}/{len(rows)}')
    print(f'  Top DSC: {positive}; bottom DSC: {negative}; HD95 candidates: {boundary}')
    print(f'  Output: {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='bus')
    p.add_argument('--runs-dir',type=Path,default=Path('runs712'))
    p.add_argument('--output-dir',type=Path,default=None)
    p.add_argument('--top',type=int,default=6)
    p.add_argument('--bottom',type=int,default=3)
    p.add_argument('--hd95-top',type=int,default=4)
    p.add_argument('--cases',nargs='+',default=None)
    args=p.parse_args()
    if min(args.top,args.bottom,args.hd95_top)<0:p.error('top/bottom/hd95-top must be >= 0')
    runs=(ROOT/args.runs_dir).resolve()
    out_base=(ROOT/args.output_dir).resolve() if args.output_dir else runs/'compare_workspace_verified'
    for d in DATASETS if args.dataset=='all' else (args.dataset,):
        work_dataset(runs,out_base,d,args.top,args.bottom,args.hd95_top,args.cases)

if __name__=='__main__':main()
