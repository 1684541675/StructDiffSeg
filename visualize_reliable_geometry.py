#!/usr/bin/env python
"""Export single-case paper assets from an existing Reliable Geometry checkpoint.

Run from the StructDiffSeg repository root (exp/bus-unet-8020).
Only use trusted checkpoints produced by your own trainer. No training, no
changes to model source or weights. GT is never supplied to reverse inference.
PNG files have no labels/axes; .npy preserves unscaled values.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
from matplotlib import colormaps


def array(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def save_map(folder, name, x, cmap='gray', limits=None, *, raw=True):
    """x is 2D. Fixed limits where physically meaningful; otherwise robust display scaling."""
    folder.mkdir(parents=True, exist_ok=True)
    a = array(x).astype(np.float32)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected finite 2D map, got {a.shape}')
    if raw:
        np.save(folder / (name + '.npy'), a)
    if limits is None:
        lo, hi = np.percentile(a, [1, 99])
        if hi <= lo:
            lo, hi = float(a.min()), float(a.max())
        if hi <= lo:
            lo, hi = float(lo) - 0.5, float(hi) + 0.5
    else:
        lo, hi = limits
    v = np.clip((a - lo) / (hi - lo), 0, 1)
    rgb = colormaps[cmap](v, bytes=True)[..., :3]
    path = folder / (name + '.png')
    Image.fromarray(rgb).save(path)
    return path


def save_mask(folder, name, x):
    return save_map(folder, name, x, 'gray', (0, 1))


def save_latent(folder, name, x):
    """Save all channels; grayscale per-channel contrast-stretched for illustration."""
    folder.mkdir(parents=True, exist_ok=True)
    a = array(x)
    np.save(folder / (name + '.npy'), a)
    paths = []
    for ch in range(a.shape[1]):
        paths.append(save_map(folder, f'{name}_ch{ch}', a[0, ch], raw=False))
    return paths[0]


def save_feature(folder, name, x, full=True):
    """RMS projection, not a segmentation mask or a selected feature channel."""
    folder.mkdir(parents=True, exist_ok=True)
    a = array(x)
    if full:
        np.save(folder / (name + '.npy'), a)
    rms = np.sqrt(np.mean(a[0] ** 2, axis=0))
    return save_map(folder, name + '_rms', rms, 'viridis')


def load_pair(image_path, mask_path, size):
    with Image.open(image_path) as im:
        rgb = np.array(im.convert('RGB'))
    with Image.open(mask_path) as im:
        mask = np.array(im)
    if mask.ndim == 3 and mask.shape[2] in (3, 4):
        if not np.all(mask[..., :3] == mask[..., :1]):
            raise ValueError('Mask RGB channels must be identical; use a binary mask.')
        mask = mask[..., 0]
    if mask.ndim != 2 or mask.shape != rgb.shape[:2]:
        raise ValueError('Image and mask must have matching original spatial dimensions.')
    rgb = np.array(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR))
    mask = np.array(Image.fromarray((mask > 0).astype(np.uint8)).resize(
        (size, size), Image.Resampling.NEAREST))
    image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32))[None] / 255
    label = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64))[None]
    return rgb, mask, image, label


def preview(path, entries, cols=5, tile=176):
    """A contact sheet for selection; standalone PNGs remain unlabelled."""
    rows = (len(entries) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * (tile + 12) + 12, rows * (tile + 28) + 12), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (label, p) in enumerate(entries):
        x = 12 + i % cols * (tile + 12)
        y = 12 + i // cols * (tile + 28)
        with Image.open(p) as im:
            thumb = im.convert('RGB').resize((tile, tile), Image.Resampling.BILINEAR)
            canvas.paste(thumb, (x, y))
        draw.text((x, y + tile + 4), label, fill='black')
    canvas.save(path)


class Trace:
    """Capture only actual DDIM forwards; hooks are removed after one inference."""
    def __init__(self, model, out, full_features):
        self.model = model
        self.denoiser = model.denoise_model
        self.out = out
        self.full_features = full_features
        self.handles = []
        self.steps = []
        self.preview_entries = []
        self.geom = None
        self.local = {}

    def add(self, module, callback, pre=False):
        self.handles.append((module.register_forward_pre_hook if pre else module.register_forward_hook)(callback))

    def __enter__(self):
        self.add(self.model.edge_model, self.geometry_hook)
        self.add(self.denoiser.encoder, self.encoder_pre, pre=True)
        self.add(self.denoiser.decoder, self.decoder_hook)
        for key, block in self.denoiser.encoder.conditioning.items():
            self.local[key] = {}
            for name, sub in [('geometry', block.geometry_projection), ('gate_logits', block.gate_conv), ('time_bias', block.time_projection)]:
                def capture(m, args, output, key=key, name=name):
                    self.local[key][name] = output.detach()
                self.add(sub, capture)
            def capture_block(m, args, output, key=key):
                self.interaction_hook(key, m, args, output)
            self.add(block, capture_block)
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.local.clear()

    def geometry_hook(self, module, args, output):
        aux, features, sdf, logvar = output
        self.geom = (aux.detach(), sdf.detach(), logvar.detach())
        for l, f in enumerate(features):
            save_feature(self.out / '07_features' / 'geometry_encoder', f'stage{l+1:02d}', f, self.full_features)

    def encoder_pre(self, module, args):
        inputs = args[0]
        # The repository concatenates [RGB image, noisy mask embedding].
        latent = inputs[:, -self.denoiser.num_classes:].detach()
        i = len(self.steps)
        self.steps.append({'latent': latent, 'logits': None})
        p = save_latent(self.out / '05_reverse_diffusion', f'step{i:02d}_input', latent)
        self.preview_entries.append((f'Reverse {i} input (ch0)', p))

    def decoder_hook(self, module, args, output):
        i = len(self.steps) - 1
        if i < 0:
            raise RuntimeError('Unexpected decoder invocation before encoder.')
        self.steps[i]['logits'] = output.detach()
        folder = self.out / '05_reverse_diffusion'
        np.save(folder / f'step{i:02d}_logits.npy', array(output))
        p = save_mask(folder, f'step{i:02d}_pred_mask', output[0].argmax(dim=0))
        self.preview_entries.append((f'Reverse {i} prediction', p))
        save_map(folder, f'step{i:02d}_foreground_probability', output[0].softmax(dim=0)[1], 'viridis', (0,1))

    def interaction_hook(self, key, module, args, output):
        denoise, geo, sdf_logvar, temb = args
        c = self.local[key]
        h = c['geometry']
        gate = torch.sigmoid(c['gate_logits'] + c['time_bias'][:, :, None, None])
        s = F.interpolate(sdf_logvar[:, 1:2], size=h.shape[-2:], mode='bilinear', align_corners=False)
        r = torch.sigmoid(-s.to(h.dtype))
        if r.shape[0] == 1 and h.shape[0] > 1:
            r = r.expand(h.shape[0], -1, -1, -1)
        update = module.gamma * r * gate * h
        torch.testing.assert_close(output, denoise + update, rtol=1e-4, atol=1e-5)
        i = len(self.steps) - 1
        stage = int(key) + 1
        folder = self.out / '06_interaction' / f'step{i:02d}_stage{stage:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'gate_full.npy', array(gate))
        np.save(folder / 'reliability_full.npy', array(r))
        np.save(folder / 'time_embedding.npy', array(temb))
        (folder / 'gamma.txt').write_text(str(float(module.gamma)), encoding='utf-8')
        gate_png = save_map(folder, 'sgi_gate_mean', gate[0].mean(0), 'viridis', (0,1))
        self.preview_entries.append((f'Step {i} S{stage} SGI gate', gate_png))
        save_map(folder, 'rgm_reliability', r[0,0], 'viridis', (0,1))
        effective_png = save_map(folder, 'effective_gate_mean', (gate*r)[0].mean(0), 'viridis', (0,1))
        self.preview_entries.append((f'Step {i} S{stage} SGI x RGM', effective_png))
        save_map(folder, 'resized_sdf', F.interpolate(sdf_logvar[:, :1], size=h.shape[-2:], mode='bilinear', align_corners=False)[0,0], 'RdBu_r', (-1,1))
        feats = self.out / '07_features' / f'step{i:02d}_stage{stage:02d}'
        for name, tensor in [('geometry_feature', geo), ('cgr_condition', h), ('denoise_before', denoise), ('sgi_update', gate*h), ('rgm_update', update), ('denoise_after', output)]:
            save_feature(feats, name, tensor, self.full_features)
        c.clear()


def embed_mask(denoiser, label):
    return (torch.sigmoid(denoiser.embedding_table(label.long()).permute(0,3,1,2))*2-1)*denoiser.bit_scale


def forward_assets(denoiser, label, folder, seed, entries, alpha_sigma):
    # Same embedding, same cosine log-SNR and one shared noise draw for display.
    x0 = embed_mask(denoiser, label)
    gen = torch.Generator(device=x0.device).manual_seed(seed)
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=gen)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'clean_embedding.npy', array(x0))
    np.save(folder / 'shared_noise.npy', array(noise))
    for i,t in enumerate([0., .25, .5, .75, .999]):
        time = torch.tensor([t], device=x0.device)
        logsnr = denoiser.right_pad_dims_to(x0, denoiser.log_snr(time))
        a,s = alpha_sigma(logsnr)
        x = a*x0 + s*noise
        p = save_latent(folder, f'forward_{i:02d}_t{t:.3f}', x)
        entries.append((f'Forward t={t:g} (ch0)',p))


def reverse_next_assets(denoiser, trace, alpha_sigma):
    """Reconstruct the exact DDIM update from captured inputs/logits, and verify
    against the next real encoder input. Last update is not exposed by a hook."""
    folder = trace.out / '05_reverse_diffusion'
    steps = trace.steps
    time_pairs = denoiser._get_sampling_timesteps(denoiser.randsteps, device=steps[0]['latent'].device)
    records = []
    for i, (step, pair) in enumerate(zip(steps, time_pairs)):
        x, logits = step['latent'], step['logits']
        t, tn = pair
        a,s = alpha_sigma(denoiser.right_pad_dims_to(x, denoiser.log_snr(t)))
        an,sn = alpha_sigma(denoiser.right_pad_dims_to(x, denoiser.log_snr(tn)))
        clean = embed_mask(denoiser, logits.argmax(1))
        noise = (x-a*clean)/s.clamp(min=1e-8)
        next_x = clean*an + noise*sn
        if i+1 < len(steps):
            torch.testing.assert_close(next_x, steps[i+1]['latent'], rtol=1e-4, atol=1e-6)
        save_latent(folder, f'step{i:02d}_updated_latent', next_x)
        records.append({'step':i,'t_now':float(t[0]),'t_next':float(tn[0]),'next_input_verified':i+1<len(steps)})
    return records


@torch.inference_mode()
def run(args):
    # Lazy imports: --help works without importing repository architecture.
    from models.DiffUNet3201.diffunet.gcf_residual import build_model
    from models.DiffUNet3201.diffunet.sdf_target import binary_sdf_target
    from models.DiffUNet3201.diffunet.nnunet2d_denoise import log_snr_to_alpha_sigma
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use the training environment or --device cpu.')
    checkpoint = Path(args.checkpoint).resolve()
    # Trusted local checkpoint only: includes optimizer and RNG states.
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    if config['variant'] != 'reliable_geometry':
        raise ValueError(f"Expected reliable_geometry checkpoint, found {config['variant']!r}")
    size = int(config['size'])
    radius = float(config['sdf_radius'])
    seed = args.seed if args.seed is not None else int(config['seed'])+100000+args.case_index
    rgb, mask, image, label = load_pair(args.image, args.mask, size)
    image, label = image.to(device), label.to(device)
    model = build_model(config['variant'], int(config['ddim_steps'])).to(device)
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    out = Path(args.output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}. Use a new directory.')
    out.mkdir(parents=True, exist_ok=True)
    for d in ['01_input','02_geometry','03_reliability','04_forward_diffusion','05_reverse_diffusion','06_interaction','07_features','08_prediction']:
        (out/d).mkdir(exist_ok=True)
    Image.fromarray(rgb).save(out/'01_input'/'image.png')
    gt_path = save_mask(out/'01_input','gt',mask)
    entries = [('Input image',out/'01_input'/'image.png'),('Ground truth',gt_path)]
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    print(f'Loaded {checkpoint} | {config["variant"]} | {size}x{size} | seed={seed}', flush=True)
    # Only image is passed to the inference call. GT is never a conditioning input.
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        with Trace(model, out, not args.light) as trace:
            logits, pred_sdf, logvar = model(image, ddim=True, return_sdf=True, return_geometry_logvar=True)
    if len(trace.steps) != model.denoise_model.timesteps or any(s['logits'] is None for s in trace.steps):
        raise RuntimeError('Unexpected DDIM trace length; check model version.')
    # Confirm final logits match the actual repository's accumulation rule.
    if getattr(model, 'diffusion_only_output', False) and model.denoise_model.accumulation:
        expected = torch.stack([s['logits'] for s in trace.steps]).reshape(len(trace.steps), model.denoise_model.randsteps, 1, *logits.shape[1:]).mean(1).mean(0)
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)
    aux = trace.geom[0]
    true_sdf = binary_sdf_target(label, radius=radius)
    for name, tensor in [('gt_sdf',true_sdf),('pred_sdf',pred_sdf)]:
        p = save_map(out/'02_geometry',name,tensor[0,0],'RdBu_r',(-1,1))
        entries.append((name,p))
    for name,tensor,cmap,limits in [('log_variance',logvar,'magma',(-4,4)),('variance',logvar.exp(),'magma',(float(np.exp(-4)),float(np.exp(4)))),('reliability',torch.sigmoid(-logvar),'viridis',(0,1))]:
        p=save_map(out/'03_reliability',name,tensor[0,0],cmap,limits)
        entries.append((name,p))
    forward_assets(model.denoise_model,label,out/'04_forward_diffusion',seed,entries,log_snr_to_alpha_sigma)
    records=reverse_next_assets(model.denoise_model,trace,log_snr_to_alpha_sigma)
    entries.extend(trace.preview_entries)
    pred=logits.argmax(1)
    np.save(out/'08_prediction'/'final_logits.npy',array(logits))
    entries.append(('Auxiliary mask',save_mask(out/'08_prediction','auxiliary_mask',aux[0].argmax(0))))
    entries.append(('Final prediction',save_mask(out/'08_prediction','final_prediction',pred[0])))
    save_map(out/'08_prediction','foreground_probability',logits[0].softmax(0)[1],'viridis',(0,1))
    p,g = pred.bool(),label.bool()
    tp=int((p&g).sum()); union=int((p|g).sum()); total=int(p.sum()+g.sum())
    metadata={'checkpoint':str(checkpoint),'checkpoint_epoch':int(state['epoch']) if 'epoch' in state else None,'image':str(Path(args.image).resolve()),'mask':str(Path(args.mask).resolve()),'variant':config['variant'],'size':size,'dataset':config.get('dataset'),'seed':seed,'case_index_for_default_seed':args.case_index,'sdf_radius':radius,'ddim_steps':len(trace.steps),'geometry_stages_zero_based':list(model.denoise_model.encoder.geometry_stages),'reverse_steps':records,'dice':2*tp/total if total else 1.,'iou':tp/union if union else 1.,'notes':{'reverse':'Actual encoder inputs and decoder logits; updated latent reconstructed by exact DDIM rule and checked against next input where available. Final mask from accumulated logits. GT never input to inference.','forward':'Actual checkpoint embedding and cosine schedule applied independently to GT using a shared noise realization; not a logged training run.','latent_png':'First and second embedding channels shown separately, each independently contrast stretched (1st–99th percentiles); raw .npy contains exact tensor.','feature_png':'Channel RMS projection, independently contrast stretched. Gate PNG is channel mean; reliability is single channel. Not segmentation predictions.','sdf_png':'Fixed [-1,1] range, blue negative/red positive.','reliability_png':'Fixed [0,1] range. Log variance fixed [-4,4].','auxiliary_mask':'Geometry branch prediction, not used as final segmentation.'},'full_feature_arrays':not args.light}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    preview(out/'preview.png',entries)
    print(f'Finished: {out}\nDice={metadata["dice"]:.4f} IoU={metadata["iou"]:.4f}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--image',required=True)
    p.add_argument('--mask',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--case-index',type=int,default=0,help='Original zero-based test index for matching test-script RNG seed.')
    p.add_argument('--seed',type=int,default=None,help='Override seed (default checkpoint seed + 100000 + case-index).')
    p.add_argument('--light',action='store_true',help='Skip full intermediate feature tensors, retain all PNGs and core arrays.')
    run(p.parse_args())


if __name__=='__main__':
    main()
