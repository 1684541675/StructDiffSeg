"""Read-only full-forward inference cost measurement."""
from contextlib import contextmanager
import time

import numpy as np
import torch


def sampling_steps(requested, native):
    if any(int(s) != s or s < 1 for s in [*requested, native]):
        raise ValueError("DDIM steps must be positive integers")
    return sorted(set([*requested, native]))


@contextmanager
def use_steps(model, steps):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Invalid DDIM steps")
    denoiser = model.denoise_model
    original = denoiser.timesteps
    denoiser.timesteps = steps
    try:
        yield model
    finally:
        denoiser.timesteps = original


def parameter_count(model):
    # parameters() deduplicates the shared encoder/decoder aliases.
    return sum(p.numel() for p in model.parameters())


def forward(model, image, diffusion):
    return model(image, ddim=True) if diffusion else model(image)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def rng_devices(device):
    device = torch.device(device)
    return ([device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda" else [])


@torch.inference_mode()
def benchmark(model, samples, device, diffusion, seed, warmup=5, repeats=3):
    """Batch-one wall-clock latency of complete forward to logits.

    Inputs are already on device. Synchronize before/after every forward.
    Excludes loading, transfer, seed setup, argmax, metric computation and
    FLOP instrumentation. Reports all repeats, not just fastest time.
    """
    if not samples or warmup < 0 or repeats < 1:
        raise ValueError("Need samples, nonnegative warmup and positive repeats")
    model.eval()
    rows = []
    with torch.random.fork_rng(devices=rng_devices(device)):
        for i in range(warmup):
            torch.manual_seed(seed+i%len(samples))
            forward(model, samples[i%len(samples)][1], diffusion)
        sync(device)
        for repeat in range(repeats):
            for index,(name,image) in enumerate(samples):
                torch.manual_seed(seed+index)
                sync(device)
                start=time.perf_counter()
                logits=forward(model,image,diffusion)
                sync(device)
                elapsed=(time.perf_counter()-start)*1000
                if not torch.isfinite(logits).all().item():
                    raise FloatingPointError("Nonfinite timed prediction")
                rows.append({"case_name":name,"repeat":repeat+1,"latency_ms":elapsed})
                del logits
    return rows


def latency_summary(rows):
    if not rows:
        raise ValueError("No timing rows")
    x=np.asarray([r["latency_ms"] for r in rows],dtype=float)
    return {"latency_mean_ms":float(x.mean()),"latency_median_ms":float(np.median(x)),
            "latency_p95_ms":float(np.percentile(x,95)),
            "latency_std_ms":float(x.std(ddof=1)) if x.size>1 else None,
            "latency_observations":int(x.size)}


@torch.inference_mode()
def count_forward_flops(model,image,device,diffusion,seed):
    """Operator-level estimate for one real full forward, including all DDIM steps.

    PyTorch counts supported conv/matmul/attention operators (2 FLOPs per
    multiply-add). Other operators may be omitted. This is not an exact
    count of every arithmetic operation. No profiler is active during timing.
    """
    from torch.utils.flop_counter import FlopCounterMode
    with torch.random.fork_rng(devices=rng_devices(device)):
        torch.manual_seed(seed)
        with FlopCounterMode(display=False) as counter:
            logits=forward(model,image,diffusion)
        sync(device)
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Nonfinite profiled prediction")
    counts=counter.get_flop_counts().get("Global",{})
    total=int(counter.get_total_flops())
    if total<=0:
        raise RuntimeError("No supported FLOPs counted")
    return total,{str(op):int(value) for op,value in counts.items()}
