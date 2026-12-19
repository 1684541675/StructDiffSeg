"""Label-free DDIM inference using the common binary metric implementation."""
import torch
from metrics_2d import binary_case_metrics, summarize_metrics


@torch.inference_mode()
def evaluate_diffusion(model, loader, device, *, seed):
    device = torch.device(device)
    model.eval()
    rows = []
    cuda_devices = ([device.index if device.index is not None
                     else torch.cuda.current_device()]
                    if device.type == "cuda" else [])
    for index, batch in enumerate(loader):
        images = batch["image"].to(device, dtype=torch.float32)
        # This protocol evaluates one image per call to retain the original
        # reproducible per-case DDIM noise sequence.
        if images.shape[0] != 1:
            raise ValueError("DDIM evaluation requires batch_size=1")
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed + index)
            logits = model(images, ddim=True)
        if logits.shape != (1, 2, *images.shape[2:]):
            raise ValueError("Unexpected DDIM prediction shape")
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite DDIM predictions")
        pred = logits.argmax(dim=1).cpu().numpy()[0]
        gt = batch["label"].cpu().numpy()[0]
        rows.append(binary_case_metrics(pred, gt))
    return summarize_metrics(rows)
