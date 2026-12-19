"""Label-free DDIM or direct-logit inference with the common metrics."""
import torch
import numpy as np
from metrics_2d import binary_case_metrics, summarize_metrics


@torch.inference_mode()
def evaluate_diffusion(model, loader, device, *, seed, on_case=None, diffusion=True):
    device = torch.device(device)
    model.eval()
    rows = []
    soft_scores = []
    cuda_devices = ([device.index if device.index is not None
                     else torch.cuda.current_device()]
                    if device.type == "cuda" else [])
    for index, batch in enumerate(loader):
        images = batch["image"].to(device, dtype=torch.float32)
        # This protocol evaluates one image per call to retain the original
        # reproducible per-case DDIM noise sequence.
        if images.shape[0] != 1:
            raise ValueError("Common evaluation requires batch_size=1")
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed + index)
            logits = model(images, ddim=True) if diffusion else model(images)
        if logits.shape != (1, 2, *images.shape[2:]):
            raise ValueError("Unexpected segmentation prediction shape")
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite segmentation predictions")
        pred = logits.argmax(dim=1).cpu().numpy()[0]
        gt = batch["label"].cpu().numpy()[0]
        row = binary_case_metrics(pred, gt)
        rows.append(row)
        prob = logits.float().softmax(dim=1)[0, 1].cpu().numpy()
        gt_float = gt.astype(np.float64)
        denominator = float(prob.sum(dtype=np.float64) + gt_float.sum())
        intersection = float((prob * gt_float).sum())
        soft = 2 * intersection / denominator if denominator else 0.0
        soft_scores.append(soft)
        if on_case is not None:
            on_case(index, batch, pred, gt, {**row, "soft_dice": soft})
    result = summarize_metrics(rows)
    result["mean_soft_dice"] = float(np.mean(soft_scores))
    return result
