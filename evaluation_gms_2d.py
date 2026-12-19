"""Label-free DDIM or GMS inference using the common binary metrics."""
import torch
import numpy as np
from metrics_2d import binary_case_metrics, summarize_metrics, probability_to_mask


@torch.inference_mode()
def evaluate_diffusion(model, loader, device, *, seed, on_case=None):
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
            raise ValueError("DDIM evaluation requires batch_size=1")
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed + index)
            if getattr(model, "is_gms", False):
                probability = model.probability(images)
                logits = None
            else:
                logits = model(images, ddim=True)
        if logits is None:
            if probability.shape != (1, 1, *images.shape[2:]):
                raise ValueError("Unexpected GMS probability shape")
            prob = probability[0, 0].float().cpu().numpy()
            pred = probability_to_mask(prob)
        else:
            if logits.shape != (1, 2, *images.shape[2:]):
                raise ValueError("Unexpected DDIM prediction shape")
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("Non-finite DDIM predictions")
            pred = logits.argmax(dim=1).cpu().numpy()[0]
            prob = logits.float().softmax(dim=1)[0, 1].cpu().numpy()
        gt = batch["label"].cpu().numpy()[0]
        row = binary_case_metrics(pred, gt)
        rows.append(row)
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
