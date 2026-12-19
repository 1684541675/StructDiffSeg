"""Shared binary semantic segmentation metrics for the GMS-style protocol.

DSC and IoU follow GMS valid.py (per-case foreground hard overlap; zero
denominator -> 0). GMS does not provide HD95: the extension uses 8-connected
erosion boundaries and pooled bidirectional Euclidean surface distances.
All distances are on the supplied evaluation grid, in pixels, not millimeters.
No implicit resizing, smoothing, or connected-component postprocessing.
"""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

METRIC_PROTOCOL = "gms_hard_overlap_hd95_8conn_v1"


def _binary(mask):
    array = np.asarray(mask)
    if array.ndim != 2 or not array.size:
        raise ValueError("Expected nonempty 2D binary mask")
    if not np.isin(array, (0, 1)).all():
        raise ValueError("Mask must contain only 0 and 1")
    return array.astype(bool, copy=False)


def probability_to_mask(probability):
    """GMS prediction rule: foreground probability strictly greater than 0.5."""
    array = np.asarray(probability)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected finite nonempty 2D probability map")
    if (array < 0).any() or (array > 1).any():
        raise ValueError("Probability must be in [0, 1]")
    return array > 0.5


def binary_case_metrics(prediction, target):
    pred, gt = _binary(prediction), _binary(target)
    if pred.shape != gt.shape:
        raise ValueError("Prediction and target shapes differ")
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    dsc_den = 2 * tp + fp + fn
    iou_den = tp + fp + fn
    hd95 = None
    if pred.any() and gt.any():
        structure = np.ones((3, 3), dtype=bool)
        pred_surface = pred & ~binary_erosion(pred, structure=structure, border_value=0)
        gt_surface = gt & ~binary_erosion(gt, structure=structure, border_value=0)
        distances = np.concatenate((
            distance_transform_edt(~gt_surface)[pred_surface],
            distance_transform_edt(~pred_surface)[gt_surface],
        ))
        hd95 = float(np.percentile(distances, 95))
    return {
        "dice": 2 * tp / dsc_den if dsc_den else 0.0,
        "iou": tp / iou_den if iou_den else 0.0,
        "hd95_px": hd95,
        "tp": tp, "fp": fp, "fn": fn,
        "prediction_empty": not bool(pred.any()),
        "target_empty": not bool(gt.any()),
    }


def summarize_metrics(rows):
    """Macro mean per case; report undefined HD95 explicitly, never as zero.

    mean_hd95_px is available only with complete coverage. The defined-only
    mean is a separate diagnostic, not an unconditional full-set estimate.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot summarize zero cases")
    dice = [r["dice"] for r in rows]
    iou = [r["iou"] for r in rows]
    hd = [r["hd95_px"] for r in rows if r["hd95_px"] is not None]
    def std(values):
        return float(np.std(values, ddof=1)) if len(values) > 1 else None
    mean_hd = float(np.mean(hd)) if hd else None
    return {
        "mean_dice": float(np.mean(dice)),
        "mean_iou": float(np.mean(iou)),
        "std_dice": std(dice),
        "std_iou": std(iou),
        "mean_hd95_px": mean_hd if len(hd) == len(rows) else None,
        "mean_hd95_defined_only_px": mean_hd,
        "std_hd95_defined_only_px": std(hd),
        "hd95_defined_cases": len(hd),
        "hd95_undefined_cases": len(rows) - len(hd),
        "empty_prediction_cases": sum(r["prediction_empty"] for r in rows),
        "empty_target_cases": sum(r["target_empty"] for r in rows),
        "cases_evaluated": len(rows),
    }
