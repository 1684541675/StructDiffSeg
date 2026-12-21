"""Read-only diagnostics for the existing reliable_geometry model."""
from contextlib import contextmanager

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon


def region_statistics(error, reliability, region):
    """Per-image correlation and within-image error quintiles (ties retained).

    Quantile intervals use <= on their upper edge, so identical errors are
    never arbitrarily split. Empty bins and constant-variable correlations
    are undefined rather than imputed. Each image is one statistical unit.
    """
    e, r = np.asarray(error)[region], np.asarray(reliability)[region]
    if not np.isfinite(e).all() or not np.isfinite(r).all():
        raise ValueError("Nonfinite geometry map")
    result = {"pixels": int(e.size), "sdf_mae": None, "mean_r": None,
              "spearman": None, "high_minus_low_r": None}
    bins = []
    if e.size:
        result.update(sdf_mae=float(e.mean()), mean_r=float(r.mean()))
        if e.size > 1 and np.ptp(e) > 0 and np.ptp(r) > 0:
            result["spearman"] = float(spearmanr(e, r).statistic)
        cuts = np.quantile(e, [.2, .4, .6, .8])
        groups = np.searchsorted(cuts, e, side="left")
    else:
        groups = np.empty(0, dtype=int)
    for q in range(5):
        chosen = groups == q
        count = int(chosen.sum())
        bins.append({"quintile": q+1, "pixels": count,
                     "mean_error": float(e[chosen].mean()) if count else None,
                     "mean_r": float(r[chosen].mean()) if count else None})
    if bins[0]["pixels"] and bins[-1]["pixels"]:
        result["high_minus_low_r"] = bins[-1]["mean_r"] - bins[0]["mean_r"]
    return result, bins


def describe(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    return {"n": int(x.size), "mean": float(x.mean()) if x.size else None,
            "std": float(x.std(ddof=1)) if x.size > 1 else None,
            "median": float(np.median(x)) if x.size else None}


def paired_signed_rank(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if x.size < 2 or not np.any(x):
        return None
    return float(wilcoxon(x, alternative="two-sided").pvalue)


class GeometryRecorder:
    """Observe real forward outputs, not a modified forward implementation.

    The geometry branch is called once per image; gate and time projection
    outputs are captured from submodules. Actual update = F_out - F_in.
    No hooks change outputs, consume RNG, or update parameters.
    """
    def __init__(self, model):
        self.model = model
        self.handles = []
        self.reset()

    def reset(self):
        self.geometry = None
        self.log_snr = []
        self.pending = {}
        self.rows = []
        self.maps = {}

    def _edge(self, module, args, output):
        if self.geometry is not None or len(output) != 4:
            raise RuntimeError("Expected one geometry forward with aux, SDF and logvar")
        aux, _, sdf, logvar = output
        self.geometry = (aux.detach().cpu(), sdf.detach().cpu(), logvar.detach().cpu())

    def _time(self, module, args, output):
        self.log_snr.append(args[0].detach().float().cpu().reshape(-1))

    def _capture(self, stage, key):
        def hook(module, args, output):
            self.pending[(stage, key)] = output.detach()
        return hook

    def _interaction(self, stage):
        def hook(module, args, output):
            if not self.log_snr:
                raise RuntimeError("No observed diffusion time")
            step = len(self.log_snr) - 1
            x, _, condition, _ = args
            gate_logits = self.pending.pop((stage, "gate"))
            time_bias = self.pending.pop((stage, "time"))[:, :, None, None]
            gate = torch.sigmoid(gate_logits + time_bias)
            u = condition[:, 1:2]
            r = torch.sigmoid(-torch.nn.functional.interpolate(
                u, size=x.shape[-2:], mode="bilinear", align_corners=False
            ).to(dtype=gate.dtype))
            update = (output - x).float()
            x = x.float()
            gate = gate.float()
            ratio = update.norm() / x.norm().clamp_min(1e-12)
            self.rows.append({
                "stage": int(stage), "step": step,
                "log_snr": float(self.log_snr[-1].mean()),
                "gate_mean": gate.mean().item(),
                "gate_std": gate.std(unbiased=False).item(),
                "reliability_mean": r.float().mean().item(),
                "update_abs_mean": update.abs().mean().item(),
                "update_l2_ratio": ratio.item(),
                "gamma": module.gamma.item(),
            })
            # Average over sampled trajectories and feature channels.
            self.maps[(int(stage), step)] = {
                "gate": gate.mean(dim=(0, 1)).cpu().numpy(),
                "reliability": r.float().mean(dim=(0, 1)).cpu().numpy(),
                "update_abs": update.abs().mean(dim=(0, 1)).cpu().numpy(),
            }
        return hook

    @contextmanager
    def attached(self):
        from models.DiffUNet3201.diffunet.reliable_geometry import ReliableGeometryEncoder
        denoiser = self.model.denoise_model
        encoder = denoiser.encoder
        if not isinstance(encoder, ReliableGeometryEncoder) or tuple(encoder.geometry_stages) != (2, 3):
            raise ValueError("Expected reliable_geometry stages 2 and 3")
        try:
            self.handles.append(self.model.edge_model.register_forward_hook(self._edge))
            self.handles.append(denoiser.time_mlp.register_forward_hook(self._time))
            for stage, block in encoder.conditioning.items():
                self.handles.append(block.gate_conv.register_forward_hook(self._capture(stage, "gate")))
                self.handles.append(block.time_projection.register_forward_hook(self._capture(stage, "time")))
                self.handles.append(block.register_forward_hook(self._interaction(stage)))
            yield self
        finally:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            self.pending.clear()

    def sampling_rows(self):
        """Verify the recorded log-SNR against the actual sampler schedule."""
        d = self.model.denoise_model
        pairs = d._get_sampling_timesteps(d.randsteps, device=torch.device("cpu"))
        if len(self.log_snr) != len(pairs) or len(self.rows) != 2 * len(pairs):
            raise RuntimeError("Unexpected number of DDIM/interaction calls")
        if set((r["stage"], r["step"]) for r in self.rows) != {
            (s, i) for s in (2, 3) for i in range(len(pairs))
        }:
            raise RuntimeError("Missing or duplicate stage observations")
        for i, pair in enumerate(pairs):
            now, nxt = pair
            torch.testing.assert_close(self.log_snr[i], d.log_snr(now).float(),
                                       rtol=1e-4, atol=1e-4)
        for row in self.rows:
            now, nxt = pairs[row["step"]]
            row["t"] = float(now[0])
            row["t_next"] = float(nxt[0])
        return self.rows
