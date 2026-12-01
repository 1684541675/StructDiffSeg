# Geometry uncertainty in cached 2D diffusion training

This is an **opt-in variant**. It does not replace the original `gcf_residual`
experiment or change `train_cached_2d.py` data caching.

## What the new variant does

`gcf_residual_uncertainty` keeps the existing predicted SDF, geometry
features, diffusion-time gate, legacy shallow fusion, and bottleneck affinity.
It adds one learned pixelwise SDF log-variance head to the image geometry branch.

- SDF head: `D_hat = tanh(Conv(feature))`.
- Uncertainty head: `s = clamp(Conv(feature), -4, 4)` (predicted log-variance).
- Geometry reliability: `r = sigmoid(-resize(s))`.
- Stage-2 GCF: `F_out = F_old + r * gamma * gate(F_old, H_g, t) * H_g`.
- Loss: original diffusion + auxiliary segmentation + `0.25 * SmoothL1(D_hat, D_gt)`
  plus `lambda_geometry_uncertainty * 0.5 * mean(exp(-s)*(D_hat-D_gt)^2+s)`.
  The new loss term trains the variance head from SDF regression error.
- At inference, **only the input image** produces SDF and reliability. The
  GT SDF is never passed as an input to the prediction.

This is a working research implementation, **not** a claim of calibrated
clinical uncertainty. Reliability must be evaluated empirically.

## Run on Windows from repository root

Check the new block and one synthetic update:

```powershell
python -m unittest discover -s tests -p test_geometry_uncertainty_gcf.py -v
```

Use cached GlaS training loader for a quick smoke test:

```powershell
python train_cached_2d.py --trainer gcf-residual --dataset glas --data-path D:/code/Python/MedSeg/glas --variant gcf_residual_uncertainty --mode overfit --size 64 --epochs 1 --batch-size 1 --uncer-samples 1 --ddim-steps 1 --output-dir runs/glas_geo_uncer_smoke --device cuda
```

Formal training (use your own output directory):

```powershell
python train_cached_2d.py --trainer gcf-residual --dataset glas --data-path D:/code/Python/MedSeg/glas --variant gcf_residual_uncertainty --mode train --size 256 --epochs 100 --batch-size 4 --uncer-samples 3 --ddim-steps 3 --val-interval 5 --lambda-sdf 0.25 --lambda-geometry-uncertainty 0.1 --output-dir runs/glas_geo_uncer_256 --device cuda
```

The old test entry point recognizes the checkpoint's variant:

```powershell
python test_gcf_residual_2d.py --checkpoint runs/glas_geo_uncer_256/best.pt --device cuda
```

The `overfit` mode reports the same training subset and is *not* a
held-out validation result. For formal comparison, use `--mode train`
with the same dataset splits and hyperparameters for all variants.

Training history additionally logs
`loss_geometry_uncertainty`, `mean_geometry_reliability`, and
`grad_geometry_uncertainty_head` for the new variant. The existing
`gcf_residual`, `gcf_residual_no_sdf`, and `gcf_residual_no_time`
variants remain unchanged.

Note: this update does not precompute SDF EDT targets. The cached loader
caches image/mask decoding and resizing, not the CPU distance transform.
