# Reliable continuous geometry conditioning

Research status: an opt-in model variant, not a validated final result.

## Unified motivation

The framework addresses three connected questions:
1. How to construct continuous geometric evidence for diffusion segmentation?
2. How to make it interact with the current denoising state and diffusion time?
3. How to prevent unreliable predicted geometry from dominating denoising?

The image branch predicts SDF D_hat, multi-scale geometry features, and a
pixelwise SDF log-variance s. Ground-truth SDF is for training supervision only.

## Geometry interaction in the proposed model

At denoiser encoder stages 2 and 3 (zero-based):

  H_g = phi([F_g, resize(D_hat)])
  A_t = sigmoid(Conv([F_d, H_g]) + Linear(time_embedding))
  r = sigmoid(-resize(s))
  F_out = F_d + gamma * r * A_t * H_g

Here gamma is learned separately at each selected stage; geometry reliability
weights the entire injected geometry update. Non-selected stages propagate
denoising features without cross-branch geometry injection.

This model intentionally replaces the original shallow concatenate-plus-1x1
geometry fusion and bottleneck affinity geometry fusion. Neither is executed
in this new variant, so no uncontrolled geometry path bypasses reliability.

The auxiliary image-branch segmentation head is still supervised during
training, but its logits are not added at inference for this variant. The
final result is the conditioned diffusion segmentation prediction.

The base diffusion process, diffusion-time features and original MC
segmentation uncertainty loss remain inherited foundations, not claimed
contributions. SDF regression and heteroscedastic SDF uncertainty supervision
are retained. New weights and gradients must be experimentally validated.

## Run tests

From repository root:

    python -m unittest discover -s tests -p test_reliable_geometry.py -v

Cached local smoke test; change the data path and use a new empty output:

    python train_cached_2d.py --trainer gcf-residual --dataset glas --data-path ../glas --variant reliable_geometry --mode train --size 64 --epochs 2 --batch-size 1 --ddim-steps 1 --uncer-samples 1 --output-dir runs/glas_reliable_geometry_smoke --device cuda

Example 256x256 training with conservative batch size:

    python train_cached_2d.py --trainer gcf-residual --dataset glas --data-path ../glas --variant reliable_geometry --mode train --size 256 --epochs 100 --batch-size 4 --ddim-steps 3 --uncer-samples 3 --val-interval 1 --lambda-sdf 0.25 --lambda-geometry-uncertainty 0.1 --output-dir runs/glas_reliable_geometry_256 --device cuda

The existing held-out evaluation entry recognizes the new checkpoint variant:

    python test_gcf_residual_2d.py --checkpoint runs/glas_reliable_geometry_256/best.pt --device cuda

History reports geometry_gamma_stage2, geometry_gamma_stage3,
loss_geometry_uncertainty, and mean_geometry_reliability. Older variants
remain available, with their existing training and inference behavior.

## Paper organization

Method: overall architecture; continuous geometry prediction; diffusion-state
aware interaction; geometry reliability modulation; training objectives.

Comparisons: the full method against Diff-UNet and other external methods.
Internal ablations are to be built inside this architecture (e.g. reliability
disabled, time-independent gate, single-scale geometry, alternative geometry
representation); these future variants have NOT yet been implemented.

Any segmentation improvements, or correspondence between uncertainty and SDF
error, require actual experiments. This code does not establish them.
