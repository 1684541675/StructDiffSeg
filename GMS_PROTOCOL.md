# GMS-style experiment protocol — Stage 6 (official GMS adapter)

This branch adds a new data path, without modifying model files, old training
scripts, or original datasets. Adapted from https://github.com/King-HAW/GMS
(main, data/image_dataset.py). It is not a verbatim reproduction of GMS.

- Input: root/images/ID.png and root/masks/ID.png. TXT/PKL files are ignored.
- Random split: sorted IDs, independent Python RNG, default seed 42, 80% train,
  20% test (round to nearest count). Optional --val-ratio and
  --split-policy glas-official (GlaS original train_/testA_/testB_ names).
- GMS-style augmentation before resize; explicit Albumentations 2.x settings.
  GlaS labels use nonzero foreground; BUS/BUSI use 0/1 or >=128.
- Image float32 RGB [0,1], label int64 binary, SDF computed online AFTER all
  augmentation. No precomputed SDF cache. Training and test resize are configurable.
- Default --cache-mode ram: training caches original-resolution RGB uint8 and
  binary uint8 mask; normalization, random augmentation and resize still happen
  per access. Evaluation caches resized float32 RGB and uint8 binary mask.
  --cache-mode none is the original per-access PNG decode path. Both use the
  same transforms and return fresh tensors. No cache files are written to
  datasets, no SDF is cached, and cache choice does not change split identity.
  Startup logs and cache_stats.json report initialization time and array bytes
  (not process RSS or worker copies); include startup cost in timing comparisons.
  On Windows/spawn, workers can duplicate RAM caches; start with num-workers 0.
- split.json in run directory records exact case IDs, split hashes and library
  versions. Existing output directories are not reused except valid resume.
- AdamW, model losses and DDIM stay unchanged. The new entry defaults to
  GMS-inspired linear warmup + cosine decay (5 warmup epochs, shortened to
  at most epochs-1 for smoke tests, nonzero first LR). --scheduler cosine
  disables warmup. --lr and --weight-decay retain the original 1e-3/1e-2
  defaults; use --lr 0.002 to match GMS's configured peak LR.
- Default checkpoint selection is --selection-metric mean_soft_dice,
  calculated per image from foreground softmax probabilities of accumulated
  DDIM logits. --selection-metric mean_dice selects by hard Dice instead.
  Both are logged; best_dice in checkpoint/return is the hard Dice at the
  selected checkpoint, best_selection_score is the selection score.
  best.pt/last.pt and full optimizer/RNG resume are retained. Test selection
  is exploratory, not independent evaluation. Unlike GMS, no latent losses
  or auxiliary best-loss checkpoints are added; drop_last remains False.
  New protocol settings require a new run, not resuming a Stage-2 checkpoint.
- metrics_2d.py is the common per-case binary metric implementation. DSC and
  IoU use GMS valid.py foreground overlap formulas and zero-denominator value
  0 (both empty). Predicted probabilities >0.5 are foreground; two-channel
  diffusion logits use argmax (ties background). GMS's original 224 grid is
  not forced: predictions and labels are evaluated at --size, with no second
  resize. Use identical --size for all compared methods.
- HD95 is an extension (not from official GMS): 8-connected erosion boundary,
  pooled symmetric Euclidean surface distances, 95th percentile in grid
  pixels. Either empty -> undefined (JSON null). History records full-set HD95
  only if every case is defined, and separately defined-only mean and counts.
  Metrics are fractions, not percentages; standard deviations use ddof=1.
  New metric protocol and evaluation grid are recorded in checkpoint config.
  Old stage-1 checkpoints cannot resume this new metric protocol; use a new run.

Install in the existing StructDiffSeg environment:
    python -m pip install -r requirements-gms-protocol.txt
    python -m unittest discover -s tests -p test_gms_protocol.py -v
    python -m unittest discover -s tests -p test_gms_metrics_2d.py -v
    python -m unittest discover -s tests -p test_gms_training_2d.py -v

Run read-only audit (no GPU needed for execution; existing trainer imports apply):
    python train_gms_protocol_2d.py --dataset bus --data-path ../bus --output-dir runs/audit_bus --audit-only

Run smoke test:
    python train_gms_protocol_2d.py --dataset bus --data-path ../bus --mode train --size 64 --epochs 2 --batch-size 2 --num-workers 0 --seed 42 --split-seed 42 --selection-split test --variant reliable_geometry --ddim-steps 3 --uncer-samples 3 --lambda-sdf 0.25 --lambda-geometry-uncertainty 0.1 --output-dir runs/bus_gms_protocol_smoke --device cuda

For independent test, use e.g. --train-ratio 0.7 --val-ratio 0.1
--selection-split val. The standalone test entry reads the exact saved
test IDs from split.json next to the checkpoint; it checks split hashes, all
case IDs, metric grid and preprocessing-library versions. It never re-splits
or trains. Legacy TXT-based test scripts are not needed.

    python -m unittest discover -s tests -p test_gms_inference_2d.py -v
    python test_gms_protocol_2d.py --checkpoint runs/bus_gms_protocol_smoke_training/best.pt --data-path ../bus --device cuda

Outputs: test_results/metrics.csv (per case), summary.json (macro means),
images/, ground_truth/, predictions/ (evaluation-size PNGs). Output folders
must be empty; use --output-dir for another evaluation. The saved test split
is independent of checkpoint selection only if selection_split was val.
The existing smoke checkpoint used test selection; its results are exploratory.
Split checks verify IDs/order, not the contents of the PNG files.

Cross-dataset evaluation (BUS <-> BUSI, no target training or checkpoint selection):

    python -m unittest discover -s tests -p test_gms_cross_domain_2d.py -v
    python test_cross_gms_protocol_2d.py --checkpoint runs/bus_gms_protocol_smoke_training/best.pt --target-dataset busi --target-data-path ../busi --device cuda

Defaults: target test split generated with train ratio 0.8, val ratio 0,
split seed 42 (129 BUSI or 33 BUS cases on the current datasets).
Use --target-split-manifest PATH to reuse an existing target run's exact
test IDs, or --target-scope all to evaluate every target case (distinct
protocol; do not mix scores with test-only results). Generated target splits
support --target-train-ratio, --target-val-ratio and --target-split-seed.
The source checkpoint and source split manifest are required, not source PNGs.
The source grid, model, DDIM settings, and metric protocol are preserved.
The default output is cross_bus_to_busi_test (or the reverse) beside the
checkpoint, with target_split.json, metrics.csv, summary.json and PNG folders.
Source-domain test selection is reported separately; target independence
cannot be certified from code alone (e.g. prior tuning or dataset overlap).

The stage-1 loader and RAM cache passed local unit tests and two-epoch BUS smoke
tests. Shared metrics and training schedule also passed local tests and smoke runs. Standalone evaluation reproduced the BUS smoke checkpoint metrics exactly in
the local environment. Cross-dataset code requires its own verification. Compare --cache-mode ram and
--cache-mode none with identical options and separate output directories.
Cache statistics are recorded at initial run creation and printed again on resume.

## GMS baseline

Use a local official King-HAW/GMS checkout (default ../GMS-main). Network
code is imported in an isolated namespace, not copied. Download the original
768-v-ema-first-stage-VAE.ckpt using the upstream README and place it in
GMS-main/SD-VAE-weights, or specify --vae-weights. Only load trusted weights.
The run records upstream source and VAE SHA256 hashes. No GMS pretrained
mapping checkpoint is used; the mapping is trained from scratch on our split.
Frozen VAE, latent mean perturbation, deep-supervised latent MSE and MONAI
DiceLoss match upstream train.py. The decoder stays differentiable with respect
to the mapping output. The shared loader, cache, schedule, Soft Dice selection,
metrics and saved artifacts remain identical across models. Checkpoints save
only the mapping weights plus optimizer/scheduler/RNG and asset references.

    python -m pip install -r requirements-gms-baseline.txt
    python -m unittest discover -s tests -p test_gms_adapter_2d.py -v
    python train_gms_protocol_2d.py --model gms --gms-root ../GMS-main --dataset bus --data-path ../bus --size 64 --epochs 2 --batch-size 2 --seed 42 --split-seed 42 --output-dir runs/bus_gms_baseline_smoke --device cuda
    python test_gms_protocol_2d.py --checkpoint runs/bus_gms_baseline_smoke/best.pt --data-path ../bus --device cuda
    python test_cross_gms_protocol_2d.py --checkpoint runs/bus_gms_baseline_smoke/best.pt --target-dataset busi --target-data-path ../busi --device cuda

The common LR defaults to 0.001 (official GMS uses 0.002); --lr can override.
The same 64 grid is only a smoke test. The VAE is required on every machine,
and --gms-root/--vae-weights can relocate assets at inference. This is a
GMS baseline under the shared protocol, not a reproduction of published GMS
scores. Real official VAE and CUDA training need local verification.
