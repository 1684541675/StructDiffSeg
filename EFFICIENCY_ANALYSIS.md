# Frozen-checkpoint sampling steps and efficiency

No training, parameter updates or source-run edits. Use the existing Ours,
Diff-UNet and U-Net checkpoints. All must have identical test IDs/order,
evaluation grid, seed and metric protocol. Only trusted checkpoints.

    python -m unittest discover -s tests -p test_efficiency_2d.py -v
    python analyze_efficiency_2d.py --checkpoint runs/bus_ours/best.pt --diffunet-checkpoint runs/bus_diffunet/best.pt --unet-checkpoint runs/bus_unet/best.pt --data-path ../bus --output-dir analysis_results/bus_efficiency_smoke --steps 3 5 --limit 2 --warmup 1 --repeats 1 --device cuda
    python analyze_efficiency_2d.py --checkpoint runs/bus_ours/best.pt --diffunet-checkpoint runs/bus_diffunet/best.pt --unet-checkpoint runs/bus_unet/best.pt --data-path ../bus --output-dir analysis_results/bus_efficiency --device cuda --plots

Defaults: 3/5/10/20/50 DDIM steps plus each model's native step count.
U-Net has one direct setting. The existing sampler, time_difference and
accumulation of logits over all steps are unchanged. Same per-case initial
noise seed for accuracy evaluation. --diffunet-native-only reduces the
baseline sweep. --limit is for smoke tests only.

Accuracy evaluates all saved test cases. Timing uses up to ten equally spaced
fixed test cases, five warmups, three repeats, batch size one, FP32 inputs
without autocast, synchronized wall-clock complete forward to logits. Excludes
I/O, device transfers, postprocessing, metrics and FLOP profiling. Hardware,
software and TF32 settings are recorded. Other GPU workload can affect results.

Params count unique model parameters, including the auxiliary branch.
FLOPs are estimated for a complete real forward using PyTorch
FlopCounterMode, including every denoising step and supported functional
matmul/conv operations (2 FLOPs per multiply-add); unsupported operations
are omitted. This is not an exact all-operator count. Operator breakdowns
are saved. Failures are recorded as null with an explicit status, not zero.
--skip-flops disables this separate measurement.

Outputs: comparison.csv/json, native_comparison.csv, experiment.json,
per-setting metrics.csv, latency.csv, summary.json and flop_ops.json,
optional sampling_steps.png and accuracy_latency.png. All output directories
must be empty. No performance trend is assumed. Run local unit tests and
real-checkpoint smoke test before full evaluation.
