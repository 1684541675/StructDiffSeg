# Frozen-checkpoint inference-time ablation

No training, parameter updates, model source edits or source-run output changes.
Use trusted existing Ours checkpoints under runs/{bus,busi,glas}_ours.
The checkpoint config, exact split.json, grid and dependency versions are
validated just as in the standalone test entry. Full is always re-evaluated
with original forward and original per-case noise seeds. Each intervention
uses the same weights, images, grid, seeds and metrics.

    python -m unittest discover -s tests -p test_inference_ablation_2d.py -v
    python analyze_ablation_2d.py --checkpoint runs/bus_ours/best.pt --data-path ../bus --output-dir analysis_results/bus_ablation_smoke --limit 2 --device cuda
    python analyze_ablation_2d.py --checkpoint runs/bus_ours/best.pt --data-path ../bus --output-dir analysis_results/bus_ablation --device cuda --save-predictions

Repeat for busi and glas. Optional --variants full no_cgr no_sgi no_rgm
limits the interventions; full is always included. --limit is a partial-test
smoke option, never use it for final results. Output directories must be empty.
comparison.csv/json records per-variant metrics and paired deltas (variant
minus full); HD95 remains undefined for an empty mask, and the paired HD95
delta uses only cases defined in BOTH variants. Each variant has its own
metrics.csv and summary.json, optionally prediction PNGs. experiment.json
records weight SHA256, exact case IDs and evaluation settings. A reference
check is emitted if the previous test summary metadata matches.

These are inference-time interventions, not retrained architectural ablations:
no_cgr zeros only the explicit SDF input (learned geometry features and
uncertainty remain); no_sgi sets gate=1; no_rgm sets R=1;
no_time removes the explicit SGI time projection (including bias);
exp_rgm uses exp(-U), potentially >1; non_residual drops F;
stage2_only/stage3_only bypass the other trained stage;
no_rgi bypasses both; aux_only uses trained auxiliary logits;
sdf_only thresholds the trained SDF at zero (positive foreground).
SDF-only soft Dice is intentionally not reported. No new untrained layers,
channel attention or independent SDF-CNN are created. Stage numbering is
zero-based encoder index, as in the repository. Loss weights cannot be
ablated after training. A test set used for checkpoint selection is not
independent. Results must be reported as inference-time analysis.

The repository's unit tests and real-checkpoint GPU verification must be run
locally; this addition has not been validated on the user's checkpoints.
