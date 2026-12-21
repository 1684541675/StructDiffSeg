# Frozen-checkpoint synthetic corruption robustness

Full Ours, inference-only R=1 (same weights), and optional Diff-UNet receive
identical corruptions of the normalized, resized images. No training, source
run writes or changes to masks. No claim of retrained ablation or real
clinical corruption. Checkpoints must share test IDs/order, grid, seed, DDIM
steps and metric protocol. Synthetic severity levels are fixed before testing.

- Clean, Gaussian blur sigma 1/2/3/4 grid pixels (reflect).
- Additive Gaussian noise std .025/.05/.075/.1 on [0,1].
- Multiplicative Gaussian speckle std .1/.2/.3/.4 on [0,1].
- Noise is one deterministic spatial field per case/type, shared across RGB
  channels, severity levels and models; values clipped to [0,1].
- Full Ours additionally records SDF MAE and R, full grid and GT boundary band.
- Each method's change is relative to its own clean result. RGM retention
  advantage = (Full corrupt - Full clean) - (R=1 corrupt - R=1 clean).
  Positive DSC/IoU or negative HD95 advantage suggests reduced degradation.
  HD95 change uses defined pairs only, retention uses defined quadruples.
  Undefined full-set HD95 remains null, not zero or silently omitted.
- All per-case rows and summaries saved; optional PNGs and plots. PNG inputs
  are saved only under full; predictions saved for every method if requested.

    python -m unittest discover -s tests -p test_robustness_2d.py -v
    python analyze_robustness_2d.py --checkpoint runs/bus_ours/best.pt --diffunet-checkpoint runs/bus_diffunet/best.pt --data-path ../bus --output-dir analysis_results/bus_robustness_smoke --limit 2 --device cuda
    python analyze_robustness_2d.py --checkpoint runs/bus_ours/best.pt --diffunet-checkpoint runs/bus_diffunet/best.pt --data-path ../bus --output-dir analysis_results/bus_robustness --device cuda --plots --save-predictions

Repeat for busi or glas. --corruptions blur gaussian selects a subset.
Omit --diffunet-checkpoint to compare only Full and R=1. --plots uses matplotlib.
Outputs: comparison.csv/json, rgm_retention_advantage.csv, experiment.json,
per-method/per-condition metrics.csv/summary.json, optional PNGs and plots.
No expected outcome is enforced. Selection split and partial test status are
recorded. Run local unit tests and real-checkpoint smoke before full analysis.
