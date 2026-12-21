# Read-only geometry mechanism analysis

Run with the existing trained reliable_geometry checkpoint and saved test
split. The original forward is unchanged. Hooks observe the geometry branch,
actual gate convolution and time projection outputs, and the interaction's
input/output. Actual update is F_out-F_in. The sampler's observed log-SNR is
checked against its own normalized t/t_next schedule. No training, new layers,
or source-run writes. Ground truth is used only after inference for analysis.

    python -m unittest discover -s tests -p test_geometry_analysis_2d.py -v
    python analyze_geometry_2d.py --checkpoint runs/bus_ours/best.pt --data-path ../bus --output-dir analysis_results/bus_geometry_smoke --limit 2 --device cuda --plots
    python analyze_geometry_2d.py --checkpoint runs/bus_ours/best.pt --data-path ../bus --output-dir analysis_results/bus_geometry --device cuda --plots

Repeat for busi and glas. --plots is optional and requires matplotlib.
The default DDIM steps are restored from the checkpoint. An optional
--ddim-steps 20 gives a separate, denser sampling trajectory; save it in a
different directory and do not confuse with original inference settings.

Outputs:
- maps/NNNN.npz: image, GT, prediction, aux, SDF sign mask, target and predicted
  SDF, log-variance, reliability, error, boundary region, stage-level gate,
  reliability and absolute geometry update maps at every actual step.
- panels/NNNN.png: corresponding fixed-scale visualization (if --plots).
- case_metrics.csv: segmentation, auxiliary/SDF Dice, geometry statistics.
- reliability_per_case.csv and reliability_quintiles_per_case.csv: full-image
  and boundary-region statistics, within-image error quintiles.
- reliability_quintiles_summary.csv: macro-average over defined images.
- gate_per_case_step.csv and gate_summary.csv: actual time, log-SNR, gate,
  update magnitude, relative L2 injection strength; encoder indices 2 and 3.
- summary.json: segmentation summary, image-level Spearman summaries and
  exploratory paired Wilcoxon high-vs-low reliability comparison.
- mechanism_summary.png and injection_strength.png: measured curves.

SDF is positive inside the lesion, clipped and normalized using the training
radius. Boundary band defaults to 3 resized-grid pixels; no millimeter claims.
Constant-error or constant-R correlation and empty quintiles are undefined;
tied errors stay together. Each image, not each pixel, is the statistical
unit. Wilcoxon p values are exploratory and unadjusted; patient clustering
cannot be inferred from these data. A negative correlation or changing gate
does not by itself establish causal effect. A monotonic gate is not assumed.
Raw map files preserve the true values. Panel update colors are scaled per
case; raw arrays support common scales across cases when needed.
Local unit tests and real GPU checks are required.
