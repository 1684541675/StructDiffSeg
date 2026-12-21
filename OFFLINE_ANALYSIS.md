# Offline analysis of existing runs

No new model inference, checkpoint loading, CUDA, or training. Reads the
in-domain geometry NPZ files, test PNGs/CSV/summary, config, split and history
of the six integrated models. Does not read or modify GMS external runs.
Requires NumPy, SciPy, Pillow; optional matplotlib for figures.

    python -m unittest discover -s tests -p test_offline_analysis_2d.py -v
    python analyze_saved_results_2d.py --dataset bus --geometry-dir analysis_results/bus_geometry --output-dir analysis_results/bus_offline --plots

Repeat for busi and glas. All six models by default; use --models ours
diffunet if only those saved outputs are available. Output must be empty.
Exact case IDs, test split, grid, GT masks and saved metrics are checked.
Geometry mask disagreement with original Ours test output is reported,
not silently substituted: case analysis uses geometry NPZ predictions,
measurement uses original test PNGs. Model weights are not opened; historical
checkpoint identity cannot be independently verified beyond recorded metadata.

- boundary_subset_comparison.csv: all, lowest one-third mean Sobel-gradient
  GT-band cases, remaining defined-gradient cases; Ours, Diff-UNet and paired
  differences. Selection is image/GT based, not model performance. It is a
  low-boundary-gradient proxy, not validated clinical blur labels.
- case_analysis.csv and optional worst/low_gradient/high_error_high_r/
  high_error_low_r figures: lowest DSC candidates and low-gradient examples;
  failure candidates have DSC <= bottom-tertile cutoff and above-median
  boundary SDF MAE. High vs low R splits by median R on each image's top
  error quintile of boundary pixels. These are descriptive candidates,
  not established causal failure modes. Empty categories produce no figure.
- history.csv, history_summary.csv, convergence.png, training_loss.png:
  actual existing model histories, selection-set DSC/HD95 and separate loss
  panels. No invented w/o RGM/SGI training curves; no across-seed stability
  claims. Test selection is exploratory.
- measurement_per_case.csv and measurement_summary.csv: foreground area
  in resized pixels squared, maximum Euclidean pixel-center distance (Feret
  extent) in pixels, absolute and relative errors. Empty prediction gives
  zero extent/area; relative errors undefined when GT denominator is zero.
  GlaS is whole foreground union extent, not individual gland diameter.
  No mm/mm2 or clinical measurement claim. Null metrics retain coverage.
- summary.json: thresholds, case IDs, selected examples, provenance and
  aggregate results.

Run the local unit tests and check outputs against the saved experiments.
