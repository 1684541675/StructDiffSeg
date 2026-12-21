# Cross-domain geometry reliability

No retraining. Reuse existing in-domain geometry summaries and run the
same geometry analysis on the target test set with source checkpoint.
Use target saved split.json (not generated again). For direct comparison
with existing cross segmentation experiments, ensure their saved target
IDs are identical to the target domain's own test IDs.

    python -m unittest discover -s tests -p test_cross_geometry_2d.py -v
    python analyze_geometry_2d.py --checkpoint runs/bus_ours/best.pt --data-path ../busi --target-dataset busi --target-split-manifest runs/busi_ours/split.json --output-dir analysis_results/bus_to_busi_geometry --device cuda --plots
    python analyze_geometry_2d.py --checkpoint runs/busi_ours/best.pt --data-path ../bus --target-dataset bus --target-split-manifest runs/bus_ours/split.json --output-dir analysis_results/busi_to_bus_geometry --device cuda --plots
    python compare_cross_geometry_2d.py --bus analysis_results/bus_geometry/summary.json --busi analysis_results/busi_geometry/summary.json --bus-to-busi analysis_results/bus_to_busi_geometry/summary.json --busi-to-bus analysis_results/busi_to_bus_geometry/summary.json --output-dir analysis_results/cross_geometry --plots

Comparison checks checkpoint SHA256, source split, target IDs/order,
evaluation resolution, SDF radius, boundary band, seed (within each
source) and sampling steps. Use original in-domain settings. Outputs
comparison.csv, domain_shift.csv (cross minus in-domain), summary.json
and optional cross_geometry.png. Per-case data and maps remain in the
individual geometry directories. Differences are descriptive, not paired
across distinct datasets. No expected response direction is enforced.
The existing same-domain geometry command is unchanged. Local unit tests
and real checkpoints are needed to validate new cross-domain operation.
