# GMS-style experiment protocol — Stage 1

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
- split.json in run directory records exact case IDs, split hashes and library
  versions. Existing output directories are not reused except valid resume.
- Current trainer's AdamW/cosine, losses, model selection, Dice/IoU and DDIM are
  unchanged; HD95 and GMS-style training/evaluation alignment are later stages.
  Test selection is exploratory, not independent evaluation.

Install in the existing StructDiffSeg environment:
    python -m pip install -r requirements-gms-protocol.txt
    python -m unittest discover -s tests -p test_gms_protocol.py -v

Run read-only audit (no GPU needed for execution; existing trainer imports apply):
    python train_gms_protocol_2d.py --dataset bus --data-path ../bus --output-dir runs/audit_bus --audit-only

Run smoke test:
    python train_gms_protocol_2d.py --dataset bus --data-path ../bus --mode train --size 64 --epochs 2 --batch-size 2 --num-workers 0 --seed 42 --split-seed 42 --selection-split test --variant reliable_geometry --ddim-steps 3 --uncer-samples 3 --lambda-sdf 0.25 --lambda-geometry-uncertainty 0.1 --output-dir runs/bus_gms_protocol_smoke --device cuda

For independent test, use e.g. --train-ratio 0.7 --val-ratio 0.1
--selection-split val. A separate held-out test entry will be needed; legacy
test scripts still expect TXT files and must not be used for these checkpoints
without adaptation.

No training performance or local dataset integrity has been verified by this change.
