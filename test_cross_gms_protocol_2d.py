"""Evaluate a trusted source checkpoint on BUS/BUSI without target training."""
import argparse
import json

from test_gms_protocol_2d import run_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gms-root", default=None)
    parser.add_argument("--vae-weights", default=None)
    parser.add_argument("--target-dataset", choices=("bus", "busi"), required=True)
    parser.add_argument("--target-data-path", required=True)
    parser.add_argument("--target-scope", choices=("test", "all"), default="test")
    parser.add_argument("--target-split-manifest", default=None,
                        help="Optional split.json from a target-domain run")
    parser.add_argument("--target-train-ratio", type=float, default=0.8)
    parser.add_argument("--target-val-ratio", type=float, default=0.0)
    parser.add_argument("--target-split-seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cache-mode", choices=("ram", "none"), default="ram")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    args = vars(parser.parse_args())
    args["data_path"] = args.pop("target_data_path")
    print(json.dumps(run_test(**args), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
