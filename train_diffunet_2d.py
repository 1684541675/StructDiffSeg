"""Canonical Diff-UNet training entry; legacy SDF variants remain available."""
import json
import sys
import train_sdf_2d as _implementation

if __name__ == "__main__":
    options = _implementation.make_parser().parse_args()
    print(json.dumps(_implementation.run(options), ensure_ascii=False, indent=2))
else:
    # Expose the actual module so the RAM-cache entry can patch its dataset.
    sys.modules[__name__] = _implementation
