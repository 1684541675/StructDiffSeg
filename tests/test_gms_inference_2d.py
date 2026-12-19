import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from datasets.gms_protocol import PROTOCOL, split_hashes
from metrics_2d import METRIC_PROTOCOL
from evaluation_gms_2d import evaluate_diffusion
from test_gms_protocol_2d import checked_test_ids, save_case


class TestGMSInference(unittest.TestCase):
    def test_manifest_validation(self):
        splits = {"train": ["a"], "val": ["b"], "test": ["d", "c"]}
        hashes = split_hashes(splits)
        manifest = {"protocol": PROTOCOL, "dataset": "bus", "splits": splits,
                    "split_sha256": hashes}
        config = {"mode": "train", "protocol": PROTOCOL, "dataset": "bus",
                  "metric_protocol": METRIC_PROTOCOL, "split_sha256": hashes,
                  "selection_split": "val"}
        pairs = {name: None for name in "abcd"}
        self.assertEqual(checked_test_ids(config, manifest, pairs), ["d", "c"])
        changed = copy.deepcopy(manifest)
        changed["splits"]["test"].reverse()
        with self.assertRaises(ValueError):
            checked_test_ids(config, changed, pairs)
        with self.assertRaises(ValueError):
            checked_test_ids(config, manifest, {**pairs, "e": None})
        changed = copy.deepcopy(manifest)
        changed["splits"]["test"] = ["c", "a"]
        changed["split_sha256"] = split_hashes(changed["splits"])
        with self.assertRaises(ValueError):
            checked_test_ids({**config, "split_sha256": changed["split_sha256"]},
                             changed, pairs)

    def test_saved_masks_and_metrics_match(self):
        class Dummy(torch.nn.Module):
            def forward(self, image, *, ddim):
                return torch.cat([1 - image[:, :1], image[:, :1]], dim=1)
        gt = torch.tensor([[[1, 0], [0, 1]]])
        batch = {"image": gt[:, None].float().repeat(1, 3, 1, 1),
                 "label": gt, "case_name": ["case_a"]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("images", "ground_truth", "predictions"):
                (root / folder).mkdir()
            rows = []
            def callback(index, batch, pred, gt, metrics):
                rows.append(save_case(root, index, batch, pred, gt, metrics))
            reference = evaluate_diffusion(Dummy(), [batch], "cpu", seed=42)
            actual = evaluate_diffusion(Dummy(), [batch], "cpu", seed=42, on_case=callback)
            self.assertEqual(reference, actual)
            self.assertEqual(rows[0]["case_name"], "case_a")
            self.assertEqual(rows[0]["dice"], 1.0)
            with Image.open(root / rows[0]["prediction_png"]) as image:
                np.testing.assert_array_equal(np.asarray(image), gt[0].numpy() * 255)


if __name__ == "__main__":
    unittest.main()
