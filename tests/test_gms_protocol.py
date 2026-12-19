import tempfile
import unittest
from unittest.mock import patch

import torch
from pathlib import Path

import numpy as np
from PIL import Image

from datasets.gms_protocol import make_split, read_pair, scan_pairs, split_hashes, GMSProtocolDataset


class TestGMSProtocol(unittest.TestCase):
    def test_split_reproducible_and_complete(self):
        pairs = {str(i): None for i in range(163)}
        a = make_split(pairs, "bus")
        b = make_split(dict(reversed(list(pairs.items()))), "bus")
        self.assertEqual(a, b)
        self.assertEqual([len(a[k]) for k in ("train", "val", "test")], [130, 0, 33])
        self.assertEqual(split_hashes(a), split_hashes(b))
        self.assertEqual(set(a["train"] + a["test"]), set(pairs))
        self.assertFalse(set(a["train"]) & set(a["test"]))
        self.assertNotEqual(a, make_split(pairs, "bus", seed=43))

    def test_glas_official(self):
        pairs = {name: None for name in
                 [f"train_{i}" for i in range(1, 86)] +
                 [f"testA_{i}" for i in range(1, 61)] +
                 [f"testB_{i}" for i in range(1, 21)]}
        split = make_split(pairs, "glas", policy="glas-official")
        self.assertEqual(len(split["train"]), 85)
        self.assertEqual(len(split["test"]), 80)
        self.assertTrue(all(x.startswith("train_") for x in split["train"]))

    def test_binary_and_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            image = np.zeros((20, 30, 3), dtype=np.uint8)
            mask = np.zeros((20, 30), dtype=np.uint8)
            mask[5:15, 8:22] = 255
            Image.fromarray(image).save(root / "images" / "a.png")
            Image.fromarray(mask).save(root / "masks" / "a.png")
            pairs = scan_pairs(root)
            _, binary = read_pair(pairs["a"], "bus")
            self.assertEqual(int(binary.sum()), 140)
            for augment in (False, True):
                ds = GMSProtocolDataset(pairs, ["a"], "bus", 64, augment)
                result = ds[0]
                self.assertEqual(tuple(result["image"].shape), (3, 64, 64))
                self.assertEqual(tuple(result["label"].shape), (64, 64))
                self.assertTrue(set(result["label"].unique().tolist()) <= {0, 1})
            Image.fromarray(mask).save(root / "masks" / "unpaired.png")
            with self.assertRaises(ValueError):
                scan_pairs(root)

    def test_ram_cache_matches_uncached_and_never_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            rng = np.random.default_rng(123)
            image = rng.integers(0, 256, (43, 31, 3), dtype=np.uint8)
            mask = np.zeros((43, 31), dtype=np.uint8)
            mask[4:30, 6:20] = 255
            Image.fromarray(image).save(root / "images" / "a.png")
            Image.fromarray(mask).save(root / "masks" / "a.png")
            pairs = scan_pairs(root)
            for augment in (False, True):
                with self.subTest(augment=augment):
                    uncached = GMSProtocolDataset(pairs, ["a"], "bus", 64,
                                                  augment, cache_mode="none")
                    cached = GMSProtocolDataset(pairs, ["a"], "bus", 64,
                                                augment, cache_mode="ram")
                    self.assertEqual(uncached.cache_nbytes, 0)
                    self.assertGreater(cached.cache_nbytes, 0)
                    if augment:
                        self.assertEqual(cached.cache_nbytes, 43 * 31 * 4)
                    else:
                        self.assertEqual(cached.cache_nbytes, 64 * 64 * 13)
                    state = np.random.get_state()
                    try:
                        for seed in range(8):
                            np.random.seed(seed)
                            expected = uncached[0]
                            np.random.seed(seed)
                            with patch("datasets.gms_protocol.read_pair",
                                       side_effect=AssertionError("Disk read after RAM cache")):
                                actual = cached[0]
                            self.assertTrue(torch.equal(actual["image"], expected["image"]))
                            self.assertTrue(torch.equal(actual["label"], expected["label"]))
                            self.assertEqual(actual["case_name"], expected["case_name"])
                            actual["image"].fill_(123)
                            actual["label"].fill_(99)
                        np.random.seed(7)
                        actual = cached[0]
                        self.assertTrue(torch.equal(actual["image"], expected["image"]))
                        self.assertTrue(torch.equal(actual["label"], expected["label"]))
                        if not augment:
                            with patch.object(cached, "_prepare",
                                              side_effect=AssertionError("Repeated evaluation resize")):
                                self.assertTrue(torch.equal(cached[0]["image"], expected["image"]))
                    finally:
                        np.random.set_state(state)


if __name__ == "__main__":
    unittest.main()
