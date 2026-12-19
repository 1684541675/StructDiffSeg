import json
import tempfile
import unittest
from pathlib import Path

from cross_domain_protocol_2d import resolve_target
from datasets.gms_protocol import PROTOCOL, make_split, split_hashes


class TestCrossDomain(unittest.TestCase):
    def test_generated_target_matches_training_protocol(self):
        for dataset, n, count in (("bus", 163, 33), ("busi", 647, 129)):
            pairs = {str(i): None for i in range(n)}
            ids, record = resolve_target(pairs, dataset)
            self.assertEqual(ids, make_split(pairs, dataset)["test"])
            self.assertEqual(len(ids), count)
            self.assertEqual(record["origin"], "generated")
            self.assertEqual(record["evaluation_case_sha256"],
                             split_hashes({"test": ids})["test"])

    def test_all(self):
        ids, record = resolve_target({"b": None, "a": None}, "bus", scope="all")
        self.assertEqual(ids, ["a", "b"])
        self.assertIsNone(record["splits"])
        with self.assertRaises(ValueError):
            resolve_target({"a": None}, "bus", scope="all", manifest_path="unused")

    def test_manifest_and_tampering(self):
        pairs = {str(i): None for i in range(10)}
        splits = make_split(pairs, "bus", 0.6, 0.2, 17)
        manifest = {"dataset": "bus", "protocol": PROTOCOL, "splits": splits,
                    "split_sha256": split_hashes(splits)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            ids, record = resolve_target(pairs, "bus", manifest_path=path)
            self.assertEqual(ids, splits["test"])
            self.assertEqual(record["origin"], "manifest")
            with self.assertRaises(ValueError):
                resolve_target(pairs, "busi", manifest_path=path)
            with self.assertRaises(ValueError):
                resolve_target({**pairs, "extra": None}, "bus", manifest_path=path)
            splits["test"].reverse()
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_target(pairs, "bus", manifest_path=path)


if __name__ == "__main__":
    unittest.main()
