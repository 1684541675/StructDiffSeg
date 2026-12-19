import json
import unittest

import numpy as np
import torch

from metrics_2d import binary_case_metrics, probability_to_mask, summarize_metrics
from evaluation_gms_2d import evaluate_diffusion


class TestGMSMetrics(unittest.TestCase):
    def test_perfect_and_disjoint(self):
        a = np.zeros((8, 8), dtype=np.uint8)
        a[1, 1] = 1
        b = np.zeros_like(a)
        b[4, 5] = 1
        perfect = binary_case_metrics(a, a)
        self.assertEqual((perfect["dice"], perfect["iou"], perfect["hd95_px"]), (1, 1, 0))
        shifted = binary_case_metrics(a, b)
        self.assertEqual((shifted["dice"], shifted["iou"], shifted["hd95_px"]), (0, 0, 5))

    def test_partial_overlap(self):
        a = np.array([[1, 1], [0, 0]])
        b = np.array([[1, 0], [1, 0]])
        row = binary_case_metrics(a, b)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 1, 1))
        self.assertEqual(row["dice"], 0.5)
        self.assertAlmostEqual(row["iou"], 1/3)
        self.assertEqual(row["hd95_px"], 1)

    def test_empty_and_summary(self):
        a = np.zeros((5, 5), dtype=np.uint8)
        b = a.copy()
        b[2, 2] = 1
        both = binary_case_metrics(a, a)
        one = binary_case_metrics(a, b)
        good = binary_case_metrics(b, b)
        for row in (both, one):
            self.assertEqual(row["dice"], 0)
            self.assertEqual(row["iou"], 0)
            self.assertIsNone(row["hd95_px"])
        result = summarize_metrics([both, one, good])
        self.assertAlmostEqual(result["mean_dice"], 1/3)
        self.assertIsNone(result["mean_hd95_px"])
        self.assertEqual(result["mean_hd95_defined_only_px"], 0)
        self.assertEqual(result["hd95_undefined_cases"], 2)
        self.assertEqual(result["empty_prediction_cases"], 2)
        self.assertEqual(result["empty_target_cases"], 1)
        json.dumps(result, allow_nan=False)
        self.assertEqual(summarize_metrics([good])["mean_hd95_px"], 0)
        self.assertIsNone(summarize_metrics([one])["mean_hd95_defined_only_px"])

    def test_threshold_and_validation(self):
        np.testing.assert_array_equal(probability_to_mask([[0, 0.5, 0.51, 1]]),
                                      [[False, False, True, True]])
        with self.assertRaises(ValueError):
            binary_case_metrics([[255]], [[1]])
        with self.assertRaises(ValueError):
            binary_case_metrics([[1]], [[1, 0]])
        with self.assertRaises(ValueError):
            summarize_metrics([])

    def test_ddim_evaluation_label_free(self):
        class Dummy(torch.nn.Module):
            def forward(self, image, *, ddim):
                assert ddim
                torch.rand(1)
                fg = image[:, :1]
                return torch.cat([1 - fg, fg], dim=1)
        labels = torch.tensor([[[1, 0], [0, 1]]])
        images = labels[:, None].float().repeat(1, 3, 1, 1)
        state = torch.get_rng_state().clone()
        result = evaluate_diffusion(Dummy(), [{"image": images, "label": labels}],
                                    "cpu", seed=42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(result["mean_dice"], 1)
        self.assertEqual(result["mean_hd95_px"], 0)


if __name__ == "__main__":
    unittest.main()
