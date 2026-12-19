import unittest
from types import SimpleNamespace

import torch
from torch import nn

from comparison_models_2d import (
    FAMILIES, comparison_config, is_diffusion, validate_comparison,
    build_comparison, direct_update,
)
from evaluation_gms_2d import evaluate_diffusion


class TestComparisonModels(unittest.TestCase):
    def test_families_and_config(self):
        self.assertEqual(FAMILIES, ("ours", "diffunet", "pmrnet", "spmnet", "unetrpp", "unet"))
        original = {"variant": "reliable_geometry", "lambda_sdf": .25,
                    "geometry_stages": [2, 3], "ddim_steps": 3}
        for family in FAMILIES:
            args = SimpleNamespace(model=family, size=64, base_channels=32,
                                   ddim_steps=3, uncer_samples=3)
            result = comparison_config(original, args)
            if family == "ours":
                self.assertEqual(result, original)
            else:
                self.assertEqual(result["model_family"], family)
                self.assertNotIn("lambda_sdf", result)
                self.assertNotIn("geometry_stages", result)
                self.assertEqual("ddim_steps" in result, family == "diffunet")
                self.assertEqual(is_diffusion(family), family == "diffunet")
        self.assertEqual(original["lambda_sdf"], .25)
        with self.assertRaises(ValueError):
            validate_comparison("spmnet", 96, 32)

    def test_direct_training_and_evaluation(self):
        model = nn.Conv2d(3, 2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        batch = {"image": torch.rand(1, 3, 8, 8),
                 "label": torch.ones(1, 8, 8, dtype=torch.long)}
        before = model.weight.detach().clone()
        report = direct_update(batch, model, nn.CrossEntropyLoss(), optimizer)
        self.assertGreater(report["loss_total"], 0)
        self.assertFalse(torch.equal(before, model.weight))
        result = evaluate_diffusion(model, [batch], "cpu", seed=42, diffusion=False)
        self.assertEqual(result["cases_evaluated"], 1)
        self.assertIn("mean_soft_dice", result)
        self.assertIn("mean_hd95_px", result)

    def test_unet_existing_builder(self):
        model = build_comparison("unet", 64, base_channels=4).eval()
        with torch.no_grad():
            output = model(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 2, 64, 64))


if __name__ == "__main__":
    unittest.main()
