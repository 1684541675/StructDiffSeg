"""Regression tests for a self-contained, reliability-guided diffusion architecture."""
import gc
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from models.DiffUNet3201.diffunet.reliable_geometry import ReliableGeometryInteraction
from models.DiffUNet3201.diffunet.gcf_residual import build_model
from train_diffunet_sdf_step import train_step_sdf
from train_gcf_residual_2d import make_parser, run
from test_gcf_residual_2d import run_test
from utils import CeDiceLoss


class ReliableGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def tearDown(self):
        gc.collect()

    def test_reliability_controls_the_complete_geometry_update(self):
        torch.manual_seed(3)
        block = ReliableGeometryInteraction(8)
        denoise = torch.randn(2, 8, 8, 8)
        geometry = torch.randn(1, 8, 8, 8)  # MC batch repetition
        sdf = torch.randn(1, 1, 64, 64).tanh()
        time_embedding = torch.randn(2, 32)
        trusted = torch.cat((sdf, torch.full_like(sdf, -4)), dim=1)
        untrusted = torch.cat((sdf, torch.full_like(sdf, 4)), dim=1)
        delta_trusted = (block(denoise, geometry, trusted, time_embedding) - denoise).norm()
        delta_untrusted = (block(denoise, geometry, untrusted, time_embedding) - denoise).norm()
        self.assertGreater(delta_trusted.item(), delta_untrusted.item() * 20)
        with torch.no_grad():
            block.gamma.zero_()
            result = block(denoise, geometry, trusted, time_embedding)
        self.assertTrue(torch.equal(result, denoise))

    def test_multiscale_model_uses_no_legacy_geometry_bypass(self):
        model = build_model("reliable_geometry", ddim_steps=1, shared_seed=13)
        denoise = model.denoise_model
        self.assertIs(denoise.encoder, denoise.decoder.encoder)
        self.assertEqual(denoise.encoder.geometry_stages, (2, 3))
        self.assertEqual(set(denoise.encoder.conditioning), {"2", "3"})
        self.assertFalse(hasattr(denoise.encoder, "transforms"))
        self.assertFalse(any("transforms" in key for key in denoise.state_dict()))
        self.assertTrue(model.enable_geometry_uncertainty)
        self.assertTrue(model.diffusion_only_output)

    def test_training_gradients_and_diffusion_only_inference(self):
        torch.manual_seed(17)
        model = build_model("reliable_geometry", ddim_steps=1, shared_seed=17)
        model.denoise_model.uncer_step = 1
        image = torch.rand(1, 3, 64, 64)
        label = torch.zeros(1, 64, 64, dtype=torch.long)
        label[:, 12:46, 15:50] = 1
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        report = train_step_sdf(
            {"image": image, "label": label},
            model, CeDiceLoss(2, [1, 1]), optimizer,
            epoch=1, epochs=2, lambda_sdf=0.25,
            lambda_geometry_uncertainty=0.1,
        )
        for field in ("loss_total", "loss_geometry_uncertainty",
                      "grad_geometry_uncertainty_head", "loss_sdf"):
            self.assertTrue(np.isfinite(report[field]))
        self.assertGreater(report["grad_geometry_uncertainty_head"], 0)
        model.eval()
        with torch.inference_mode():
            torch.manual_seed(29)
            actual = model(image, ddim=True)
            _, skips, sdf, logvar = model.edge_model(
                image, return_sdf=True, return_geometry_logvar=True
            )
            torch.manual_seed(29)
            expected = model.denoise_model(
                image, embeddings=skips,
                sdf=torch.cat((sdf, logvar), dim=1), ddim=True
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_formal_checkpoint_reloads_and_tests(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            for i, name in enumerate(("train", "val", "test")):
                label = np.zeros((64, 64), dtype=np.uint8)
                label[12:41, 14 + i:46 + i] = 255
                image = np.repeat(label[..., None], 3, axis=2)
                Image.fromarray(label).save(root / "masks" / (name + ".png"))
                Image.fromarray(image).save(root / "images" / (name + ".png"))
                (root / (name + ".txt")).write_text(name + "\n")
            args = make_parser().parse_args([
                "--dataset", "glas", "--data-path", str(root),
                "--variant", "reliable_geometry", "--mode", "train",
                "--device", "cpu", "--size", "64", "--epochs", "1",
                "--ddim-steps", "1", "--uncer-samples", "1",
                "--output-dir", str(root / "training")
            ])
            run(args)
            history = json.loads((root / "training/history.jsonl").read_text())
            self.assertIn("geometry_gamma_stage2", history)
            self.assertIn("geometry_gamma_stage3", history)
            self.assertNotIn("residual_gamma", history)
            checkpoint = root / "training/best.pt"
            result = run_test(checkpoint, device="cpu")
            self.assertEqual(result["cases_evaluated"], 1)
            self.assertEqual(result["mean_dice"] >= 0, True)


if __name__ == "__main__":
    unittest.main()
