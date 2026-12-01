"""Smoke tests for opt-in SDF geometric uncertainty and reliability-weighted GCF."""
import unittest

import torch

from models.DiffUNet3201.diffunet.gcf_residual import (
    UncertaintyAwareResidualGeometryConditioning, build_model,
)
from train_diffunet_sdf_step import train_step_sdf
from utils import CeDiceLoss


class GeometryUncertaintyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_reliability_scales_only_geometry_residual(self):
        torch.manual_seed(12)
        layer = UncertaintyAwareResidualGeometryConditioning(8)
        with torch.no_grad():
            layer.gamma.fill_(0.5)
        fused = torch.randn(1, 8, 8, 8)
        geometry = torch.randn(1, 8, 8, 8)
        predicted_sdf = torch.randn(1, 1, 64, 64).tanh()
        time = torch.randn(1, 32)
        confident = torch.cat((predicted_sdf, torch.full_like(predicted_sdf, -4.0)), dim=1)
        uncertain = torch.cat((predicted_sdf, torch.full_like(predicted_sdf, 4.0)), dim=1)
        delta_confident = (layer(fused, geometry, confident, time) - fused).norm()
        delta_uncertain = (layer(fused, geometry, uncertain, time) - fused).norm()
        self.assertGreater(delta_confident.item(), delta_uncertain.item() * 20.0)

    def test_model_training_and_ddim_have_no_gt_sdf_input(self):
        torch.manual_seed(17)
        model = build_model("gcf_residual_uncertainty", shared_seed=17)
        self.assertTrue(model.enable_geometry_uncertainty)
        self.assertIs(model.denoise_model.encoder, model.denoise_model.decoder.encoder)
        model.denoise_model.uncer_step = 1
        images = torch.rand(1, 3, 64, 64)
        mask = torch.zeros(1, 64, 64, dtype=torch.long)
        mask[:, 12:50, 16:48] = 1
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        report = train_step_sdf(
            {"image": images, "label": mask}, model,
            CeDiceLoss(2, [1, 1]), optimizer,
            epoch=1, epochs=2, lambda_sdf=0.25,
            lambda_geometry_uncertainty=0.1,
        )
        for field in ("loss_geometry_uncertainty", "mean_geometry_reliability",
                      "grad_geometry_uncertainty_head", "loss_total"):
            self.assertTrue(torch.isfinite(torch.tensor(report[field])).item())
        self.assertGreater(report["grad_geometry_uncertainty_head"], 0)
        self.assertGreater(report["mean_geometry_reliability"], 0)
        self.assertLess(report["mean_geometry_reliability"], 1)
        model.eval()
        with torch.inference_mode():
            prediction = model(images, ddim=True)
        self.assertEqual(prediction.shape, (1, 2, 64, 64))
        self.assertTrue(torch.isfinite(prediction).all().item())


if __name__ == "__main__":
    unittest.main()
