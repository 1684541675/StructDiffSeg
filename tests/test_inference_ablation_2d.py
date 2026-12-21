import unittest
from types import SimpleNamespace

import torch
from torch import nn

from analyze_ablation_2d import paired_delta
from inference_ablation_2d import interaction_forward, PredictionOutlet, intervention
from models.DiffUNet3201.diffunet.reliable_geometry import (
    ReliableGeometryInteraction, ReliableGeometryEncoder,
)


class TestInferenceAblation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.block = ReliableGeometryInteraction(4).eval()
        self.args = (torch.randn(2, 4, 8, 8), torch.randn(1, 4, 8, 8),
                     torch.randn(1, 2, 16, 16), torch.randn(2, 32))

    def test_full_formula_matches_original(self):
        with torch.no_grad():
            torch.testing.assert_close(interaction_forward(self.block, self.args, "full"),
                                       self.block(*self.args), rtol=0, atol=0)

    def test_no_cgr_and_no_time(self):
        x, g, s, t = self.args
        zero_sdf = s.clone()
        zero_sdf[:, :1] = 0
        with torch.no_grad():
            torch.testing.assert_close(interaction_forward(self.block, self.args, "no_cgr"),
                                       self.block(x, g, zero_sdf, t))
            first = interaction_forward(self.block, self.args, "no_time")
            second = interaction_forward(self.block, (x, g, s, t+99), "no_time")
            torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_no_reliability_and_non_residual(self):
        x, g, s, t = self.args
        modified = s.clone()
        modified[:, 1:] += 3
        with torch.no_grad():
            a = interaction_forward(self.block, self.args, "no_rgm")
            b = interaction_forward(self.block, (x, g, modified, t), "no_rgm")
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(
                interaction_forward(self.block, self.args, "non_residual"),
                self.block(*self.args) - x, rtol=1e-4, atol=1e-7)

    def test_gate_disabled_and_exp(self):
        x, g, s, t = self.args
        with torch.no_grad():
            a = interaction_forward(self.block, self.args, "no_sgi") - x
            b = interaction_forward(self.block, (x+3, g, s, t+99), "no_sgi") - (x+3)
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
            self.assertTrue(torch.isfinite(interaction_forward(
                self.block, self.args, "exp_rgm")).all())

    def test_context_restores_and_stage_bypass(self):
        original = SimpleNamespace(gcf=None, bta=True,
            stages=nn.ModuleList([nn.Identity() for _ in range(5)]),
            output_channels=[4]*5, strides=[1]*5, return_skips=True)
        encoder = ReliableGeometryEncoder(original)
        model = SimpleNamespace(denoise_model=SimpleNamespace(encoder=encoder),
                                diffusion_only_output=True)
        block = encoder.conditioning["2"]
        with torch.no_grad():
            reference = block(*self.args).clone()
            with self.assertRaises(RuntimeError):
                with intervention(model, "no_rgm"):
                    self.assertFalse(torch.equal(reference, block(*self.args)))
                    raise RuntimeError("simulated failure")
            torch.testing.assert_close(reference, block(*self.args), rtol=0, atol=0)
            with intervention(model, "stage3_only"):
                torch.testing.assert_close(block(*self.args), self.args[0], rtol=0, atol=0)
            torch.testing.assert_close(reference, block(*self.args), rtol=0, atol=0)

    def test_outlet_and_sdf_sign(self):
        class Edge(nn.Module):
            def forward(self, image, return_sdf=False):
                sdf = image[:, :1]
                logits = torch.cat((-sdf, sdf), dim=1)
                return (logits, [], sdf) if return_sdf else (logits, [])
        model = nn.Module()
        model.edge_model = Edge()
        image = torch.tensor([[[[-1., 0., 1.]]]])
        for variant in ("aux_only", "sdf_only"):
            pred = PredictionOutlet(model, variant)(image).argmax(1)
            self.assertEqual(pred.tolist(), [[[0, 0, 1]]])

    def test_paired_delta(self):
        a = [{"case_name":"a", "dice":.5, "iou":.3, "hd95_px":2.},
             {"case_name":"b", "dice":.2, "iou":.1, "hd95_px":None}]
        b = [{"case_name":"a", "dice":.4, "iou":.2, "hd95_px":3.},
             {"case_name":"b", "dice":.1, "iou":.0, "hd95_px":None}]
        result = paired_delta(a, b)
        self.assertAlmostEqual(result["delta_dice"], -.1)
        self.assertEqual(result["delta_hd95_px_paired_defined_only"], 1.)
        self.assertEqual(result["hd95_paired_defined_cases"], 1)


if __name__ == "__main__":
    unittest.main()
