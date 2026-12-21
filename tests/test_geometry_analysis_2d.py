import unittest
import numpy as np
import torch
from torch import nn
from types import SimpleNamespace

from geometry_analysis_2d import region_statistics, GeometryRecorder
from models.DiffUNet3201.diffunet.reliable_geometry import ReliableGeometryEncoder


class TestGeometryAnalysis(unittest.TestCase):
    def test_reliability_statistics(self):
        error = np.arange(10, dtype=float).reshape(2, 5)
        r = 1 - error / 10
        stats, bins = region_statistics(error, r, np.ones_like(error, dtype=bool))
        self.assertAlmostEqual(stats["spearman"], -1)
        self.assertEqual([q["pixels"] for q in bins], [2]*5)
        self.assertLess(stats["high_minus_low_r"], 0)
        stats, bins = region_statistics(error*0, r, np.ones_like(error, dtype=bool))
        self.assertIsNone(stats["spearman"])
        self.assertIsNone(stats["high_minus_low_r"])
        self.assertEqual(sum(q["pixels"] for q in bins), 10)
        stats, _ = region_statistics(error, r, np.zeros_like(error, dtype=bool))
        self.assertIsNone(stats["mean_r"])

    def test_recording_is_observational(self):
        original = SimpleNamespace(gcf=None, bta=True,
            stages=nn.ModuleList([nn.Identity() for _ in range(5)]),
            output_channels=[4]*5, strides=[1]*5, return_skips=True)
        encoder = ReliableGeometryEncoder(original)
        class Edge(nn.Module):
            def forward(self, x):
                return x[:, :2], [], x[:, :1], x[:, 1:2]
        class Denoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = encoder
                self.time_mlp = nn.Linear(1, 32)
                self.randsteps = 1
            def _get_sampling_timesteps(self, batch, device):
                return [torch.tensor([[1.0], [0.0]], device=device)]
            def log_snr(self, t):
                return t
        model = SimpleNamespace(edge_model=Edge(), denoise_model=Denoiser())
        block = encoder.conditioning["2"]
        x = torch.randn(1, 4, 8, 8)
        g = torch.randn_like(x)
        cond = torch.randn(1, 2, 8, 8)
        with torch.no_grad():
            temb = model.denoise_model.time_mlp(torch.ones(1, 1))
            expected = block(x, g, cond, temb)
            recorder = GeometryRecorder(model)
            with recorder.attached():
                model.edge_model(x)
                temb = model.denoise_model.time_mlp(torch.ones(1, 1))
                actual = block(x, g, cond, temb)
                encoder.conditioning["3"](x, g, cond, temb)
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                rows = recorder.sampling_rows()
                self.assertEqual(len(rows), 2)
                self.assertAlmostEqual(rows[0]["update_l2_ratio"],
                                       ((actual-x).norm()/x.norm()).item())
                self.assertEqual(rows[0]["t"], 1.)
                self.assertEqual(recorder.maps[(2,0)]["gate"].shape, (8,8))
            self.assertEqual(len(block._forward_hooks), 0)
            self.assertEqual(len(block.gate_conv._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
