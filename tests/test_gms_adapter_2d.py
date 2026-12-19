import unittest
from unittest.mock import patch

import torch
from torch import nn
from gms_adapter_2d import GMSAdapter, LEVELS
from evaluation_gms_2d import evaluate_diffusion


class FakePosterior:
    def __init__(self, mean):
        self.mean = mean
    def mu_and_sigma(self):
        return self.mean, torch.zeros_like(self.mean)


class FakeVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 1)
        self.decoder = nn.Conv2d(4, 3, 1)
    def encode(self, x):
        return FakePosterior(self.encoder(x))
    def decode(self, z):
        return self.decoder(z).tanh()


class FakeMapping(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 1)
    def forward(self, x):
        z = self.conv(x)
        return {key: z for key in LEVELS}


class TestGMSAdapter(unittest.TestCase):
    def test_gradient_and_frozen_vae(self):
        model = GMSAdapter(FakeMapping(), FakeVAE(), 0.18215, nn.MSELoss())
        model.train()
        self.assertFalse(model.vae.training)
        image = torch.rand(2, 3, 8, 8)
        label = torch.ones(2, 8, 8)
        with patch("numpy.random.uniform", return_value=0.1):
            total, rec, dice = model.training_losses(image, label)
        self.assertTrue(torch.allclose(total, rec + dice))
        # Image-space loss alone must backpropagate through frozen decoder.
        dice.backward()
        self.assertGreater(model.mapping.conv.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(not p.requires_grad and p.grad is None
                            for p in model.vae.parameters()))

    def test_threshold_and_common_metrics(self):
        class Dummy(nn.Module):
            is_gms = True
            def probability(self, image):
                return image[:, :1]
        image = torch.tensor([[[[0.5, 0.6], [0.2, 0.9]]]]).repeat(1, 3, 1, 1)
        label = torch.tensor([[[0, 1], [0, 1]]])
        batch = {"image": image, "label": label}
        result = evaluate_diffusion(Dummy(), [batch], "cpu", seed=42)
        self.assertEqual(result["mean_dice"], 1)
        self.assertEqual(result["mean_hd95_px"], 0)
        self.assertAlmostEqual(result["mean_soft_dice"], 3/4.2, places=6)


if __name__ == "__main__":
    unittest.main()
