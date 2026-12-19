import unittest
from types import SimpleNamespace
import torch

from training_protocol_2d import effective_warmup, lr_factor, make_scheduler
from evaluation_gms_2d import evaluate_diffusion


class TestGMSTraining(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(effective_warmup(2, 5), 1)
        self.assertEqual(effective_warmup(1, 5), 0)
        self.assertEqual(effective_warmup(1000, 5), 5)
        self.assertAlmostEqual(lr_factor(0, 1000, 5, 0.001), 0.2)
        self.assertEqual(lr_factor(4, 1000, 5, 0.001), 1)
        self.assertEqual(lr_factor(1000, 1000, 5, 0.001), 0.001)
        self.assertGreater(lr_factor(0, 2, 1, 0.001), 0)

    def test_scheduler_resume(self):
        args = SimpleNamespace(scheduler="warmup-cosine", epochs=10,
                               warmup_epochs=3, min_lr=1e-6, lr=1e-3)
        def setup():
            p = torch.nn.Parameter(torch.ones(1))
            opt = torch.optim.AdamW([p], lr=args.lr)
            return p, opt, make_scheduler(opt, args)
        p, opt, scheduler = setup()
        for _ in range(4):
            p.grad = torch.ones_like(p)
            opt.step()
            scheduler.step()
        p2, opt2, scheduler2 = setup()
        opt2.load_state_dict(opt.state_dict())
        scheduler2.load_state_dict(scheduler.state_dict())
        self.assertEqual(opt.param_groups[0]["lr"], opt2.param_groups[0]["lr"])
        for pp, oo, ss in [(p, opt, scheduler), (p2, opt2, scheduler2)]:
            pp.grad = torch.ones_like(pp)
            oo.step()
            ss.step()
        self.assertEqual(opt.param_groups[0]["lr"], opt2.param_groups[0]["lr"])

    def test_soft_and_hard_are_distinct(self):
        class Dummy(torch.nn.Module):
            def forward(self, image, *, ddim):
                return torch.cat([torch.zeros_like(image[:, :1]),
                                  torch.ones_like(image[:, :1])], dim=1)
        batch = {"image": torch.zeros(1, 3, 2, 2),
                 "label": torch.ones(1, 2, 2, dtype=torch.long)}
        result = evaluate_diffusion(Dummy(), [batch], "cpu", seed=42)
        p = torch.sigmoid(torch.tensor(1.)).item()
        self.assertAlmostEqual(result["mean_soft_dice"], 2*p/(1+p), places=6)
        self.assertEqual(result["mean_dice"], 1.0)


if __name__ == "__main__":
    unittest.main()
