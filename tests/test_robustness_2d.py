import unittest
import torch
from robustness_2d import perturb, CorruptedDataset, conditions, paired_retention


class TestRobustness(unittest.TestCase):
    def test_clean_and_noise_deterministic(self):
        x=torch.full((3,32,32),.5)
        rng=torch.get_rng_state().clone()
        self.assertTrue(torch.equal(perturb(x,"clean",0,42,"a"),x))
        for kind in ("gaussian","speckle"):
            a=perturb(x,kind,.025,42,"a")
            b=perturb(x,kind,.025,42,"a")
            c=perturb(x,kind,.05,42,"a")
            self.assertTrue(torch.equal(a,b))
            self.assertFalse(torch.equal(a,perturb(x,kind,.025,42,"b")))
            torch.testing.assert_close(c-x,2*(a-x),atol=1e-6,rtol=1e-5)
            self.assertTrue(torch.equal(a[0],a[2]))
            self.assertTrue(torch.equal(x,torch.full_like(x,.5)))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_blur_and_mask_unchanged(self):
        x=torch.zeros(3,32,32)
        x[:,16,16]=1
        y=perturb(x,"blur",2,42,"a")
        self.assertLess(y[:,16,16].max().item(),1)
        self.assertGreater(y[:,16,17].min().item(),0)
        mask=torch.ones(32,32,dtype=torch.long)
        base=[{"image":x,"label":mask,"case_name":"a"}]
        actual=CorruptedDataset(base,"blur",2,42)[0]
        self.assertTrue(torch.equal(actual["label"],mask))
        self.assertTrue(torch.equal(base[0]["image"],x))
        self.assertEqual(len(conditions(["blur","gaussian","speckle"])),13)

    def test_retention(self):
        def row(d,h):
            return [{"case_name":"a","dice":d,"iou":d,"hd95_px":h}]
        r=paired_retention(row(.8,2),row(.7,3),row(.75,3),row(.5,8))
        self.assertAlmostEqual(r["dice_retention_advantage"],.15)
        self.assertEqual(r["hd95_px_retention_advantage"],-4)
        r=paired_retention(row(.8,2),row(.7,None),row(.75,3),row(.5,8))
        self.assertIsNone(r["hd95_px_retention_advantage"])
        self.assertEqual(r["hd95_px_paired_cases"],0)


if __name__=="__main__":
    unittest.main()
