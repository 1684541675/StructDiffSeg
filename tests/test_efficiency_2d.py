import unittest
import torch
from torch import nn
from types import SimpleNamespace
from efficiency_2d import (sampling_steps,use_steps,parameter_count,benchmark,
                           latency_summary,count_forward_flops)


class TestEfficiency(unittest.TestCase):
    def test_steps_and_restore(self):
        self.assertEqual(sampling_steps([5,3,5],7),[3,5,7])
        model=SimpleNamespace(denoise_model=SimpleNamespace(timesteps=3))
        with self.assertRaises(RuntimeError):
            with use_steps(model,20):
                self.assertEqual(model.denoise_model.timesteps,20)
                raise RuntimeError("test")
        self.assertEqual(model.denoise_model.timesteps,3)

    def test_parameter_alias(self):
        m=nn.Module()
        m.a=nn.Conv2d(3,2,1,bias=False)
        m.b=m.a
        self.assertEqual(parameter_count(m),6)

    def test_timing_and_rng(self):
        m=nn.Conv2d(3,2,1)
        x=torch.zeros(1,3,8,8)
        state=torch.get_rng_state().clone()
        rows=benchmark(m,[("a",x),("b",x)],"cpu",False,42,warmup=1,repeats=2)
        self.assertEqual(len(rows),4)
        self.assertGreater(latency_summary(rows)["latency_mean_ms"],0)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_full_forward_flops(self):
        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv=nn.Conv2d(3,3,1,bias=False)
                self.denoise_model=SimpleNamespace(timesteps=3)
            def forward(self,x,ddim=True):
                for _ in range(self.denoise_model.timesteps):
                    x=self.conv(x)
                return x
        m=Dummy()
        x=torch.zeros(1,3,8,8)
        a,_=count_forward_flops(m,x,"cpu",True,42)
        self.assertEqual(a,3*2*3*3*8*8)
        with use_steps(m,5):
            b,_=count_forward_flops(m,x,"cpu",True,42)
        self.assertEqual(b,5*2*3*3*8*8)


if __name__=="__main__":
    unittest.main()
