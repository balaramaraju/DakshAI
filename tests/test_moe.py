import unittest

import torch

from model import MoE, SwiGLU


class MoETests(unittest.TestCase):
    def test_swiglu(self):
        layer = SwiGLU(4, 7)
        x = torch.randn(2, 3, 4)
        gate = x @ layer.gate_proj.weight.T
        up = x @ layer.up_proj.weight.T
        expected = (gate * gate.sigmoid() * up) @ layer.down_proj.weight.T
        torch.testing.assert_close(layer(x), expected)

    def test_sparse_routing(self):
        layer = MoE(4, 3, 2, 6, 8)
        with torch.no_grad():
            layer.router.weight.copy_(torch.eye(3, 4))
            layer.routing_bias[2] = 4
        x = torch.tensor([[[2., 1., 0., 1.], [2., 1., 0., 2.]]])
        w = torch.tensor([2., 0.]).softmax(0)
        expected = layer.shared(x) + w[0]*layer.experts[0](x) + w[1]*layer.experts[2](x)
        y = layer(x)
        torch.testing.assert_close(y, expected)
        y.sum().backward()
        self.assertIsNone(layer.experts[1].up_proj.weight.grad)
        for expert in (layer.shared, layer.experts[0], layer.experts[2]):
            self.assertIsNotNone(expert.up_proj.weight.grad)
        self.assertGreater(layer.router.weight.grad.abs().sum().item(), 0)

        layer(x)
        self.assertEqual(layer.counts.tolist(), [4, 0, 4])
        layer.update_bias()
        torch.testing.assert_close(layer.routing_bias, torch.tensor([-.001, .001, 3.999]))
        layer.eval()(x)
        self.assertEqual(layer.counts.tolist(), [0, 0, 0])

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            MoE(num_experts=2, top_k=3)
