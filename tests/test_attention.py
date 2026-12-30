import unittest

import torch

from model import Attention, DakshAI


class AttentionTests(unittest.TestCase):
    def test_defaults(self):
        layer = Attention()
        self.assertEqual(layer.head_dim, 64)
        self.assertEqual(layer.k_proj.out_features, 512)
        self.assertEqual(layer(torch.randn(1, 5, 2048)).shape, (1, 5, 2048))

    def test_causality_and_backward(self):
        # Exercise every parameter here. Sparse dispatch is tested separately.
        model = DakshAI(width=64, heads=8, kv_heads=2, num_experts=2, num_layers=3)
        x = torch.randn(2, 9, 64, requires_grad=True)
        y = model(x)
        torch.testing.assert_close(y[:, :5], model(x[:, :5]))
        (y * torch.randn_like(y)).mean().backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_limits(self):
        with self.assertRaises(ValueError):
            Attention(width=64, heads=8, kv_heads=3)
        with self.assertRaises(ValueError):
            Attention(64, 8, 2, max_seq_len=4)(torch.randn(1, 5, 64))
