import unittest

import torch

from model import DakshAI, TransformerBlock


class TransformerTests(unittest.TestCase):
    def test_default_depth_without_allocating_weights(self):
        with torch.device("meta"):
            model = DakshAI()
        self.assertEqual(len(model.layers), 28)
        self.assertIsInstance(model.layers[0], TransformerBlock)

    def test_stack_and_router_updates(self):
        model = DakshAI(width=16, heads=4, kv_heads=2, num_experts=3, num_layers=3)
        self.assertEqual(len({id(b.moe.router.weight) for b in model.layers}), 3)
        x = torch.randn(1, 5, 16)
        y = model(x)
        for layer in model.layers:
            self.assertEqual(layer.moe.counts.sum().item(), 10)
        model.update_bias()
        for layer in model.layers:
            self.assertEqual(layer.moe.counts.sum().item(), 0)
            self.assertTrue(layer.moe.routing_bias.any())
        model.eval()
        expected = x
        for layer in model.layers:
            expected = layer(expected)
        torch.testing.assert_close(model(x), model.norm(expected))
        self.assertEqual(y.shape, x.shape)

    def test_empty_stack_rejected(self):
        with self.assertRaises(ValueError):
            DakshAI(num_layers=0)
