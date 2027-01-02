import unittest

import torch

from audit_routing import measure, summarize
from model.lm import DakshAIForCausalLM


class RoutingTests(unittest.TestCase):
    def test_counts_match_training_and_leave_no_changes(self):
        model = DakshAIForCausalLM(vocab_size=32, width=16, heads=4, kv_heads=2,
                                    num_layers=2, num_experts=4).eval()
        before = {name: p.clone() for name, p in model.state_dict().items()}
        ids = torch.arange(32)
        rows = measure(model, ids, 4, 2, windows=2, batches=2)
        self.assertFalse(model.training)
        torch.testing.assert_close(before, model.state_dict())
        for block in model.backbone.layers:
            self.assertEqual(block.moe.counts.sum().item(), 0)
            self.assertFalse(block.moe.experts[0]._forward_pre_hooks)
        model.train()
        for batch in ids.split(8):
            model(batch.reshape(2, 4))
        for block, row in zip(model.backbone.layers, rows):
            self.assertEqual(row["counts"], block.moe.counts.tolist())
            self.assertEqual(sum(row["counts"]), 64)

    def test_balance_and_skew(self):
        self.assertEqual(summarize([[2]*16]*4, 2, 16)["cv"], 0)
        rows = summarize([[0, 2, 6, 8]]*4, 2, 8)
        self.assertEqual(rows["unused"], [0])
        self.assertEqual(rows["cold"], [0])
        self.assertEqual(rows["hot"], [3])
        with self.assertRaises(ValueError):
            summarize([[0]*16], 2, 16)
