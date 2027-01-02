import copy
import math
from unittest import TestCase
from unittest.mock import Mock

import torch

from evaluation import generate, validate
from model.lm import DakshAIForCausalLM
from prepare_data import split_documents
from train import train_step


def tiny():
    return DakshAIForCausalLM(vocab_size=32, width=16, heads=4, kv_heads=2,
                             num_layers=1, num_experts=3)


class EvaluationTests(TestCase):
    def test_chunked_loss_and_gradients(self):
        torch.manual_seed(17)
        group = [torch.arange(12).reshape(2, 6), torch.tensor([[7, 2, 3]])]
        for precision, tol in (("fp32", 2e-6), ("bf16", 0.003)):
            reference = tiny()
            chunked = copy.deepcopy(reference)
            sizes = []
            chunked.lm_head.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0])))
            def update(model, size):
                opt = torch.optim.SGD(model.parameters(), lr=0.01)
                return train_step(model, opt, group, precision, loss_chunk_size=size)
            expected = update(reference, 0)
            actual = update(chunked, 3)
            self.assertEqual(sizes, [3, 3, 3, 1, 2])
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
            for p, q in zip(reference.parameters(), chunked.parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=tol, rtol=tol)
                torch.testing.assert_close(p, q, atol=tol, rtol=tol)
            for a, b in zip(reference.buffers(), chunked.buffers()):
                torch.testing.assert_close(a, b)

    def test_chunked_validation_tail(self):
        model = tiny()
        args = (model, torch.arange(16), 4, 2, 10, "fp32")
        full = validate(*args)
        split = validate(*args, loss_chunk_size=3)
        self.assertEqual(split["tokens"], 15)
        self.assertAlmostEqual(split["loss"], full["loss"], places=5)

    def test_partition_preserves_cursor(self):
        docs = [str(i) for i in range(3000)] + ["42"]
        train = list(split_documents(docs, False))
        held = list(split_documents(docs, True))
        self.assertTrue(any(held))
        self.assertTrue(all(bool(a) != bool(b) for a, b in zip(train, held)))
        self.assertEqual(train[42], train[-1])
        self.assertEqual(list(split_documents(docs[42:], False)), train[42:])

    def test_loss_and_perplexity_include_tail(self):
        model = tiny()
        model.lm_head.weight.data.zero_()
        result = validate(model, torch.arange(12), 4, 2, 10, "fp32")
        self.assertEqual(result["tokens"], 11)
        self.assertAlmostEqual(result["loss"], math.log(32), places=5)
        self.assertAlmostEqual(result["perplexity"], 32, places=4)
        self.assertTrue(model.training)
        self.assertEqual(model.backbone.layers[0].moe.counts.sum(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_accumulation_matches_combined_update(self):
        model = tiny()
        other = copy.deepcopy(model)
        batch = torch.arange(15).reshape(3, 5)
        results = []
        for m, inputs in [(model, batch), (other, [batch[:2], batch[2:]])]:
            results.append(train_step(m, torch.optim.SGD(m.parameters(), lr=0.01), inputs))
        torch.testing.assert_close(*results)
        torch.testing.assert_close(model.state_dict(), other.state_dict())

    def test_sampling_restores_mode_and_random_state(self):
        tok = Mock()
        tok.token_to_id.side_effect = lambda name: 1 if "begin" in name else 2
        tok.encode.return_value.ids = [3, 4]
        tok.decode.side_effect = lambda ids, **kwargs: ids
        model = tiny()
        rng = torch.get_rng_state()
        first = generate(model, tok, "x", max_new_tokens=3, top_k=5)
        self.assertEqual(first, generate(model, tok, "x", max_new_tokens=3, top_k=5))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertEqual(model.backbone.layers[0].moe.counts.sum(), 0)
        with self.assertRaises(ValueError):
            generate(model, tok, "x", max_new_tokens=4096)
