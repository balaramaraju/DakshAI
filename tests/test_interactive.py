from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

import generate
from checkpoint import CheckpointManager
from model.lm import build_model


class InteractiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manager = CheckpointManager(self.root / "checkpoints")
        config = dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                      num_layers=1, num_experts=3)
        model = build_model(config, "cpu", torch.float32)
        model.lm_head.weight.data.zero_()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 1)
        for step in (1, 2):
            self.manager.save(model, opt, scheduler, step, dict(device="cpu", config=config))
        self.tok = Mock()
        self.tok.token_to_id.side_effect = lambda name: 1 if "begin" in name else 2
        self.tok.encode.return_value.ids = [3, 4]
        self.tok.decode.side_effect = lambda ids, **kwargs: str(ids)

    def invoke(self, flags, lines):
        args = ["generate.py", "--device", "cpu", "--max-new-tokens", "1", "--greedy", *flags]
        out = io.StringIO()
        with patch.object(sys, "argv", args), patch("builtins.input", side_effect=lines), \
                patch.object(generate, "load_tokenizer", return_value=self.tok) as load_tok, \
                patch.object(generate, "load_model", wraps=generate.load_model) as load, redirect_stdout(out):
            generate.main()
        load.assert_called_once()
        load_tok.assert_called_once()
        return out.getvalue(), load.call_args.args[0]

    def test_latest_interactive(self):
        out, path = self.invoke(["--checkpoint-dir", str(self.manager.root)],
                                ["", "What is AI?", "/complete AI is", "/exit"])
        self.assertEqual(path, self.manager.latest())
        self.assertEqual(out.count("DakshAI> [0]"), 2)
        self.assertEqual([c.args[0] for c in self.tok.encode.call_args_list],
                         ["Question: What is AI?\nAnswer:", "AI is"])

    def test_explicit_and_single_prompt(self):
        older = self.manager.entries()[-1]
        for path in [older, older/"state.ckpt"]:
            out, actual = self.invoke(["--checkpoint", str(path)], ["Hello", EOFError])
            self.assertEqual(actual, path)
            self.assertIn("DakshAI> [0]", out)
        out, _ = self.invoke(["--storage-root", str(self.root), "--prompt", "AI"], [])
        self.assertEqual(out.strip(), "[3, 4, 0]")
