import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmark_precision import summarize
from compute_profile import ModelCompute, hardware, rates
from model.lm import PRESETS, build_model


class ComputeTests(unittest.TestCase):
    def test_presets(self):
        for name, length, active, expected in [
            ("500m", 128, 175583232, 1064116224),
            ("10b", 4096, 2318794752, 16731340800),
        ]:
            profile = ModelCompute.from_model(build_model(PRESETS[name], "meta", torch.float32))
            self.assertEqual(profile.active, active)
            self.assertEqual(profile.per_token(length), expected)

    def test_mixed_lengths_and_top_k(self):
        config = dict(width=16, heads=4, kv_heads=2, num_layers=1, num_experts=4,
                      top_k=1, expert_dim=8, shared_dim=12, vocab_size=32)
        profile = ModelCompute.from_model(build_model(config, "meta", torch.float32))
        self.assertEqual(profile.routed_experts, 3*16*8)
        batches = [torch.empty(2, 9), torch.empty(1, 4)]
        self.assertEqual(profile.group_flops(batches), 16*profile.per_token(8) + 3*profile.per_token(3))

    def test_t4_and_unknown_device(self):
        props = SimpleNamespace(name="Tesla T4", total_memory=16000000000, major=7, minor=5)
        with patch("torch.cuda.current_device", return_value=0), patch(
                "torch.cuda.get_device_properties", return_value=props):
            self.assertEqual(hardware("cuda", "fp16")["peak_tflops"], 65)
            props.name = "NVIDIA H100 80GB HBM3"
            self.assertEqual(hardware("cuda", "bf16")["peak_tflops"], 989)
            props.name = "NVIDIA H100 80GB HBM3 MIG 1g.10gb"
            self.assertIsNone(hardware("cuda", "bf16")["peak_tflops"])
            self.assertEqual(hardware("cuda", "bf16", 100)["peak_tflops"], 100)
        data = rates(1064116224, 5136.02, 65, 1, None)
        self.assertAlmostEqual(data["mfu_percent"], 8.408188, places=5)
        self.assertIsNone(data["cost_per_billion_usd"])

    def test_cluster(self):
        data = rates(16731340800, 120000, 989, 8, 4.39)
        self.assertAlmostEqual(data["cost_per_billion_usd"], 81.296296, places=5)
        self.assertAlmostEqual(data["mfu_percent"], 25.376149, places=5)

    def test_report_after_warmup(self):
        rows = [dict(step=i, precision="fp16", tokens=2048, interval_steps=1,
                     loss=11, grad_norm=1, step_ms=900 if i <= 5 else 400,
                     cuda_peak_allocated_bytes=5*2**30, gpu_name="Tesla T4",
                     peak_tflops=65, gpu_count=1, gpu_cost_per_hour=0.5,
                     interval_flops=2048*1064116224) for i in range(1, 129)]
        result = summarize(rows, 16, "fp16")
        self.assertAlmostEqual(result["achieved_tflops"], 5120*1064116224/1e12)
        self.assertAlmostEqual(result["cost_per_billion_usd"], 0.5e9/5120/3600)
