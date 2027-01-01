"""Useful training FLOPs, dense peak reference and GPU rental scenarios."""
import argparse
from dataclasses import asdict, dataclass
import json
import math

import torch


@dataclass(frozen=True)
class ModelCompute:
    total_parameters: int
    attention_projections: int
    router: int
    routed_experts: int
    shared_experts: int
    lm_head: int
    attention_coefficient: int

    @classmethod
    def from_model(cls, model):
        def size(module):
            return sum(p.numel() for p in module.parameters())

        layers = model.backbone.layers
        return cls(size(model),
                   sum(size(b.attention) for b in layers),
                   sum(size(b.moe.router) for b in layers),
                   sum(b.moe.top_k * size(b.moe.experts[0]) for b in layers),
                   sum(size(b.moe.shared) for b in layers),
                   size(model.lm_head),
                   12 * sum(b.attention.q_proj.out_features for b in layers))

    @property
    def active(self):
        return (self.attention_projections + self.router + self.routed_experts
                + self.shared_experts + self.lm_head)

    def per_token(self, length):
        # Forward + backward, one multiply-add = 2 FLOPs, full square attention.
        return 6 * self.active + self.attention_coefficient * length

    def group_flops(self, group):
        return sum(b.size(0) * (b.size(1)-1) * self.per_token(b.size(1)-1) for b in group)


# Dense reference rates, never the structured-sparsity marketing number.
# name -> (FP32, FP16, BF16, bandwidth in decimal GB/s)
SPECS = {
    "t4": (8.1, 65, None, 320),
    "a100": (19.5, 312, 312, None),
    "h100-sxm": (67, 989, 989, 3350),
}


def gpu_family(name):
    name = name.lower().replace("nvidia ", "").replace("tesla ", "").strip()
    if "mig" in name:
        return None
    if name == "t4":
        return "t4"
    if name.split("-")[0].split(" ")[0] == "a100":
        return "a100"
    if name.startswith("h100") and ("sxm" in name or name == "h100 80gb hbm3"):
        return "h100-sxm"
    return None


def reference(family, precision):
    if family is None:
        return None
    return SPECS[family][{"fp32": 0, "fp16": 1, "bf16": 2}[precision]]


def hardware(device, precision, override=None):
    if device != "cuda":
        return dict(gpu_count=0, gpu_name=None, peak_tflops=None, peak_source=None)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    family = gpu_family(props.name)
    peak = reference(family, precision)
    if precision == "fp32" and torch.get_float32_matmul_precision() != "highest":
        peak = None
    # The trainer uses one device even if other GPUs are visible.
    return dict(gpu_count=1, gpu_name=props.name, gpu_memory_bytes=props.total_memory,
                compute_capability=f"{props.major}.{props.minor}",
                bandwidth_gb_s=SPECS[family][3] if family else None,
                peak_tflops=override if override is not None else peak,
                peak_source="override" if override is not None else family if peak else None)


def rates(flops_per_token, tokens_per_sec, peak_tflops, gpu_count, hourly_price):
    achieved = flops_per_token * tokens_per_sec / 1e12
    hours = 1e9 / tokens_per_sec / 3600
    return dict(flops_per_token=flops_per_token, achieved_tflops=achieved,
                mfu_percent=100 * achieved / (peak_tflops * gpu_count) if peak_tflops and gpu_count else None,
                hours_per_billion_tokens=hours,
                cost_per_billion_usd=hours * hourly_price * gpu_count
                if hourly_price is not None and gpu_count else None)


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def add_cost_options(parser):
    parser.add_argument("--gpu-cost-per-hour", type=positive, help="USD per active GPU-hour")
    parser.add_argument("--peak-tflops", type=positive, help="Override dense TFLOPS per GPU at selected precision")


def main():
    from model.lm import PRESETS, build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], required=True)
    parser.add_argument("--gpu", choices=SPECS)
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--tokens-per-sec", type=positive, required=True, help="Aggregate throughput")
    parser.add_argument("--tokens", type=int, default=10**9)
    add_cost_options(parser)
    args = parser.parse_args()
    if not 1 <= args.seq_len <= 4096 or min(args.gpu_count, args.tokens) < 1:
        parser.error("Use sequence length 1..4096 and positive GPU and token counts")
    peak = args.peak_tflops or reference(args.gpu, args.precision)
    if args.gpu and peak is None:
        parser.error("No native peak for that precision and GPU")
    model = build_model(PRESETS[args.preset], "meta", torch.float32)
    profile = ModelCompute.from_model(model)
    values = rates(profile.per_token(args.seq_len), args.tokens_per_sec, peak,
                   args.gpu_count, args.gpu_cost_per_hour)
    hours = args.tokens / args.tokens_per_sec / 3600
    print(json.dumps(dict(inputs=vars(args), model=asdict(profile),
                          active_matmul_parameters=profile.active, peak_per_gpu_tflops=peak,
                          training_hours=hours, gpu_hours=hours * args.gpu_count,
                          compute_cost_usd=hours * args.gpu_count * args.gpu_cost_per_hour
                          if args.gpu_cost_per_hour else None, **values), indent=2))


if __name__ == "__main__":
    main()
