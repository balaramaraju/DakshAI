# How much does it cost to train a 1B-parameter language model from scratch?

**Preliminary results · 992.7M total parameters · 332.9M active matrix weights per token.** The tables cover nine timed updates per run. The 50-update confirmation and 300M-token pilot are pending.

*I benchmarked DakshAI on two rented GPUs to find out how model size, training tokens and batch size shape the bill.*

For DakshAI-1B, I'd estimate **about $20 in GPU rental per billion training tokens** on a single H100 with 2,048-token context. At that rate, 10 billion tokens would take about 46 hours and cost **$201**. If validation, checkpointing and restarts add 20% to the rental time, the estimate rises to **$241**, plus data preparation and storage.

I got there by measuring how much text the model could process each second. The most surprising part was how much the estimate changed on the very same machine.

The first time I ran DakshAI on an H100, I thought I'd picked the wrong GPU. I took the settings that worked best on my RTX PRO 4000, ran them on the H100 and watched the estimated cost of training on a billion tokens jump from $18.90 to $84.89.

I was paying almost eight times as much per hour. The model was only running 1.7 times as fast.

Then I changed how much text I sent through the H100 at once. A billion tokens came down to **$19.58**. At that price, I'd happily spend the extra $7 on a 10B-token run to get my results almost 12 days sooner.

**I'd rent the H100 for the next 300 million tokens.** I'd start with a context length of 2,048, eight sequences per microbatch and four gradient accumulation steps. That choice puts the first real training run at about **82 minutes and $6.02 in GPU time**. It's a small enough experiment to run now, and it'll answer questions that another afternoon of tuning can't.

My fastest H100 measurements cover less than ten seconds apiece. I'll walk through how I turned those measurements into a cost estimate and how I plan to check it against a real training bill.

## What exactly am I paying to train?

DakshAI-1B is a decoder-only mixture-of-experts language model I'm training from scratch. The “1B” in the name refers to the model's **992,699,392 trainable parameters**. The number of tokens I plan to feed it is a separate decision. Doubling that token budget roughly doubles the bill if throughput stays steady.

| Inside DakshAI-1B | Configuration |
|---|---|
| Transformer layers and hidden width | 12 layers, width 1,024 |
| Grouped-query attention | 16 query heads, 4 key/value heads |
| Experts per layer | 16 routed experts, 2 selected per token, plus 1 shared expert |
| Routed and shared expert widths | 1,024 and 2,560 |
| Vocabulary | 128,256 tokens |
| Active matrix weights in the compute estimate | 332,857,344 per token |

I use total parameters for weight storage and optimizer planning. For FLOPs I count active matrices in attention, routing, selected experts, shared experts and the output projection. I exclude embedding lookups and normalization weights from that arithmetic count. I'll recompute the active count and attention term from the 10B model's own architecture.

I need space for all the experts and their optimizer state. Each token only visits a subset of them. That's why I wouldn't use the cost of this particular 1B model to price a dense 1B model, or multiply it by ten to price a 10B model. The amount of arithmetic and how efficiently the GPU executes it can both change.

## I had the data waiting for the GPU

I used a CPU Pod to download the `sample-10BT` subset of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) as needed and tokenize the text with `meta-llama/Llama-3.2-1B`. I wrote three shards of 100 million training targets each, set aside another million for validation and checked the file checksums. The prepared files occupied about 2.3 GiB.

I kept those files on a **RunPod Global Volume** mounted at `/workspace`. When I switched from the RTX to the H100, I attached the same volume. The code, data and earlier benchmark logs were already there. I didn't spend H100 rental time downloading the dataset again.

The trainer memory-maps the shards and queues three microbatches in host memory. The sweep never got beyond the first shard. I'll need a longer run to see whether checking and reading the next shard from persistent storage causes a pause.

| What I rented | RTX PRO 4000 Blackwell | H100 SXM |
|---|---:|---:|
| Single-GPU rate at the time | $0.57/hour | $4.39/hour |
| VRAM reported by PyTorch | 23.43 GiB | 79.18 GiB |
| Power limit reported by the driver | 145 W | 700 W |

Both Pods ran PyTorch 2.8.0 with CUDA runtime 12.9 and [the same DakshAI commit](https://github.com/balaramaraju/DakshAI/tree/1bf8079). I used AdamW, FP32 weights and BF16 mixed precision. All dollar comparisons below use GPU rental alone. CPU preparation, container disk, persistent storage and time spent with a rented GPU sitting idle belong in the final bill too.

## How I kept the workload comparable

Think of a microbatch as the amount of text the GPU sees in one forward and backward pass. I can give it a small amount many times, or a larger amount fewer times, before AdamW updates the weights.

I kept **65,536 next-token targets per optimizer update** throughout the comparison.

```text
Sequence length × sequences per microbatch × accumulation steps

1,024 ×  2 × 32 = 65,536    RTX winner and first H100 test
1,024 × 16 ×  4 = 65,536    H100 with a larger batch
2,048 ×  8 ×  4 = 65,536    H100 with longer context
```

Every configuration started fresh at the beginning of the same dataset. I ran ten optimizer updates and left the first one out of the timing. That gave me **589,824 timed targets** per successful run. I used the same cosine schedule with a 2B-token horizon and 40M warmup tokens. All ten updates were still in learning-rate warmup.

The benchmark updated the weights, then discarded them. It skipped validation, text generation and checkpoint writes. It measured how fast we could train. It couldn't tell me which model would write better answers.

## Comparison 1 — What did I get by changing only the GPU?

First I kept the sequence length at 1,024, batch size at 2 and accumulation at 32.

| Same training settings | RTX PRO 4000 | H100 |
|---|---:|---:|
| Time for nine measured updates | 70.41 s | 41.06 s |
| Tokens per second | 8,377 | 14,365 |
| Seconds per update | 7.82 | 4.56 |
| Estimated model TFLOPS | 18.00 | 30.86 |
| Peak memory allocated by PyTorch | 21.57 GiB | 21.61 GiB |
| Projected GPU cost per billion tokens | $18.90 | $84.89 |

The H100 was **1.71× faster and 4.49× more expensive per token**. The memory column gave me the next experiment. A configuration that used about 92% of the RTX's capacity occupied only 27% of the H100's. I had room to put more work into each pass.

## Comparison 2 — What if I tune each GPU separately?

### RTX PRO 4000

| Context | Batch | Accum. | Tokens/s | Model TFLOPS | Peak GiB | GPU $/1B |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 128 | 2,436 | 5.05 | 17.73 | $65.00 |
| 512 | 2 | 64 | 4,769 | 9.88 | 18.99 | $33.20 |
| 512 | 4 | 32 | 8,315 | 17.23 | 21.57 | $19.04 |
| 1,024 | 1 | 64 | 4,608 | 9.90 | 19.02 | $34.36 |
| **1,024** | **2** | **32** | **8,377** | **18.00** | **21.57** | **$18.90** |
| 1,024 | 4 | 16 | Out of memory | — | — | — |

At context 512, changing the batch from 1 to 4 cut the projected bill by **70.7%**. The two fastest runs both processed 2,048 tokens per pass. Their throughputs were within 1% of each other, so I picked the one with longer context for the comparison.

I stopped the RTX sweep after the memory error. I don't have a completed RTX result at context 2,048. That's important when comparing the options below.

### H100 SXM

| Context | Batch | Accum. | Tokens/s | Model TFLOPS | MFU | Peak GiB | GPU $/1B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 16 | 8 | 47,790 | 99.05 | 10.02% | 37.03 | $25.52 |
| 512 | 32 | 4 | **62,611** | 129.77 | 13.12% | 57.47 | $19.48 |
| 512 | 64 | 2 | Out of memory | — | — | — | — |
| 1,024 | 8 | 8 | 48,580 | 104.36 | 10.55% | 37.03 | $25.10 |
| 1,024 | 16 | 4 | 62,268 | 133.76 | 13.52% | 57.48 | $19.58 |
| 1,024 | 32 | 2 | Out of memory | — | — | — | — |
| 2,048 | 4 | 8 | 47,667 | 109.59 | 11.08% | 37.04 | $25.58 |
| **2,048** | **8** | **4** | **60,773** | **139.73** | **14.13%** | **57.48** | **$20.07** |
| 2,048 | 16 | 2 | Out of memory | — | — | — | — |

The fastest H100 run used 512-token sequences. I'd still pick 2,048 for the pilot. Here's the decision in terms of **10 billion training tokens**.

| Candidate | Projected GPU time | Projected GPU rental |
|---|---:|---:|
| RTX, context 1,024, batch 2 | 331.58 hours | $189.00 |
| H100, context 512, batch 32 | 44.37 hours | $194.76 |
| H100, context 1,024, batch 16 | 44.61 hours | $195.84 |
| H100, context 2,048, batch 8 | 45.71 hours | $200.66 |

At the same 1,024-token context, the H100 is **7.43× faster** for a projected **$6.84 extra**. Doubling context on the H100 costs another **$4.82**. I'd pay that to give the model a chance to learn across longer passages. I'll check whether it helps on held-out text.

The RTX is still my pick for debugging and small experiments where I spend time reading logs or editing code. An idle hour costs me $0.57 there. For sustained training, the H100 gets me to the next decision much sooner.

## What did 14.13% MFU mean over nine timed updates?

I sampled `nvidia-smi` every two seconds. Of 200 readings, many caught the machine waiting between runs. I matched the session timestamps to windows where memory usage had settled. These are approximate averages from short windows, especially for the faster tests.

| H100 context × batch | Samples | GPU busy | Memory busy | Driver memory | Power | Temp |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 × 2 | 20 | 54.6% | 13.4% | 22.60 GiB | 218 W | 34°C |
| 512 × 16 | 7 | 90.6% | 46.3% | 40.45 GiB | 390 W | 38°C |
| 512 × 32 | 4 | 93.3% | 60.0% | 59.30 GiB | 469 W | 42°C |
| 1,024 × 8 | 6 | 90.5% | 48.3% | 40.47 GiB | 401 W | 41°C |
| 1,024 × 16 | 5 | 94.2% | 61.6% | 59.34 GiB | 474 W | 42°C |
| 2,048 × 4 | 6 | 91.3% | 47.0% | 40.46 GiB | 400 W | 41°C |
| 2,048 × 8 | 5 | 90.6% | 57.8% | 59.29 GiB | 466 W | 43°C |

GPU busy measures how often a kernel was running. Memory busy tracks activity reading or writing device memory. The driver's memory figure includes more than the live tensors counted by PyTorch. For the RTX I only have six samples from the first, smallest batch, averaging 40.8% GPU activity and 91 W. I wouldn't use those to compare the energy efficiency of the two winning configurations.

**Model FLOPs utilization**, or MFU, asks a different question. How much of the GPU's theoretical arithmetic capacity went into the work counted by our model estimate? Here's the calculation for the 2,048-token H100 candidate.

```text
Estimated training FLOPs/token
  = 6 × active matrix weights + 12 × layers × hidden width × sequence length
  = 6 × 332,857,344 + 12 × 12 × 1,024 × 2,048
  = 2,299,133,952

Model TFLOPS = 2,299,133,952 × 60,772.89 / 10^12 = 139.73
MFU          = 139.73 / 989 = 14.13%
```

The trainer uses a full-square attention approximation and a 989 TFLOPS dense BF16 reference for this H100. The resulting TFLOPS are calculated from throughput. They aren't a second, independent hardware measurement. I left RTX MFU out because the trainer didn't have a verified peak reference for that card.

A GPU can spend plenty of time moving tensors, routing tokens or running small matrix operations. That helps explain how 90.6% activity and 14.13% MFU can coexist. It doesn't tell me which operation to rewrite. And I can't divide 100 by 14.13 and claim there's a sevenfold speedup waiting for me.

## Could I squeeze more out of it?

Probably. I'd keep the current implementation as a baseline and investigate three things in order.

### 1. Check whether the speed holds up

The H100's 1,024 × 16 run took 9.47 seconds for the nine timed updates. That's too short to decide whether the small difference in price per token between GPUs is repeatable.

I'd run 1,024 × 16 and 2,048 × 8 three times each, alternating the order. I'd use 50 updates per run, exclude five warmup updates and compare median throughput, the slowest steps, peak memory and any non-finite losses or gradients. If the 2,048 run stays within 5% of the shorter context and remains stable, I'd keep it. That's my decision threshold for this project.

### 2. Profile the vocabulary projection and loss

All three H100 failures had something in common. Multiply context by batch size and each one comes to **32,768 tokens in a single pass**. All three failed inside cross-entropy, asking for another 15.66 GiB with only 14.19–14.29 GiB free.

The model scores every vocabulary entry at every position. The [training loop](https://github.com/balaramaraju/DakshAI/blob/1bf8079/train.py) converts those scores to FP32 for the loss. Here's the size of just one such tensor.

```text
32,768 positions × 128,256 vocabulary entries × 4 bytes = 15.66 GiB
```

That matches the failed allocation. On the RTX, the 4,096-token microbatch failed during backward with a 1.96 GiB request. That's also the size of a full FP32 score tensor at that shape, although the RTX traceback doesn't identify the operation.

I added a chunked loss option that projects 4,096 token positions at a time, retaining the full vocabulary for each position. One FP32 score tensor at that size takes 1.96 GiB. Each chunk runs backward immediately. The backbone receives all the hidden-state gradients in one backward pass. Small CPU tests matched the original loss and gradients within FP32 and BF16 tolerances. H100 memory and speed are still unmeasured for this path.

The real test is whether a 32,768-token pass with two accumulation steps **beats** the current 16,384-token pass with four. Simply fitting into memory doesn't save money.

### 3. Find out how much time the experts take

The [MoE implementation](https://github.com/balaramaraju/DakshAI/blob/1bf8079/model/moe.py) loops over 16 experts in each of 12 layers. It finds the selected tokens, gathers them, runs each expert and adds the results back. That's 192 expert selections per forward pass through the layers, with varying numbers of tokens assigned to each expert.

I'd profile a few warmed-up updates and look at time in routing, indexing, matrix multiplications, CPU gaps and data transfers. If gathering and dispatch dominate, I'd test grouping the tokens by expert once and running grouped matrix multiplications. If the trace shows we're waiting for the next shard, I'd fix that first. I'd change one thing at a time and rerun the same benchmark without the profiler.

## When is more tuning worth paying for?

At 60,773 tokens/sec and $4.39/hour, the arithmetic for 10B tokens is simple.

```text
GPU hours = 10,000,000,000 / 60,772.89 / 3,600 = 45.71
GPU cost  = 45.71 × $4.39 ≈ $200.66
```

What would an improvement actually buy me?

| Throughput improvement | Projected 10B GPU cost | Savings | H100 time those savings buy |
|---|---:|---:|---:|
| Current speed | $200.66 | — | — |
| 5% faster | $191.10 | $9.56 | 2.18 hours |
| 10% faster | $182.41 | $18.24 | 4.16 hours |
| 20% faster | $167.21 | $33.44 | 7.62 hours |

These are scenarios, not measured speedups. On the 300M pilot, even a 20% speedup saves only about **one dollar**. I wouldn't delay the pilot for that. On multiple long runs the savings add up, especially if the change also lets me train at longer context.

## How much would a full training run cost?

The **20% overhead is unmeasured**. I expect the ratio to change for the 10B-parameter model. Larger checkpoints, longer jobs, more opportunities for restarts and possible distributed synchronization all affect it. I'll use the 1B pilot as a starting estimate and measure the larger model separately.

Here's how the estimate changes as I train on more text with the 2,048-token H100 configuration. The last column adds 20% to rented time for validation, checkpoint writes and restarts. That's an illustrative assumption until I measure the real overhead.

| Training targets | GPU hours at benchmark speed | GPU rental | With 20% extra time |
|---:|---:|---:|---:|
| 300M | 1.37 | $6.02 | $7.22 |
| 1B | 4.57 | $20.07 | $24.08 |
| 2B | 9.14 | $40.13 | $48.16 |
| 5B | 22.85 | $100.33 | $120.39 |
| 10B | 45.71 | $200.66 | $240.79 |
| 20B | 91.42 | $401.31 | $481.57 |

I calculated each row before rounding. The longer runs also need more data. I have 300M training targets ready, and reaching 20B unique tokens would require going beyond the current FineWeb-Edu sample.

### How I'd turn the GPU estimate into a project cost

I keep the cost of a successful training run separate from the cost of getting there. That way I can see what I'd pay to repeat the run with the same prepared data.

| Expense | How I'd calculate it |
|---|---|
| Training GPU | Billed hours from launch through the final checkpoint × hourly GPU rate |
| Data preparation | CPU Pod hours spent downloading, tokenizing and verifying the data × hourly rate |
| Storage | Volume and container disk charges over the period I keep them, including time between runs |
| Experiments | Rental cost of smoke tests, benchmark sweeps and failed attempts outside the training run |
| Other charges | Any separately billed data transfer or evaluation jobs |

For example, if the 10B run takes 54.85 billed hours, the GPU line is about $241. Those hours already include pauses, so I wouldn't add another 20%. I'd add the separately billed items once, checking which ones the provider already includes in the hourly price. I don't have those invoices yet, so the table above stops at GPU rental.

## My next run on RunPod

For reproducibility, these were the original sweeps. I ran each command on its corresponding Pod using the same mounted data. The RTX sweep was stopped early.

```bash
cd /workspace/DakshAI
GPU_HOURLY_USD=0.57 bash benchmark_sweep.sh --profile 24gb --steps 10
GPU_HOURLY_USD=4.39 bash benchmark_sweep.sh --profile 80gb --steps 10
```

The updated checkout includes a four-case H100 confirmation script. The original benchmark commit predates this script. Each run measures 45 updates after five warmup updates, or 2,949,120 timed targets per case.

```bash
GPU_HOURLY_USD=4.39 bash benchmark_confirm.sh
```

It tests the original loss at contexts 1,024 and 2,048, repeats 2,048 × 8 with chunking, then retries 2,048 × 16 with chunking. I'll compare median throughput and MFU across three runs and report the range. I'll check five-update windows for drift and extend the run if performance hasn't settled. A future MFU difference on the 10B model needs a separate profile before I attribute it to communication.

For a comparison of just the two original full-loss candidates, this loop alternates their order.

```bash
cd /workspace/DakshAI
ROOT=/workspace/dakshai/fineweb-2b
for round in 1 2 3; do
  configs=("1024 16" "2048 8")
  if (( round % 2 == 0 )); then configs=("2048 8" "1024 16"); fi
  for config in "${configs[@]}"; do
    read -r SEQ BS <<< "$config"
    python train.py --storage-root "$ROOT" \
      --preset 1b --device cuda --precision bf16 --optimizer adamw \
      --seq-len "$SEQ" --batch-size "$BS" --grad-accum-steps 4 \
      --prefetch-batches 3 --scheduler cosine \
      --total-tokens 2000000000 --warmup-tokens 40000000 \
      --lr 3e-4 --min-lr 3e-5 \
      --benchmark 50 --benchmark-warmup 5 \
      --metrics basic --log-every 5 --gpu-cost-per-hour 4.39
  done
done
```

The 2B horizon keeps the confirmation comparable with the original sweep. For a pilot that will become the first 300M tokens of a 10B run, I'd set the intended 10B schedule **before the first training checkpoint**. The trainer can then continue the same schedule as I append shards.

Before writing up the 10B model, I'll run all three shards with validation every 100 updates and checkpoint saves roughly every 50M targets. I'll restart from a mid-shard checkpoint, check the token offset, optimizer and learning rate, and verify that the run finishes with 300M targets. I'll record elapsed and billed time, validation loss, perplexity and responses to fixed prompts.

I'll compute the overhead ratio as **(actual elapsed time / benchmark-predicted training time) − 1** using the same configuration. I'll report the deliberate restart separately so readers can adjust for their expected interruption rate.

The number I want at the end is **300 million divided by total elapsed seconds**. At 55,000 tokens/sec, for example, the pilot would take about 91 minutes and cost $6.65 in GPU rental. At 40,000, it would take 125 minutes and cost $9.15. That small difference on a pilot becomes roughly $166 over 20B tokens.

My starting estimate for DakshAI is **$20.07 per billion tokens at benchmark speed**, or **$24.08 with the illustrative 20% time allowance**. After the pilot, I'll replace that allowance with a measured number. I'll divide the GPU bill by the billions of tokens successfully trained, then add the separate project expenses. Alongside that figure, I'll report how much validation loss improved. That's how I'll decide whether another billion tokens is worth paying for.
