# How much does it cost to train a 1B-parameter language model from scratch?

**992.7M total parameters · 332.9M active matrix weights per token.** After the 50-update H100 confirmation, I trained the first 50 million targets of a 300M pilot. The GPU estimate and the clock on the wall told different stories.

*I benchmarked DakshAI on two rented GPUs to find out how model size, training tokens and batch size shape the bill.*

My best measured configuration for DakshAI-1B projects to **$18.32 in H100 rental per billion training tokens** at a context length of 2,048. At that speed, 10 billion tokens would take about 42 hours and cost **$183**. If validation, checkpointing and restarts add 20% to rental time, that becomes **$220**, plus data preparation and storage.

I got there by measuring how much text the model could process each second. The most surprising part was how much the estimate changed on the very same machine.

The first time I ran DakshAI on an H100, I thought I'd picked the wrong GPU. I took the settings that worked best on my RTX PRO 4000, ran them on the H100 and watched the estimated cost of training on a billion tokens jump from $18.90 to $84.89.

I was paying almost eight times as much per hour. The model was only running 1.7 times as fast.

I increased the amount of text I sent through the H100 at once. The estimate fell to $19.58 per billion tokens in the initial sweep. Then I changed how the model computes loss, and the batch that had crashed the H100 became my fastest run.

**I'd rent the H100 for the next 300 million tokens.** I'd start with a context length of 2,048, 16 sequences per microbatch, two gradient accumulation steps and 4,096 token rows per loss chunk. That choice puts the first real training run at about **75 minutes and $5.49 in GPU time**. It's a small enough experiment to run now, and it'll answer questions that another afternoon of tuning can't.

My initial H100 estimates came from samples shorter than ten seconds. I repeated two configurations over a longer window and added two tests to isolate the effect of the loss change.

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

### 1. Did the speed hold up over 50 updates?

The H100's 1,024 × 16 run took 9.47 seconds for the nine timed updates. That's too short to decide whether the small difference in price per token between GPUs is repeatable.

I reran both candidates with the original full loss. Each processed 3,276,800 targets over 50 updates. I excluded five warmup updates and timed the remaining 2,949,120 targets. Here's how much the short sweep overstated throughput.

| Context × batch | Initial tokens/s | Longer tokens/s | Change | Timed seconds | Model TFLOPS | MFU | Peak GiB | GPU $/1B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 × 16 | 62,268 | 59,954 | −3.72% | 49.19 | 128.79 | 13.02% | 57.48 | $20.34 |
| 2,048 × 8 | 60,773 | 59,497 | −2.10% | 49.57 | 136.79 | 13.83% | 57.49 | $20.50 |

The longer context was only 0.76% slower in this pair of runs. Over 10B tokens, that's an extra $1.56 in GPU time. I'd keep the longer context for the pilot.

There was some drift. At context 2,048, the first timed five-update window averaged 60,611 tokens/sec. The slowest averaged 57,741, and the last averaged 59,117. This is one run per configuration.

### 2. Profile the vocabulary projection and loss

All three H100 failures had something in common. Multiply context by batch size and each one comes to **32,768 tokens in a single pass**. All three failed inside cross-entropy, asking for another 15.66 GiB with only 14.19–14.29 GiB free.

The model scores every vocabulary entry at every position. The [training loop](https://github.com/balaramaraju/DakshAI/blob/1bf8079/train.py) converts those scores to FP32 for the loss. Here's the size of just one such tensor.

```text
32,768 positions × 128,256 vocabulary entries × 4 bytes = 15.66 GiB
```

That matches the failed allocation. On the RTX, the 4,096-token microbatch failed during backward with a 1.96 GiB request. That's also the size of a full FP32 score tensor at that shape, although the RTX traceback doesn't identify the operation.

I added a chunked loss option that projects 4,096 token positions at a time, retaining the full vocabulary for each position. One FP32 score tensor at that size takes 1.96 GiB. Each chunk runs backward immediately. The backbone receives all the hidden-state gradients in one backward pass. Small CPU tests matched the original loss and gradients within FP32 and BF16 tolerances.

### All four H100 results over 50 updates

Each configuration completed 50 updates. I excluded five from timing, leaving 45 updates and 2,949,120 timed targets per run. I kept 65,536 targets per update throughout. Both chunked runs used 4,096 token rows per loss calculation.

| Context | Batch | Accum. | Loss | Timed seconds | Tokens/s | Model TFLOPS | MFU | Peak GiB | GPU $/1B |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | 16 | 4 | Full | 49.19 | 59,954 | 128.79 | 13.02% | 57.48 | $20.34 |
| 2,048 | 8 | 4 | Full | 49.57 | 59,497 | 136.79 | 13.83% | 57.49 | $20.50 |
| 2,048 | 8 | 4 | Chunked | 49.90 | 59,097 | 135.87 | 13.74% | 39.98 | $20.63 |
| 2,048 | 16 | 2 | Chunked | 44.29 | 66,582 | 153.08 | 15.48% | 57.38 | $18.32 |

At batch 8, chunking saved **17.51 GiB (30.45%)** of peak allocated memory. Throughput dipped 0.67%, a difference small enough to check across repeats. The payoff came when I used that space for batch 16. It completed all 50 updates, including 45 timed updates in 44.29 seconds. That's **11.91% faster** than the full-loss batch-8 run and **10.64% cheaper per token**. The 10B-token projection fell from $204.96 to $183.15.

All three runs reported 9.9815 loss and 1.971 gradient norm in the final five-update window at the displayed precision. That's a useful sanity check. The fastest run's nine timed windows ranged from 65,089 to 68,327 tokens/sec. I'll repeat it before using 15.48% MFU as a reference for the 10B model.

The H100 projection also edged below the original RTX figure of $18.90 per billion. The RTX run used shorter context, full loss and a shorter timing window. I'd rerun it with chunking before declaring a winner on cost alone. For the pilot, I'd choose the H100 for its turnaround time.

### 3. Find out how much time the experts take

The [MoE implementation](https://github.com/balaramaraju/DakshAI/blob/1bf8079/model/moe.py) loops over 16 experts in each of 12 layers. It finds the selected tokens, gathers them, runs each expert and adds the results back. That's 192 expert selections per forward pass through the layers, with varying numbers of tokens assigned to each expert.

I'd profile a few warmed-up updates and look at time in routing, indexing, matrix multiplications, CPU gaps and data transfers. If gathering and dispatch dominate, I'd test grouping the tokens by expert once and running grouped matrix multiplications. If the trace shows we're waiting for the next shard, I'd fix that first. I'd change one thing at a time and rerun the same benchmark without the profiler.

## When is more tuning worth paying for?

At 66,582 tokens/sec and $4.39/hour, the arithmetic for 10B tokens is simple.

```text
GPU hours = 10,000,000,000 / 66,581.60 / 3,600 ≈ 41.72
GPU cost  = 41.72 × $4.39 ≈ $183.15
```

What would an improvement actually buy me?

| Throughput improvement | Projected 10B GPU cost | Savings | H100 time those savings buy |
|---|---:|---:|---:|
| Current speed | $183.15 | — | — |
| 5% faster | $174.43 | $8.72 | 1.99 hours |
| 10% faster | $166.50 | $16.65 | 3.79 hours |
| 20% faster | $152.63 | $30.53 | 6.95 hours |

These are scenarios, not measured speedups. On the 300M pilot, even a 20% speedup saves only about **one dollar**. I wouldn't delay the pilot for that. On multiple long runs the savings add up, especially if the change also lets me train at longer context.

## How much would a full training run cost?

The **20% overhead is unmeasured**. I expect the ratio to change for the 10B-parameter model. Larger checkpoints, longer jobs, more opportunities for restarts and possible distributed synchronization all affect it. I'll use the 1B pilot as a starting estimate and measure the larger model separately.

Here's how the estimate changes as I train on more text with the 2,048-token H100 configuration. The last column adds 20% to rented time for validation, checkpoint writes and restarts. That's an illustrative assumption until I measure the real overhead.

| Training targets | GPU hours at benchmark speed | GPU rental | With 20% extra time |
|---:|---:|---:|---:|
| 300M | 1.25 | $5.49 | $6.59 |
| 1B | 4.17 | $18.32 | $21.98 |
| 2B | 8.34 | $36.63 | $43.96 |
| 5B | 20.86 | $91.58 | $109.89 |
| 10B | 41.72 | $183.15 | $219.78 |
| 20B | 83.44 | $366.30 | $439.56 |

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

For example, if the 10B run takes 50.06 billed hours, the GPU line is about $220. Those hours already include pauses, so I wouldn't add another 20%. I'd add the separately billed items once, checking which ones the provider already includes in the hourly price. I don't have those invoices yet, so the table above stops at GPU rental.

## How to reproduce the benchmarks

For reproducibility, these were the original sweeps. I ran each command on its corresponding Pod using the same mounted data. The RTX sweep was stopped early.

```bash
cd /workspace/DakshAI
GPU_HOURLY_USD=0.57 bash benchmark_sweep.sh --profile 24gb --steps 10
GPU_HOURLY_USD=4.39 bash benchmark_sweep.sh --profile 80gb --steps 10
```

I used the [four-case confirmation script](https://github.com/balaramaraju/DakshAI/blob/59a329b/benchmark_confirm.sh) from commit `59a329b`. The earlier sweep used `1bf8079`.

```bash
cd /workspace/DakshAI
GPU_HOURLY_USD=4.39 bash benchmark_confirm.sh
```

## The first 50 million tokens took six minutes longer than expected

I started at 07:09:54 UTC and stopped deliberately after update 763. The trainer saved a checkpoint at target 50,003,968 in the first shard. The process exited successfully after 1,110.293 seconds. At $4.39/hour, that's **$1.35 of GPU time**, compared with a benchmark prediction of $0.92. This excludes time I spent inspecting the checkpoint after exit.

### Where did the extra 47.84% come from?

The checkpoint manager timestamps the directory **before** it serializes the state. The timestamp was 07:23:14.944 UTC. That gives me two windows with roughly one-second precision.

| Window | Elapsed | What it includes |
|---|---:|---|
| Launch to checkpoint start | ~801 s | Startup, shard verification, 763 training updates and scheduled validation |
| Checkpoint start to exit | ~309 s | Serialization, volume writes, checksum, publication, final validation and shutdown |
| Whole process | 1,110.293 s | Both windows |

The benchmark predicted 751 seconds. The first window ran about 50 seconds beyond that, and the final window added another 309 seconds. **(50 + 309) / 751 ≈ 47.8%**. About 86% of the additional elapsed time fell in that final window. Calling all 309 seconds network transfer would overstate what I measured.

I didn't time startup separately. It's already inside the 801 seconds. Faster training intervals can offset some startup time, so even the 50-second difference isn't a startup measurement. A longer run also spreads initialization across more tokens while checkpoint costs recur.

### Which tokens-per-second number should I use?

| Measurement | Tokens/s | Model FLOPs utilization |
|---|---:|---:|
| H100 confirmation, 45 timed updates | 66,582 | 15.48% |
| Ten-update interval ending at 750 | 70,532 | 16.40% |
| Launch to save, including startup and scheduled validation | ~62,430 | ~14.51% over that window |
| Full Phase 1 process | 45,037 | Includes time outside training |

The ~62,430 figure is a useful intermediate rate. To isolate training intervals I need the complete session JSONL. The trainer reports the number of targets, elapsed seconds and estimated model FLOPs for each interval. The last interval contains only three updates. Averaging the printed rates would give that short interval too much weight.

```text
Training throughput = sum(tokens) / sum(interval_seconds)
Training MFU (%)    = 100 × sum(interval_flops) / (sum(interval_seconds) × 989 × 10^12)
```

These intervals exclude separately scheduled validation and checkpoint saves but include data waits within an update, including first-batch preparation. A kernel-only measurement needs a GPU trace. I'll use the interval aggregate for sustained training and wall time for rental cost.

### Why did validation loss read 5.1704 twice?

| Update | Reason | Held-out loss | Perplexity |
|---:|---|---:|---:|
| 250 | Scheduled | 6.451569 | 633.70 |
| 750 | Scheduled | 5.170436 | 175.99 |
| 763 | Stop-triggered | 5.170418 | 175.99 |

The trainer evaluates every 250 updates and again at the requested stop. Only 13 updates separated the last two readings on the same 655,360 held-out targets. The loss changed by about 0.000018, which disappears at four decimal places. That's too short a window to infer a plateau. The table shows the readings available in the console excerpts.

## Before I publish — finish the remaining 249,996,032 targets

The original 300M prediction was 75.1 minutes and $5.49 in H100 rental. With the assumed 20% allowance that became 90.1 minutes and $6.59. I'll keep both predictions for comparison. The first phase alone doesn't tell me the recurring overhead.

### What I'll run

| Setting | Pilot plan |
|---|---|
| Dataset | Three verified 100M-target FineWeb-Edu shards on the RunPod Global Volume |
| Hardware and model | One H100 SXM, DakshAI-1B, BF16 mixed precision, AdamW |
| Update | 2,048 context × 16 sequences × 2 accumulation steps |
| Loss and prefetch | 4,096 token rows per loss chunk, three microbatches queued |
| Learning rate | 40M-token warmup to 0.0003, then cosine decay toward 0.00003 on a 10B-token schedule |
| Metrics | Training loss, gradient norm, throughput, MFU and memory every 10 updates |
| Validation | Every 250 updates, 20 batches per evaluation |
| Checkpoints | At each 50M-target crossing and shard end, retaining the latest three |

I started from fresh weights in a dedicated pilot directory. I chose a 10B-token learning-rate horizon so I can append more shards later without resetting the schedule. This pilot stops after the 300M targets currently available.

Each shard has 48,828 full sequences and a final 256-token tail. The trainer handles that tail separately and finishes accumulation at shard boundaries. That gives **1,527 optimizer updates per shard, or 4,581 in total**.

### How I'll check learning and recovery

1. **Measure learning on unseen text.** Every 250 updates, about 16.38M training targets apart, I'll evaluate the same 655,360 held-out targets from the 1M-target validation file. I'll plot validation loss and perplexity against tokens trained and compare them with training loss. I'll also compare responses to fixed prompts.
2. **Restart inside the first shard.** The first launch used `--stop-after 763`. I verified the saved offset and completion marker. I'll remove the stop flag, resume from the same directory and check that the next update is 764. I'll record the cost of reading and restoring the checkpoint separately from recurring saves.
3. **Finish all three shards.** I'll confirm the final count is 300,000,000 targets. I expect 18 regular evaluations through step 4,500 and one final evaluation. The planned stop triggers an additional evaluation at step 763, for **20 evaluations** in this pilot. I'll separate the extra evaluation and restart from routine overhead.

### What I'll compare with the bill

For the five remaining saves I'll measure time spent serializing tensors, waiting on the volume's file operations, reading and hashing the checkpoint, and publishing and rotating files. I'll time validation and cleanup separately. A buffered write can return before the storage service finishes its work. To distinguish local disk from network storage, I'd repeat a representative save on local disk with the same timing instrumentation. If writes and checksum reads dominate, I'll test background transfer. If serialization dominates, moving just the transfer off the training thread won't recover most of that time.

I'll time both launches from initialization through the final checkpoint, including data verification, validation and saves. I'll record the gap between launches separately and include it in rental cost if the Pod stayed billed.

```text
End-to-end tokens/sec = 300,000,000 / total elapsed seconds
Overhead (%)          = 100 × (elapsed seconds / benchmark-predicted seconds − 1)
GPU rental            = billed GPU hours × $4.39
GPU cost per 1B       = pilot GPU rental / 0.3
```

| Pilot measurement | Benchmark projection | What I'll record before publishing |
|---|---:|---|
| Throughput | 66,582 tokens/sec | End-to-end rate across all three shards |
| Elapsed time | 75.1 minutes | Wall time and a breakdown of pauses |
| GPU rental | $5.49 | Billed GPU hours and charge |
| Operational overhead | 20% illustrative allowance | Measured ratio with and without the planned interruption |
| Learning | Unknown | First and final validation loss, perplexity and sample outputs |

The question I want to answer in the published post is how much learning I got for each dollar. I'll replace the allowance with the measured pilot overhead and show how that changes the 10B-token estimate. For a future 10B-parameter model, I'll measure checkpoint and restart costs again before carrying over any of these assumptions.
