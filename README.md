# DakshAI

DakshAI trains a decoder-only mixture-of-experts (MoE) language model from
scratch in PyTorch. Start with **500m** to test the pipeline on a CPU or one GPU.
Use **10b** to inspect the larger architecture or test it on a high-memory GPU.

[Local setup](#local-setup) · [Sequential shards](#sequential-shards) · [Google Colab](#google-colab) · [RunPod](#runpod) · [Training options](#training-options) · [Architecture](#architecture)

**Current scope** — One process on one device. Use [checkpoints](#checkpoints)
to save and resume training. The loop reports loss, learning rate and step
time. It does not distribute layers across GPUs. Use short runs to verify
your setup before spending GPU time.

| Preset | Parameters | Layers | Width | Query / KV heads | Routed / shared expert width |
|---|---:|---:|---:|---:|---:|
| `500m` | 497,051,904 | 9 | 768 | 12 / 3 | 768 / 1,536 |
| `1b` | 992,699,392 | 12 | 1,024 | 16 / 4 | 1,024 / 2,560 |
| `10b` | 9,980,332,032 | 28 | 2,048 | 32 / 8 | 3,072 / 4,096 |

All presets use the same 128,256-token vocabulary. Counts include separate
input embeddings and output weights. The 10b preset uses wider routed experts
than the original 2,048-wide design to reach approximately 10B parameters.

## Local setup

### 1. Open the project and install PyTorch

Run commands from the folder containing `train.py`, `prepare_data.py`, `model/`
and `tests/`. On the original Windows workstation, open PowerShell and run:

```powershell
cd C:\Users\code\DakshAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux, open a terminal in the project folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For CPU training, install PyTorch in the activated environment:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For NVIDIA GPU training, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/)
to install a compatible CUDA build instead. The local CPU test used PyTorch 2.13.
Check your environment and run the tests:

```bash
python -c "import torch; print(torch.__version__, 'CUDA', torch.cuda.is_available())"
python -m unittest discover -s tests -v
python train.py --preset 10b --inspect
```

The last command prints `9,980,332,032 parameters` using the meta device,
which avoids allocating the full weights.

### 2. Test training without downloads

```bash
python train.py --preset 500m --device cpu --steps 2 --seq-len 8
```

Expect a summary at step 2 with finite loss and average step time. Without `--tokens`
the inputs are random. This checks execution only.

### 3. Train on FineWeb-Edu

If `fineweb-edu.pt` is already in the project folder, skip preparation.
Otherwise install the data tools and choose **one** of the following methods.

```bash
python -m pip install datasets huggingface_hub tokenizers pyarrow
```

**Online** — Obtain access to [Meta Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)
with your Hugging Face account. Use [interactive login](https://huggingface.co/docs/huggingface_hub/en/quick-start)
with a read token that has access to the gated repository. Keep credentials out of code and notebooks.

```bash
hf auth login
python prepare_data.py --limit 100000 --output fineweb-edu.pt
```

**Offline** — If the tokenizer and FineWeb-Edu sample/10BT Parquet shards
are already in your Hugging Face cache, run:

```bash
python prepare_data.py --offline --limit 100000 --output fineweb-edu.pt
```

Run the CPU test with real data:

```bash
python train.py --preset 500m --device cpu --tokens fineweb-edu.pt --steps 2 --seq-len 8
```

On a compatible NVIDIA GPU, use:

```bash
python train.py --preset 500m --device cuda --tokens fineweb-edu.pt --steps 2 --seq-len 64
```

## Validation, gradient accumulation and text generation

Use a **new storage root** for the first validation run. The example below
assumes a Colab T4 runtime, mounted Drive, an authenticated Hugging Face
session and the current checkout. It uses a small dataset to test execution.
For a terminal remove the notebook prefixes and substitute a real folder.

```python
ROOT = "/content/drive/MyDrive/DakshAI/pilot-eval-01"
!python prepare_data.py --storage-root "{ROOT}" --shard-size 16384 --validation-size 2048
```

Run preparation once. The preparer hashes each stripped document's text
before tokenization. Approximately 1 in 200 documents is eligible for
validation. All such documents are excluded from training, including exact
text duplicates. The first 2,048 held-out targets go into a fixed
`data/validation.pt` file, with a checksum in `data/dataset_state.json`.
This split does not detect paraphrases or near duplicates. Repeat preparation
to append training shards only. The split remains active even if you omit
`--validation-size` on later calls. It cannot be retrofitted to trained shards.

```python
!python train.py --storage-root "{ROOT}" --device cuda --precision fp16 --preset 500m --optimizer sgd --seq-len 128 --batch-size 4 --grad-accum-steps 4 --eval-every 4 --eval-batches 4 --sample-every 8 --max-new-tokens 16 --log-every 1
```

Expect 32 microbatches, 8 optimizer updates, 2 evaluations and a checkpoint.
For CPU testing replace `--device cuda --precision fp16` with `--device cpu`.
The effective target count for a full update is batch size × sequence length
× accumulation steps. Here it is 2,048. A short group at a shard boundary
gets its own update. Loss is weighted by actual targets. Clipping, optimizer,
scheduler and routing bias updates occur once per successful group. FP16
overflow replays the whole group. Keep the same accumulation setting when
resuming. Older checkpoints default to one microbatch per update.

Validation runs on a fixed prefix with no gradients or routing updates.
Perplexity is exp(mean cross-entropy per target). Compare runs on the same
held-out set and context length. Both evaluation and sampling are opt-in
and also run at the last update when enabled. Their intervals count optimizer
updates. See `metrics/validation-*.jsonl` and `metrics/samples-*.jsonl`.
The regular training log includes the cumulative microstep. Repeat
`--sample-prompt "Your prompt"` to replace the default prompts. For
single-file training, supply an independently held-out flat long tensor via
`--validation-tokens PATH --eval-every 100`. Ensure it contains unseen data.

### Generate from the latest checkpoint

```python
!python generate.py --storage-root "{ROOT}" --device cuda --prompt "The solar system consists of" --max-new-tokens 32 --greedy
```

Use `--checkpoint PATH` instead of `--storage-root` for a specific checkpoint
file or completed folder. Remove `--greedy` for sampling with defaults
`--seed 42 --temperature 0.8 --top-k 50 --top-p 0.9`. The prompt and output
must fit the context window. Use `--offline` for cached tokenizer access
in preparation, sampling and generation. Generation recomputes the prefix
each token. Expect incoherent output from a short smoke test.

## Interactive inference

Run from the repository root with the training tokenizer available. After
training exits, select the latest verified checkpoint from the pilot history.

```bash
RUN=/workspace/dakshai/fineweb-2b/training-1b-300m
python generate.py --checkpoint-dir "$RUN/checkpoints" --device cuda --max-new-tokens 80
```

Alternatively, `--storage-root "$RUN"` searches the same checkpoints folder.
For a specific snapshot, pass its completed directory or its `state.ckpt`.
For example, after the pilot completes:

```bash
python generate.py --checkpoint "$RUN"/checkpoints/checkpoint-*-step-000004581 --greedy
```

The model and tokenizer load once. Type a question and press Enter. Each
question uses a fresh `Question: ...` / `Answer:` prompt. No chat history
is sent to the model. The base model may continue the text or invent answers.
Use `/complete` for a direct continuation and `/exit` to quit.

```text
You> What is photosynthesis?
You> /complete Photosynthesis is the process by which
You> /exit
```

The session stays on the chosen checkpoint until restarted. Add `--offline`
if the training tokenizer is already in the Hugging Face cache. Otherwise
use a logged-in account with access to the tokenizer. For a single raw
completion including the original prompt, keep using `--prompt "Text here"`.

## Check expert allocation after the 300M pilot

After the final checkpoint is published, run from the repository root.
The command requires exactly one matching completed checkpoint directory.

```bash
ROOT=/workspace/dakshai/fineweb-2b
RUN="$ROOT/training-1b-300m"
python audit_routing.py --checkpoint "$RUN"/checkpoints/checkpoint-*-step-000004581 \
  --data-dir "$ROOT/data" --expected-tokens 300000000 \
  --output "$RUN/metrics/routing-300m-$(date -u +%Y%m%d-%H%M%S).json"
```

This replays 20 microbatches from the start of validation and 20 from
the last full training batches of the completed shard. Each sample has
four five-batch windows. For the pilot that's 655,360 tokens per sample.
The frozen checkpoint uses its saved routing bias. Checkpoints omit past
assignment counts, so the report describes current routing on these inputs.

For each layer, two assignments per token across 16 routed experts gives
6.25% of assignments per expert under uniform routing. The shared expert is
excluded. CV is the population standard deviation divided by mean count.
The JSON has per-window counts and aggregate assignment percentages in
expert order. REVIEW flags a layer/expert below half or above 1.5 times
the mean in every window on both samples. This is a diagnostic heuristic.
Check other data and earlier checkpoints before changing the router.

## Async checkpoints on RunPod

For a **new invocation** of sequential shard training, add these options
to the existing training command. Keep the data, checkpoint and metrics
directories on your persistent mount. Existing synchronous checkpoints
can resume in async mode and vice versa. Never run two writers against
the same checkpoint history.

```bash
--checkpoint-mode async \
--checkpoint-staging-dir /tmp/dakshai-checkpoints \
--timing
```

Use `df -h /tmp /workspace` to check that staging uses local disk and
the destination is mounted. Without an explicit staging directory,
async mode uses the operating system's temporary directory. Allow room
for one full snapshot locally (roughly 12 GB for 1B with FP32 AdamW,
120 GB for 10B), plus any failed snapshots you kept. Allow room for
four copies on the volume while rotating three retained checkpoints.

1. **Staged step** means the trainer finished serializing a consistent
   snapshot locally. Training can continue. This copy is temporary.
2. A single worker hashes the local file, copies it into a hidden pending
   directory on the mount, and reads back the copy to verify SHA-256.
   It writes the progress JSON and COMPLETE marker before renaming the
   directory. **Saved step** confirms publication. Only then does it rotate
   history and release the local snapshot.
3. If the previous transfer is still running at the next boundary, training
   waits before taking another snapshot. Normal exit and `--stop-after`
   wait for pending work. Wait for successful exit before terminating a Pod.

The worker attempts a failed copy or checksum mismatch up to three times
with backoff. On persistent failure training exits with an error and prints
the retained snapshot path. Fix storage before restarting. Automatic resume
uses completed persistent history only. If necessary, explicitly select a
trusted retained file with `--resume /path/to/state.ckpt` on the same Pod.
A forced shutdown can lose all updates since the last published checkpoint.
Async mode does not compress files or change single-file mirror behavior.

With `--timing`, use `checkpoint_stage.local_save_s` and `wait_s` for
blocking time at each save, plus `checkpoint_drain.wait_s` at the end.
`checkpoint_transfer` reports the background duration, attempts, bytes,
local hash and successful copy and destination hash times. Transfer time
overlaps training, so adding it to training time would double count it.
Compare wall time and tokens/sec against a synchronous control.

## Measuring pilot overhead

For one complete training session, aggregate targets and model FLOPs over
the sum of interval times. Pass the number of targets processed in this
invocation, excluding any already present in the restored checkpoint.

```bash
RUN=/workspace/dakshai/fineweb-2b/training-1b-300m
python report_training.py "$RUN/metrics/training-20270102T071009Z-698cc3aad2.jsonl" --expected-tokens 50003968
```

Use `--timing` on a sequential training command to add
`timing-<session>.jsonl` alongside the usual training metrics. Keep basic
metrics enabled. Setup includes loading and restoring state after entry
to main. The first batch is inside the first training interval. Validation
includes writing its result. Cleanup times the metrics and prefetch shutdown.
Capture the Unix time immediately after Python exits (before any log inspection)
and subtract the cleanup event's `unix_time` to estimate remaining process
teardown. Use the shell's elapsed time for total rental duration.

For each shard checkpoint, `checkpoint_s` includes `serialization_s`
(torch.save outside file calls, including tensor staging), `volume_write_s`
(write, flush and close), `checksum_s` (read and SHA-256) and remaining
metadata, publication and rotation costs. Don't sum the total with its parts.
Timing uses a Python file writer instead of the default path writer and may
affect performance. It measures application waits, not physical network time.
Use the same flag for a local-disk control and keep the main checkpoint
history on persistent storage.

## H100 confirmation benchmark

Run `GPU_HOURLY_USD=4.39 bash benchmark_confirm.sh` on the H100 with the
prepared volume mounted. Override the example hourly rate as needed. The
optional first argument is the storage root. Results go to
`ROOT/benchmark-confirm/<run>/`. Each test uses 50 updates, 5 excluded and
45 timed. Repeat for independent measurements.

The first two configurations use the original full loss at contexts 1024 and
2048. At 2048 the script repeats batch 8 with `--loss-chunk-size 4096`
and attempts batch 16 with the same chunk size. This caps token rows per
output projection and cross-entropy call in training and validation. Zero
(default) keeps the full output. Chunking can change rounding and runtime.
Fitting a larger batch is not guaranteed. All four tests keep 65,536 targets
per update. The benchmark skips checkpoint saves and validation.

## RunPod batch and sequence length sweep

Run `bash benchmark_sweep.sh` from the repository on a BF16-capable GPU.
The default storage root is `/workspace/dakshai/fineweb-2b`. To use another
dataset, run `bash benchmark_sweep.sh /path/to/root` with the folder containing
`data/dataset_state.json`.

The script defaults to `1b`. Supply your rental rate to print the projected
GPU cost for 2B training tokens per configuration. For example, at $3/hour
run `GPU_HOURLY_USD=3 bash benchmark_sweep.sh`. This projects steady-state
training only. Budget separately for the sweep, validation, checkpointing,
startup, idle time and storage. Use `PRESET=500m bash benchmark_sweep.sh`
for a smaller comparison.

The script runs nine independent AdamW benchmarks across sequence lengths
512, 1024 and 2048. Each starts at the beginning with 65,536 targets per
full update. Set the number of updates per configuration with `--steps`.

```bash
GPU_HOURLY_USD=0.57 bash benchmark_sweep.sh --steps 50
GPU_HOURLY_USD=0.57 bash benchmark_sweep.sh --profile 24gb --steps 50
GPU_HOURLY_USD=4.39 bash benchmark_sweep.sh --profile 80gb --steps 500
```

Choose one command and use your actual hourly rate. The default `--profile auto`
checks the current CUDA device for native BF16 support and total VRAM.
It selects `24gb` from 22 to under 74 GiB and `80gb` from 74 GiB up,
allowing for differences in reported capacity. Below 22 GiB, auto stops.
Explicit profiles override memory selection. Free memory and model size
still affect whether a run fits. The selected settings are saved in `sweep.txt`.

| Sequence length | 24gb microbatch sizes | 80gb microbatch sizes |
|---:|---:|---:|
| 512 | 1, 2, 4 | 16, 32, 64 |
| 1024 | 1, 2, 4 | 8, 16, 32 |
| 2048 | 1, 2, 4 | 4, 8, 16 |

Both profiles adjust gradient accumulation to maintain 65,536 targets per
full update. GPUs without a known peak reference still report throughput
and estimated TFLOPS, but MFU may be unavailable.

The default is 50 steps. Throughput excludes the first 10% of updates rounded
down, capped at 25. The log interval matches warmup with a minimum of one.
At 50 steps this gives 45 measured updates, and at 500 it gives 475.

Find logs and JSON summaries under `ROOT/benchmark-sweep/<run>/<configuration>/`.
Failed configurations leave a run.log. The sweep continues and exits nonzero
if any configuration failed.

## RunPod H100 pilot with 300M targets and a 2B schedule

From the repository root in Bash, use the mounted volume containing the
three prepared 100M-target shards and validation.pt. Start with a benchmark.

```bash
ROOT=/workspace/dakshai/fineweb-2b
RUN=(python train.py --data-dir "$ROOT/data" --checkpoint-dir "$ROOT/checkpoints-1b"
     --metrics-dir "$ROOT/metrics-1b" --preset 1b --device cuda
     --precision bf16 --optimizer adamw --seq-len 1024 --batch-size 8
     --grad-accum-steps 8 --scheduler cosine --total-tokens 2000000000
     --warmup-tokens 40000000 --lr 3e-4 --min-lr 3e-5 --log-every 10)
"${RUN[@]}" --benchmark 100 --benchmark-warmup 5
```

`--benchmark` alone runs 100 optimizer updates from fresh weights. It skips
validation and checkpoint reads and writes. Check the summary JSON under
`$ROOT/metrics-1b/benchmarks/`. Throughput excludes the first five updates.
Peak GPU memory includes warmup. Add `--gpu-cost-per-hour` with your hourly
rate for cost estimates.

Start training in the same Bash session. Rerun this command to resume.

```bash
"${RUN[@]}" --checkpoint-every-tokens 250000000 --checkpoint-interval-only --eval-every 250 --eval-batches 20
```

Each full update processes 65,536 targets. With `--checkpoint-interval-only`,
the trainer saves every 250M additional targets at the next completed
update, skipping intermediate shard boundaries. It still saves at a planned
stop or end of data. Only the latest three checkpoints are retained.
When switching an existing run to this mode, keep its original training
settings and checkpoint directory. For example, resuming from 300M sets
targets of 550M, 800M and 1.05B. The origin persists across pauses and
appended shards until the interval changes. This also works with async saves.
The three shards take 4,578 updates including shorter final groups.

`--total-tokens` sets the learning-rate horizon. The trainer stops when
the prepared shards run out. Linear warmup spans 40M targets, then cosine
decay continues toward 3e-5 at 2B. Each update uses the actual target count
through the end of its accumulation group. Append the remaining 17 shards
as available and rerun with the same schedule and batch settings.

## Sequential shards

Use this mode to train through FineWeb-Edu in order. Rerun the same command
to resume at the latest saved target offset. By default, training saves at
shard ends, so an interrupted shard starts over. With no checkpoint, it starts at
shard 1. The existing `--tokens` mode still samples random windows.

### Background reads on persistent volumes

Sequential training and benchmarks default to `--prefetch-batches 3`.
One worker copies upcoming CPU microbatches from memory-mapped PyTorch
shards in order. Taking the first batch frees a slot for the fourth.
CUDA runs use pinned host buffers and nonblocking transfers. Gradient
accumulation still controls how many microbatches make up an update.
Checkpoint offsets count only targets in completed updates.

The first shard must pass checksum and token checks before training.
While training, a second worker verifies the next shard if this run will
need it. Both checks scan the full file. The OS may cache mapped pages
beyond the three queued batches. Slow storage can still drain the queue.

Compare these runs in the same Bash session as the H100 pilot. Use the
same GPU and repeat in reverse order to check for filesystem cache effects.

```bash
"${RUN[@]}" --benchmark 100 --prefetch-batches 0
"${RUN[@]}" --benchmark 100 --prefetch-batches 3
```

Zero disables both background workers. A 100-update run within one shard
measures steady-state throughput only. To measure the effect of verifying
the next shard ahead of time, include a shard boundary in the run.

### Prepare and train

After installing the data tools above, run these commands from the project
root. Each preparation call appends **one** shard. This small CPU example
creates two shards with 64 prediction targets each. With sequence length
16 and batch size 1, each shard takes four optimizer steps.

```bash
python prepare_data.py --offline --shard-size 64
python prepare_data.py --offline --shard-size 64
python train.py --preset 500m --device cpu --data-dir data/fineweb-edu --seq-len 16 --batch-size 1
```

For **Colab**, use the Git checkout, install the data tools and log in as
described below. Prefix each command with `!` and omit `--offline` to stream
the dataset. Keep the data and checkpoint folders on persistent storage
if the runtime may reset. The Colab notebook below automates this setup.

For a larger experiment use a separate folder and, for example, one million
targets per shard. Repeat this pair whenever you want to add more data:

```bash
python prepare_data.py --shard-size 1000000 --output-dir data/fineweb-edu/large
python train.py --data-dir data/fineweb-edu/large --checkpoint-dir checkpoints/large --seq-len 128 --optimizer adamw
```

Use the same preparation mode, tokenizer and shard size within a folder.
The preparer pins the dataset revision and tracks the next source document
and token position. Each file contains one extra ID so the final target
becomes the next shard's first input. Training includes a shorter final
batch or sequence when necessary. Preparation requires enough source data
for a full shard. If a preparation crash leaves an unlisted file, move it
aside and rerun preparation. Use one preparer per folder.

### How progress is saved

| Location | Meaning |
|---|---|
| `data/fineweb-edu/dataset_state.json` | Preparation cursor, dataset identity and ordered list of shard files with checksums. |
| `data/fineweb-edu/shard_00001.pt` | First shard of token IDs. |
| `checkpoints/<run>/checkpoint-*/dataset_state.json` | Human-readable last completed shard, next shard and global step. |
| `checkpoints/<run>/checkpoint-*/state.ckpt` | Authoritative training progress stored with model, optimizer, scheduler and random state. |

The trainer makes one sequential pass through the shards listed at startup.
By default it saves after every completed shard and retains the latest three local
checkpoints. If all shards are complete, it exits. Append another shard
and rerun to continue. Preparation can be ahead of training. Keep the
original manifest, and retain older token files if you might start fresh
or roll back to an earlier checkpoint.

- Append `-fresh` to start at shard 1. Choose a new `--checkpoint-dir` to
  keep a separate history. Use `--resume path/to/state.ckpt` to select
  a specific checkpoint. Preserve batch size, accumulation and sequence length.
- Shard mode defaults to a constant learning rate for both SGD and AdamW,
  so the total training length can grow. Step-based cosine requires a fixed
  dataset. For cosine across appended shards, set `--total-tokens` from
  the first run and use `--warmup-tokens` instead of `--warmup-steps`.
- Use `--stop-after N` to save and pause at global optimizer step N.
  Remove that flag to continue. Use `--checkpoint-every-tokens N` for
  periodic saves within shards. Unsaved updates are replayed after a crash.
- Omit `--steps`, `--save-every`, `--tokens`, `--checkpoint` and `--mirror`.

## Persistent storage for sequential training

Use **Google Drive on Colab** and a **Network Volume on RunPod**. The
trainer writes directly to the selected mount by default. For local staging
and background transfers see [Async checkpoints on RunPod](#async-checkpoints-on-runpod).
No storage credentials, upload daemon or cloud SDK are required in DakshAI.
Use one writer per dataset and checkpoint directory.

Pass the same `--storage-root` to both scripts. Preparation writes to
`ROOT/data` and training reads that directory and saves to `ROOT/checkpoints`.
Use a separate root for each experiment. This option replaces `--output-dir`
for preparation and both `--data-dir` and `--checkpoint-dir` for training.
It also works with a local path, including paths with spaces. Check the
mount first. A directory name alone cannot guarantee persistent storage.

### Colab with Google Drive

Run the clone cell in [Google Colab](#google-colab) and select a trusted
runtime. Run the dependency install and interactive Hugging Face login
from cell 2 when preparing new data. Skip the single-file preparation.
[Mounting Drive](https://research.google.com/colaboratory/faq.html?hl=en)
lets notebook code access Drive files. Review the code before granting access.

```python
from google.colab import drive
drive.mount("/content/drive")
root = "/content/drive/MyDrive/DakshAI/shards-500m-cpu"
```

Run the following cell **only to append a shard**. Skip it on restart.

```python
!python prepare_data.py --shard-size 4096 --storage-root "{root}"
```

Start or resume with the same command. This example works on a T4 runtime
by using the CPU. Keep the device type unchanged across restarts.

```python
!python train.py --preset 500m --device cpu --optimizer sgd --seq-len 16 --storage-root "{root}"
```

After training finishes, run `drive.flush_and_unmount()` in a separate
cell. Check the files in Drive before deleting the runtime. On reconnect,
clone the code, mount Drive, set the same root and rerun training.

### RunPod with a Network Volume

Create a [Network Volume](https://console.runpod.io/user/storage) in a
datacenter with suitable GPUs. Attach it to a PyTorch GPU Pod. **Confirm
the volume identity and mount path in the console** before writing data.
Both a temporary Pod volume disk and a Network Volume can appear at
`/workspace`. Only the latter of these two survives Pod termination.
See [RunPod storage types](https://docs.runpod.io/pods/storage/types).

In the Pod terminal, use an ephemeral checkout and keep training data on
the volume. Adjust the mount path if configured differently.

```bash
cd /tmp
git clone https://github.com/balaramaraju/DakshAI.git
cd DakshAI
export ROOT=/workspace/DakshAI/shards-500m-cuda
df -h /workspace
export HF_HUB_CACHE=/workspace/DakshAI/cache/hub
```

Only when adding data, install the preparation tools, sign in interactively
and append a shard. Keep the Hugging Face token outside persistent storage.
Use a private volume for cached gated files. Skip this block on recovery.

```bash
python -m pip install datasets huggingface_hub tokenizers pyarrow
hf auth login
python prepare_data.py --shard-size 4096 --storage-root "$ROOT"
hf auth logout
```

Start or resume on a compatible CUDA GPU:

```bash
python train.py --preset 500m --device cuda --optimizer sgd --seq-len 128 --storage-root "$ROOT"
```

Wait for a completed save before terminating the Pod. For a new Pod,
attach the **same volume in the same datacenter**, repeat the checkout
and environment setup, and rerun training. A different compatible CUDA
GPU can resume the same settings. Never run two trainers against the
same history. [Network Volume charges](https://docs.runpod.io/storage/network-volumes)
continue independently of GPU usage. Allow room for four checkpoints
during rotation, plus shards and caches. Keep an independent backup of
important runs.

### What persists

Both workflows keep `data/dataset_state.json` and `data/shard_*.pt` under
the selected root. Each of the three retained checkpoint directories
contains `state.ckpt`, `dataset_state.json` and `COMPLETE`. Training resumes
at the saved shard and offset. If all shards are complete, append
another one before continuing. Drive and RunPod are separate stores and
do not sync with one another.

## Package the project for cloud runs

If the current scripts are only available locally, run this command **from the
project root** after preparing the token file. It creates a portable archive
with relative paths and the small training sample. It excludes the virtual
environment, Git history, Hugging Face credentials and model weights.

```bash
python -m zipfile -c DakshAI.zip train.py evaluation.py generate.py benchmark_precision.py compute_profile.py training_metrics.py checkpoint.py prepare_data.py model tests README.md LICENSE fineweb-edu.pt
```

Upload the archive only to your own runtime. If using a Git checkout instead,
verify that the branch contains the training scripts first. The generated
`fineweb-edu.pt` is ignored by Git, so upload it separately or prepare it there.

```bash
git clone https://github.com/balaramaraju/DakshAI.git
cd DakshAI
python train.py --help
```

## Google Colab

**Recommended for persistent training** — Open [DakshAI_Colab.ipynb](DakshAI_Colab.ipynb)
in Colab and run the cells in order. The notebook uses Google Drive, CPU and
SGD. On first use it prepares one 4,096-target shard. Leave `append_shard`
false to resume, or set it true once to add more data. The notebook uses
the same root as the [manual shard commands](#colab-with-google-drive).
Earlier single-file experiments can use [these commands](#google-drive-for-colab).

### Alternative single-file test

Open a [Colab notebook](https://colab.research.google.com/) and run each block
as a separate cell. **Returning to the same runtime with `fineweb-edu2.pt`
already prepared? Run cells 1, 3 and 4.** No ZIP upload is required.

### Cell 1 — Clone once or pull the latest code

```python
from pathlib import Path
import subprocess

repo = Path("/content/DakshAI")
if (repo / ".git").is_dir():
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
elif repo.exists():
    raise RuntimeError("This folder has no .git directory. Back up your data and rename the folder before cloning.")
else:
    subprocess.run(["git", "clone", "https://github.com/balaramaraju/DakshAI.git", str(repo)], check=True)
%cd /content/DakshAI
!git log -1 --oneline
!python train.py --preset 500m --inspect
```

Expect `497,051,904 parameters`. Pulling updates the code and leaves your
ignored token file in place. After a runtime reset, clone again and restore
the token file to `/content/DakshAI` or run cell 2.

### Cell 2 — Prepare 50,000 tokens on first use

Skip this cell if you already have the file. Request access to
[Meta Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B) first.
Enter your [Hugging Face read token](https://huggingface.co/settings/tokens)
in the hidden login prompt. The script downloads only the tokenizer from
Meta and streams FineWeb-Edu.

```python
%pip install -q datasets huggingface_hub tokenizers pyarrow
from huggingface_hub import login

if not Path("fineweb-edu2.pt").exists():
    login()
    !python prepare_data.py --limit 50000 --output fineweb-edu2.pt
```

### Cell 3 — Verify the tokens and choose the training device

CUDA uses BF16 autocast when supported natively. A Tesla T4 uses FP16 mixed precision
and automatic attention kernel selection. For 500m SGD allow about 4 GB
for FP32 parameters and full gradients plus activations and temporary buffers.
Start with short sequences. [GPU availability varies](https://research.google.com/colaboratory/faq.html?hl=en).

```python
import torch
from model import Attention

tokens = torch.load("fineweb-edu2.pt", map_location="cpu", weights_only=True)
assert tokens.dtype == torch.long and tokens.ndim == 1 and len(tokens) >= 17
assert 0 <= tokens.min().item() and tokens.max().item() < 128256
print("Tokens:", len(tokens), "ID range:", tokens.min().item(), tokens.max().item())

device = "cpu"
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
    layer = Attention(768, 12, 3).to("cuda", dtype=dtype)
    layer(torch.randn(1, 8, 768, device="cuda", dtype=dtype)).sum().backward()
    device = "cuda"
    del layer
print("Training device", device)
```

### Cell 4 — Run five training steps

```python
!python train.py --preset 500m --device {device} --tokens fineweb-edu2.pt --steps 5 --seq-len 16 --batch-size 1
```

Look for a summary at step 5. Add `--log-every 1` for per-step reports. This configuration completed on
Colab CPU with 50,000 tokens. Repeating the command resumes the latest
local save. Append `-fresh` to repeat the test from step 1.

**Optional checks**

```python
!python -m unittest discover -s tests -v
!python train.py --preset 10b --inspect
```

## RunPod

1. In [RunPod Pods](https://console.runpod.io/pods), deploy a **single GPU**
   Pod with a PyTorch template that includes CUDA and JupyterLab. For 500m,
   start with a BF16-capable GPU such as an RTX 4090. For 10b, prefer an
   A100 80 GB or H100 80 GB. Review the hourly rate before deployment.
2. Open **Connect → JupyterLab**. Upload `DakshAI.zip` to `/workspace`
   using the file browser, then open a JupyterLab **Terminal**.
3. Run these shell commands. No notebook prefixes are needed.

```bash
cd /workspace
python -m zipfile -e DakshAI.zip DakshAI
cd DakshAI
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), 'BF16', torch.cuda.is_bf16_supported(including_emulation=False))"
python train.py --preset 500m --device cuda --tokens fineweb-edu.pt --steps 2 --seq-len 64
```

Only after the smaller test succeeds, check free GPU memory with `nvidia-smi`.
With default SGD, the 10b model needs about **40 GB** for BF16 weights and full gradients
alone. Leave room for activations, logits and CUDA allocations. Memory from
multiple GPUs is not pooled by this script.

```bash
python train.py --preset 10b --inspect
python train.py --preset 10b --device cuda --tokens fineweb-edu.pt --batch-size 1 --seq-len 16 --steps 2
```

Save any logs you want to keep and stop the Pod when finished. A default
[RunPod volume disk](https://docs.runpod.io/pods/storage/types) persists
across stops but is deleted on termination. Storage charges may continue
while stopped. Terminate the Pod when you no longer need its files.

## FP16 comparison on Tesla T4

Use the existing benchmark root containing one 262,144-target shard.
Do not run preparation again. In a CUDA runtime, run from the checkout:

```python
!python benchmark_precision.py --storage-root "/content/drive/MyDrive/DakshAI/benchmark-large"
```

Four fresh processes compare FP32 and FP16 at batches 8 and 16 with SGD,
sequence length 128 and the same seed. Each run writes only temporary
checkpoints. See `precision-tests/<id>/report.json` and per-run logs under
the root. Throughput excludes five warmup steps and checkpoint I/O. Peak
allocated memory includes warmup. FP16 goals are 4,000 and 5,000 tokens/s
respectively, under 7 GiB allocated at batch 16 and zero overflow retries.
These are experimental targets. Inspect loss and gradient logs as well.

For ordinary training use `--precision auto|fp32|fp16|bf16`. Auto keeps
the existing CPU behavior and selects native BF16 or FP16 on CUDA. FP16
uses FP32 master weights, FP32 cross-entropy and dynamic gradient scaling.
Gradients are unscaled before clipping. Overflow retries the same batch
with a reduced scale. Checkpoints include precision and scaler state.
Use `--precision fp32` for previous T4 checkpoints. Keep separate checkpoint
directories when comparing precisions. A prior BF16 AdamW checkpoint lacks
precision metadata and is treated as FP32 because it stores FP32 weights.

## FLOPs, hardware efficiency and cost

Run the calculator locally without allocating training weights or renting a GPU.
The first command uses measured T4 throughput. The second is a hypothetical
eight-GPU projection with an example rental rate. Supply aggregate tokens/sec
and a per-GPU hourly rate. The calculator does not launch distributed training.

```bash
python compute_profile.py --preset 500m --seq-len 128 --gpu t4 --precision fp16 --tokens-per-sec 5136.02
python compute_profile.py --preset 10b --seq-len 4096 --gpu h100-sxm --gpu-count 8 --precision bf16 --tokens-per-sec 120000 --gpu-cost-per-hour 4.39 --tokens 1000000000000
```

The T4 example yields 5.465 model TFLOPS and 8.41% MFU. At the assumed
120,000 tokens/s the H100 scenario yields 25.38% MFU, $81.30 per billion
tokens and $81,296 in raw compute for a trillion tokens. Use benchmark
results at the same architecture, context length, precision and GPU count
before using these projections for budgeting.

### Collect measurements

Basic training metrics include these fields automatically. Supply the actual
price for the active GPU to enable cost estimates. Example with a hypothetical
hourly rate on a prepared T4 benchmark root:

```bash
python benchmark_precision.py --storage-root /content/drive/MyDrive/DakshAI/benchmark-large --gpu-cost-per-hour 0.50
```

The same price flag works with `train.py`. For a GPU without a known
specification, pass `--peak-tflops` to train.py or compute_profile.py using
the **dense** rating at the selected precision. A price is optional. Missing
rates and unknown peaks produce null cost and MFU respectively. CPU runs
report model TFLOPS only. The trainer counts one active CUDA device even
when several are visible. Logs include GPU name, device memory, capability,
nominal bandwidth when known, peak source, precision and batch settings.

| GPU | Dense FP32 | Dense FP16 | Dense BF16 |
|---|---:|---:|---:|
| [T4](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf) | 8.1 | 65 | unavailable |
| [A100](https://www.nvidia.com/en-us/data-center/a100/) | 19.5 | 312 | 312 |
| [H100 SXM](https://www.nvidia.com/en-eu/data-center/h100/) | 67 | 989 | 989 |

### Accounting convention

Following the [PaLM MFU convention](https://arxiv.org/abs/2204.02311),
estimate training work per target as `6 × active matrix weights + 12 × layers × width × sequence length`.
Count Q/K/V/output projections, router, top-k equal-sized routed experts,
shared experts and LM head. Exclude embedding lookups, normalization,
pointwise operations and optimizer work. Full-square attention is a reference
convention even when causal kernels skip masked entries. Each multiply-add
counts twice. This estimates useful model work, not hardware counter FLOPs
or GPU busy time. Do not use 2:4 structured sparsity peaks for MoE routing.

- Sum actual microbatch FLOPs, including short tails. Divide by interval
  seconds and 1e12 for achieved TFLOPS. MFU is 100 times this rate divided
  by aggregate reference TFLOPS. Use sums of work and time across intervals.
- Compute USD per billion targets as `1e9 × GPUs × USD/hour/GPU ÷ (3600 × aggregate tokens/sec)`.
  Training intervals exclude validation, sample generation and checkpoint
  writes. The precision report excludes the first five updates for steady
  state and separately times each training process including startup and
  its temporary checkpoint. `wall_cost_per_billion_usd` extrapolates that
  short-run overhead. Neither estimate includes storage or idle rental time.

## Training metrics

Basic logging is enabled by default. Use `--log-every 10` to report every
ten updates or `--log-every 1` for a short Colab test. The trainer also
reports partial intervals at checkpoint boundaries. Use `--metrics off`
to disable periodic summaries and metrics files for comparison runs.

Each active training session creates a separate `training-<session>.jsonl`
under `ROOT/metrics` with `--storage-root`, or `metrics/<run>` otherwise.
Override either with `--metrics-dir PATH`. Resuming an already completed
run performs no training and creates no file. Checkpoint rotation leaves
metrics untouched. Use the session ID and resumed_after field to distinguish
replayed steps after an interruption.

Each row contains token-weighted mean loss, mean gradient norm before
clipping, last learning rate, step, shard, interval and cumulative target
counts, tokens/sec and mean milliseconds per step. Time includes data loading
and the reporting transfer, excluding checkpoint writes. CPU process RSS
is in bytes when psutil is installed, otherwise null. CUDA adds allocated,
reserved and peak allocated bytes since process start. GPU statistics
are allocator snapshots, not total device usage.

A bounded writer thread flushes JSONL every 30 seconds, at checkpoint
boundaries and on normal exit. If storage cannot keep up, a warning reports
dropped rows. A crash can lose the last buffered rows. Device summaries
transfer once per interval. GPU overhead has not yet been benchmarked.
The Colab notebook displays the latest log before unmounting Drive.

## Training options

| Flag | Default | Purpose |
|---|---|---|
| `--storage-root` | omitted | Use sequential shards in ROOT/data and three checkpoints in ROOT/checkpoints. |
| `--preset` | `500m` | Select `500m`, `1b` or `10b`. |
| `--device` | `auto` | Prefer CUDA when detected. Specify `cpu` or `cuda` explicitly to override. |
| `--steps` | 1 | Number of optimizer updates. |
| `--batch-size` | 1 | Token windows per microbatch. |
| `--grad-accum-steps` | 1 | Microbatches per optimizer update, capped at each shard boundary. |
| `--eval-every` | 0 | Evaluate every N updates and at the end when enabled. |
| `--eval-batches` | 20 | Maximum validation batches per evaluation. |
| `--sample-every` | 0 | Generate fixed-prompt samples every N updates and at the end when enabled. |
| `--seq-len` | 8 | Input tokens per window, from 1 to 4,096. |
| `--optimizer` | `sgd` | Choose `adamw` for adaptive updates. |
| `--lr` | 0.01 SGD / 0.0003 AdamW | Peak learning rate. |
| `--weight-decay` | 0 SGD / 0.1 AdamW | AdamW excludes normalization scales and biases. |
| `--scheduler` | constant SGD / cosine AdamW | Both support linear warmup. |
| `--warmup-steps` | 10% of steps rounded down for cosine, otherwise 0 | Must be less than total steps. |
| `--min-lr` | 10% of peak | Final cosine rate, from zero to peak. |
| `--tokens` | omitted | Path to a flat `torch.long` tensor. Omit for synthetic inputs. |
| `--inspect` | off | Count parameters and exit. |

The preparation script streams [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
and uses only the Llama 3.2 tokenizer. It inserts BOS (128000) and EOS
(128001) around nonempty documents. The token limit may truncate the last
document. To prepare more tokens, use a new filename, for example
`python prepare_data.py --limit 1000000 --output fineweb-edu-1m.pt`.

With `--tokens`, the trainer samples random contiguous windows of length `seq_len + 1`.
Targets are shifted one token forward. Each step computes cross-entropy,
clips gradient norm to 1.0, applies the optimizer and updates the routing biases.
Short runs check that loss stays finite. A few random windows cannot establish
a learning trend.

### AdamW with linear warmup and cosine decay

For Colab, run this after the data and device checks above. Check free RAM
or VRAM first. For a terminal, remove the leading `!`, replace `{device}`
with `cpu` or `cuda`, and use your local token filename.

```python
!python train.py --preset 500m --device {device} --tokens fineweb-edu2.pt --steps 100 --seq-len 16 --optimizer adamw --lr 3e-4 --weight-decay 0.1 --scheduler cosine --warmup-steps 10 --min-lr 3e-5
```

The logged LR is the rate used for that update. In this example it starts
at 0.00003, reaches 0.0003 on step 10 and returns to 0.00003 on step 100.
A single-step run uses the peak rate. AdamW uses betas (0.9, 0.95), FP32
weights and moments, and BF16 autocast on compatible CUDA devices.
Allow roughly **8 GB for 500m**, **16 GB for 1b** or **160 GB for 10b** for weights, full
gradients and moments, plus activations and runtime memory. Use the default
BF16 SGD on smaller machines. The 80 GB GPU example above applies to SGD only.

## Checkpoints

By default training saves locally every 100 steps and at the end of a run
or planned pause. The newest three completed directories are retained per
run. Allow free space for a fourth copy during a save. No cloud account is
needed. Local Colab files disappear when the temporary runtime is deleted.

```text
checkpoints/500m-sgd/
  checkpoint-20261229T150000000000Z-step-000000100/
    state.ckpt
    COMPLETE
```

- Default folders use the preset and optimizer, with a separate `-synthetic`
  suffix for random inputs. Use `--checkpoint-dir checkpoints/experiment2`
  for an independent history. Use only one writer per directory.
- If no checkpoint exists, training starts at step 1. Otherwise it automatically
  selects the newest completed save by UTC timestamp, verifies its SHA-256
  checksum and falls back to an older copy on checksum failure. An incompatible
  configuration or an entirely damaged history stops the run.
- `--resume path/to/state.ckpt` selects an explicit file instead. A completed
  directory also works. New saves go to the configured output history.
- `-fresh` or `--fresh` bypasses loading. New saves still rotate the same
  three slots. Use a new directory to preserve the previous experiment.
- For compatibility, `--checkpoint path/to/run.ckpt` selects a single rolling
  file for loading and saving, without three-copy rotation. `--mirror` uses
  this separate mode and defaults to `checkpoints/latest.ckpt`.

### Local pause and resume

Run the first command to pause at update 25 of a planned 100. The second
continues from the saved step through 100. Adjust the token filename as needed.

```bash
python train.py --device cpu --tokens fineweb-edu.pt --steps 100 --stop-after 25 --save-every 10
python train.py --device cpu --tokens fineweb-edu.pt --steps 100 --save-every 10
```

Keep the same total steps (constant LR schedules also allow an increase),
device type, model, batch size, sequence length,
optimizer, schedule settings and token contents. For AdamW add `--optimizer adamw`
to both commands. The checkpoint contains model weights, routing biases,
optimizer and scheduler state, step number and PyTorch random states.
It stores a digest of the token IDs. Back up the token file separately.
Only load trusted checkpoints. A completed run exits when resumed.

### Microsoft OneDrive

**Windows desktop** — Confirm that the OneDrive account shown in File Explorer
has the intended storage quota. In PowerShell, with OneDrive running:

```powershell
if (-not $env:OneDrive) { throw "Sign in to OneDrive first" }
$run = Join-Path $env:OneDrive "DakshAI\run1"
New-Item -ItemType Directory -Force -Path $run
python train.py --device cpu --tokens fineweb-edu.pt --steps 100 --seq-len 16 --save-every 25 --checkpoint checkpoints/run1.ckpt --mirror "$run\latest.ckpt"
```

Append `--resume "$run\latest.ckpt"` to resume from the synced folder.
The mirror message confirms the local copy. Check OneDrive sync status before
shutting down. If the quota belongs to a different account, set $run to its
actual synced folder. Keep a separate copy of the original token file.

**Colab and RunPod** — Use [rclone OneDrive](https://rclone.org/onedrive/)
with a remote named exactly `onedrive`. On a trusted desktop, install rclone,
run `rclone config --config dakshai-rclone.conf` outside the repository,
create a OneDrive remote and authorize the correct Microsoft account.
Keep this dedicated configuration private. It contains credentials.
In Colab install rclone with `!apt-get -qq install -y rclone` and upload
the configuration into the private runtime at `/content/dakshai-rclone.conf`.
Use only trusted notebooks. Never print the file, commit it or share it.

```python
%env RCLONE_CONFIG=/content/dakshai-rclone.conf
!rclone about onedrive:
```

Verify the quota before training. After the Colab data and device checks:

```python
!python train.py --device {device} --tokens fineweb-edu2.pt --steps 100 --seq-len 16 --save-every 25 --checkpoint checkpoints/run1.ckpt --mirror onedrive:DakshAI/run1/latest.ckpt
```

Append `--resume onedrive:DakshAI/run1/latest.ckpt` to read the last uploaded
step. Restore the same token file and rclone configuration after a runtime
reset. RunPod uses the same remote syntax with rclone configured in the
terminal. Downloads need temporary disk space. Avoid multiple writers
to one remote path. Monitor OneDrive version history and available storage.

### Google Drive for Colab

After cells 1–3, mount Drive and preserve the token file once per experiment.
Use a new run folder for each experiment.

```python
from google.colab import drive
from pathlib import Path
import shutil
drive.mount("/content/drive")
run = Path("/content/drive/MyDrive/DakshAI/run1")
run.mkdir(parents=True, exist_ok=True)
if not (run / "tokens.pt").exists():
    shutil.copyfile("fineweb-edu2.pt", run / "tokens.pt")
```

```python
!python train.py --device {device} --tokens fineweb-edu2.pt --steps 100 --seq-len 16 --save-every 25 --checkpoint checkpoints/run1.ckpt --mirror {run}/latest.ckpt
```

After a runtime reset, run cell 1, remount Drive using the mount cell above,
then restore the tokens, run cell 3 to select the same device and resume.

```python
shutil.copyfile(run / "tokens.pt", "fineweb-edu2.pt")
```

```python
!python train.py --device {device} --tokens fineweb-edu2.pt --steps 100 --seq-len 16 --save-every 25 --checkpoint checkpoints/run1.ckpt --mirror {run}/latest.ckpt --resume {run}/latest.ckpt
```

### Amazon S3 for multiple machines

Install `python -m pip install boto3` and configure an AWS role or profile
with read and write access to a private checkpoint prefix. For multipart
cleanup allow AbortMultipartUpload. Replace the Drive mirror filename with
`s3://YOUR-BUCKET/dakshai/run1/latest.ckpt` in both --mirror and --resume.
Keep --checkpoint on local disk. S3 restores download to temporary storage.
Use a unique object key per run. Consider bucket versioning with a lifecycle
rule to expire old versions. Storage and transfer charges may apply.

Mirroring is synchronous. Wait for **Mirrored step** before closing the
runtime. On a mirror failure the local save remains available and training
continues with a warning. Resume from the newest successful copy. A mounted
folder must already exist. Remote copies replace the named destination.
Allow space for the previous file and the temporary replacement. A 500m
checkpoint is about 1 GB with SGD or up to 6 GB with AdamW. For 10b the
corresponding estimates are 20 GB and 120 GB.

## Troubleshooting

| Symptom | Action |
|---|---|
| Missing `train.py` | Check your working directory and use the ZIP workflow if the remote branch lacks the scripts. |
| Hugging Face 401 or 403 | Verify access to the tokenizer repository and sign in with the approved account. |
| `FileExistsError` during preparation | Reuse the existing token file or choose a new `--output` path. |
| No available attention kernel | Update both train.py and model/attention.py. Check that PyTorch math SDPA is enabled on older GPUs. |
| Out of memory | Start with batch size 1 and sequence length 8. If weights alone exceed memory, choose 500m or use `--inspect`. |
| Invalid token tensor | Use at least `seq_len + 1` IDs in the range 0–128255, stored as a one-dimensional `torch.long` tensor. |

## Architecture

```text
Token IDs → Embedding → Transformer blocks × N → RMSNorm → LM head → Logits

Each block
  x = x + Attention(RMSNorm(x))
  x = x + MoE(RMSNorm(x))
```

- **Attention** uses causal grouped-query attention, 64 dimensions per head,
  rotary embeddings with theta 500,000 and a 4,096-token context.
- **Normalization** uses pre-layer RMSNorm with epsilon 1e-5.
- **MoE** selects two of 16 routed SwiGLU experts per token and always runs
  one shared SwiGLU expert. Selection uses a balancing bias. The selected
  logits determine the mixture weights before bias. Each optimizer step
  adjusts the bias at a default rate of 0.001.
- **Source files** — `model/lm.py` defines presets and the language model,
  `model/transformer.py` stacks blocks, and `model/attention.py`,
  `model/moe.py` and `model/feedforward.py` implement the sublayers.

### Planned distributed experiments

The proposed layout uses two nodes with four GPUs each. Within a node,
expert parallelism would place four routed experts per GPU and use NVLink
for all-to-all token exchange. Across nodes, FSDP2 would shard state between
matching GPU ranks, such as GPU 0 and GPU 4. Future tests would measure
communication overlap, memory use and throughput. The current trainer
does not implement DeviceMesh, DTensor, FSDP2 or multi-GPU dispatch.
