# DakshAI

DakshAI trains a decoder-only mixture-of-experts (MoE) language model from
scratch in PyTorch. Start with **500m** to test the pipeline on a CPU or one GPU.
Use **10b** to inspect the larger architecture or test it on a high-memory GPU.

[Local setup](#local-setup) · [Google Colab](#google-colab) · [RunPod](#runpod) · [Training options](#training-options) · [Architecture](#architecture)

**Current scope** — One process on one device. Each run initializes fresh weights.
The loop reports training loss and step time. It does not save checkpoints,
resume training, or distribute layers across GPUs. Use short runs to verify
your setup before spending GPU time.

| Preset | Parameters | Layers | Width | Query / KV heads | Routed / shared expert width |
|---|---:|---:|---:|---:|---:|
| `500m` | 497,051,904 | 9 | 768 | 12 / 3 | 768 / 1,536 |
| `10b` | 9,980,332,032 | 28 | 2,048 | 32 / 8 | 3,072 / 4,096 |

Both presets use the same 128,256-token vocabulary. Counts include separate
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

Expect two lines with finite loss and elapsed seconds. Without `--tokens`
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

## Package the project for cloud runs

If the current scripts are only available locally, run this command **from the
project root** after preparing the token file. It creates a portable archive
with relative paths and the small training sample. It excludes the virtual
environment, Git history, Hugging Face credentials and model weights.

```bash
python -m zipfile -c DakshAI.zip train.py prepare_data.py model tests README.md LICENSE fineweb-edu.pt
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

The current CUDA path requires native BF16 and FlashAttention. A Tesla T4
uses the CPU path automatically in this cell. [GPU availability varies](https://research.google.com/colaboratory/faq.html?hl=en).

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
    if torch.cuda.is_bf16_supported(including_emulation=False):
        try:
            layer = Attention(768, 12, 3).to("cuda", dtype=torch.bfloat16)
            layer(torch.randn(1, 8, 768, device="cuda", dtype=torch.bfloat16)).sum().backward()
            device = "cuda"
            del layer
        except RuntimeError as error:
            print("GPU check failed", error)
print("Training device", device)
```

### Cell 4 — Run five training steps

```python
!python train.py --preset 500m --device {device} --tokens fineweb-edu2.pt --steps 5 --seq-len 16 --batch-size 1
```

Look for five finite losses and step times. This configuration completed on
Colab CPU with 50,000 tokens. Each invocation starts from fresh weights.
Pulling the latest code does not resume training.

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
The 10b model needs about **40 GB** for BF16 weights and full gradients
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

## Training options

| Flag | Default | Purpose |
|---|---|---|
| `--preset` | `500m` | Select `500m` or `10b`. |
| `--device` | `auto` | Prefer CUDA when detected. Specify `cpu` or `cuda` explicitly to override. |
| `--steps` | 1 | Number of optimizer updates. |
| `--batch-size` | 1 | Independent token windows per update. |
| `--seq-len` | 8 | Input tokens per window, from 1 to 4,096. |
| `--lr` | 0.01 | SGD learning rate. |
| `--tokens` | omitted | Path to a flat `torch.long` tensor. Omit for synthetic inputs. |
| `--inspect` | off | Count parameters and exit. |

The preparation script streams [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
and uses only the Llama 3.2 tokenizer. It inserts BOS (128000) and EOS
(128001) around nonempty documents. The token limit may truncate the last
document. To prepare more tokens, use a new filename, for example
`python prepare_data.py --limit 1000000 --output fineweb-edu-1m.pt`.

The trainer samples random contiguous windows of length `seq_len + 1`.
Targets are shifted one token forward. Each step computes cross-entropy,
clips gradient norm to 1.0, applies BF16 SGD and updates the routing biases.
Short runs check that loss stays finite. A few random windows cannot establish
a learning trend.

## Troubleshooting

| Symptom | Action |
|---|---|
| Missing `train.py` | Check your working directory and use the ZIP workflow if the remote branch lacks the scripts. |
| Hugging Face 401 or 403 | Verify access to the tokenizer repository and sign in with the approved account. |
| `FileExistsError` during preparation | Reuse the existing token file or choose a new `--output` path. |
| No available attention kernel | CUDA explicitly requires FlashAttention with BF16 and grouped queries. Try `--device cpu --preset 500m` or switch GPU/runtime. |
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
