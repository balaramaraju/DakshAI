# DakshAI — 10B Distributed MoE Systems & Scaling Lab

**DakshAI** is a 10.2B-parameter (~2.85B active) text-only Mixture-of-Experts (MoE) LLM built from scratch in **pure PyTorch (`FSDP2` + `DTensor` + `FlashAttention-2`)**. 

Rather than chasing frontier benchmark scores, DakshAI is engineered as a **distributed AI systems laboratory**: it forces real multi-node VRAM limits, intra-node `All-to-All` token routing, communication-computation overlap, and profiling telemetry so that hardware sizing, MFU, and training costs for **100B–500B+ parameter models** can be accurately extrapolated from empirical measurements.

---

## 1. Architecture Specifications

DakshAI pairs a standard **Llama-3 dense backbone** with a **DeepSeek-style Fine-Grained MoE** layer (16 routed experts + 1 always-on shared expert).

| Component | Specification | Systems & Scaling Rationale |
| :--- | :--- | :--- |
| **Total / Active Parameters** | **~10.2B** total / **~2.85B** active | Forces multi-GPU sharding (~163 GB static mixed-precision state) while keeping per-token FLOPs low for fast iteration. |
| **Layers / Hidden Dim** | `28` layers / `d_model = 2,048` | Deep enough to profile per-layer activation memory and `All-to-All` latency; clean power-of-2 Tensor Core alignment. |
| **Attention** | GQA (`32` Q heads, `8` KV heads, `head_dim = 64`) | Standard 4:1 KV-head compression; uses RoPE (`theta = 500,000`) and `RMSNorm` (`eps = 1e-5`). |
| **Attention Kernel** | **FlashAttention-2** (`SDPBackend.FLASH_ATTENTION`) | Enforces explicit FlashAttention kernel selection to prevent silent fallbacks and maximize HBM bandwidth efficiency. |
| **Routed Experts** | `16` experts/layer (`Top-2`, SwiGLU `d_ff = 2,048`) | Divides cleanly across `EP=4` (4 experts/GPU) and `EP=8` (2 experts/GPU) while keeping GEMM shapes compute-bound. |
| **Shared Expert** | `1` always-on expert/layer (SwiGLU `d_ff = 4,096`) | Provides a local compute stream to overlap with async `All-to-All` dispatch over NVLink. |
| **Load Balancing** | Auxiliary-Loss-Free Dynamic Bias (`lr = 1e-3`) | Adjusts non-learned router bias post-step to balance `All-to-All` token splits without distorting task gradients. |
| **Context / Vocabulary** | `4,096` max seq len / `128,256` vocab | Llama-3 tokenizer alignment (divisible by 128 for efficient embedding/LM-head GEMMs). |

---

## 2. Multi-Node 2D Parallelism Topology

DakshAI maps logical parallelism directly onto physical network tiers using PyTorch `DeviceMesh`: **Expert Parallelism (`EP`)** stays strictly inside the high-bandwidth intra-node NVLink domain, while **FSDP2 (`fully_shard`)** shards weights and optimizer states across the slower inter-node network (EFA / InfiniBand / RoCE).

### Reference Layout: 2 Nodes × 4 GPUs (8 × 80GB GPUs)

```text
Node 0 (NVLink Domain): [ GPU 0 | GPU 1 | GPU 2 | GPU 3 ]  ──► EP Group 0 (4 experts/GPU)
                           │       │       │       │
                    Inter-Node Network (EFA / InfiniBand / RoCE)
                           │       │       │       │
Node 1 (NVLink Domain): [ GPU 4 | GPU 5 | GPU 6 | GPU 7 ]  ──► EP Group 1 (4 experts/GPU)
                           ▲
                           └── FSDP2 Data-Parallel Group (e.g., GPU 0 & GPU 4)
