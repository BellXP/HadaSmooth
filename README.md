# Incoherent Feedback: Decoupling Common-Mode Gradients at Softmax Boundaries

[![arXiv](https://img.shields.io/badge/arXiv-2612.31016-b31b1b.svg)](https://arxiv.org/abs/2612.31016)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-18%20Checkpoints-FFD21E.svg?logo=huggingface&logoColor=000)](https://huggingface.co/BellXP/IncoherentFeedback)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=fff)](pyproject.toml)

Official PyTorch library, standalone model loaders, and reproducibility suite for **Incoherent Feedback: Decoupling Common-Mode Gradients at Softmax Boundaries** (Peng Xu, Jiacheng Sun; [arXiv:2612.31016](https://arxiv.org/abs/2612.31016)).

![Unified Common-Mode Gradient Law](assets/fig_mechanism_schematic.png)

At any Softmax projection boundary `z = W h` trained with coordinate-wise AdamW, the token-shared activation mean `μ = E[h]` injects a rank-1 common-mode row gradient `G_A = δ̄ μᵀ` that couples back into the residual trunk. **`incoherent-feedback`** provides two zero-dependency, **exact offline-foldable** PyTorch decouplings with **zero extra parameters** and **+0.0% inference latency**:

- **HadaSmooth (`HadaSmoothLinear`, `DualHadamardEmbedding`)**: inserts a fixed orthonormal Paley-I × Sylvester Hadamard rotation `H ∈ O(d)` before the LM head (and `Hᵀ` after tied input embeddings), folding offline into `W_deploy ← W H`.
- **Router EMA Centering (`RouterEMACentering`)**: subtracts an FP64 dynamic-warmup EMA activation mean strictly before **shift-invariant Softmax MoE routers**, folding offline into a static pre-gating bias `b_fold ← b_orig − W_r μ_corr`.

---

## Key Findings

- **9B MoE (134.2B tokens, mHC + MLA):** HadaSmooth reduces late-layer top-1 channel energy share by **54×** (`0.2837 → 0.00526`; **207×** with frozen final γ) and peak residual magnitude by **8.5×** (`84.8 → 9.97`). On 8-task zero-shot `lm-evaluation-harness`, HadaSmooth gains **+8.5 pp** at zero inference overhead (`W_deploy ← W H` folded: `51.28% → 59.78%` native `res_int8`, `47.04% → 55.54%` W8A4) and **+10.2 pp** when paired with matched online Hadamard rotations (`fc2` online `H`: `47.93% → 58.12%` W8A4). With folded SmoothQuant, static W8A8 reaches **60.56%** (`+10.86 pp` over Baseline `49.70%`), beating 215-op full online rotations (`59.73%`) at **0.0%** L20X latency overhead.
- **3B-A0.5B Standard MoE Dichotomy (15 arms, 10.0B tokens/arm):** EMA centering cuts No-Aux Softmax router Term A by **836×** and eliminates dead experts (`4.8% → 0.0%`), and compounds with HadaSmooth on Switch Softmax+Aux (`2.2757 → 2.2699` Val CE, `0.0%` dead experts, `47.22%` Avg8 BF16). By contrast, on non-shift-invariant **Sigmoid+ALF** routers, centering strips the negative sparsity anchor and causes **59.7%** rank-1 row collapse (`+0.0164` nat regression), while **HadaSmooth alone** achieves the best 3B score (`2.2595` Val CE, `47.92%` Avg8 BF16).
- **Attention Boundary Self-Decoupling (FP64 probes):** Unrotated causal attention keys (`W_K^NoPE` in 163M GPT-2 and `W_UK` in 9B MLA) self-cancel Term A down to `5.28×10⁻¹³` and `4.19×10⁻⁷` without any intervention, whereas RoPE keys (`11.46%`–`23.04%`), queries, and values break cancellation.

![3B-A0.5B MoE Router Dichotomy](assets/fig_3b_moe_dichotomy.png)

---

## 30-Second Quickstart

### 1. Install the Core Package

```bash
pip install git+https://github.com/BellXP/IncoherentFeedback.git
# Or from a local clone:
git clone https://github.com/BellXP/IncoherentFeedback.git
cd IncoherentFeedback
pip install --no-deps -e .
```

Requires only Python ≥ 3.9 and `torch >= 2.0` (`[hub]`, `[figures]`, and `[test]` extras are optional).

### 2. Drop-In Boundary Decoupling in PyTorch

```python
from incoherent_feedback import (
    DualHadamardEmbedding,
    HadaSmoothLinear,
    RouterEMACentering,
    apply_hadasmooth,
    fold_hadamard_weights,
)

# (a) LM head & tied input embeddings (HadaSmooth)
model = apply_hadasmooth(model)          # auto-detects tied vs. untied embeddings
# ... pretrain or fine-tune ...
model = fold_hadamard_weights(model)     # offline W_deploy <- W @ H; zero runtime ops

# (b) Shift-invariant Softmax MoE router ONLY (do NOT apply to Sigmoid+ALF)
centering = RouterEMACentering(hidden_size=1024, beta_max=0.99, warmup_offset=5.0)
logits = router_linear(centering(hidden_states))
centering.step()                                        # once per optimizer step
folded_router = centering.fold_to_linear(router_linear) # b_fold = b_orig - W_r @ mu_corr
```

### 3. Download & Run Pretrained Checkpoints

All **18 checkpoints** (3 × 9B + 15 × 3B-A0.5B, ~131 GB total) live at **[BellXP/IncoherentFeedback](https://huggingface.co/BellXP/IncoherentFeedback)**. Always use `allow_patterns` to download a single arm:

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from models.modeling_mhc_moe import MHCMoEForCausalLM

path = snapshot_download(
    repo_id="BellXP/IncoherentFeedback",
    allow_patterns=["9B-hadasmooth/*"],
)
tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3", trust_remote_code=True)
model = MHCMoEForCausalLM.from_pretrained(
    path, subfolder="9B-hadasmooth", device="cuda", dtype=torch.bfloat16, fold_hadamard=True
)
ids = torch.tensor([tok.encode("Incoherent feedback at softmax boundaries")], device="cuda")
print(tok.decode(model.generate(ids, max_new_tokens=48)[0].tolist()))
```

For any 3B-A0.5B arm, import `StandardMoE3BForCausalLM` from `models/modeling_3b_moe.py` with `subfolder="3B-moe/<arm>"` and `fold_router_ema=True` (see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for CLI commands).

---

## Model Zoo (`BellXP/IncoherentFeedback`)

### 9B mHC + MLA MoE Suite (134.2B tokens, 8.02B total / 1.24B active)

| Subfolder | Description | L24 Top-1 Share | Static W8A8 Avg8 |
|---|---|---:|---:|
| `9B-baseline` | Muon-trunk + AdamW-head baseline | 0.28369 | 49.70% |
| `9B-hadasmooth` | HadaSmooth (raw W; call `fold_hadamard()`) | 0.00526 | 60.45% |
| `9B-hadasmooth-frozen-gamma` | HadaSmooth + frozen final γ (raw W; call `fold_hadamard()`) | 0.00137 | 60.56% |

Static W8A8 averages 8 zero-shot tasks; baseline row is native plain quantization while both HadaSmooth rows include folded SmoothQuant at zero runtime Hadamard ops. Full 41-row matrix and matched `fc2` online-H table are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### 3B-A0.5B Standard MoE Suite (15 Arms, 10.0B FineWeb-Edu tokens/arm)

| Subfolder (`3B-moe/<arm>`) | Routing Regime | Method | Val CE | Dead % |
|---|---|---|---:|---:|
| `noaux-baseline` | No-Aux Softmax | Baseline | 2.2670 | 4.79% |
| `noaux-learnable-bias` | No-Aux Softmax | Learnable bias | 2.2676 | 5.18% |
| `noaux-router-hadamard` | No-Aux Softmax | Router H | 2.2672 | 3.91% |
| `noaux-batchmean-oracle` | No-Aux Softmax | Batch-mean oracle | 2.2696 | 0.10% |
| `noaux-router-ema` | No-Aux Softmax | Router EMA | 2.2691 | 0.00% |
| `shared-noaux-baseline` | 1-Shared + Top-7 | Baseline | 2.2618 | 2.34% |
| `shared-noaux-router-ema` | 1-Shared + Top-7 | Router EMA | 2.2628 | 0.10% |
| `switch-baseline` | Switch Softmax+Aux | Baseline | 2.2757 | 0.00% |
| `switch-router-ema` | Switch Softmax+Aux | Router EMA | 2.2754 | 0.00% |
| `switch-hadasmooth` | Switch Softmax+Aux | HadaSmooth (pre-folded) | 2.2712 | 0.00% |
| `switch-hadasmooth-router-ema` | Switch Softmax+Aux | HadaSmooth + Router EMA | 2.2699 | 0.00% |
| `sigmoid-alf-baseline` | Sigmoid+ALF | Baseline | 2.2606 | 0.00% |
| `sigmoid-alf-hadasmooth` | Sigmoid+ALF | HadaSmooth (pre-folded) | 2.2595 | 0.00% |
| `sigmoid-alf-router-ema-pinned` | Sigmoid+ALF | Diagnostic only (collapse) | 2.2770 | 0.00% |
| `sigmoid-alf-hadasmooth-router-ema-pinned` | Sigmoid+ALF | Diagnostic only (collapse) | 2.2753 | 0.00% |

> **Diagnostic warning:** The two `*-pinned` subfolders are Proposition 2(iii) boundary-test checkpoints demonstrating that zero-mean EMA centering collapses non-shift-invariant Sigmoid+ALF routers (`59.7%`–`60.8%` rank-1 row share). Do **not** deploy them.

---

## Repository Structure

```text
IncoherentFeedback/
├── incoherent_feedback/          # Zero-dependency pure-PyTorch core package
│   ├── __init__.py               # Public exports (v2.0.0)
│   ├── lm_head.py                # HadaSmoothLinear, DualHadamardEmbedding, fwht, folding, RowAdam
│   └── router_ema.py             # RouterEMACentering (FP64 dynamic-warmup EMA + folding)
├── models/                       # Standalone pure-PyTorch checkpoint loaders
│   ├── modeling_mhc_moe.py       # 9B mHC + MLA MoE loader & Table 1 / Table 2 CLI
│   └── modeling_3b_moe.py        # 3B-A0.5B Standard MoE loader & fold-check CLI
├── examples/
│   ├── lm_head/                  # 3-link repro, eval_lm_harness, 163M & attention Term-A probes
│   │   └── megatron_patch/       # Reference Megatron-LM kernels & monitors (BSD-3 notice)
│   ├── moe_router/               # 15-arm 3B-A0.5B training, probing, and evaluation suite
│   └── paper_figures/            # All 7 paper figure scripts + bundled data/ & InterPlot TTFs
├── tests/
│   └── test_incoherent_feedback.py  # CPU-only unit tests for both modules
├── assets/                       # Hero figures rendered in README
├── docs/
│   └── EXPERIMENTS.md            # Full metric tables, latency benchmarks & reproduction guide
└── pyproject.toml                # Pure-Python wheel metadata (incoherent-feedback 2.0.0)
```

---

## Release History

- **`v2.0`** *(current `main`)*: Unified `incoherent-feedback` pure-PyTorch package, 15-arm 3B-A0.5B MoE suite, `models/` standalone loaders, all 7 publication figures, and updated repo name `BellXP/IncoherentFeedback`.
- **`v1.1-checkpoints`**: Standalone 9B MoE checkpoint loader and full legacy Megatron-LM `v0.17.2` fork tree.
- **`v1.0-arxiv`**: Initial arXiv release (`arXiv:2612.31016`, HadaSmooth LM-head rotation on Megatron-LM `v0.17.2`).

See **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** for full benchmark tables, L20X CUTLASS INT8 latency numbers, unit-test commands, and paper-figure regeneration.

---

## Citation

```bibtex
@article{xu2026incoherent,
  title={Incoherent Feedback: Decoupling Common-Mode Gradients at Softmax Boundaries},
  author={Xu, Peng and Sun, Jiacheng},
  journal={arXiv preprint arXiv:2612.31016},
  year={2026},
  url={https://arxiv.org/abs/2612.31016}
}
```
