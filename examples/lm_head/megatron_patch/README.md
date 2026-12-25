# Megatron-LM Reference Integration Modules

This directory contains the reference kernel and online-monitor modules used for the paper's 9B MoE and dense Megatron-LM (`core_r0.17.0` / `v0.17.2`) training runs. They are isolated here to keep the core `incoherent_feedback` PyTorch package completely zero-dependency.

> **Attribution & License:** These integration hooks were developed on top of NVIDIA Megatron-LM (`v0.17.2`, BSD-3-Clause). Upstream copyright notices are preserved in the file headers. To inspect or run the full legacy Megatron-LM fork tree, check out git tag `v1.1-checkpoints`.

## Files

| File | Megatron-LM Target Path | Purpose |
|---|---|---|
| `hadamard.py` | `megatron/core/transformer/hadamard.py` | Exact Paley-I × Sylvester Kronecker Hadamard builder & `HadamardRotator` (`dense` / `fast` / `fast_triton`) |
| `hadamard_triton.py` | `megatron/core/transformer/hadamard_triton.py` | Fused register-level FWHT + `tl.dot` Triton forward/backward kernels (`d = 1280 = 20 × 64`) |
| `lm_head_grad_monitor.py` | `megatron/core/models/common/language_module/lm_head_grad_monitor.py` | Read-only online LM-head Term-A / Term-B & head-vs-residual basis share monitor |
| `activation_monitor.py` | `megatron/core/transformer/activation_monitor.py` | Read-only per-layer residual-stream channel-concentration monitor |

## CLI Flags Used in `examples/lm_head/train_gpt_hadasmooth.sh`

### Core Boundary Decoupling
- `--hadamard-lm-head`: insert fixed orthonormal Hadamard rotation `H` between final LayerNorm and `output_layer` (main head, MTP heads, and spec-decode MTP). Fold offline via `W_deploy = W @ H`.
- `--hadamard-transform-impl {dense,fast,fast_triton}`: backend implementing the identical mathematical operator `H`.
- `--hadamard-embedding`: Symmetric Dual-Hadamard Tying for tied input embeddings (`x @ H` before positional/token-type addition).
- `--freeze-final-layernorm`: freeze `decoder.final_layernorm.weight` (`γ ≡ 1`).

### Mechanistic Ablations & Online Monitors
- `--lm-head-hidden-detach`: Link-1 cut (training-only mean-detached head call, exact forward and `∂L/∂h`, Term B only on `∂L/∂W`).
- `--lm-head-intercept-decoupled` + `--lm-head-vocab-bias`: intercept-decoupled head with trainable per-vocabulary bias (excluded from weight decay).
- `--freeze-lm-head {none,init,random}`: sufficiency probes (F1 / F2).
- `--lm-head-grad-monitor`, `--activation-stats-monitor`: read-only TensorBoard monitors.
