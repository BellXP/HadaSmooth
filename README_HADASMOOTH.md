# HadaSmooth — Incoherent Feedback

Official reproduction codebase for:

> **Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining**
> Paper: [arXiv:2612.31016](https://arxiv.org/abs/2612.31016)
> Repository: <https://github.com/BellXP/HadaSmooth>
> Checkpoints: <https://huggingface.co/BellXP/HadaSmooth>

This repository is built cleanly on top of official **NVIDIA Megatron-LM `core_r0.17.0` (`v0.17.2`, commit `963bf3921`)**, adding only the modules required for **HadaSmooth**, the paper's three-link causal ablations, online gradient/channel monitors, a standalone PyTorch three-link reproduction (`HadaSmooth` + `RowAdam`), and publication figure scripts.

---

## 1. Method Overview (`HadaSmooth`)

In language models trained with Muon on trunk matrices and AdamW on the LM head (with or without explicit vocabulary bias), late-layer residual-stream **massive activations** arise from a three-link serial causal chain:

1. **Link 1 (Calibration-deficit injection):** the exact LM-head row-gradient decomposition `G`<sub>`j`</sub> `= (p̄`<sub>`j`</sub> `− f`<sub>`j`</sub>`) μ + Cov`<sub>`t`</sub>`(r`<sub>`j`</sub>`, h`<sub>`t`</sub>`)` injects a coherent Term A along the token-shared mean `μ`.
2. **Link 2 (Head-side `O(d)` symmetry breaking):** coordinate-wise AdamW on `output_layer.weight` (and trained 1-D `final_layernorm.weight` `γ`) breaks rotational equivariance and collapses `μ` onto a single head-basis axis.
3. **Link 3 (Basis alignment):** because the head and residual stream share the same coordinate basis, head-to-trunk feedback writes that axis back into the residual stream.

**HadaSmooth** cuts Link 3 by inserting a fixed, parameter-free normalized Hadamard rotation `H ∈ O(d)` strictly between the final LayerNorm and the LM head:

```math
h_{\mathrm{head}} = H h_{\mathrm{res}}, \qquad \ell = W h_{\mathrm{head}}.
```

- **Zero trainable parameters** (`state_dict()` keys unchanged; non-persistent buffers).
- **Exact zero-overhead inference folding**: fold `W`<sub>`deploy`</sub> `← W H` once at export time so inference is algebraically equivalent to a standard LM head.
- **Exact Kronecker factorization & fused Triton kernel**: supports powers of two, Paley type I (`q + 1`, prime `q ≡ 3 (mod 4)`), and multi-Paley Kronecker products across standard widths `768–8,192` (e.g., `H`<sub>`1280`</sub> `= H`<sub>`20`</sub> `⊗ H`<sub>`64`</sub> via `--hadamard-transform-impl fast_triton`, with automatic fallback to factorized FWHT `'fast'` on pure `2`<sup>`k`</sup>, multi-Paley, or `dense_order > 64` widths).

---

## 1b. Standalone PyTorch / HuggingFace Quickstart (`hadasmooth_torch.py`)

For pure PyTorch or HuggingFace models with **zero Megatron dependency**, [`examples/hadasmooth/hadasmooth_torch.py`](examples/hadasmooth/hadasmooth_torch.py) provides `apply_hadasmooth(model)` (automatically detecting tied vs. untied embeddings and applying `transpose=True` to tied input embeddings before positional addition) and `fold_hadasmooth(model)`:

```python
from hadasmooth_torch import apply_hadasmooth, fold_hadasmooth

model = apply_hadasmooth(model)   # wraps lm_head (and tied input embedding if tied)
# ... pretrain or fine-tune as usual ...
model = fold_hadasmooth(model)    # offline W_deploy <- W @ H; zero runtime overhead
```

---

## 2. Quickstart in Megatron-LM

Enable **HadaSmooth** on any `GPTModel` training run with two flags:

```bash
--hadamard-lm-head \
--hadamard-transform-impl fast_triton   # or 'fast' / 'dense' (all realize the exact same H)
```

Optional appendix extension (freezes `decoder.final_layernorm.weight` `γ ≡ 1` to also dissolve head-basis concentration):

```bash
--hadamard-lm-head \
--hadamard-transform-impl fast_triton \
--freeze-final-layernorm
```

A full, self-contained official Megatron-LM launch template (supporting `baseline`, `hadasmooth`, `hadasmooth_freezefinaln`, `detach`, `idh`, and `frozenhead_rand`) is provided at [`examples/hadasmooth/train_gpt_hadasmooth.sh`](examples/hadasmooth/train_gpt_hadasmooth.sh) *(note: the paper's 3-arm 9B 16k checkpoints—4-stream mHC + MLA + 128-expert MoE—are released at [BellXP/HadaSmooth](https://huggingface.co/BellXP/HadaSmooth) with a standalone pure-PyTorch loader in [`examples/hadasmooth/modeling_mhc_moe.py`](examples/hadasmooth/modeling_mhc_moe.py), whereas `train_gpt_hadasmooth.sh` provides the clean dense/MoE training reproduction on official Megatron-LM v0.17.2)*:

```bash
DRY_RUN=1 DATA_PATH=/tmp/data TOKENIZER_MODEL=gpt2 ARM=hadasmooth \
  bash examples/hadasmooth/train_gpt_hadasmooth.sh
```

### Inference Weight Folding

After training with `--hadamard-lm-head`, fold `H` directly into `output_layer.weight` so no runtime rotation is needed at inference:

```python
from megatron.core.transformer.hadamard import build_hadamard_matrix

H = build_hadamard_matrix(weight.shape[1], dtype=torch.float32).to(weight.device)
weight_folded = (weight.float() @ H).to(weight.dtype)  # (h @ H.T) @ W.T == h @ (W @ H).T
```

---

## 3. CLI Flags Summary

### Core Method (Tier 1)
| Flag | Default | Description |
|---|---|---|
| `--hadamard-lm-head` | `False` | **HadaSmooth**: fixed orthonormal Hadamard rotation between final LayerNorm and LM head (main head, MTP heads, and spec-decode MTP in `GPTModel`). Protected by asymmetric checkpoint basis checks. |
| `--hadamard-transform-impl` | `dense` | Backend: `dense` (`n × n` GEMM), `fast` (FWHT butterflies + tiny Paley GEMMs), or `fast_triton` (fused register-level FWHT + `tl.dot` Triton kernel for 1 dense atom `≤ 64` + 1 power-of-two atom; automatically falls back to `'fast'` on pure `2`<sup>`k`</sup>, multi-Paley, or `dense_order > 64`). |
| `--hadamard-embedding` | `False` | Symmetric Dual-Hadamard Tying in `LanguageModelEmbedding`: applies `HadamardRotator(..., transpose=True)` (`x @ H`) strictly on `word_embeddings(input_ids)` before positional/tokentype additions and dropout so tied weights fold into a single `W`<sub>`deploy`</sub> `= W H`. |
| `--freeze-final-layernorm` | `False` | Freeze `decoder.final_layernorm.weight` (`γ ≡ 1` from scratch or checkpoint value on resume) via `lr=0`, `wd_mult=0`, and forward-hook restoration under `overlap_param_gather`. |

### Mechanistic Ablations & Online Monitors (Tier 2)
| Flag | Default | Description |
|---|---|---|
| `--lm-head-hidden-detach` | `False` | **Link-1 cut (`detach-only`)**: training-only mean-detached head call (`h - sg(mu)` + `sg(mu) @ W.detach().T`); exact forward and `∂L/∂h`, Term B only on `∂L/∂W`. |
| `--lm-head-intercept-decoupled` | `False` | **IDH**: same mean-detached head call paired with `--lm-head-vocab-bias`. |
| `--lm-head-vocab-bias` | `False` | Add a trainable per-vocabulary bias vector to `output_layer` (automatically excluded from weight decay). |
| `--freeze-lm-head` | `none` | `none \| init \| random`: freeze `output_layer.weight` and `decoder.final_layernorm.weight` (`requires_grad=False`, excluded from optimizer/DDP) for F1 (`init` via `--lm-head-init-checkpoint`) and F2 (`random`) sufficiency probes. Includes the 3-D → 2-D GEMM fix in `LinearWithFrozenWeight.backward`. |
| `--lm-head-grad-monitor` | `False` | Read-only online LM-head gradient decomposition monitor (`lm monitor/grad/*`: Term A/B, head → trunk push, head-basis vs. residual-basis L1 top-1 share). Controlled by `--lm-head-grad-monitor-interval`, `--lm-head-grad-monitor-microbatches`, and optional `--lm-head-grad-monitor-counts` (`.counts.npy`) / `--lm-head-grad-monitor-counts-sha1`. |
| `--activation-stats-monitor` | `False` | Read-only per-layer residual-stream channel-concentration monitor (`activation/layer_output/layer_N/{top1_channel_energy_share, top5_channel_energy_share, mean_vector_energy_frac, abs_max, token_norm_*}`). Controlled by `--activation-stats-interval`. |

---

## 4. Standalone PyTorch Three-Link Reproduction (`RowAdam` + `HadaSmooth` + Tied Dual-Hadamard)

To verify the three-link causal framework in a few seconds on a single GPU (or CPU) without setting up distributed training, run [`examples/hadasmooth/minimal_three_link_repro.py`](examples/hadasmooth/minimal_three_link_repro.py):

```bash
python3 examples/hadasmooth/minimal_three_link_repro.py --steps 400 --d 128 --vocab 1024
```

This self-contained script also provides a reusable **`RowAdam`** PyTorch optimizer (strictly `O(d)`-equivariant row-pooled AdamW, verified to `< 10`<sup>`-10`</sup> in float64 unit tests), `detach_only_linear`, `fold_hadasmooth_weight`, and `ToyTrunkAndHead(..., tied_dual_hadamard=True)` implementing Symmetric Dual-Hadamard Tying (`x`<sub>`t`</sub><sup>`(0)`</sup> `= W`<sub>`t,:`</sub> `H`, `ℓ`<sub>`t`</sub> `= (h`<sub>`t`</sub> `H`<sup>`⊤`</sup>`) W`<sup>`⊤`</sup>, folding via `W`<sub>`deploy`</sub> `← W H`).

---

## 4b. Downstream `lm-evaluation-harness` & PTQ Evaluation

[`examples/hadasmooth/eval_lm_harness.py`](examples/hadasmooth/eval_lm_harness.py) evaluates any pretrained causal LM checkpoint across zero-shot `lm-evaluation-harness` tasks (`lambada_openai`, `arc_challenge`, `hellaswag`, etc.) in `bf16` and end-to-end simulated PTQ modes (`res_int8_pertensor`, `lin_w8a8_pertensor`, `lin_w8a8_pertensor_static`, `lin_w8a8_pertensor_had`, `lin_w8a4_pertoken`, `lin_fp8_pertensor`, `all_fp8_pertensor`, `lin_mxfp8_g32`), quantizing all trunk linears and `lm_head` while keeping input embeddings and MoE router gates in bf16, with exact offline weight folding (`--fold-hadamard`, `--tied-embeddings`) and optional `--online-hadamard` / `--static-calib-seqs`:

```bash
# Verify Kronecker Hadamard folding (untied & tied) and PTQ hooks on CPU:
python3 examples/hadasmooth/eval_lm_harness.py --self-test

# Evaluate a folded HadaSmooth checkpoint on zero-shot tasks:
python3 examples/hadasmooth/eval_lm_harness.py \
  --model /path/to/checkpoint \
  --fold-hadamard \
  --tasks lambada_openai,arc_challenge,hellaswag \
  --quant-modes bf16,res_int8_pertensor,lin_w8a8_pertensor,lin_w8a4_pertoken
```

---

## 4c. Loading the Released 9B 16k Checkpoints

All three matched 16k-step 9B MoE arms (`9B-baseline`, `9B-hadasmooth`, `9B-hadasmooth-frozen-gamma`; `8.02B` inference params across `603` tensors per arm) are hosted at [BellXP/HadaSmooth](https://huggingface.co/BellXP/HadaSmooth) and load directly with zero Megatron/TE dependency via [`examples/hadasmooth/modeling_mhc_moe.py`](examples/hadasmooth/modeling_mhc_moe.py):

```bash
# 1. Sanity generation (offline-folded W_deploy = W @ H, zero runtime Hadamard ops)
python3 examples/hadasmooth/modeling_mhc_moe.py --repo BellXP/HadaSmooth --subfolder 9B-hadasmooth --mode generate --fold-hadamard

# 2. Reproduce Table 1 L24 residual & head-basis channel concentration across all 3 arms
python3 examples/hadasmooth/modeling_mhc_moe.py --repo BellXP/HadaSmooth --subfolder all --mode table1

# 3. Reproduce Table 2 folded PTQ comparison (bf16 / res_int8_pertensor / lin_w8a8_pertensor / lin_w8a4_pertoken)
python3 examples/hadasmooth/modeling_mhc_moe.py --repo BellXP/HadaSmooth --subfolder all --mode table2
```

---

## 5. Reproducing Paper Figures

All 6 publication figures from the paper (`fig_mechanism_schematic`, `fig_9b_overview`, `fig_9b_monitor`, `fig_9b_depth`, `fig_9b_ptq`, and `fig_appendix_freeze_gamma`) can be regenerated at native `6.75in` two-column paper scale directly from the bundled JSON metrics in `examples/hadasmooth/analysis/data/` (including real-hardware NVIDIA L20X CUTLASS INT8 + Triton Hadamard measurements in `bench_9b_int8_latency.json`, with programmatic zero-overlap bounding-box verification):

```bash
python3 examples/hadasmooth/analysis/plot_paper_schematic.py
python3 examples/hadasmooth/analysis/plot_paper_curves.py
```

Figures are written to `examples/hadasmooth/analysis/figs/` (override with `HADASMOOTH_FIG_DIR=/path/to/out`).

---

## 6. Running Unit Tests

```bash
PYTHONPATH=. pytest -o addopts="" --noconftest \
  tests/unit_tests/test_hadamard_transform.py \
  tests/unit_tests/test_hadasmooth_torch.py \
  tests/unit_tests/transformer/test_hadamard_model_integration.py \
  tests/unit_tests/transformer/test_hadamard_triton.py \
  tests/unit_tests/tensor_parallel/test_linear_frozen_weight.py \
  tests/unit_tests/models/test_lm_head_grad_monitor.py \
  tests/unit_tests/transformer/test_head_link1_cuts.py \
  tests/unit_tests/training/test_freeze_lm_head.py \
  tests/unit_tests/transformer/test_activation_monitor_channel_stats.py \
  tests/unit_tests/test_hadasmooth_rowadam_repro.py
```

---

## 7. Repository Architecture & Code Map

- `megatron/core/transformer/hadamard.py` — Exact Paley-I × Sylvester Kronecker Hadamard builder & `HadamardRotator` (`dense` / `fast` / `fast_triton`)
- `megatron/core/transformer/hadamard_triton.py` — Fused register-level FWHT + `tl.dot` Triton forward/backward kernels
- `megatron/core/models/gpt/gpt_model.py` — `HadaSmooth` wiring (main + MTP + spec-decode), `_head_call` (Link-1 cuts), `lm_head_grad_monitor` hook
- `megatron/core/models/common/language_module/lm_head_grad_monitor.py` — Read-only online gradient-decomposition monitor
- `megatron/core/transformer/activation_monitor.py` — Read-only per-layer channel-concentration monitor
- `megatron/training/{arguments,checkpointing,training}.py` — CLI flags, asymmetric/symmetric checkpoint guards, `--freeze-final-layernorm`, and `--freeze-lm-head`
- `examples/hadasmooth/modeling_mhc_moe.py` — Standalone pure-PyTorch loader & Table 1 / Table 2 CLI for the released 3-arm 9B checkpoints (`BellXP/HadaSmooth`)
- `examples/hadasmooth/` — Standalone PyTorch three-link + `RowAdam` repro (`hadasmooth_torch.py`), Megatron launch template, and paper figure scripts

---

## 8. Citation

```bibtex
@article{xu2026incoherent,
  title={Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining},
  author={Xu, Peng and Sun, Jiacheng},
  journal={arXiv preprint arXiv:2612.31016},
  year={2026},
  url={https://arxiv.org/abs/2612.31016}
}
```
