"""Incoherent Feedback: Decoupling Common-Mode Gradients at Softmax Boundaries.

Standalone, zero-dependency PyTorch package providing:
  - LM-head & tied-embedding boundary decoupling (``lm_head``):
      ``HadaSmoothLinear``, ``DualHadamardEmbedding``, ``HadamardRotation``,
      ``fwht``, ``fold_hadamard_weights``, ``apply_hadasmooth``,
      ``build_hadamard_matrix``, ``hadamard_order_supported``,
      ``hadamard_transform_plan``, ``RowAdam``.
  - Softmax MoE router boundary decoupling (``router_ema``):
      ``RouterEMACentering``.
"""

from .lm_head import (
    DualHadamardEmbedding,
    HadaSmoothLinear,
    HadamardRotation,
    RowAdam,
    apply_hadasmooth,
    build_hadamard_matrix,
    fold_hadamard_weights,
    fwht,
    hadamard_order_supported,
    hadamard_transform_plan,
)
from .router_ema import RouterEMACentering

__version__ = "2.0.0"

__all__ = [
    "DualHadamardEmbedding",
    "HadaSmoothLinear",
    "HadamardRotation",
    "RouterEMACentering",
    "RowAdam",
    "__version__",
    "apply_hadasmooth",
    "build_hadamard_matrix",
    "fold_hadamard_weights",
    "fwht",
    "hadamard_order_supported",
    "hadamard_transform_plan",
]
