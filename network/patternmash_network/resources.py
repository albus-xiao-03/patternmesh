"""Parameter accounting and attention-cost estimates.

Attention runs over ``N = T * S`` tokens of one ``(b, v)`` pair, so its score
matrix has ``h * N**2`` entries per pair. These helpers *report* cost; nothing here pools,
prunes signals or otherwise changes the architecture to make a configuration fit.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .config import NetworkConfig

__all__ = [
    "attention_cost",
    "count_trainable_parameters",
    "expected_parameter_counts",
    "expected_parameter_shapes",
    "format_bytes",
]

_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}


def expected_parameter_counts(net: NetworkConfig) -> dict[str, int]:
    """General counts for parameter-free activations (specification section 6)."""
    s, t, p = net.signal, net.d_model, net.prediction.d_p
    fc = net.feature
    k, f, h, d_k = fc.k, fc.f, fc.h, fc.d_k
    c = fc.latent_width
    feature = s * f * (k + 1) + 2 * h * d_k * (f + 1) + c * (f + 1) + c * (c + 1)
    predictor = t * p * c + s * p * c + c + s * p
    return {"feature": feature, "predictor": predictor, "total": feature + predictor}


def expected_parameter_shapes(net: NetworkConfig) -> dict[str, tuple[int, ...]]:
    """Expected PyTorch parameter shapes keyed by the combined model's state-dict names."""
    s, t, p = net.signal, net.d_model, net.prediction.d_p
    fc = net.feature
    k, f, h, d_k, c = fc.k, fc.f, fc.h, fc.d_k, fc.latent_width
    return {
        "feature.conv.weight": (s * f, 1, k),
        "feature.conv.bias": (s * f,),
        "feature.W_q.weight": (h * d_k, f),
        "feature.W_q.bias": (h * d_k,),
        "feature.W_k.weight": (h * d_k, f),
        "feature.W_k.bias": (h * d_k,),
        "feature.W_v.weight": (c, f),
        "feature.W_v.bias": (c,),
        "feature.W_o.weight": (c, c),
        "feature.W_o.bias": (c,),
        "prediction.P_channel": (t, p, c),
        "prediction.B_channel": (s, p, c),
        "prediction.P_combine": (c,),
        "prediction.B_combine": (s, p),
    }


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(param.numel() for param in module.parameters() if param.requires_grad)


def format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    raise AssertionError  # pragma: no cover


def attention_cost(
    net: NetworkConfig,
    *,
    pairs: int,
    dtype: str | torch.dtype = "float32",
) -> dict[str, Any]:
    """Rough forward/training cost of the feature subnet for one execution chunk.

    ``pairs`` is the number of independent ``(b, v)`` pairs (timeline, version)
    executed together - ``version_chunk_size`` or the whole logical update. Each
    pair attends only over its own ``N = T * S`` tokens; the cost of a logical
    update is the per-pair cost times the number of executed pairs, whatever the
    chunking.
    """
    if isinstance(pairs, bool) or not isinstance(pairs, int) or pairs <= 0:
        raise ValueError(f"pairs must be a positive int, got {pairs!r}")
    name = str(dtype).replace("torch.", "")
    if name not in _DTYPE_BYTES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    nbytes = _DTYPE_BYTES[name]
    fc = net.feature
    s, t = net.signal, net.d_model
    n, c = net.N, net.C
    h, d_k, d_v, f, k = fc.h, fc.d_k, fc.d_v, fc.f, fc.k
    score_entries_per_pair = h * n * n
    flops_per_pair = {
        "conv": 2 * s * f * k * t,
        "qkv_projection": 2 * n * f * (2 * h * d_k + c),
        "attention_scores_QK": 2 * h * n * n * d_k,
        "attention_weighted_values": 2 * h * n * n * d_v,
        "output_projection": 2 * n * c * c,
    }
    forward_flops_pair = sum(flops_per_pair.values())
    score_bytes_pair = score_entries_per_pair * nbytes
    score_bytes = pairs * score_bytes_pair
    # The math backend keeps the score matrix and the softmax probabilities in the
    # forward pass (~2x); training additionally stores/derives gradients (~4x).
    est_forward = 2 * score_bytes
    est_training = 4 * score_bytes
    cpu_flash_possible = d_k == d_v
    return {
        "dtype": name,
        "pairs_per_chunk": pairs,
        "S": s,
        "T": t,
        "N_tokens": n,
        "C_latent": c,
        "heads": h,
        "score_entries_per_pair": score_entries_per_pair,
        "score_matrix_bytes_per_pair": score_bytes_pair,
        "score_matrix_bytes_per_chunk": score_bytes,
        "estimated_peak_attention_bytes_forward_math_backend": est_forward,
        "estimated_peak_attention_bytes_training_math_backend": est_training,
        "forward_flops_per_pair": forward_flops_pair,
        "forward_flops_per_chunk": pairs * forward_flops_pair,
        "training_flops_per_chunk_approx": 3 * pairs * forward_flops_pair,
        "flops_breakdown_per_pair": flops_per_pair,
        "sdpa_backend_note": (
            "d_k == d_v: PyTorch's CPU flash kernel can serve the Boolean key mask with O(N) memory; "
            "the math estimate is an upper bound"
            if cpu_flash_possible
            else "d_k != d_v: PyTorch's CPU flash kernel requires equal query/value widths, so SDPA uses the "
            "math backend, which materialises the h*N*N score matrix (estimate applies)"
        ),
        "human": {
            "score_matrix_per_pair": format_bytes(score_bytes_pair),
            "score_matrix_per_chunk": format_bytes(score_bytes),
            "forward_attention_peak_estimate": format_bytes(est_forward),
            "training_attention_peak_estimate": format_bytes(est_training),
            "forward_gflops_per_pair": round(forward_flops_pair / 1e9, 3),
            "forward_gflops_per_chunk": round(pairs * forward_flops_pair / 1e9, 3),
        },
    }
