"""Token layout helpers.

Tokens are time-major with the signal index varying fastest::

    n = t * S + s

``tokens_to_signal_time`` is the inverse view specified for the predictor:
``Z.reshape(B, V, T, S, C).permute(0, 1, 3, 2, 4)``. Reshaping directly from
``[B, V, N, C]`` to ``[B, V, S, T, C]`` would scramble the axes and is never done.
"""

from __future__ import annotations

import torch

__all__ = ["signal_time_to_tokens", "token_coordinates", "token_index", "tokens_to_signal_time"]


def token_index(t: int, s: int, signal: int) -> int:
    """Token position of history offset ``t`` and signal ``s``."""
    return t * signal + s


def token_coordinates(n: int, signal: int) -> tuple[int, int]:
    """Inverse of :func:`token_index`: ``(t, s)`` of token ``n``."""
    return divmod(n, signal)


def tokens_to_signal_time(z: torch.Tensor, signal: int, d_model: int) -> torch.Tensor:
    """``[B, V, N, C]`` -> ``[B, V, S, T, C]`` (a view-based permutation, no data change)."""
    if z.ndim != 4 or z.shape[2] != signal * d_model:
        raise ValueError(f"expected [B, V, N={signal * d_model}, C], got {tuple(z.shape)}")
    b, v, _, c = z.shape
    return z.reshape(b, v, d_model, signal, c).permute(0, 1, 3, 2, 4)


def signal_time_to_tokens(a: torch.Tensor) -> torch.Tensor:
    """``[B, V, S, T, C]`` -> ``[B, V, N, C]`` with ``n = t * S + s``."""
    if a.ndim != 5:
        raise ValueError(f"expected [B, V, S, T, C], got {tuple(a.shape)}")
    b, v, s, t, c = a.shape
    return a.permute(0, 1, 3, 2, 4).reshape(b, v, t * s, c)
