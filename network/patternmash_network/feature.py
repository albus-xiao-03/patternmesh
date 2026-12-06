"""Feature Reveal Subnet (``ACHGateFeature``).

Transcription of the later Python implementation's feature architecture —
grouped per-signal temporal convolution, full-width Q/K/V projections, scaled
dot-product attention over ``N = T * S`` tokens, output projection and
activation — with the authorised element-wise mask adaptation:

* unavailable inputs are cleared before the convolution (``torch.where``);
* unavailable tokens are excluded as attention keys (broadcast Boolean mask);
* unavailable query tokens are zeroed *after* output projection and activation;
* completely empty ``[S, T]`` sample/version slices skip attention entirely and
  produce exact zeros.

There are no residual paths, normalisation layers, positional encodings,
dropout, pooling or extra trainable parameters.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import FeatureConfig, NetworkConfig

__all__ = ["ACHGateFeature"]


class ACHGateFeature(nn.Module):
    """``forward(x, x_mask) -> Z`` with ``x, x_mask: [B,V,S,T]`` and ``Z: [B,V,N,C]``."""

    def __init__(self, feature: FeatureConfig, net: NetworkConfig) -> None:
        super().__init__()
        if not isinstance(feature, FeatureConfig):
            raise TypeError(f"feature must be a FeatureConfig, got {type(feature).__name__}")
        if not isinstance(net, NetworkConfig):
            raise TypeError(f"net must be a NetworkConfig, got {type(net).__name__}")
        if feature != net.feature:
            raise ValueError("feature configuration must equal net.feature")

        self.signal = net.signal  # S
        self.d_model = net.d_model  # T
        self.k = feature.k
        self.f = feature.f
        self.h = feature.h
        self.d_k = feature.d_k
        self.d_v = feature.d_v
        self.n_tokens = net.d_model * net.signal  # N = T * S
        self.latent_width = feature.h * feature.d_v  # C = h * d_v
        self.feature_config = feature
        self.net_config = net

        s, f, c = self.signal, self.f, self.latent_width
        # Independent temporal filters: each signal owns f filters; groups=S keeps signals unmixed.
        self.conv = nn.Conv1d(
            in_channels=s,
            out_channels=s * f,
            kernel_size=self.k,
            stride=1,
            padding="same",
            dilation=1,
            groups=s,
            bias=True,
            padding_mode="zeros",
        )
        self.conv_activation = feature.conv_activation
        # Full-width projections: every head sees the entire f-dimensional token.
        self.W_q = nn.Linear(f, self.h * self.d_k, bias=True)
        self.W_k = nn.Linear(f, self.h * self.d_k, bias=True)
        self.W_v = nn.Linear(f, c, bias=True)
        self.W_o = nn.Linear(c, c, bias=True)
        self.atte_activation = feature.atte_activation

    # ------------------------------------------------------------------ checks
    def _validate(self, x: torch.Tensor, x_mask: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor) or not isinstance(x_mask, torch.Tensor):
            raise TypeError("x and x_mask must be torch tensors")
        if not x.is_floating_point():
            raise TypeError(f"x must be a floating-point tensor, got {x.dtype}")
        if x_mask.dtype != torch.bool:
            raise TypeError(f"x_mask must be a Boolean tensor, got {x_mask.dtype}")
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B, V, S, T], got {tuple(x.shape)}")
        if x.shape != x_mask.shape:
            raise ValueError(f"x {tuple(x.shape)} and x_mask {tuple(x_mask.shape)} must have identical shapes")
        b, v, s, t = x.shape
        if b == 0 or v == 0:
            raise ValueError(f"batch and version axes must be non-empty, got {tuple(x.shape)}")
        if s != self.signal:
            raise ValueError(f"x has S={s} signals but the network was configured with signal={self.signal}")
        if t != self.d_model:
            raise ValueError(f"x has T={t} history steps but the network was configured with d_model={self.d_model}")
        weight = self.conv.weight
        if x.dtype != weight.dtype:
            raise TypeError(f"x dtype {x.dtype} does not match the module dtype {weight.dtype}; convert explicitly")
        if x.device != weight.device or x_mask.device != weight.device:
            raise ValueError(f"x ({x.device}) and x_mask ({x_mask.device}) must be on the module device {weight.device}")
        bad = x_mask & ~torch.isfinite(x)
        if bool(bad.any()):
            raise ValueError(f"x contains {int(bad.sum())} non-finite value(s) at observed (x_mask=True) positions")

    # ----------------------------------------------------------------- stages
    def tokens(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        """Convolution stage: ``[B,V,S,T] -> [B,V,N,f]`` tokens (``n = t*S + s``)."""
        self._validate(x, x_mask)
        return self._tokens(x, x_mask)

    def _tokens(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        b, v, s, t = x.shape
        f = self.f
        x_safe = torch.where(x_mask, x, torch.zeros_like(x))
        q = self.conv(x_safe.reshape(b * v, s, t))  # [B*V, S*f, T]
        q = q.reshape(b, v, s, f, t).permute(0, 1, 3, 4, 2)  # [B, V, f, T, S]
        q = self.conv_activation(q)  # activation applied at the [B, V, f, T, S] layout
        return q.reshape(b, v, f, t * s).transpose(-1, -2)  # [B, V, N, f]

    @staticmethod
    def token_mask(x_mask: torch.Tensor) -> torch.Tensor:
        """``[B,V,S,T] -> [B,V,N]`` availability in token order ``n = t*S + s``."""
        b, v, s, t = x_mask.shape
        return x_mask.transpose(-1, -2).reshape(b, v, t * s)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        self._validate(x, x_mask)
        b, v, s, t = x.shape
        n, f, c = self.n_tokens, self.f, self.latent_width

        tokens = self._tokens(x, x_mask)  # [B, V, N, f]
        token_mask = self.token_mask(x_mask)  # [B, V, N]

        flat_tokens = tokens.reshape(b * v, n, f)
        flat_mask = token_mask.reshape(b * v, n)
        active = flat_mask.any(dim=-1)  # slices with at least one valid key
        if bool(active.all()):
            z = self._attend(flat_tokens, flat_mask)
        else:
            # Evaluate attention only for non-empty slices, then restore them in
            # place; empty slices keep exact (finite) zeros. index_copy is
            # out-of-place, so autograd flows to the active slices.
            index = active.nonzero(as_tuple=True)[0]
            z = flat_tokens.new_zeros((b * v, n, c))
            if index.numel() > 0:
                packed = self._attend(flat_tokens.index_select(0, index), flat_mask.index_select(0, index))
                z = z.index_copy(0, index, packed)
        return z.reshape(b, v, n, c)

    def _attend(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """Attention for a packed batch ``[A, N, f]`` whose slices all have >= 1 valid key."""
        a, n, _ = tokens.shape
        h, d_k, d_v, c = self.h, self.d_k, self.d_v, self.latent_width
        q = self.W_q(tokens).reshape(a, n, h, d_k).transpose(-2, -3)  # [A, h, N, d_k]
        k = self.W_k(tokens).reshape(a, n, h, d_k).transpose(-2, -3)  # [A, h, N, d_k]
        values = self.W_v(tokens).reshape(a, n, h, d_v).transpose(-2, -3)  # [A, h, N, d_v]
        key_mask = token_mask[:, None, None, :]  # [A, 1, 1, N]; True = key participates
        head_output = F.scaled_dot_product_attention(
            q,
            k,
            values,
            attn_mask=key_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=1.0 / math.sqrt(d_k),
        )  # [A, h, N, d_v]
        joined = head_output.transpose(-3, -2).reshape(a, n, c)  # [A, N, C]
        z = self.W_o(joined)
        z = self.atte_activation(z)
        # Mask queries after projection and activation so biases/activation offsets
        # cannot revive unavailable tokens.
        return torch.where(token_mask.unsqueeze(-1), z, torch.zeros_like(z))
