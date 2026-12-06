"""Prediction Subnet (``ACHGatePrediction``) — DECLARED RECONSTRUCTION.

No later prediction implementation was supplied. This module implements the
documented two-stage design exactly as specified, and is *not* claimed to match
unavailable source code:

1. per-latent-channel temporal map ``T -> P`` shared across signals, plus a
   signal-specific bias, followed by ``fc_channel_activation``;
2. a combination over latent channels shared across signals and positions, plus
   a signal/position-specific bias, followed by ``fc_combine_activation``.

The placement of ``fc_channel_activation`` (after stage 1) and the
initialisation policy below are reconstruction choices:

* ``P_channel``, ``B_channel`` ~ U[-1/sqrt(T), +1/sqrt(T)]
* ``P_combine``, ``B_combine`` ~ U[-1/sqrt(C), +1/sqrt(C)]

The seed is set externally (by the caller) and recorded with the run.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .config import NetworkConfig, PredictionConfig
from .layout import tokens_to_signal_time

__all__ = ["ACHGatePrediction"]


class ACHGatePrediction(nn.Module):
    """``forward(Z) -> y_hat`` with ``Z: [B,V,N,C]`` and ``y_hat: [B,V,S,P]``."""

    def __init__(self, prediction: PredictionConfig, net: NetworkConfig) -> None:
        super().__init__()
        if not isinstance(prediction, PredictionConfig):
            raise TypeError(f"prediction must be a PredictionConfig, got {type(prediction).__name__}")
        if not isinstance(net, NetworkConfig):
            raise TypeError(f"net must be a NetworkConfig, got {type(net).__name__}")
        if prediction != net.prediction:
            raise ValueError("prediction configuration must equal net.prediction")

        self.signal = net.signal  # S
        self.d_model = net.d_model  # T
        self.d_p = prediction.d_p  # P
        self.latent_width = net.feature.latent_width  # C
        self.n_tokens = net.d_model * net.signal  # N
        self.prediction_config = prediction
        self.net_config = net

        t, s, p, c = self.d_model, self.signal, self.d_p, self.latent_width
        self.P_channel = nn.Parameter(torch.empty(t, p, c))  # shared across signals
        self.B_channel = nn.Parameter(torch.empty(s, p, c))  # signal-specific
        self.P_combine = nn.Parameter(torch.empty(c))  # shared across signals and positions
        self.B_combine = nn.Parameter(torch.empty(s, p))  # signal/position-specific
        self.fc_channel_activation = prediction.fc_channel_activation
        self.fc_combine_activation = prediction.fc_combine_activation
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Declared reconstruction initialisation (see module docstring)."""
        bound_t = 1.0 / math.sqrt(self.d_model)
        bound_c = 1.0 / math.sqrt(self.latent_width)
        with torch.no_grad():
            nn.init.uniform_(self.P_channel, -bound_t, bound_t)
            nn.init.uniform_(self.B_channel, -bound_t, bound_t)
            nn.init.uniform_(self.P_combine, -bound_c, bound_c)
            nn.init.uniform_(self.B_combine, -bound_c, bound_c)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not isinstance(z, torch.Tensor):
            raise TypeError("Z must be a torch tensor")
        if not z.is_floating_point():
            raise TypeError(f"Z must be a floating-point tensor, got {z.dtype}")
        if z.ndim != 4 or z.shape[2] != self.n_tokens or z.shape[3] != self.latent_width:
            raise ValueError(
                f"Z must have shape [B, V, N={self.n_tokens}, C={self.latent_width}], got {tuple(z.shape)}"
            )
        if z.dtype != self.P_channel.dtype:
            raise TypeError(f"Z dtype {z.dtype} does not match the module dtype {self.P_channel.dtype}")
        if z.device != self.P_channel.device:
            raise ValueError(f"Z ({z.device}) must be on the module device {self.P_channel.device}")

        a = tokens_to_signal_time(z, self.signal, self.d_model)  # [B, V, S, T, C]
        # Stage 1: each latent channel has its own T -> P temporal map.
        u = torch.einsum("bvstc,tpc->bvspc", a, self.P_channel)
        u = u + self.B_channel
        u = self.fc_channel_activation(u)  # [B, V, S, P, C]
        # Stage 2: combine latent channels.
        y_hat = torch.einsum("bvspc,c->bvsp", u, self.P_combine)
        y_hat = y_hat + self.B_combine
        return self.fc_combine_activation(y_hat)  # [B, V, S, P]
