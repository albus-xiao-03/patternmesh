"""Combined training wrapper: feature subnet followed by the predictor."""

from __future__ import annotations

import torch
from torch import nn

from .config import NetworkConfig
from .feature import ACHGateFeature
from .prediction import ACHGatePrediction

__all__ = ["PatternMashNetwork"]


class PatternMashNetwork(nn.Module):
    """Joint model used for predictive self-supervision.

    ``forward(x, x_mask)`` runs ``Z = feature(x, x_mask)`` and then
    ``y_hat = prediction(Z)``. Only history tensors enter the forward path;
    future values and masks are consumed exclusively by the loss.

    Construction order (relevant to seeded initialisation): feature subnet
    (conv, W_q, W_k, W_v, W_o), then predictor (P_channel, B_channel, P_combine,
    B_combine).
    """

    def __init__(self, net: NetworkConfig) -> None:
        super().__init__()
        if not isinstance(net, NetworkConfig):
            raise TypeError(f"net must be a NetworkConfig, got {type(net).__name__}")
        self.config = net
        self.feature = ACHGateFeature(net.feature, net)
        self.prediction = ACHGatePrediction(net.prediction, net)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        z = self.feature(x, x_mask)
        return self.prediction(z)
