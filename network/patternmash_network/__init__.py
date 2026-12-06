"""PatternMash network library.

Jointly trains a Feature Reveal Subnet (:class:`ACHGateFeature`) and a
Prediction Subnet (:class:`ACHGatePrediction`) through predictive
self-supervision on ``patternmash.dataset.v1`` datasets, and supports
feature-only export and extraction.
"""

from ._version import __version__
from .activations import ACTIVATION_NAMES, NamedActivation
from .config import FeatureConfig, NetworkConfig, PredictionConfig
from .feature import ACHGateFeature
from .layout import signal_time_to_tokens, token_index, tokens_to_signal_time
from .model import PatternMashNetwork
from .prediction import ACHGatePrediction
from .resources import (
    attention_cost,
    count_trainable_parameters,
    expected_parameter_counts,
)

__all__ = [
    "ACTIVATION_NAMES",
    "ACHGateFeature",
    "ACHGatePrediction",
    "FeatureConfig",
    "NamedActivation",
    "NetworkConfig",
    "PatternMashNetwork",
    "PredictionConfig",
    "__version__",
    "attention_cost",
    "count_trainable_parameters",
    "expected_parameter_counts",
    "signal_time_to_tokens",
    "token_index",
    "tokens_to_signal_time",
]
