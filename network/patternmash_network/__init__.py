"""PatternMash network library.

Jointly trains a Feature Reveal Subnet (:class:`ACHGateFeature`) and a
Prediction Subnet (:class:`ACHGatePrediction`) through predictive
self-supervision on ``patternmash.dataset.v1`` datasets, and supports
feature-only export and extraction.

Inputs are logical forecast *versions* of each canonical timeline:
``X, M_X: [B, V, S, T]``, ``Y, M_Y: [B, V, S, P]``, ``Z: [B, V, N, C]``. ``V`` is
derived by the single authoritative planner (:func:`plan_versions`) from the
timeline under the confirmed scheduling rule (origins ``P .. D-1`` one day
apart, left-aligned rolling history, padded final targets): ``V = max(0, D - P)``.
It is never configured.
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
from .splits import DateRange, SplitSpec
from .versions import (
    SCHEDULE_RULE,
    VersionBatch,
    VersionedTimeline,
    VersionPlan,
    assign_partitions,
    plan_summary,
    plan_versions,
    schedule_metadata,
    verify_plan,
)

__all__ = [
    "ACTIVATION_NAMES",
    "ACHGateFeature",
    "ACHGatePrediction",
    "DateRange",
    "FeatureConfig",
    "NamedActivation",
    "NetworkConfig",
    "PatternMashNetwork",
    "PredictionConfig",
    "SCHEDULE_RULE",
    "SplitSpec",
    "VersionBatch",
    "VersionPlan",
    "VersionedTimeline",
    "__version__",
    "assign_partitions",
    "attention_cost",
    "count_trainable_parameters",
    "expected_parameter_counts",
    "plan_summary",
    "plan_versions",
    "schedule_metadata",
    "signal_time_to_tokens",
    "token_index",
    "tokens_to_signal_time",
    "verify_plan",
]
