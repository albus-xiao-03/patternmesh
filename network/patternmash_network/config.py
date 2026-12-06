"""Keyword-only architecture configuration objects.

``FeatureConfig``, ``PredictionConfig`` and ``NetworkConfig`` carry exactly the
fields named in the specification. ``d_p`` belongs only to ``PredictionConfig``.
Activation fields hold named registry activations; names, ``{"name", "args"}``
mappings and standard torch activations are resolved through
:mod:`patternmash_network.activations` (custom callables are rejected).
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .activations import (
    activation_from_config,
    activation_identity,
    activation_to_config,
    describe_activation,
    resolve_activation,
)

__all__ = ["FeatureConfig", "NetworkConfig", "PredictionConfig", "positive_int"]


def positive_int(name: str, value: Any) -> int:
    """Validate a positive integer dimension, rejecting bool (and numpy bool)."""
    is_bool = isinstance(value, bool) or (
        type(value).__module__ == "numpy" and "bool" in type(value).__name__
    )
    if is_bool or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name} must be a positive int, got {type(value).__name__} {value!r} "
            "(bool is not accepted as an integer)"
        )
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _check_keys(cls_name: str, data: Any, required: tuple[str, ...], hints: Mapping[str, str] | None = None) -> None:
    if not isinstance(data, Mapping):
        raise TypeError(f"{cls_name} configuration must be a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - set(required))
    if unknown:
        details = "; ".join((hints or {}).get(key, f"{cls_name} has no field {key!r}") for key in unknown)
        raise ValueError(f"{cls_name}: unknown field(s) {unknown}: {details}")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{cls_name}: missing required field(s) {missing} (all fields are explicit)")


@dataclass(frozen=True, kw_only=True, eq=False)
class FeatureConfig:
    k: int
    f: int
    conv_activation: Callable
    d_k: int
    d_v: int
    h: int
    atte_activation: Callable

    def __post_init__(self) -> None:
        for name in ("k", "f", "d_k", "d_v", "h"):
            object.__setattr__(self, name, positive_int(f"FeatureConfig.{name}", getattr(self, name)))
        if self.k % 2 != 1:
            raise ValueError(f"FeatureConfig.k must be odd (centred 'same' convolution), got {self.k}")
        if self.f % self.h != 0:
            raise ValueError(f"FeatureConfig.f ({self.f}) must be divisible by FeatureConfig.h ({self.h})")
        for name in ("conv_activation", "atte_activation"):
            object.__setattr__(self, name, resolve_activation(getattr(self, name), field=f"FeatureConfig.{name}"))

    @property
    def latent_width(self) -> int:
        """C = h * d_v."""
        return self.h * self.d_v

    def _identity(self) -> tuple[Any, ...]:
        return (
            self.k,
            self.f,
            activation_identity(self.conv_activation),
            self.d_k,
            self.d_v,
            self.h,
            activation_identity(self.atte_activation),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FeatureConfig):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "f": self.f,
            "conv_activation": activation_to_config(self.conv_activation, field="FeatureConfig.conv_activation"),
            "d_k": self.d_k,
            "d_v": self.d_v,
            "h": self.h,
            "atte_activation": activation_to_config(self.atte_activation, field="FeatureConfig.atte_activation"),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureConfig:
        _check_keys(
            "FeatureConfig",
            data,
            ("k", "f", "conv_activation", "d_k", "d_v", "h", "atte_activation"),
            {"d_p": "d_p belongs only to PredictionConfig (there is no FeatureConfig.d_p)"},
        )
        return cls(
            k=data["k"],
            f=data["f"],
            conv_activation=activation_from_config(data["conv_activation"], field="FeatureConfig.conv_activation"),
            d_k=data["d_k"],
            d_v=data["d_v"],
            h=data["h"],
            atte_activation=activation_from_config(data["atte_activation"], field="FeatureConfig.atte_activation"),
        )

    def describe(self) -> str:
        return (
            f"FeatureConfig(k={self.k}, f={self.f}, conv_activation={describe_activation(self.conv_activation)}, "
            f"d_k={self.d_k}, d_v={self.d_v}, h={self.h}, atte_activation={describe_activation(self.atte_activation)})"
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class PredictionConfig:
    d_p: int
    fc_channel_activation: Callable
    fc_combine_activation: Callable

    def __post_init__(self) -> None:
        object.__setattr__(self, "d_p", positive_int("PredictionConfig.d_p", self.d_p))
        for name in ("fc_channel_activation", "fc_combine_activation"):
            object.__setattr__(self, name, resolve_activation(getattr(self, name), field=f"PredictionConfig.{name}"))

    def _identity(self) -> tuple[Any, ...]:
        return (
            self.d_p,
            activation_identity(self.fc_channel_activation),
            activation_identity(self.fc_combine_activation),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PredictionConfig):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_p": self.d_p,
            "fc_channel_activation": activation_to_config(
                self.fc_channel_activation, field="PredictionConfig.fc_channel_activation"
            ),
            "fc_combine_activation": activation_to_config(
                self.fc_combine_activation, field="PredictionConfig.fc_combine_activation"
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PredictionConfig:
        _check_keys("PredictionConfig", data, ("d_p", "fc_channel_activation", "fc_combine_activation"))
        return cls(
            d_p=data["d_p"],
            fc_channel_activation=activation_from_config(
                data["fc_channel_activation"], field="PredictionConfig.fc_channel_activation"
            ),
            fc_combine_activation=activation_from_config(
                data["fc_combine_activation"], field="PredictionConfig.fc_combine_activation"
            ),
        )

    def describe(self) -> str:
        return (
            f"PredictionConfig(d_p={self.d_p}, "
            f"fc_channel_activation={describe_activation(self.fc_channel_activation)}, "
            f"fc_combine_activation={describe_activation(self.fc_combine_activation)})"
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class NetworkConfig:
    signal: int
    d_model: int
    feature: FeatureConfig
    prediction: PredictionConfig

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", positive_int("NetworkConfig.signal", self.signal))
        object.__setattr__(self, "d_model", positive_int("NetworkConfig.d_model", self.d_model))
        if not isinstance(self.feature, FeatureConfig):
            raise TypeError(f"NetworkConfig.feature must be a FeatureConfig, got {type(self.feature).__name__}")
        if not isinstance(self.prediction, PredictionConfig):
            raise TypeError(
                f"NetworkConfig.prediction must be a PredictionConfig, got {type(self.prediction).__name__}"
            )

    # Symbols of the specification ------------------------------------------------
    @property
    def S(self) -> int:  # noqa: N802 - specification symbol
        return self.signal

    @property
    def T(self) -> int:  # noqa: N802
        return self.d_model

    @property
    def P(self) -> int:  # noqa: N802
        return self.prediction.d_p

    @property
    def N(self) -> int:  # noqa: N802
        return self.d_model * self.signal

    @property
    def C(self) -> int:  # noqa: N802
        return self.feature.latent_width

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NetworkConfig):
            return NotImplemented
        return (self.signal, self.d_model, self.feature, self.prediction) == (
            other.signal,
            other.d_model,
            other.feature,
            other.prediction,
        )

    def __hash__(self) -> int:
        return hash((self.signal, self.d_model, self.feature, self.prediction))

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "d_model": self.d_model,
            "feature": self.feature.to_dict(),
            "prediction": self.prediction.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NetworkConfig:
        _check_keys("NetworkConfig", data, ("signal", "d_model", "feature", "prediction"))
        return cls(
            signal=data["signal"],
            d_model=data["d_model"],
            feature=FeatureConfig.from_dict(data["feature"]),
            prediction=PredictionConfig.from_dict(data["prediction"]),
        )

    def describe(self) -> str:
        return (
            f"NetworkConfig(signal={self.signal}, d_model={self.d_model}) "
            f"N={self.N} C={self.C} P={self.P}; {self.feature.describe()}; {self.prediction.describe()}"
        )
