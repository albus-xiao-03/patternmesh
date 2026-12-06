"""Whitelisted, parameter-free, element-wise activation functions.

The four activations of the network are explicit configuration choices. File
configurations *name* an activation (optionally with arguments); names are
resolved through the fixed registry below into torch modules. Nothing read from
a configuration file is ever evaluated as code or as an expression, and no
callable outside the registry is accepted: every registry activation acts on
each scalar independently, so it can never couple different ``(b, v)`` items,
tokens or channels.

No original activation choices were supplied with the specification, so this
module deliberately has no "default" activation: every configuration must say
which one it uses.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "ACTIVATION_NAMES",
    "NamedActivation",
    "activation_from_config",
    "activation_identity",
    "activation_output_range",
    "activation_to_config",
    "describe_activation",
    "output_range_compatibility",
    "resolve_activation",
]

_INF = math.inf

# Global minima of the non-monotone activations (value at the minimiser). The
# test suite re-derives them numerically.
_GELU_MINIMUM = {"none": -0.16997120747990366, "tanh": -0.17004075057125403}
_SILU_MINIMUM = -0.2784645427610738


@dataclass(frozen=True)
class _Arg:
    default: Any
    kind: str  # "float" or "choice"
    choices: tuple[str, ...] = ()
    positive: bool = False


# (low, high, low_inclusive, high_inclusive)
Range = tuple[float, float, bool, bool]


@dataclass(frozen=True)
class _Spec:
    build: Callable[..., nn.Module]
    args: Mapping[str, _Arg]
    output_range: Callable[[Mapping[str, Any]], Range]
    description: str


def _leaky_range(args: Mapping[str, Any]) -> Range:
    if args["negative_slope"] > 0:
        return (-_INF, _INF, False, False)
    return (0.0, _INF, True, False)


_REGISTRY: dict[str, _Spec] = {
    "identity": _Spec(
        lambda: nn.Identity(), {}, lambda a: (-_INF, _INF, False, False), "y = x"
    ),
    "relu": _Spec(lambda: nn.ReLU(), {}, lambda a: (0.0, _INF, True, False), "max(x, 0)"),
    "gelu": _Spec(
        lambda approximate: nn.GELU(approximate=approximate),
        {"approximate": _Arg("none", "choice", ("none", "tanh"))},
        lambda a: (_GELU_MINIMUM[a["approximate"]], _INF, True, False),
        "x * Phi(x)",
    ),
    "silu": _Spec(
        lambda: nn.SiLU(), {}, lambda a: (_SILU_MINIMUM, _INF, True, False), "x * sigmoid(x)"
    ),
    "leaky_relu": _Spec(
        lambda negative_slope: nn.LeakyReLU(negative_slope=negative_slope),
        {"negative_slope": _Arg(0.01, "float")},
        _leaky_range,
        "x if x >= 0 else negative_slope * x",
    ),
    "tanh": _Spec(lambda: nn.Tanh(), {}, lambda a: (-1.0, 1.0, False, False), "tanh(x)"),
    "sigmoid": _Spec(
        lambda: nn.Sigmoid(), {}, lambda a: (0.0, 1.0, False, False), "1 / (1 + exp(-x))"
    ),
    "elu": _Spec(
        lambda alpha: nn.ELU(alpha=alpha),
        {"alpha": _Arg(1.0, "float", positive=True)},
        lambda a: (-a["alpha"], _INF, False, False),
        "x if x > 0 else alpha * (exp(x) - 1)",
    ),
    "softplus": _Spec(
        lambda beta, threshold: nn.Softplus(beta=beta, threshold=threshold),
        {
            "beta": _Arg(1.0, "float", positive=True),
            "threshold": _Arg(20.0, "float", positive=True),
        },
        lambda a: (0.0, _INF, False, False),
        "log(1 + exp(beta * x)) / beta",
    ),
}

ACTIVATION_NAMES: tuple[str, ...] = tuple(_REGISTRY)


def _normalize_args(name: str, spec: _Spec, args: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(args, Mapping):
        raise TypeError(f"arguments of activation {name!r} must be a mapping, got {type(args).__name__}")
    unknown = sorted(set(args) - set(spec.args))
    if unknown:
        allowed = sorted(spec.args) or "none"
        raise ValueError(f"activation {name!r} does not accept argument(s) {unknown}; allowed: {allowed}")
    normalized: dict[str, Any] = {}
    for arg_name, arg in spec.args.items():
        value = args.get(arg_name, arg.default)
        if arg.kind == "float":
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(
                    f"argument {arg_name!r} of activation {name!r} must be a real number, got {value!r}"
                )
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"argument {arg_name!r} of activation {name!r} must be finite")
            if arg.positive and value <= 0:
                raise ValueError(f"argument {arg_name!r} of activation {name!r} must be > 0, got {value}")
        elif arg.kind == "choice":
            if not isinstance(value, str) or value not in arg.choices:
                raise ValueError(
                    f"argument {arg_name!r} of activation {name!r} must be one of {list(arg.choices)}, got {value!r}"
                )
        else:  # pragma: no cover - registry invariant
            raise AssertionError(arg.kind)
        normalized[arg_name] = value
    return normalized


class NamedActivation(nn.Module):
    """A registry activation with a serialisable ``(name, args)`` identity.

    Parameter-free and element-wise (hence shape-preserving), so it adds no
    trainable parameters to the network.
    """

    def __init__(self, name: str, args: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        if not isinstance(name, str):
            raise TypeError(f"activation name must be a string, got {type(name).__name__}")
        key = name.lower()
        spec = _REGISTRY.get(key)
        if spec is None:
            raise ValueError(
                f"unknown activation {name!r}; supported names: {', '.join(ACTIVATION_NAMES)} "
                "(configuration values are names, never expressions)"
            )
        self.name = key
        self.args = _normalize_args(key, spec, {} if args is None else args)
        self.fn = spec.build(**self.args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, "args": dict(self.args)}

    def extra_repr(self) -> str:
        return f"name={self.name!r}, args={self.args!r}"


# Plain torch callables that are unambiguous registry members with default args.
_FUNCTION_ALIASES: dict[Callable[..., Any], str] = {
    F.relu: "relu",
    torch.relu: "relu",
    F.gelu: "gelu",
    F.silu: "silu",
    torch.tanh: "tanh",
    torch.sigmoid: "sigmoid",
    F.leaky_relu: "leaky_relu",
    F.elu: "elu",
    F.softplus: "softplus",
}


def _named_from_module(module: nn.Module) -> NamedActivation | None:
    kind = type(module)
    if kind is nn.Identity:
        return NamedActivation("identity")
    if kind is nn.ReLU:  # inplace or not: identical values, out-of-place here
        return NamedActivation("relu")
    if kind is nn.GELU:
        return NamedActivation("gelu", {"approximate": module.approximate})
    if kind is nn.SiLU:
        return NamedActivation("silu")
    if kind is nn.LeakyReLU:
        return NamedActivation("leaky_relu", {"negative_slope": module.negative_slope})
    if kind is nn.Tanh:
        return NamedActivation("tanh")
    if kind is nn.Sigmoid:
        return NamedActivation("sigmoid")
    if kind is nn.ELU:
        return NamedActivation("elu", {"alpha": module.alpha})
    if kind is nn.Softplus:
        return NamedActivation("softplus", {"beta": module.beta, "threshold": module.threshold})
    return None


def resolve_activation(value: Any, *, field: str) -> NamedActivation:
    """Resolve a configuration value into a named registry activation.

    Accepts a registry name, a ``{"name": ..., "args": {...}}`` mapping, a
    :class:`NamedActivation`, or a standard torch activation module/function that
    maps unambiguously onto a registry entry. Every registry activation is
    parameter-free and element-wise, so it cannot add layers or couple different
    ``(b, v)`` items (or tokens) of a batch. Any other callable is rejected: an
    arbitrary shape-preserving callable could still mix batch/version items
    (e.g. a softmax over dimension 0) and could not be serialised.
    """
    if isinstance(value, NamedActivation):
        return value
    if isinstance(value, (str, Mapping)):
        return activation_from_config(value, field=field)
    if isinstance(value, nn.Module):
        named = _named_from_module(value)
        if named is not None:
            return named
        raise ValueError(
            f"{field}: {type(value).__name__} is not a registry activation. Only named, parameter-free, "
            f"element-wise activations are allowed ({', '.join(ACTIVATION_NAMES)}); custom modules could add "
            "parameters or couple batch/version items"
        )
    if callable(value):
        try:
            alias = _FUNCTION_ALIASES.get(value)
        except TypeError:  # unhashable callable
            alias = None
        if alias is not None:
            return NamedActivation(alias)
        raise ValueError(
            f"{field}: {value!r} is not a registry activation. Only named, parameter-free, element-wise "
            f"activations are allowed ({', '.join(ACTIVATION_NAMES)}); a custom callable could couple "
            "batch/version items and cannot be recorded in a checkpoint"
        )
    raise TypeError(
        f"{field} must be an activation name, a {{'name', 'args'}} mapping or a torch activation; "
        f"got {type(value).__name__}"
    )


def activation_from_config(value: Any, *, field: str) -> NamedActivation:
    """Parse the file representation: ``"gelu"`` or ``{"name": "gelu", "args": {...}}``."""
    if isinstance(value, str):
        return NamedActivation(value)
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - {"name", "args"})
        if unknown:
            raise ValueError(f"{field}: unknown activation keys {unknown}; expected 'name' and optional 'args'")
        if "name" not in value:
            raise ValueError(f"{field}: activation mapping requires a 'name'")
        args = value.get("args", {})
        if args is None:
            args = {}
        return NamedActivation(value["name"], args)
    raise TypeError(f"{field}: activation must be a name or a mapping, got {type(value).__name__}")


def activation_to_config(fn: Any, *, field: str) -> dict[str, Any]:
    if isinstance(fn, NamedActivation):
        return fn.to_config()
    raise TypeError(
        f"{field} ({fn!r}) is not a named registry activation and cannot be serialised; "
        f"use one of: {', '.join(ACTIVATION_NAMES)}"
    )


def activation_identity(fn: Any) -> tuple[Any, ...]:
    """Hashable identity used for configuration equality."""
    if isinstance(fn, NamedActivation):
        return ("named", fn.name, tuple(sorted(fn.args.items())))
    return ("object", id(fn))


def describe_activation(fn: Any) -> str:
    if isinstance(fn, NamedActivation):
        if fn.args:
            inner = ", ".join(f"{k}={v!r}" for k, v in fn.args.items())
            return f"{fn.name}({inner})"
        return fn.name
    return repr(fn)


def activation_output_range(fn: Any) -> Range | None:
    """``(low, high, low_inclusive, high_inclusive)`` or ``None`` when unknown."""
    if isinstance(fn, NamedActivation):
        return _REGISTRY[fn.name].output_range(fn.args)
    return None


def output_range_compatibility(fn: Any, observed_targets: Any) -> dict[str, Any]:
    """Compare an output activation's range with observed target values.

    This only *reports*. It never changes the activation, clips data or
    rescales targets.
    """
    import numpy as np

    values = np.asarray(observed_targets, dtype=np.float64).reshape(-1)
    # Counts only: the report is printed and stored in run artefacts, so it never
    # carries target values (not even their minimum or maximum).
    report: dict[str, Any] = {
        "activation": describe_activation(fn),
        "n_targets": int(values.size),
    }
    rng = activation_output_range(fn)
    if rng is None:
        report.update(known_range=False, compatible=None, message="output range of this activation is unknown")
        return report
    low, high, low_inc, high_inc = rng
    below = (values < low) | ((values == low) & (not low_inc))
    above = (values > high) | ((values == high) & (not high_inc))
    n_bad = int(below.sum() + above.sum())
    report.update(
        known_range=True,
        range=[low if math.isfinite(low) else None, high if math.isfinite(high) else None],
        range_inclusive=[low_inc, high_inc],
        n_below=int(below.sum()),
        n_above=int(above.sum()),
        n_unreachable=n_bad,
        compatible=n_bad == 0,
    )
    if n_bad:
        lo = "[" if low_inc else "("
        hi = "]" if high_inc else ")"
        report["message"] = (
            f"INCOMPATIBLE: output activation {report['activation']} can only produce values in "
            f"{lo}{low}, {high}{hi}, but {n_bad} of {values.size} observed targets lie outside it "
            f"({report['n_below']} below, {report['n_above']} above). "
            "Nothing was changed: the activation, data and targets are left as configured."
        )
    else:
        report["message"] = "all observed targets lie inside the output activation's range"
    return report
