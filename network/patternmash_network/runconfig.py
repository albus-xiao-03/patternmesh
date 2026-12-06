"""Explicit run configuration files (JSON or TOML), format ``run_config.v2``.

Every run parameter — architecture, version schedule, split boundaries,
optimizer settings, execution chunking, device, dtype, seed and dataset path —
is an explicit value; missing keys are errors rather than silent defaults.
``model.signal`` may be the string ``"infer"``: S is then taken from the
dataset's ``features.csv`` and the resolved value is recorded.

There is no version count, window stride or window batch size: ``V`` is derived
by the version planner from the timeline, ``P`` and ``versions.schedule``. While
no schedule has been confirmed by the user, a configuration must set
``versions.acknowledge_unconfirmed_schedule: true`` to use one.
``execution.version_chunk_size`` only bounds memory.

Relative paths inside a configuration file resolve against the file's directory.
"""

from __future__ import annotations

import json
import math
import numbers
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import NetworkConfig, positive_int
from .splits import SplitSpec
from .synthetic import SyntheticSpec
from .versions import SchedulePolicy

__all__ = [
    "LEGACY_RUN_CONFIG_FORMATS",
    "RUN_CONFIG_FORMAT",
    "ExecutionConfig",
    "OptimizerConfig",
    "RunConfig",
    "RuntimeConfig",
    "TrainingConfig",
    "load_run_config",
    "run_config_from_dict",
]

RUN_CONFIG_FORMAT = "patternmash_network.run_config.v2"
LEGACY_RUN_CONFIG_FORMATS = ("patternmash_network.run_config.v1",)
_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _keys(where: str, data: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    if not isinstance(data, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - set(required) - set(optional))
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{where}: missing key(s) {missing} (every run parameter must be explicit)")


def _real(where: str, value: Any, *, minimum: float | None = None, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{where} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where} must be finite")
    if minimum is not None and (value <= minimum if strict else value < minimum):
        raise ValueError(f"{where} must be {'>' if strict else '>='} {minimum}, got {value}")
    return value


def _bool(where: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{where} must be true or false, got {value!r}")
    return value


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    lr: float
    weight_decay: float
    betas: tuple[float, float] | None = None
    eps: float | None = None
    momentum: float | None = None

    _REQUIRED = {
        "adamw": ("name", "lr", "weight_decay", "betas", "eps"),
        "adam": ("name", "lr", "weight_decay", "betas", "eps"),
        "sgd": ("name", "lr", "weight_decay", "momentum"),
    }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OptimizerConfig:
        if not isinstance(data, Mapping) or "name" not in data:
            raise ValueError("training.optimizer must be a mapping with a 'name'")
        name = data["name"]
        if name not in cls._REQUIRED:
            raise ValueError(f"training.optimizer.name must be one of {sorted(cls._REQUIRED)}, got {name!r}")
        _keys("training.optimizer", data, cls._REQUIRED[name])
        lr = _real("training.optimizer.lr", data["lr"], minimum=0.0, strict=True)
        weight_decay = _real("training.optimizer.weight_decay", data["weight_decay"], minimum=0.0)
        if name in ("adamw", "adam"):
            betas = data["betas"]
            if not (isinstance(betas, (list, tuple)) and len(betas) == 2):
                raise ValueError("training.optimizer.betas must be a list of two numbers")
            b1, b2 = (_real("training.optimizer.betas", b, minimum=0.0) for b in betas)
            if not (b1 < 1.0 and b2 < 1.0):
                raise ValueError("training.optimizer.betas must lie in [0, 1)")
            eps = _real("training.optimizer.eps", data["eps"], minimum=0.0, strict=True)
            return cls(name=name, lr=lr, weight_decay=weight_decay, betas=(b1, b2), eps=eps)
        momentum = _real("training.optimizer.momentum", data["momentum"], minimum=0.0)
        return cls(name=name, lr=lr, weight_decay=weight_decay, momentum=momentum)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "lr": self.lr, "weight_decay": self.weight_decay}
        if self.name in ("adamw", "adam"):
            out.update(betas=list(self.betas or ()), eps=self.eps)
        else:
            out.update(momentum=self.momentum)
        return out

    def build(self, params: Any) -> torch.optim.Optimizer:
        if self.name == "adamw":
            return torch.optim.AdamW(params, lr=self.lr, betas=self.betas, eps=self.eps, weight_decay=self.weight_decay)
        if self.name == "adam":
            return torch.optim.Adam(params, lr=self.lr, betas=self.betas, eps=self.eps, weight_decay=self.weight_decay)
        return torch.optim.SGD(params, lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay)


@dataclass(frozen=True)
class TrainingConfig:
    """One optimizer update per epoch covers every training-eligible version of the timeline."""

    epochs: int
    max_steps: int | None
    eval_interval: int
    grad_clip_norm: float | None
    optimizer: OptimizerConfig

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingConfig:
        if isinstance(data, Mapping):
            obsolete = sorted({"batch_size", "eval_batch_size", "shuffle"} & set(data))
            if obsolete:
                raise ValueError(
                    f"training: {obsolete} belonged to the superseded window loader (one window per batch item); "
                    "a logical update now covers every version of the timeline - remove them"
                )
        _keys("training", data, ("epochs", "max_steps", "eval_interval", "grad_clip_norm", "optimizer"))
        return cls(
            epochs=positive_int("training.epochs", data["epochs"]),
            max_steps=None if data["max_steps"] is None else positive_int("training.max_steps", data["max_steps"]),
            eval_interval=positive_int("training.eval_interval", data["eval_interval"]),
            grad_clip_norm=None
            if data["grad_clip_norm"] is None
            else _real("training.grad_clip_norm", data["grad_clip_norm"], minimum=0.0, strict=True),
            optimizer=OptimizerConfig.from_dict(data["optimizer"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "max_steps": self.max_steps,
            "eval_interval": self.eval_interval,
            "grad_clip_norm": self.grad_clip_norm,
            "optimizer": self.optimizer.to_dict(),
        }


@dataclass(frozen=True)
class ExecutionConfig:
    """Execution memory control only: never changes V, masks, targets or the update meaning."""

    version_chunk_size: int | None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionConfig:
        _keys("execution", data, ("version_chunk_size",))
        size = data["version_chunk_size"]
        return cls(version_chunk_size=None if size is None else positive_int("execution.version_chunk_size", size))

    def to_dict(self) -> dict[str, Any]:
        return {"version_chunk_size": self.version_chunk_size}


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    dtype: str
    seed: int
    deterministic: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeConfig:
        _keys("runtime", data, ("device", "dtype", "seed", "deterministic"))
        device = data["device"]
        if not isinstance(device, str) or not device:
            raise ValueError("runtime.device must be an explicit device string such as 'cpu' or 'cuda:0'")
        torch.device(device)  # syntax check
        dtype = data["dtype"]
        if dtype not in _DTYPES:
            raise ValueError(f"runtime.dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
        seed = data["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"runtime.seed must be a non-negative int, got {seed!r}")
        return cls(device=device, dtype=dtype, seed=seed, deterministic=_bool("runtime.deterministic", data["deterministic"]))

    def to_dict(self) -> dict[str, Any]:
        return {"device": self.device, "dtype": self.dtype, "seed": self.seed, "deterministic": self.deterministic}

    @property
    def torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.dtype]

    def torch_device(self) -> torch.device:
        return resolve_device(self.device)


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {name!r} requested but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"device {name!r} requested but MPS is not available")
    return device


@dataclass(frozen=True)
class RunConfig:
    description: str
    dataset_path: Path | None
    model: dict[str, Any]
    schedule: SchedulePolicy
    acknowledge_unconfirmed_schedule: bool
    splits: SplitSpec
    training: TrainingConfig
    execution: ExecutionConfig
    runtime: RuntimeConfig
    synthetic_data: SyntheticSpec | None = None
    source_path: Path | None = None

    def resolve_network(self, dataset_signal: int) -> NetworkConfig:
        """Resolve ``model.signal`` against the dataset's S and build the NetworkConfig."""
        model = dict(self.model)
        if model.get("signal") == "infer":
            model["signal"] = int(dataset_signal)
        net = NetworkConfig.from_dict(model)
        if net.signal != dataset_signal:
            raise ValueError(
                f"model.signal={net.signal} but the dataset's features.csv defines S={dataset_signal} signals; "
                "the reader never drops or reorders signals to make a configuration fit"
            )
        return net

    def to_dict(self, *, network: NetworkConfig | None = None, dataset_path: Path | None = None) -> dict[str, Any]:
        path = dataset_path if dataset_path is not None else self.dataset_path
        out: dict[str, Any] = {
            "format": RUN_CONFIG_FORMAT,
            "description": self.description,
            "dataset": {"path": None if path is None else str(path)},
            "model": network.to_dict() if network is not None else self.model,
            "versions": {
                "schedule": self.schedule.to_dict(),
                "acknowledge_unconfirmed_schedule": self.acknowledge_unconfirmed_schedule,
            },
            "splits": self.splits.to_dict(),
            "training": self.training.to_dict(),
            "execution": self.execution.to_dict(),
            "runtime": self.runtime.to_dict(),
        }
        if self.synthetic_data is not None:
            out["synthetic_data"] = self.synthetic_data.to_dict()
        return out


def _versions(data: Any) -> tuple[SchedulePolicy, bool]:
    _keys("versions", data, ("schedule", "acknowledge_unconfirmed_schedule"))
    policy = SchedulePolicy.from_dict(data["schedule"])
    acknowledged = _bool("versions.acknowledge_unconfirmed_schedule", data["acknowledge_unconfirmed_schedule"])
    if not policy.confirmed and not acknowledged:
        raise ValueError(
            f"versions.schedule [{policy.describe()}] is {policy.status}. The exact scheduling rule has not been "
            "confirmed; set versions.acknowledge_unconfirmed_schedule to true to run with this explicit candidate "
            "(it is recorded as unconfirmed in every output)"
        )
    return policy, acknowledged


def run_config_from_dict(data: Mapping[str, Any], *, base_dir: Path | None = None, source: Path | None = None) -> RunConfig:
    if isinstance(data, Mapping) and data.get("format") in LEGACY_RUN_CONFIG_FORMATS:
        raise ValueError(
            f"{data['format']!r} configurations describe the superseded window loader (windows.stride, one window "
            f"per batch item, V=1). Convert to {RUN_CONFIG_FORMAT!r}: replace 'windows' by 'versions' "
            "{schedule, acknowledge_unconfirmed_schedule}, drop training.batch_size/eval_batch_size/shuffle, add "
            "training.eval_interval and execution.version_chunk_size"
        )
    _keys(
        "run configuration",
        data,
        ("format", "description", "dataset", "model", "versions", "splits", "training", "execution", "runtime"),
        ("synthetic_data",),
    )
    if data["format"] != RUN_CONFIG_FORMAT:
        raise ValueError(f"run configuration format must be {RUN_CONFIG_FORMAT!r}, got {data['format']!r}")
    if not isinstance(data["description"], str):
        raise TypeError("description must be a string")
    _keys("dataset", data["dataset"], ("path",))
    raw_path = data["dataset"]["path"]
    dataset_path: Path | None = None
    if raw_path is not None:
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError("dataset.path must be a non-empty string or null")
        dataset_path = Path(raw_path).expanduser()
        if not dataset_path.is_absolute() and base_dir is not None:
            dataset_path = (base_dir / dataset_path).resolve()
    model = data["model"]
    if not isinstance(model, Mapping):
        raise TypeError("model must be a mapping")
    model = json.loads(json.dumps(model))  # detached plain copy
    if model.get("signal") != "infer":
        NetworkConfig.from_dict(model)  # validate now
    else:
        NetworkConfig.from_dict({**model, "signal": 1})  # validate everything except S
    schedule, acknowledged = _versions(data["versions"])
    return RunConfig(
        description=data["description"],
        dataset_path=dataset_path,
        model=model,
        schedule=schedule,
        acknowledge_unconfirmed_schedule=acknowledged,
        splits=SplitSpec.from_dict(data["splits"]),
        training=TrainingConfig.from_dict(data["training"]),
        execution=ExecutionConfig.from_dict(data["execution"]),
        runtime=RuntimeConfig.from_dict(data["runtime"]),
        synthetic_data=None if data.get("synthetic_data") is None else SyntheticSpec.from_dict(data["synthetic_data"]),
        source_path=source,
    )


def load_run_config(path: str | Path) -> RunConfig:
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    if path.suffix.lower() == ".toml":
        data = tomllib.loads(raw.decode("utf-8"))
    elif path.suffix.lower() == ".json":
        data = json.loads(raw.decode("utf-8"))
    else:
        raise ValueError(f"configuration files must be .json or .toml, got {path.name}")
    return run_config_from_dict(data, base_dir=path.parent, source=path)
