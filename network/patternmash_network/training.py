"""Joint training objective, evaluation metrics and run orchestration.

Only *observed future targets* enter the loss::

    valid = y_mask.bool()
    error = y_hat[valid] - y[valid]
    loss  = error.square().mean()

Boolean selection happens before any arithmetic on targets, so missing target
storage (even NaN) contributes neither loss nor gradient. A batch without any
observed target skips the optimizer step entirely (no weight-decay update).

Values are raw (normalisation is deferred by the dataset contract): no hidden
scaler, reference-range transform, logarithm, clipping or imputation is applied.
Raw-scale MSE is scale-dependent; a successful run demonstrates wiring and
trainability, not biomedical usefulness.
"""

from __future__ import annotations

import json
import math
import platform
import random
import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ._version import __version__
from .activations import output_range_compatibility
from .checkpoint import (
    CHECKPOINT_FORMAT,
    TOKEN_ORDER,
    atomic_torch_save,
    check_inference_compatibility,
    load_checkpoint,
    model_from_checkpoint,
    preprocessing_mode,
    utc_now,
)
from .config import NetworkConfig
from .dataset import PreparedDataset, load_dataset
from .model import PatternMashNetwork
from .resources import (
    attention_cost,
    count_trainable_parameters,
    expected_parameter_counts,
)
from .runconfig import RunConfig, resolve_device
from .windows import (
    DateRange,
    ForecastWindowDataset,
    SplitSpec,
    plan_windows,
    to_model_tensors,
)

__all__ = [
    "EvaluationResult",
    "StepResult",
    "evaluate",
    "evaluate_checkpoint",
    "forward_dry_run",
    "masked_mse",
    "peak_rss_bytes",
    "run_training",
    "seed_everything",
    "train_step",
]


# --------------------------------------------------------------------------- objective
def masked_mse(y_hat: torch.Tensor, y: torch.Tensor, y_mask: torch.Tensor) -> tuple[torch.Tensor | None, int]:
    """Mean squared error over observed targets only; ``(None, 0)`` when none are observed."""
    if y_hat.shape != y.shape or y.shape != y_mask.shape:
        raise ValueError(f"y_hat {tuple(y_hat.shape)}, y {tuple(y.shape)} and y_mask {tuple(y_mask.shape)} must match")
    valid = y_mask.bool()
    if not bool(valid.any()):
        return None, 0
    if not bool(torch.isfinite(y_hat).all()):
        raise FloatingPointError("the network produced non-finite predictions")
    observed = y[valid]
    if not bool(torch.isfinite(observed).all()):
        raise ValueError("observed targets contain non-finite values")
    error = y_hat[valid] - observed
    return error.square().mean(), int(valid.sum())


@dataclass(frozen=True)
class StepResult:
    skipped: bool
    n_targets: int
    loss: float | None


def train_step(
    model: PatternMashNetwork,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    *,
    device: torch.device | str = "cpu",
    grad_clip_norm: float | None = None,
) -> StepResult:
    """One joint optimisation step on a batch of windows."""
    device = torch.device(device)
    y_mask = batch["y_mask"].to(device)
    valid = y_mask.bool()
    if not bool(valid.any()):
        # No observed target: skip forward, backward and the optimizer step
        # entirely, so not even decoupled weight decay touches the parameters.
        return StepResult(skipped=True, n_targets=0, loss=None)
    x = batch["x"].to(device)
    x_mask = batch["x_mask"].to(device)
    y = batch["y"].to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    y_hat = model(x, x_mask)  # history only: future values/masks never enter the forward path
    loss, n_targets = masked_mse(y_hat, y, valid)
    assert loss is not None
    loss.backward()
    if grad_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return StepResult(skipped=False, n_targets=n_targets, loss=float(loss.detach()))


# --------------------------------------------------------------------------- evaluation
def _safe_div(num: float, den: float) -> float | None:
    return None if den == 0 else float(num) / float(den)


@dataclass
class EvaluationResult:
    """Per-signal and aggregate squared/absolute error sums with observed counts."""

    signals: int
    horizon: int
    sse: np.ndarray = field(init=False)
    sae: np.ndarray = field(init=False)
    count: np.ndarray = field(init=False)
    sse_by_position: np.ndarray = field(init=False)
    count_by_position: np.ndarray = field(init=False)
    n_windows: int = 0

    def __post_init__(self) -> None:
        self.sse = np.zeros(self.signals, dtype=np.float64)
        self.sae = np.zeros(self.signals, dtype=np.float64)
        self.count = np.zeros(self.signals, dtype=np.int64)
        self.sse_by_position = np.zeros(self.horizon, dtype=np.float64)
        self.count_by_position = np.zeros(self.horizon, dtype=np.int64)

    def update(self, y_hat: torch.Tensor, y: torch.Tensor, y_mask: torch.Tensor) -> None:
        if y_hat.shape != y.shape or y.shape != y_mask.shape:
            raise ValueError("prediction/target/mask shapes differ")
        if not bool(torch.isfinite(y_hat).all()):
            raise FloatingPointError("the network produced non-finite predictions")
        valid = y_mask.bool()
        if not bool(torch.isfinite(y[valid]).all()):
            raise ValueError("observed targets contain non-finite values")
        y_safe = torch.where(valid, y, torch.zeros_like(y))
        diff = torch.where(valid, y_hat - y_safe, torch.zeros_like(y_hat)).double()
        self.sse += diff.square().sum(dim=(0, 1, 3)).cpu().numpy()
        self.sae += diff.abs().sum(dim=(0, 1, 3)).cpu().numpy()
        self.count += valid.sum(dim=(0, 1, 3)).cpu().numpy()
        self.sse_by_position += diff.square().sum(dim=(0, 1, 2)).cpu().numpy()
        self.count_by_position += valid.sum(dim=(0, 1, 2)).cpu().numpy()
        self.n_windows += int(y.shape[0])

    def aggregate(self) -> dict[str, Any]:
        n = int(self.count.sum())
        sse = float(self.sse.sum())
        mse = _safe_div(sse, n)
        return {
            "windows": self.n_windows,
            "observed_targets": n,
            "sse": sse,
            "mse": mse,
            "rmse": None if mse is None else math.sqrt(mse),
            "mae": _safe_div(float(self.sae.sum()), n),
        }

    def report(self, feature_ids: Sequence[str]) -> dict[str, Any]:
        per_signal = []
        for s in range(self.signals):
            n = int(self.count[s])
            mse = _safe_div(self.sse[s], n)
            per_signal.append(
                {
                    "column_index": s,
                    "feature_id": feature_ids[s],
                    "observed_targets": n,
                    "sse": float(self.sse[s]),
                    "mse": mse,
                    "rmse": None if mse is None else math.sqrt(mse),
                    "mae": _safe_div(self.sae[s], n),
                }
            )
        per_position = [
            {
                "position": p + 1,
                "observed_targets": int(self.count_by_position[p]),
                "mse": _safe_div(self.sse_by_position[p], self.count_by_position[p]),
            }
            for p in range(self.horizon)
        ]
        return {
            "aggregate": self.aggregate(),
            "per_position": per_position,
            "per_signal": per_signal,
            "note": "Raw-scale errors (no normalisation); aggregate = total SSE / total observed targets across batches.",
        }


@torch.no_grad()
def evaluate(model: PatternMashNetwork, loader: DataLoader, device: torch.device | str = "cpu") -> EvaluationResult:
    device = torch.device(device)
    model.eval()
    result = EvaluationResult(model.config.signal, model.config.prediction.d_p)
    for batch in loader:
        y_hat = model(batch["x"].to(device), batch["x_mask"].to(device))
        result.update(y_hat, batch["y"].to(device), batch["y_mask"].to(device))
    return result


# --------------------------------------------------------------------------- helpers
def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage * 1024)


def _target_values(dataset: PreparedDataset, origins: Sequence[int], horizon: int) -> np.ndarray:
    cells = np.zeros(dataset.mask.shape, dtype=bool)
    for origin in origins:
        cells[origin : origin + horizon] = True
    cells &= dataset.mask
    return dataset.observations[cells]


def _loader(values: torch.Tensor, mask: torch.Tensor, origins: Sequence[int], net: NetworkConfig, batch_size: int, **kw: Any) -> DataLoader:
    dataset = ForecastWindowDataset(values, mask, origins, history=net.d_model, horizon=net.prediction.d_p)
    return DataLoader(dataset, batch_size=batch_size, **kw)


def _parameter_report(model: PatternMashNetwork, net: NetworkConfig) -> dict[str, Any]:
    return {
        "actual": {
            "feature": count_trainable_parameters(model.feature),
            "predictor": count_trainable_parameters(model.prediction),
            "total": count_trainable_parameters(model),
        },
        "expected_formula": expected_parameter_counts(net),
    }


def _environment(device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    return {
        "library_version": __version__,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
    }


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- training run
def run_training(
    config: RunConfig,
    output_dir: str | Path,
    *,
    dataset_path: str | Path | None = None,
    resume: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Jointly train both subnets according to an explicit run configuration."""
    path = Path(dataset_path) if dataset_path is not None else config.dataset_path
    if path is None:
        raise ValueError("no dataset path: set dataset.path in the configuration or pass --dataset")
    output_dir = Path(output_dir)
    if resume is None and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} exists and is not empty; choose a new output directory or use --resume")
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    seed = config.runtime.seed
    seed_everything(seed, config.runtime.deterministic)
    device = config.runtime.torch_device()
    dtype = config.runtime.torch_dtype

    dataset = load_dataset(path)
    for warning in dataset.warnings:
        log(f"dataset warning: {warning}")
    net = config.resolve_network(dataset.S)
    horizon = net.prediction.d_p
    plan = plan_windows(
        dataset.mask, dataset.dates, history=net.d_model, horizon=horizon, stride=config.stride, ranges=config.splits.partitions()
    )
    train_part = plan.partitions.get("train")
    if train_part is None or train_part.usable == 0:
        raise ValueError(f"no usable training windows; window report: {json.dumps(plan.report())}")
    range_report = output_range_compatibility(
        net.prediction.fc_combine_activation, _target_values(dataset, train_part.origins, horizon)
    )
    if range_report.get("compatible") is False:
        log(f"WARNING: {range_report['message']}")

    values, mask = to_model_tensors(dataset.observations, dataset.mask, dtype)
    torch.manual_seed(seed)  # parameter initialisation is seeded externally and recorded
    model = PatternMashNetwork(net).to(device=device, dtype=dtype)
    optimizer = config.training.optimizer.build(model.parameters())
    generator = torch.Generator().manual_seed(seed)

    resolved_config = config.to_dict(network=net, dataset_path=path.resolve())
    start_epoch, global_step = 0, 0
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"validation_mse": None, "epoch": None}
    if resume is not None:
        payload = load_checkpoint(resume)
        if NetworkConfig.from_dict(payload["network_config"]) != net:
            raise ValueError("cannot resume: the checkpoint architecture differs from the configuration")
        check_inference_compatibility(payload, dataset)
        model.feature.load_state_dict(payload["feature_state_dict"], strict=True)
        model.prediction.load_state_dict(payload["prediction_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer"]["state_dict"])
        state = payload["run_state"]
        start_epoch, global_step = int(state["epoch"]), int(state["global_step"])
        generator.set_state(state["data_generator_state"])
        torch.set_rng_state(state["torch_rng_state"])
        history = list(payload.get("metrics_history", []))
        best = dict(state.get("best", best))
        log(f"resumed from {resume} at epoch {start_epoch}, step {global_step}")
    else:
        _write_json(output_dir / "run_config.resolved.json", resolved_config)
        _write_json(output_dir / "window_report.json", plan.report())

    train_loader = _loader(
        values, mask, train_part.origins, net, config.training.batch_size, shuffle=config.training.shuffle, generator=generator
    )
    eval_loaders = {
        name: _loader(values, mask, part.origins, net, config.training.eval_batch_size, shuffle=False)
        for name, part in plan.partitions.items()
        if name in ("train", "validation") and part.usable
    }

    def evaluate_all() -> dict[str, EvaluationResult]:
        return {name: evaluate(model, loader, device) for name, loader in eval_loaders.items()}

    metrics_path = output_dir / "metrics.jsonl"
    if start_epoch == 0 and not history:
        initial = {name: res.aggregate() for name, res in evaluate_all().items()}
        history.append({"epoch": 0, "global_step": 0, "train_loss_weighted": None, "evaluation": initial})
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(history[-1]) + "\n")
        log("epoch 0 (initialisation): " + ", ".join(f"{k} mse={v['mse']:.6g}" for k, v in initial.items()))

    max_steps = config.training.max_steps

    def checkpoint_payload(epoch: int) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "library_version": __version__,
            "torch_version": str(torch.__version__),
            "created_utc": utc_now(),
            "network_config": net.to_dict(),
            "feature_state_dict": model.feature.state_dict(),
            "prediction_state_dict": model.prediction.state_dict(),
            "optimizer": {"config": config.training.optimizer.to_dict(), "state_dict": optimizer.state_dict()},
            "run_state": {
                "epoch": epoch,
                "global_step": global_step,
                "seed": seed,
                "torch_rng_state": torch.get_rng_state(),
                "data_generator_state": generator.get_state(),
                "best": dict(best),
            },
            "run_config": resolved_config,
            "dataset_identity": dataset.identity(),
            "feature_schema": dataset.feature_schema(),
            "preprocessing": preprocessing_mode(dataset),
            "model_dtype": config.runtime.dtype,
            "window_spec": {"history_T": net.d_model, "horizon_P": horizon, "stride": config.stride},
            "splits": config.splits.to_dict(),
            "window_report": plan.report(),
            "output_range_report": range_report,
            "metrics_history": history,
            "token_order": TOKEN_ORDER,
        }

    epoch = start_epoch
    for epoch in range(start_epoch + 1, config.training.epochs + 1):
        if max_steps is not None and global_step >= max_steps:
            epoch -= 1
            break
        weighted, n_total, skipped, steps = 0.0, 0, 0, 0
        for batch in train_loader:
            if max_steps is not None and global_step >= max_steps:
                break
            result = train_step(model, optimizer, batch, device=device, grad_clip_norm=config.training.grad_clip_norm)
            if result.skipped:
                skipped += 1
                continue
            global_step += 1
            steps += 1
            weighted += float(result.loss) * result.n_targets
            n_total += result.n_targets
        evaluation = {name: res.aggregate() for name, res in evaluate_all().items()}
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "steps": steps,
            "skipped_empty_target_batches": skipped,
            "train_loss_weighted": _safe_div(weighted, n_total),
            "evaluation": evaluation,
        }
        history.append(record)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        val_mse = evaluation.get("validation", {}).get("mse")
        improved = val_mse is not None and (best["validation_mse"] is None or val_mse < best["validation_mse"])
        if improved:
            best = {"validation_mse": val_mse, "epoch": epoch, "global_step": global_step}
        payload = checkpoint_payload(epoch)
        atomic_torch_save(payload, output_dir / "checkpoint_last.pt")
        if improved:
            atomic_torch_save(payload, output_dir / "checkpoint_best.pt")
        log(
            f"epoch {epoch} step {global_step}: train_loss={record['train_loss_weighted']} "
            + ", ".join(f"{k} mse={v['mse']:.6g}" for k, v in evaluation.items())
        )

    final = {name: res.report(dataset.feature_ids) for name, res in evaluate_all().items()}
    summary = {
        "purpose": "joint predictive self-supervision of ACHGateFeature + ACHGatePrediction",
        "caveat": "raw-scale MSE (normalisation deferred); results show wiring/trainability, not biomedical usefulness",
        "output_dir": str(output_dir.resolve()),
        "seed": seed,
        "epochs_completed": epoch,
        "global_step": global_step,
        "best": best,
        "dataset": dataset.summary(),
        "dataset_identity": dataset.identity(),
        "window_report": plan.report(),
        "parameters": _parameter_report(model, net),
        "attention_cost_per_train_batch": attention_cost(net, batch_size=config.training.batch_size, dtype=config.runtime.dtype),
        "output_range_report": range_report,
        "final_evaluation": final,
        "metrics_history": history,
        "environment": _environment(device, dtype),
        "elapsed_seconds": round(time.time() - started, 3),
        "peak_rss_bytes": peak_rss_bytes(),
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- checkpoint evaluation
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    dataset_path: str | Path | None = None,
    partitions: Sequence[str] | None = None,
    date_range: DateRange | None = None,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    payload = load_checkpoint(checkpoint_path)
    path = Path(dataset_path) if dataset_path is not None else Path(payload["dataset_identity"]["path"])
    dataset = load_dataset(path)
    compatibility = check_inference_compatibility(payload, dataset)
    torch_device = resolve_device(device)
    model = model_from_checkpoint(payload, torch_device).eval()
    net = model.config
    horizon = net.prediction.d_p
    if date_range is not None:
        ranges = [("custom", date_range)]
    else:
        splits = SplitSpec.from_dict(payload["splits"]).partitions()
        ranges = [(name, rng) for name, rng in splits if partitions is None or name in partitions]
        if not ranges:
            raise ValueError(f"none of the requested partitions {partitions} is defined in the checkpoint splits")
    plan = plan_windows(
        dataset.mask, dataset.dates, history=net.d_model, horizon=horizon, stride=payload["window_spec"]["stride"], ranges=ranges
    )
    values, mask = to_model_tensors(dataset.observations, dataset.mask, model.feature.conv.weight.dtype)
    results: dict[str, Any] = {}
    for name, part in plan.partitions.items():
        if not part.usable:
            results[name] = {"aggregate": {"windows": 0, "observed_targets": 0, "mse": None}, "per_signal": []}
            continue
        loader = _loader(values, mask, part.origins, net, batch_size, shuffle=False)
        results[name] = evaluate(model, loader, torch_device).report(dataset.feature_ids)
        results[name]["output_range_report"] = output_range_compatibility(
            net.prediction.fc_combine_activation, _target_values(dataset, part.origins, horizon)
        )
    return {
        "checkpoint": {"path": str(Path(checkpoint_path).resolve()), "epoch": payload["run_state"]["epoch"]},
        "compatibility": compatibility,
        "window_report": plan.report(),
        "results": results,
        "caveat": "raw-scale errors; normalisation deferred by the dataset contract",
    }


# --------------------------------------------------------------------------- dry run
def forward_dry_run(
    config: RunConfig,
    dataset: PreparedDataset,
    *,
    max_batches: int,
    batch_size: int,
    device: str | None = None,
    backward_check: bool = False,
) -> dict[str, Any]:
    """Bounded forward pass with freshly initialised (seeded) weights; no optimizer, no training."""
    net = config.resolve_network(dataset.S)
    horizon = net.prediction.d_p
    plan = plan_windows(
        dataset.mask, dataset.dates, history=net.d_model, horizon=horizon, stride=config.stride, ranges=config.splits.partitions()
    )
    origins = sorted(o for part in plan.partitions.values() for o in part.origins)
    if not origins:
        raise ValueError("no usable windows for the dry run")
    wanted = min(len(origins), max_batches * batch_size)
    picks = sorted({origins[int(i)] for i in np.linspace(0, len(origins) - 1, wanted).round()})
    torch_device = resolve_device(device or config.runtime.device)
    dtype = config.runtime.torch_dtype
    seed_everything(config.runtime.seed, config.runtime.deterministic)
    values, mask = to_model_tensors(dataset.observations, dataset.mask, dtype)
    model = PatternMashNetwork(net).to(device=torch_device, dtype=dtype)
    loader = _loader(values, mask, picks, net, batch_size, shuffle=False)
    rss_before = peak_rss_bytes()
    started = time.time()
    batches = []
    for batch in loader:
        x, x_mask = batch["x"].to(torch_device), batch["x_mask"].to(torch_device)
        with torch.set_grad_enabled(backward_check):
            z = model.feature(x, x_mask)
            y_hat = model.prediction(z)
            loss, n_targets = masked_mse(y_hat, batch["y"].to(torch_device), batch["y_mask"].to(torch_device))
            if backward_check and loss is not None:
                model.zero_grad(set_to_none=True)
                loss.backward()  # gradient check only: no optimizer exists, parameters are untouched
        batches.append(
            {
                "x_shape": list(x.shape),
                "Z_shape": list(z.shape),
                "y_hat_shape": list(y_hat.shape),
                "Z_finite": bool(torch.isfinite(z).all()),
                "y_hat_finite": bool(torch.isfinite(y_hat).all()),
                "empty_history_slices": int((~x_mask.flatten(2).any(-1)).sum()),
                "observed_targets": n_targets,
                "masked_mse_untrained_raw_scale": None if loss is None else float(loss.detach()),
            }
        )
        if backward_check:
            batches[-1]["all_gradients_finite"] = all(
                p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()
            )
    return {
        "purpose": "bounded forward dry run with seeded random initialisation (no optimizer, no training)",
        "network": net.to_dict(),
        "parameters": _parameter_report(model, net),
        "attention_cost_per_batch": attention_cost(net, batch_size=batch_size, dtype=config.runtime.dtype),
        "window_report": plan.report(),
        "windows_evaluated": len(picks),
        "batches": batches,
        "backward_check": backward_check,
        "elapsed_seconds": round(time.time() - started, 3),
        "peak_rss_bytes_before": rss_before,
        "peak_rss_bytes_after": peak_rss_bytes(),
        "environment": _environment(torch_device, dtype),
    }
