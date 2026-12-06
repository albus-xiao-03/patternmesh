"""Joint training objective, chunked logical updates, evaluation and run orchestration.

One *logical optimizer update* covers every real ``(b, v)`` pair of a batch of
timelines. Only scorable targets enter the loss::

    valid = M_Y & version_is_eligible & target_slot_in_partition
    loss  = sum((Y_hat[valid] - Y[valid]) ** 2) / count(valid)

``valid`` entries are selected before any arithmetic on targets, so missing
target storage contributes neither loss nor gradient. An update with no
scorable target skips zero_grad, backward and the optimizer step entirely, so
not even decoupled weight decay touches the parameters.

``version_chunk_size`` only bounds execution memory. A chunked update counts
all scorable targets first, clears gradients once, backpropagates each chunk's
squared-error SUM divided by that global count, clips after accumulation and
takes exactly one optimizer step - identical to the unchunked update.

Values are raw (normalisation is deferred by the dataset contract). Raw-scale
MSE is scale-dependent: a successful run shows wiring and trainability, not
biomedical usefulness.
"""

from __future__ import annotations

import csv
import io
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
from .resources import attention_cost, count_trainable_parameters, expected_parameter_counts
from .runconfig import RunConfig, resolve_device
from .splits import DateRange, SplitSpec
from .versions import (
    SchedulePolicy,
    VersionBatch,
    VersionedTimeline,
    assign_partitions,
    plan_summary,
    plan_versions,
    to_model_tensors,
    version_rows,
)

__all__ = [
    "EvaluationResult",
    "UpdateResult",
    "build_timeline",
    "evaluate",
    "evaluate_checkpoint",
    "forward_dry_run",
    "masked_mse",
    "peak_rss_bytes",
    "run_training",
    "seed_everything",
    "train_update",
]


# --------------------------------------------------------------------------- objective
def masked_mse(y_hat: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor | None, int]:
    """Mean squared error over ``valid`` entries only; ``(None, 0)`` when there are none."""
    if y_hat.shape != y.shape or y.shape != valid.shape:
        raise ValueError(f"y_hat {tuple(y_hat.shape)}, y {tuple(y.shape)} and valid {tuple(valid.shape)} must match")
    valid = valid.bool()
    if not bool(valid.any()):
        return None, 0
    selected_hat = y_hat[valid]
    selected_y = y[valid]
    if not bool(torch.isfinite(selected_hat).all()):
        raise FloatingPointError("the network produced non-finite predictions")
    if not bool(torch.isfinite(selected_y).all()):
        raise ValueError("observed targets contain non-finite values")
    error = selected_hat - selected_y
    return error.square().sum() / error.numel(), int(error.numel())


@dataclass(frozen=True)
class UpdateResult:
    skipped: bool
    n_targets: int
    loss: float | None
    pairs_executed: int = 0
    chunks: int = 0


def _chunks(n: int, size: int | None) -> list[tuple[int, int]]:
    step = n if size is None else max(1, int(size))
    return [(i, min(i + step, n)) for i in range(0, n, step)] if n else []


def train_update(
    model: PatternMashNetwork,
    optimizer: torch.optim.Optimizer,
    batch: VersionBatch,
    *,
    partition: str | None = "train",
    version_chunk_size: int | None = None,
    grad_clip_norm: float | None = None,
    device: torch.device | str = "cpu",
) -> UpdateResult:
    """One logical joint update over every real version of ``batch``."""
    device = torch.device(device)
    total = int(sum(int(item.valid_target_counts(partition).sum()) for item in batch.items))
    if total == 0:
        # No scorable target: no zero_grad, no backward, no optimizer step (no weight decay either).
        return UpdateResult(skipped=True, n_targets=0, loss=None)
    pairs = batch.pairs(partition, scored_only=True)  # pairs without scorable targets contribute exactly zero
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sse_sum = 0.0
    counted = 0
    chunks = _chunks(len(pairs), version_chunk_size)
    for start, stop in chunks:
        part = batch.gather_pairs(pairs[start:stop], partition=partition)
        valid = part["valid"].to(device)
        y_hat = model(part["x"].to(device), part["x_mask"].to(device))  # inputs only: targets never enter forward
        selected_hat = y_hat[valid]
        selected_y = part["y"].to(device)[valid]
        if not bool(torch.isfinite(selected_hat).all()):
            raise FloatingPointError("the network produced non-finite predictions")
        if not bool(torch.isfinite(selected_y).all()):
            raise ValueError("observed targets contain non-finite values")
        sse = (selected_hat - selected_y).square().sum()
        (sse / total).backward()
        sse_sum += float(sse.detach())
        counted += int(valid.sum())
    if counted != total:
        raise AssertionError(f"scorable-target count mismatch: planned {total}, materialised {counted}")
    if grad_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return UpdateResult(skipped=False, n_targets=total, loss=sse_sum / total, pairs_executed=len(pairs), chunks=len(chunks))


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
    n_versions: int = 0

    def __post_init__(self) -> None:
        self.sse = np.zeros(self.signals, dtype=np.float64)
        self.sae = np.zeros(self.signals, dtype=np.float64)
        self.count = np.zeros(self.signals, dtype=np.int64)
        self.sse_by_position = np.zeros(self.horizon, dtype=np.float64)
        self.count_by_position = np.zeros(self.horizon, dtype=np.int64)

    def update(self, y_hat: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> None:
        """Accumulate ``[B,V,S,P]`` predictions; only ``valid`` entries are scored."""
        if y_hat.shape != y.shape or y.shape != valid.shape:
            raise ValueError("prediction/target/validity shapes differ")
        valid = valid.bool()
        if not bool(torch.isfinite(y_hat[valid]).all()):
            raise FloatingPointError("the network produced non-finite predictions")
        if not bool(torch.isfinite(y[valid]).all()):
            raise ValueError("observed targets contain non-finite values")
        diff = torch.zeros(y.shape, dtype=torch.float64, device=y.device)
        diff[valid] = (y_hat[valid] - y[valid]).double()
        self.sse += diff.square().sum(dim=(0, 1, 3)).cpu().numpy()
        self.sae += diff.abs().sum(dim=(0, 1, 3)).cpu().numpy()
        self.count += valid.sum(dim=(0, 1, 3)).cpu().numpy()
        self.sse_by_position += diff.square().sum(dim=(0, 1, 2)).cpu().numpy()
        self.count_by_position += valid.sum(dim=(0, 1, 2)).cpu().numpy()
        self.n_versions += int(valid.flatten(2).any(-1).sum())

    def aggregate(self) -> dict[str, Any]:
        n = int(self.count.sum())
        sse = float(self.sse.sum())
        mse = _safe_div(sse, n)
        return {
            "versions": self.n_versions,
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
            "note": "Raw-scale errors (no normalisation); aggregate = total SSE / total scored targets over all "
            "versions of the partition (never an average of chunk or version means).",
        }


@torch.no_grad()
def evaluate(
    model: PatternMashNetwork,
    batch: VersionBatch,
    partition: str | None,
    *,
    version_chunk_size: int | None = None,
    device: torch.device | str = "cpu",
) -> EvaluationResult:
    """Rolling-origin evaluation: every eligible version of the partition predicts its own interval."""
    device = torch.device(device)
    model.eval()
    result = EvaluationResult(model.config.signal, model.config.prediction.d_p)
    pairs = batch.pairs(partition, scored_only=True)
    for start, stop in _chunks(len(pairs), version_chunk_size):
        part = batch.gather_pairs(pairs[start:stop], partition=partition)
        y_hat = model(part["x"].to(device), part["x_mask"].to(device))
        result.update(y_hat, part["y"].to(device), part["valid"].to(device))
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


def build_timeline(
    dataset: PreparedDataset,
    net: NetworkConfig,
    policy: SchedulePolicy,
    splits: SplitSpec | Sequence[tuple[str, DateRange]] | None,
    dtype: torch.dtype,
) -> VersionedTimeline:
    """Plan the dataset's versions and wrap it as one batch item (model dtype at runtime)."""
    plan = plan_versions(dataset.dates, T=net.d_model, P=net.prediction.d_p, policy=policy)
    assignment = None if splits is None else assign_partitions(plan, splits)
    values, mask = to_model_tensors(dataset.observations, dataset.mask, dtype)
    return VersionedTimeline(values, mask, plan, assignment=assignment, name=str(dataset.root))


def _scored_target_values(timeline: VersionedTimeline, partition: str) -> np.ndarray:
    """Observed target values of a partition's scorable slots (for the output-range report only)."""
    plan = timeline.plan
    slots = timeline.target_slot_validity(partition)
    rows = np.unique(plan.target_rows[slots])
    mask = timeline.mask.numpy()
    values = timeline.values.double().numpy()
    return values[rows][mask[rows]] if rows.size else np.zeros(0)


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


def write_version_table(path: Path, rows: list[dict[str, Any]]) -> None:
    buffer = io.StringIO(newline="")
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(buffer.getvalue().encode("utf-8"))
    tmp.replace(path)


def _unconfirmed_warning(policy: SchedulePolicy, log: Callable[[str], None]) -> None:
    if not policy.confirmed:
        log(f"WARNING: version schedule [{policy.describe()}] is {policy.status}; results depend on it")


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
    chunk = config.execution.version_chunk_size

    dataset = load_dataset(path)
    for warning in dataset.warnings:
        log(f"dataset warning: {warning}")
    net = config.resolve_network(dataset.S)
    policy = config.schedule
    _unconfirmed_warning(policy, log)
    timeline = build_timeline(dataset, net, policy, config.splits, dtype)
    plan = timeline.plan
    batch = VersionBatch([timeline])
    summary_plan = plan_summary(plan, timeline.stats, timeline.assignment)
    train_targets = int(timeline.valid_target_counts("train").sum()) if "train" in timeline.assignment.names else 0
    if train_targets == 0:
        raise ValueError(f"no scorable training targets; version plan: {json.dumps(summary_plan)}")
    range_report = output_range_compatibility(
        net.prediction.fc_combine_activation, _scored_target_values(timeline, "train")
    )
    if range_report.get("compatible") is False:
        log(f"WARNING: {range_report['message']}")

    torch.manual_seed(seed)  # parameter initialisation is seeded externally and recorded
    model = PatternMashNetwork(net).to(device=device, dtype=dtype)
    optimizer = config.training.optimizer.build(model.parameters())

    resolved_config = config.to_dict(network=net, dataset_path=path.resolve())
    version_policy = policy.metadata(plan.T, plan.P)
    start_epoch, global_step, skipped_updates = 0, 0, 0
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"validation_mse": None, "epoch": None}
    if resume is not None:
        payload = load_checkpoint(resume)
        if NetworkConfig.from_dict(payload["network_config"]) != net:
            raise ValueError("cannot resume: the checkpoint architecture differs from the configuration")
        if payload["version_policy"]["schedule"] != policy.to_dict():
            raise ValueError("cannot resume: the checkpoint was trained under a different version schedule")
        check_inference_compatibility(payload, dataset)
        model.feature.load_state_dict(payload["feature_state_dict"], strict=True)
        model.prediction.load_state_dict(payload["prediction_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer"]["state_dict"])
        state = payload["run_state"]
        start_epoch, global_step = int(state["epoch"]), int(state["global_step"])
        skipped_updates = int(state.get("skipped_updates", 0))
        torch.set_rng_state(state["torch_rng_state"])
        history = list(payload.get("metrics_history", []))
        best = dict(state.get("best", best))
        log(f"resumed from {resume} at epoch {start_epoch}, step {global_step}")
    else:
        _write_json(output_dir / "run_config.resolved.json", resolved_config)
        _write_json(output_dir / "version_plan.json", summary_plan)
        write_version_table(output_dir / "versions.csv", version_rows(plan, timeline.stats, timeline.assignment))

    eval_partitions = [name for name in ("train", "validation") if name in timeline.assignment.names]

    def evaluate_all() -> dict[str, EvaluationResult]:
        return {
            name: evaluate(model, batch, name, version_chunk_size=chunk, device=device)
            for name in eval_partitions
            if timeline.valid_target_counts(name).sum() > 0
        }

    metrics_path = output_dir / "metrics.jsonl"
    if start_epoch == 0 and not history:
        initial = {name: res.aggregate() for name, res in evaluate_all().items()}
        history.append({"epoch": 0, "global_step": 0, "train_loss": None, "evaluation": initial})
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(history[-1]) + "\n")
        log("epoch 0 (initialisation): " + ", ".join(f"{k} mse={v['mse']:.6g}" for k, v in initial.items()))

    max_steps = config.training.max_steps
    interval = config.training.eval_interval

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
                "skipped_updates": skipped_updates,
                "seed": seed,
                "torch_rng_state": torch.get_rng_state(),
                "best": dict(best),
            },
            "run_config": resolved_config,
            "dataset_identity": dataset.identity(),
            "feature_schema": dataset.feature_schema(),
            "preprocessing": preprocessing_mode(dataset),
            "model_dtype": config.runtime.dtype,
            "version_policy": version_policy,
            "version_plan_run_metadata": {
                "V_derived_for_training_timeline": plan.V,
                "plan_fingerprint": plan.fingerprint(),
                "note": "run metadata only; V is re-derived for any other timeline",
            },
            "execution": config.execution.to_dict(),
            "training": config.training.to_dict(),
            "splits": config.splits.to_dict(),
            "output_range_report": range_report,
            "metrics_history": history,
            "token_order": TOKEN_ORDER,
        }

    epoch = start_epoch
    last_loss: float | None = None
    for epoch in range(start_epoch + 1, config.training.epochs + 1):
        if max_steps is not None and global_step >= max_steps:
            epoch -= 1
            break
        result = train_update(
            model, optimizer, batch, partition="train", version_chunk_size=chunk,
            grad_clip_norm=config.training.grad_clip_norm, device=device,
        )
        if result.skipped:
            skipped_updates += 1
        else:
            global_step += 1
            last_loss = result.loss
        final_epoch = epoch == config.training.epochs or (max_steps is not None and global_step >= max_steps)
        if epoch % interval != 0 and not final_epoch:
            continue
        evaluation = {name: res.aggregate() for name, res in evaluate_all().items()}
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "skipped_empty_updates": skipped_updates,
            "train_loss": last_loss,
            "scored_train_targets_per_update": result.n_targets,
            "versions_executed_per_update": result.pairs_executed,
            "execution_chunks_per_update": result.chunks,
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
        loss_text = "none (no update with a scorable training target yet)" if last_loss is None else f"{last_loss:.6g}"
        log(f"epoch {epoch} step {global_step}: train_loss={loss_text} "
            + ", ".join(f"{k} mse={v['mse']:.6g}" for k, v in evaluation.items()))

    final = {name: res.report(dataset.feature_ids) for name, res in evaluate_all().items()}
    summary = {
        "purpose": "joint predictive self-supervision of ACHGateFeature + ACHGatePrediction",
        "caveat": "raw-scale MSE (normalisation deferred); results show wiring/trainability, not biomedical usefulness",
        "output_dir": str(output_dir.resolve()),
        "seed": seed,
        "epochs_completed": epoch,
        "global_step": global_step,
        "skipped_empty_updates": skipped_updates,
        "best": best,
        "dataset": dataset.summary(),
        "dataset_identity": dataset.identity(),
        "version_plan": summary_plan,
        "parameters": _parameter_report(model, net),
        "attention_cost_per_execution_chunk": attention_cost(
            net, pairs=min(chunk or batch.B * plan.V, batch.B * plan.V), dtype=config.runtime.dtype
        ),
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
    version_chunk_size: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    payload = load_checkpoint(checkpoint_path)
    path = Path(dataset_path) if dataset_path is not None else Path(payload["dataset_identity"]["path"])
    dataset = load_dataset(path)
    compatibility = check_inference_compatibility(payload, dataset)
    torch_device = resolve_device(device)
    model = model_from_checkpoint(payload, torch_device).eval()
    net = model.config
    policy = SchedulePolicy.from_dict(payload["version_policy"]["schedule"])
    if date_range is not None:
        ranges = [("custom", date_range)]
    else:
        splits = SplitSpec.from_dict(payload["splits"]).partitions()
        ranges = [(name, rng) for name, rng in splits if partitions is None or name in partitions]
        if not ranges:
            raise ValueError(f"none of the requested partitions {partitions} is defined in the checkpoint splits")
    timeline = build_timeline(dataset, net, policy, ranges, model.feature.conv.weight.dtype)
    batch = VersionBatch([timeline])
    results: dict[str, Any] = {}
    for name, _ in ranges:
        if timeline.valid_target_counts(name).sum() == 0:
            results[name] = {"aggregate": {"versions": 0, "observed_targets": 0, "mse": None}, "per_signal": []}
            continue
        results[name] = evaluate(model, batch, name, version_chunk_size=version_chunk_size, device=torch_device).report(
            dataset.feature_ids
        )
        results[name]["output_range_report"] = output_range_compatibility(
            net.prediction.fc_combine_activation, _scored_target_values(timeline, name)
        )
    return {
        "checkpoint": {"path": str(Path(checkpoint_path).resolve()), "epoch": payload["run_state"]["epoch"]},
        "compatibility": compatibility,
        "version_policy": payload["version_policy"],
        "version_plan": plan_summary(timeline.plan, timeline.stats, timeline.assignment),
        "results": results,
        "evaluation_note": "rolling-origin evaluation with fixed weights: each eligible version of a partition "
        "predicts its own P-day interval from the observations visible at its cutoff (which may include earlier "
        "training-period measurements); empty-history versions and boundary-crossing intervals are not scored",
        "caveat": "raw-scale errors; normalisation deferred by the dataset contract",
    }


# --------------------------------------------------------------------------- dry run
def forward_dry_run(
    config: RunConfig,
    dataset: PreparedDataset,
    *,
    max_versions: int,
    version_chunk_size: int | None = None,
    device: str | None = None,
    backward_check: bool = False,
) -> dict[str, Any]:
    """Bounded forward pass over a subset of the FULL plan with seeded random weights; no optimizer."""
    net = config.resolve_network(dataset.S)
    torch_device = resolve_device(device or config.runtime.device)
    dtype = config.runtime.torch_dtype
    seed_everything(config.runtime.seed, config.runtime.deterministic)
    timeline = build_timeline(dataset, net, config.schedule, config.splits, dtype)
    plan = timeline.plan
    batch = VersionBatch([timeline])
    candidates = np.nonzero(timeline.stats.history_eligible)[0]
    if candidates.size == 0:
        candidates = np.arange(plan.V)
    wanted = min(int(max_versions), candidates.size)
    picks = np.unique(candidates[np.linspace(0, candidates.size - 1, wanted).round().astype(np.int64)])
    torch.manual_seed(config.runtime.seed)
    model = PatternMashNetwork(net).to(device=torch_device, dtype=dtype)
    pairs = np.stack([np.zeros_like(picks), picks], axis=1)
    rss_before = peak_rss_bytes()
    started = time.time()
    chunks_report = []
    for start, stop in _chunks(len(pairs), version_chunk_size):
        part = batch.gather_pairs(pairs[start:stop], partition=None)
        x, x_mask = part["x"].to(torch_device), part["x_mask"].to(torch_device)
        t0 = time.time()
        with torch.set_grad_enabled(backward_check):
            z = model.feature(x, x_mask)
            y_hat = model.prediction(z)
            loss, n_targets = masked_mse(y_hat, part["y"].to(torch_device), part["valid"].to(torch_device))
            if backward_check and loss is not None:
                model.zero_grad(set_to_none=True)
                loss.backward()  # gradient check only: no optimizer exists, parameters are untouched
        entry = {
            "version_ids": part["pair_v"].tolist(),
            "x_shape": list(x.shape),
            "Z_shape": list(z.shape),
            "y_hat_shape": list(y_hat.shape),
            "Z_finite": bool(torch.isfinite(z).all()),
            "y_hat_finite": bool(torch.isfinite(y_hat).all()),
            "empty_pairs": int((~x_mask.flatten(2).any(-1)).sum()),
            "observed_targets": n_targets,
            "masked_mse_untrained_raw_scale": None if loss is None else float(loss.detach()),
            "seconds": round(time.time() - t0, 3),
        }
        if backward_check:
            entry["all_gradients_finite"] = all(
                p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()
            )
        chunks_report.append(entry)
    return {
        "purpose": "bounded forward dry run over a subset of the full version plan with seeded random "
        "initialisation (no optimizer, no training); the plan itself is not capped",
        "network": net.to_dict(),
        "parameters": _parameter_report(model, net),
        "version_plan": plan_summary(plan, timeline.stats, timeline.assignment),
        "versions_executed": int(picks.size),
        "version_chunk_size": version_chunk_size,
        "attention_cost_per_execution_chunk": attention_cost(
            net, pairs=min(version_chunk_size or picks.size, picks.size), dtype=config.runtime.dtype
        ),
        "chunks": chunks_report,
        "backward_check": backward_check,
        "elapsed_seconds": round(time.time() - started, 3),
        "peak_rss_bytes_before": rss_before,
        "peak_rss_bytes_after": peak_rss_bytes(),
        "environment": _environment(torch_device, dtype),
    }
