#!/usr/bin/env python
"""PatternMash joint self-supervised training (regular PyTorch, terminal progress).

Trains the existing Feature Reveal Subnet (``ACHGateFeature``) and Prediction
Subnet (``ACHGatePrediction``) jointly by masked prediction error. Everything
model-related is reused from ``patternmash_network``:

* versions come from the authoritative planner (``build_timeline`` ->
  ``plan_versions``): ``V = max(0, D - P)`` is derived, never configured;
* one logical optimizer update is the library's ``train_update`` (count all
  scorable targets, clear gradients once, back-propagate each version chunk's
  SSE / global count, one optimizer step);
* evaluation is the library's ``evaluate`` (total SSE / total scored targets);
* ``training_checkpoint.pt`` uses the library checkpoint format and
  ``feature.pt`` the library feature-only export format.

This script adds: configuration overrides, batching over independent sequences,
per-chunk progress, ``training_history.csv``, ``run_config.json``, resume, and
the automatic training-loss figure.

Usage::

    python train.py --config network/configs/train_real_T90.json --dataset DATASET_DIR --output outputs/experiments/NAME
    python train.py --resume outputs/experiments/NAME [--epochs 200]

Keep experiments under outputs/ (git-ignored): checkpoints and figures are patient-derived.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent  # repository root
for _path in (HERE, HERE / "network"):  # sibling scripts + the patternmash_network library
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Deterministic cuBLAS on CUDA (runtime.deterministic); must be set before CUDA initialises. Ignored on cpu/mps.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from patternmash_network._version import __version__
from patternmash_network.checkpoint import (
    CHECKPOINT_FORMAT,
    TOKEN_ORDER,
    atomic_torch_save,
    check_inference_compatibility,
    export_feature,
    load_checkpoint,
    preprocessing_mode,
    utc_now,
)
from patternmash_network.config import NetworkConfig
from patternmash_network.dataset import load_dataset
from patternmash_network.model import PatternMashNetwork
from patternmash_network.resources import (
    attention_cost,
    count_trainable_parameters,
    format_bytes,
)
from patternmash_network.runconfig import RunConfig, run_config_from_dict
from patternmash_network.training import (
    EvaluationResult,
    build_timeline,
    evaluate,
    seed_everything,
    train_update,
)
from patternmash_network.versions import VersionBatch, schedule_metadata

RUN_FILE_FORMAT = "patternmash.train_script.run_config.v1"
SCRIPT_SECTION = "train_script"
HISTORY_COLUMNS = [
    "epoch",
    "optimizer_step",
    "train_loss",
    "validation_loss",
    "learning_rate",
    "elapsed_seconds",
    "train_targets",
    "validation_targets",
    "skipped_updates",
]

# Only "raw" exists: the dataset contract defers normalisation and no approved
# normalisation implementation is available in the repository.
PREPROCESSING_POLICIES = {
    "raw": "raw observations; no normalisation, scaling, clipping or imputation (missing = zero + mask)",
}


class TrainingError(RuntimeError):
    """User-facing failure (printed without a traceback)."""


# --------------------------------------------------------------------------- configuration
def _script_section(raw: dict[str, Any]) -> dict[str, Any]:
    section = dict(raw.get(SCRIPT_SECTION) or {})
    unknown = sorted(set(section) - {"batch_size", "preprocessing"})
    if unknown:
        raise TrainingError(f"{SCRIPT_SECTION}: unknown key(s) {unknown}")
    section.setdefault("batch_size", 1)
    section.setdefault("preprocessing", "raw")
    if not isinstance(section["batch_size"], int) or section["batch_size"] < 1:
        raise TrainingError(f"{SCRIPT_SECTION}.batch_size must be a positive int")
    if section["preprocessing"] not in PREPROCESSING_POLICIES:
        raise TrainingError(
            f"preprocessing {section['preprocessing']!r} is not available; approved policies: "
            f"{sorted(PREPROCESSING_POLICIES)} (no approved normalisation implementation exists)"
        )
    return section


def _apply_overrides(raw: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Command-line overrides of the explicit configuration (all recorded in run_config.json)."""
    out = copy.deepcopy(raw)
    feature = out["model"]["feature"]
    optimizer = out["training"]["optimizer"]
    overrides = {
        ("model", "d_model"): args.d_model,
        ("model", "prediction", "d_p"): args.d_p,
        ("training", "epochs"): args.epochs,
        ("execution", "version_chunk_size"): args.version_chunk_size,
        ("runtime", "device"): args.device,
        ("runtime", "seed"): args.seed,
    }
    for keys, value in overrides.items():
        if value is not None:
            node = out
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
    for name in ("k", "f", "h", "d_k", "d_v", "conv_activation", "atte_activation"):
        value = getattr(args, name, None)
        if value is not None:
            feature[name] = value
    if args.lr is not None:
        optimizer["lr"] = args.lr
    if args.weight_decay is not None:
        optimizer["weight_decay"] = args.weight_decay
    section = out.setdefault(SCRIPT_SECTION, {})
    if args.batch_size is not None:
        section["batch_size"] = args.batch_size
    if args.preprocessing is not None:
        section["preprocessing"] = args.preprocessing
    return out


def _parse_run_config(raw: dict[str, Any], base_dir: Path) -> tuple[RunConfig, dict[str, Any]]:
    section = _script_section(raw)
    library_part = {key: value for key, value in raw.items() if key != SCRIPT_SECTION}
    return run_config_from_dict(library_part, base_dir=base_dir), section


def _check_device(config: RunConfig) -> torch.device:
    """Resolve the requested device; never silently switch to another one."""
    name = config.runtime.device
    try:
        device = config.runtime.torch_device()
    except RuntimeError as exc:
        raise TrainingError(f"{exc}. The device is not switched automatically; choose an available one.") from None
    if device.type == "mps" and config.runtime.dtype == "float64":
        raise TrainingError("MPS does not support float64; set runtime.dtype to float32 for --device mps")
    if device.type not in ("cpu", "mps", "cuda"):
        raise TrainingError(f"unsupported device {name!r}: use cpu, mps or cuda")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise TrainingError(f"{name!r} requested but only {torch.cuda.device_count()} CUDA device(s) are visible")
    return device


@torch.no_grad()
def evaluate_on_cpu_accumulator(
    model: PatternMashNetwork, batch: VersionBatch, partition: str, chunk: int | None, device: torch.device
) -> EvaluationResult:
    """Library ``evaluate`` for MPS: the forward pass runs on ``device``; the float64 error sums
    (unsupported by MPS) are accumulated on the CPU by the library's own ``EvaluationResult``."""
    model.eval()
    result = EvaluationResult(model.config.signal, model.config.prediction.d_p)
    pairs = batch.pairs(partition, scored_only=True)
    step = len(pairs) if chunk is None else max(1, int(chunk))
    for start in range(0, len(pairs), step):
        part = batch.gather_pairs(pairs[start : start + step], partition=partition)
        y_hat = model(part["x"].to(device), part["x_mask"].to(device)).cpu()
        result.update(y_hat, part["y"], part["valid"])
    return result


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        return f"{device} ({props.name}, {props.total_memory / 2**30:.1f} GiB)"
    return str(device)


# --------------------------------------------------------------------------- progress
class ChunkProgress:
    """Forward pre-hook that reports each executed version chunk (physical execution only)."""

    def __init__(self, device: torch.device, started: float) -> None:
        self.device, self.started = device, started
        self.tty = sys.stdout.isatty()
        self.label, self.total_pairs, self.total_chunks = "", 0, 0
        self.done_pairs = self.done_chunks = 0

    def begin(self, label: str, total_pairs: int, chunk_size: int | None) -> None:
        self.label, self.total_pairs = label, total_pairs
        self.total_chunks = 0 if total_pairs == 0 else math.ceil(total_pairs / (chunk_size or total_pairs))
        self.done_pairs = self.done_chunks = 0

    def __call__(self, _module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        if not self.total_chunks:
            return
        self.done_pairs += int(args[0].shape[1])  # gather_pairs packs [1, n_pairs, S, T]
        self.done_chunks += 1
        step = max(1, self.total_chunks // 10)
        last = self.done_chunks >= self.total_chunks
        line = (
            f"  {self.label}: chunk {self.done_chunks}/{self.total_chunks} | "
            f"versions {self.done_pairs}/{self.total_pairs} | {time.time() - self.started:7.1f}s | {self.device}"
        )
        if self.tty:
            print("\r" + line, end="\n" if last else "", flush=True)
        elif last or self.done_chunks % step == 0:
            print(line, flush=True)


# --------------------------------------------------------------------------- history
def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.10g}"


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _read_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------- training
def train(
    raw_config: dict[str, Any],
    output_dir: Path,
    *,
    dataset_paths: list[Path],
    resume: bool = False,
    show_plot: bool | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    started = time.time()
    output_dir = Path(output_dir)
    ckpt_path = output_dir / "training_checkpoint.pt"
    if not resume and output_dir.exists() and any(output_dir.iterdir()):
        raise TrainingError(
            f"{output_dir} already holds an experiment; choose a new --output or continue it with --resume {output_dir}"
        )
    if resume and not ckpt_path.exists():
        raise TrainingError(f"cannot resume: {ckpt_path} does not exist")

    config, section = _parse_run_config(raw_config, base_dir or Path.cwd())
    device = _check_device(config)
    dtype = config.runtime.torch_dtype
    chunk = config.execution.version_chunk_size
    seed_everything(config.runtime.seed, config.runtime.deterministic)

    if not dataset_paths:
        if config.dataset_path is None:
            raise TrainingError("no dataset: pass --dataset or set dataset.path in the configuration")
        dataset_paths = [config.dataset_path]
    datasets = [load_dataset(path) for path in dataset_paths]
    reference = datasets[0]
    for other in datasets[1:]:
        if other.feature_ids != reference.feature_ids or other.feature_schema_sha256 != reference.feature_schema_sha256:
            raise TrainingError(f"{other.root}: ordered signal identifiers differ from {reference.root}")
        if preprocessing_mode(other) != preprocessing_mode(reference):
            raise TrainingError(f"{other.root}: preprocessing mode differs from {reference.root}")
    net = config.resolve_network(reference.S)  # S comes from the dataset
    timelines = [build_timeline(d, net, config.splits, dtype) for d in datasets]  # V from the planner
    for timeline in timelines:
        if timeline.V == 0:
            raise TrainingError(f"{timeline.name}: V = max(0, D - P) = 0 versions; nothing to train")
    batch_size = section["batch_size"]
    batches = [VersionBatch(timelines[i : i + batch_size]) for i in range(0, len(timelines), batch_size)]

    defined = {name for name, _ in config.splits.partitions()}

    def partition_targets(name: str) -> int:
        if name not in defined:
            return 0
        return int(sum(int(t.valid_target_counts(name).sum()) for t in timelines))

    train_targets, validation_targets = partition_targets("train"), partition_targets("validation")
    if train_targets == 0:
        raise TrainingError("the training partition has no scorable (observed, eligible) target")

    torch.manual_seed(config.runtime.seed)
    model = PatternMashNetwork(net).to(device=device, dtype=dtype)
    optimizer = config.training.optimizer.build(model.parameters())
    version_policy = schedule_metadata(net.d_model, net.prediction.d_p)
    preprocessing = {"policy": section["preprocessing"], "description": PREPROCESSING_POLICIES[section["preprocessing"]]}
    resolved = config.to_dict(network=net, dataset_path=Path(dataset_paths[0]).resolve())
    resolved[SCRIPT_SECTION] = section

    run_file = {
        "format": RUN_FILE_FORMAT,
        "created_utc": utc_now(),
        "library_version": __version__,
        "run_config": resolved,
        "datasets": [str(Path(p).resolve()) for p in dataset_paths],
        "dataset_identities": [d.identity() for d in datasets],
        "signal_ids": list(reference.feature_ids),
        "derived": {
            "S": net.signal,
            "T": net.d_model,
            "P": net.prediction.d_p,
            "C": net.C,
            "N": net.N,
            "B_sequences": len(timelines),
            "V_per_sequence": [t.V for t in timelines],
            "logical_updates_per_epoch": len(batches),
        },
        "preprocessing": preprocessing,
        "library_preprocessing": preprocessing_mode(reference),
        "version_policy": version_policy,
        "resumes": [],
    }

    start_epoch, step, skipped, elapsed_before = 0, 0, 0, 0.0
    rows: list[dict[str, Any]] = []
    history_path = output_dir / "training_history.csv"
    if resume:
        payload = load_checkpoint(ckpt_path)
        if NetworkConfig.from_dict(payload["network_config"]) != net:
            raise TrainingError("cannot resume: the checkpoint architecture differs from the configuration")
        if payload.get("preprocessing_policy") != preprocessing:
            raise TrainingError("cannot resume: the preprocessing policy differs from the checkpoint")
        for d in datasets:
            check_inference_compatibility(payload, d)
        model.feature.load_state_dict(payload["feature_state_dict"], strict=True)
        model.prediction.load_state_dict(payload["prediction_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer"]["state_dict"])
        state = payload["run_state"]
        start_epoch, step = int(state["epoch"]), int(state["global_step"])
        skipped, elapsed_before = int(state.get("skipped_updates", 0)), float(state.get("elapsed_seconds", 0.0))
        torch.set_rng_state(state["torch_rng_state"])
        # Rows written after the last checkpoint (interrupted run) are discarded and recomputed.
        rows = [r for r in _read_history(history_path) if int(r["epoch"]) <= start_epoch]
        _write_history(history_path, rows)
        previous = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
        run_file["created_utc"] = previous.get("created_utc")
        run_file["resumes"] = previous.get("resumes", []) + [
            {"utc": utc_now(), "from_epoch": start_epoch, "from_step": step, "epochs": config.training.epochs,
             "device": str(device), "version_chunk_size": chunk}
        ]
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "run_config.json", run_file)

    def elapsed() -> float:
        return elapsed_before + time.time() - started

    progress = ChunkProgress(device, started - elapsed_before)
    hook = model.register_forward_pre_hook(progress)

    def evaluate_partition(name: str) -> float | None:
        if name not in defined:
            return None
        sse, count = 0.0, 0
        for batch in batches:
            pairs = batch.pairs(name, scored_only=True)
            progress.begin(f"eval {name}", len(pairs), chunk)
            if len(pairs) == 0:
                continue
            if device.type == "mps":
                result = evaluate_on_cpu_accumulator(model, batch, name, chunk, device)
            else:
                result = evaluate(model, batch, name, version_chunk_size=chunk, device=device)
            sse += float(result.sse.sum())
            count += int(result.count.sum())
        return None if count == 0 else sse / count  # total SSE / total valid targets

    saved_epoch = start_epoch if resume else -1

    def save_checkpoint(epoch: int) -> None:
        nonlocal saved_epoch
        saved_epoch = epoch
        payload = {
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
                "global_step": step,
                "skipped_updates": skipped,
                "seed": config.runtime.seed,
                "torch_rng_state": torch.get_rng_state(),
                "elapsed_seconds": elapsed(),
            },
            "run_config": resolved,
            "dataset_identity": reference.identity(),
            "dataset_identities": [d.identity() for d in datasets],
            "feature_schema": reference.feature_schema(),
            "preprocessing": preprocessing_mode(reference),
            "preprocessing_policy": preprocessing,
            "model_dtype": config.runtime.dtype,
            "version_policy": version_policy,
            "version_plan_run_metadata": {
                "V_derived_per_sequence": [t.V for t in timelines],
                "plan_fingerprints": [t.plan.fingerprint() for t in timelines],
                "note": "run metadata only; V is re-derived for any other timeline",
            },
            "execution": config.execution.to_dict(),
            "training": config.training.to_dict(),
            "splits": config.splits.to_dict(),
            "token_order": TOKEN_ORDER,
        }
        atomic_torch_save(payload, ckpt_path)
        # Feature-only export through the library (no predictor inside), plus the preprocessing policy.
        staging = output_dir / ".feature.pt.staging"
        staging.unlink(missing_ok=True)
        export_feature(ckpt_path, staging)
        feature_payload = torch.load(staging, map_location="cpu", weights_only=True)
        feature_payload["preprocessing_policy"] = preprocessing
        feature_payload["signal_ids"] = list(reference.feature_ids)
        feature_payload["training_epoch"], feature_payload["optimizer_step"] = epoch, step
        atomic_torch_save(feature_payload, output_dir / "feature.pt")
        staging.unlink(missing_ok=True)

    lr = optimizer.param_groups[0]["lr"]
    print(
        f"PatternMash training | device {describe_device(device)} | dtype {config.runtime.dtype} | preprocessing {section['preprocessing']}\n"
        f"  sequences B={len(timelines)} (batch_size {batch_size}, {len(batches)} logical update(s)/epoch) | "
        f"S={net.signal} T={net.d_model} P={net.prediction.d_p} C={net.C} N={net.N}\n"
        f"  derived V per sequence: {[t.V for t in timelines]} | scorable targets: train {train_targets}, "
        f"validation {validation_targets}\n"
        f"  parameters: feature {count_trainable_parameters(model.feature)}, "
        f"prediction {count_trainable_parameters(model.prediction)} | version_chunk_size {chunk}",
        flush=True,
    )
    pairs_per_chunk = min(chunk or max(t.V for t in timelines), max(t.V for t in timelines))
    cost = attention_cost(net, pairs=pairs_per_chunk, dtype=config.runtime.dtype)
    print(f"  attention score matrices per chunk: {format_bytes(cost['score_matrix_bytes_per_pair'] * pairs_per_chunk)}",
          flush=True)

    try:
        if start_epoch == 0 and not rows:
            initial_train, initial_val = evaluate_partition("train"), evaluate_partition("validation")
            rows.append(_row(0, 0, initial_train, initial_val, lr, elapsed(), train_targets, validation_targets, 0))
            _write_history(history_path, rows)
            save_checkpoint(0)  # an interrupted run can always be resumed
            print(f"epoch 0 (initialisation) | train {_short(initial_train)} | val {_short(initial_val)}", flush=True)

        epochs, interval, max_steps = config.training.epochs, config.training.eval_interval, config.training.max_steps
        epoch = start_epoch
        for epoch in range(start_epoch + 1, epochs + 1):
            if max_steps is not None and step >= max_steps:
                epoch -= 1
                break
            sse, count = 0.0, 0
            for b, batch in enumerate(batches):
                pairs = batch.pairs("train", scored_only=True)
                progress.begin(f"epoch {epoch}/{epochs} update {b + 1}/{len(batches)}", len(pairs), chunk)
                result = train_update(
                    model, optimizer, batch, partition="train", version_chunk_size=chunk,
                    grad_clip_norm=config.training.grad_clip_norm, device=device,
                )
                if result.skipped:  # no valid target: no optimizer update
                    skipped += 1
                else:
                    step += 1
                    sse += result.loss * result.n_targets
                    count += result.n_targets
            train_loss = None if count == 0 else sse / count
            final = epoch == epochs or (max_steps is not None and step >= max_steps)
            evaluate_now = epoch % interval == 0 or final
            val_loss = evaluate_partition("validation") if evaluate_now else None
            lr = optimizer.param_groups[0]["lr"]
            rows.append(_row(epoch, step, train_loss, val_loss, lr, elapsed(), count, validation_targets if evaluate_now else None, skipped))
            _write_history(history_path, rows)
            save_checkpoint(epoch)  # every epoch (small model); validation only every eval_interval
            print(
                f"epoch {epoch}/{epochs} | step {step} | train {_short(train_loss)} | val {_short(val_loss)} | "
                f"lr {lr:.3g} | {elapsed():.1f}s | {device} | checkpoint saved",
                flush=True,
            )
        if epoch > saved_epoch:
            save_checkpoint(epoch)
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        message = str(exc).lower()
        if "out of memory" not in message and "invalid buffer size" not in message:
            raise
        hint = (" With version_chunk_size=1 the attention of a single version does not fit this device; "
                f"resume on the CPU: python train.py --resume {output_dir} --device cpu") if chunk == 1 else ""
        raise TrainingError(
            f"out of memory on {device} with version_chunk_size={chunk}: lower --version-chunk-size (the logical "
            f"version count and objective are unchanged by chunking).{hint} Last saved checkpoint: {ckpt_path}"
        ) from None
    finally:
        hook.remove()

    print(f"saved {ckpt_path}, {output_dir / 'feature.pt'}, {history_path}, {output_dir / 'run_config.json'}", flush=True)
    import plot_training  # local module; no network import

    figure = plot_training.plot_history(history_path, show=show_plot)
    print(f"saved {figure}", flush=True)
    return {"output_dir": str(output_dir), "epoch": epoch, "step": step, "rows": rows, "figure": str(figure)}


def _row(epoch, step, train_loss, val_loss, lr, seconds, train_targets, val_targets, skipped) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "optimizer_step": step,
        "train_loss": _fmt(train_loss),
        "validation_loss": _fmt(val_loss),
        "learning_rate": f"{lr:.6g}",
        "elapsed_seconds": f"{seconds:.3f}",
        "train_targets": train_targets,
        "validation_targets": "" if val_targets is None else val_targets,
        "skipped_updates": skipped,
    }


def _short(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="run configuration JSON (run_config.v3 + optional train_script section)")
    p.add_argument("--dataset", type=Path, nargs="+", default=[], help="prepared dataset directory (one per sequence)")
    p.add_argument("--output", type=Path, help="new experiment directory (never overwritten)")
    p.add_argument("--resume", type=Path, metavar="EXPERIMENT_DIR", help="continue an experiment from its checkpoint")
    g = p.add_argument_group("overrides (recorded in run_config.json)")
    g.add_argument("--d-model", type=int, help="T: temporal context length (intended real-data value 90)")
    g.add_argument("--d-p", type=int, help="P: prediction length")
    g.add_argument("--k", type=int, help="convolution kernel length")
    g.add_argument("--f", type=int, help="convolution feature count")
    g.add_argument("--h", type=int, help="attention heads")
    g.add_argument("--d-k", dest="d_k", type=int, help="query/key dimension")
    g.add_argument("--d-v", dest="d_v", type=int, help="value dimension")
    g.add_argument("--conv-activation", help="existing activation name (e.g. gelu)")
    g.add_argument("--atte-activation", help="existing activation name (e.g. gelu)")
    g.add_argument("--batch-size", type=int, help="independent sequences per logical update")
    g.add_argument("--version-chunk-size", type=int, help="versions per execution chunk (memory only)")
    g.add_argument("--epochs", type=int)
    g.add_argument("--lr", type=float)
    g.add_argument("--weight-decay", type=float)
    g.add_argument("--seed", type=int)
    g.add_argument("--device", help="cpu, mps or cuda")
    g.add_argument("--preprocessing", choices=sorted(PREPROCESSING_POLICIES))
    show = p.add_mutually_exclusive_group()
    show.add_argument("--headless", action="store_true", help="save the loss figure without opening a window")
    show.add_argument("--show", action="store_true", help="always try to open the loss figure window")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    show = False if args.headless else (True if args.show else None)
    try:
        if args.resume is not None:
            if args.config or args.output:
                raise TrainingError("--resume uses the experiment's own run_config.json; omit --config/--output")
            blocked = [n for n in ("d_model", "d_p", "k", "f", "h", "d_k", "d_v", "conv_activation", "atte_activation",
                                   "lr", "weight_decay", "seed", "batch_size", "preprocessing") if getattr(args, n) is not None]
            if blocked:
                raise TrainingError(f"cannot change {blocked} when resuming; only --epochs, --device, "
                                    "--version-chunk-size may change")
            run_file = json.loads((args.resume / "run_config.json").read_text(encoding="utf-8"))
            raw = _apply_overrides(run_file["run_config"], args)
            datasets = [Path(p) for p in (args.dataset or run_file["datasets"])]
            train(raw, args.resume, dataset_paths=datasets, resume=True, show_plot=show, base_dir=args.resume)
        else:
            if args.config is None or args.output is None:
                raise TrainingError("pass --config and --output (or --resume EXPERIMENT_DIR)")
            raw = json.loads(args.config.read_text(encoding="utf-8"))
            raw = _apply_overrides(raw, args)
            train(raw, args.output, dataset_paths=list(args.dataset), show_plot=show, base_dir=args.config.resolve().parent)
    except (TrainingError, ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted: resume from the last saved checkpoint with --resume", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
