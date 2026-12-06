"""Command-line interface: ``python -m patternmash_network <command> ...``."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ._version import __version__

DEFAULT_SMOKE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthetic_example.json"


# ----------------------------------------------------------------------------- output helpers
def _write_report(path: str | None, payload: dict[str, Any]) -> None:
    if path:
        target = Path(path)
        if target.exists():
            raise FileExistsError(f"{target} already exists; choose a new report path")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"report written to {target}")


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _print_windows(report: dict[str, Any]) -> None:
    print(
        f"windows: T={report['history_T']} P={report['horizon_P']} stride={report['stride']} "
        f"complete candidates={report['complete_candidate_windows']} "
        f"crossing partition boundary={report['excluded_crossing_partition_boundary']} "
        f"outside partitions={report['outside_all_partitions']}"
    )
    for name, part in report["partitions"].items():
        rng = part["target_date_range"]
        print(
            f"  {name:<10} targets {rng['first_target_date']}..{rng['last_target_date']}: "
            f"in partition={part['windows_with_targets_in_partition']} "
            f"skipped(no history)={part['skipped_no_observed_history']} "
            f"skipped(no target)={part['skipped_no_observed_target']} "
            f"usable={part['usable_windows']} observed target elements={part['observed_target_elements']}"
        )


def _print_cost(cost: dict[str, Any]) -> None:
    human = cost["human"]
    print(
        f"attention: N={cost['N_tokens']} tokens, C={cost['C_latent']}, h={cost['heads']}, batch={cost['batch_size']} "
        f"-> score matrix {human['score_matrix_per_batch']} per batch; peak estimate forward "
        f"{human['forward_attention_peak_estimate']}, training {human['training_attention_peak_estimate']}; "
        f"{human['forward_gflops_per_batch']} GFLOP forward"
    )
    print(f"  backend: {cost['sdpa_backend_note']}")


def _parse_date(text: str | None) -> dt.date | None:
    return None if text is None else dt.date.fromisoformat(text)


# ----------------------------------------------------------------------------- commands
def cmd_validate_data(args: argparse.Namespace) -> int:
    from .activations import output_range_compatibility
    from .dataset import load_dataset
    from .resources import attention_cost
    from .runconfig import load_run_config
    from .training import _target_values, forward_dry_run
    from .windows import plan_windows

    dataset = load_dataset(args.dataset)
    summary = dataset.summary()
    report: dict[str, Any] = {"contract": "patternmash.dataset.v1", "valid": True, "dataset": summary}
    print(f"VALID patternmash.dataset.v1 generation: {dataset.root}")
    print(
        f"  D={dataset.D} days ({summary['first_date']}..{summary['last_date']}), S={dataset.S} signals, "
        f"observed cells={summary['observed_cells']} ({summary['observed_fraction']:.4%}), "
        f"observed zeros={summary['observed_zero_values']}, empty days={summary['days_without_observations']}"
    )
    print(f"  manifest sha256={dataset.manifest_sha256}  feature schema sha256={dataset.feature_schema_sha256}")
    prov = summary["provenance"]
    print(
        f"  provenance: {prov['n_records']} records cover all {prov['n_observed_cells']} observed cells "
        f"({prov['n_duplicate_records']} consolidated duplicates)"
    )
    for warning in dataset.warnings:
        print(f"  warning: {warning}")
    if args.dry_run and not args.config:
        raise ValueError("--dry-run requires --config")
    if args.config:
        config = load_run_config(args.config)
        net = config.resolve_network(dataset.S)
        print(f"model: {net.describe()}")
        plan = plan_windows(
            dataset.mask,
            dataset.dates,
            history=net.d_model,
            horizon=net.prediction.d_p,
            stride=config.stride,
            ranges=config.splits.partitions(),
        )
        report["network"] = net.to_dict()
        report["windows"] = plan.report()
        _print_windows(plan.report())
        batch_size = args.batch_size or config.training.batch_size
        cost = attention_cost(net, batch_size=batch_size, dtype=config.runtime.dtype)
        report["attention_cost"] = cost
        _print_cost(cost)
        ranges = {}
        for name, part in plan.partitions.items():
            if part.usable:
                ranges[name] = output_range_compatibility(
                    net.prediction.fc_combine_activation, _target_values(dataset, part.origins, net.prediction.d_p)
                )
                if ranges[name].get("compatible") is False:
                    print(f"  WARNING ({name}): {ranges[name]['message']}")
        report["output_range_report"] = ranges
        if args.dry_run:
            dry = forward_dry_run(
                config,
                dataset,
                max_batches=args.max_batches,
                batch_size=batch_size,
                device=args.device,
                backward_check=args.backward_check,
            )
            report["dry_run"] = dry
            ok = all(b["Z_finite"] and b["y_hat_finite"] for b in dry["batches"])
            print(
                f"dry run: {len(dry['batches'])} batch(es), {dry['windows_evaluated']} windows, "
                f"Z {dry['batches'][0]['Z_shape']}, y_hat {dry['batches'][0]['y_hat_shape']}, "
                f"finite={ok}, {dry['elapsed_seconds']} s, peak RSS {dry['peak_rss_bytes_after'] / 2**20:.0f} MiB"
            )
            if not ok:
                _write_report(args.report, report)
                return 1
    _write_report(args.report, report)
    return 0


def cmd_smoke_test(args: argparse.Namespace) -> int:
    from .checkpoint import (
        export_feature,
        load_checkpoint,
        load_feature_export,
        model_from_checkpoint,
    )
    from .dataset import load_dataset
    from .extract import extract_features
    from .model import PatternMashNetwork
    from .resources import (
        count_trainable_parameters,
        expected_parameter_counts,
        expected_parameter_shapes,
    )
    from .runconfig import load_run_config
    from .synthetic import write_synthetic_dataset
    from .training import evaluate_checkpoint, run_training
    from .windows import ForecastWindowDataset, to_model_tensors

    config = load_run_config(args.config or DEFAULT_SMOKE_CONFIG)
    if config.synthetic_data is None:
        raise ValueError("smoke-test needs a configuration with a synthetic_data section")
    temporary = args.workdir is None
    workdir = Path(tempfile.mkdtemp(prefix="patternmash-smoke-")) if temporary else Path(args.workdir)
    if not temporary:
        if workdir.exists() and any(workdir.iterdir()):
            raise FileExistsError(f"{workdir} exists and is not empty")
        workdir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    print("EXPLICITLY SYNTHETIC smoke test: verifies implementation wiring and trainability only;")
    print("it says nothing about real-data generalisation or biomedical usefulness.")
    started = time.time()
    try:
        dataset_dir = write_synthetic_dataset(workdir / "synthetic_dataset", config.synthetic_data)
        dataset = load_dataset(dataset_dir)
        check("synthetic dataset satisfies patternmash.dataset.v1", True, f"D={dataset.D} S={dataset.S}")
        net = config.resolve_network(dataset.S)
        torch.manual_seed(config.runtime.seed)
        probe = PatternMashNetwork(net)
        expected = expected_parameter_counts(net)
        actual = {
            "feature": count_trainable_parameters(probe.feature),
            "predictor": count_trainable_parameters(probe.prediction),
            "total": count_trainable_parameters(probe),
        }
        check("parameter counts match the general formulas", actual == expected, {"actual": actual, "expected": expected})
        shapes = {name: tuple(p.shape) for name, p in probe.named_parameters()}
        check("parameter shapes match the specification", shapes == expected_parameter_shapes(net), shapes)
        if (net.signal, net.d_model, net.N, net.C) == (3, 5, 15, 6):
            check(
                "section-6 fixture: N=15, C=6, 160 + 108 = 268 parameters",
                (actual["feature"], actual["predictor"], actual["total"]) == (160, 108, 268),
                actual,
            )
        values, mask = to_model_tensors(dataset.observations, dataset.mask, torch.float32)
        origins = list(range(net.d_model, net.d_model + 4))
        batch = torch.utils.data.default_collate(
            [ForecastWindowDataset(values, mask, origins, history=net.d_model, horizon=net.P)[i] for i in range(4)]
        )
        z = probe.feature(batch["x"], batch["x_mask"])
        y_hat = probe.prediction(z)
        check(
            "forward shapes Z=[B,V,N,C], y_hat=[B,V,S,P]",
            tuple(z.shape) == (4, 1, net.N, net.C) and tuple(y_hat.shape) == (4, 1, net.S, net.P),
            {"Z": list(z.shape), "y_hat": list(y_hat.shape)},
        )

        summary = run_training(config, workdir / "run", dataset_path=dataset_dir, log=lambda m: print(f"  {m}"))
        history = summary["metrics_history"]
        first, last = history[0]["evaluation"], history[-1]["evaluation"]
        decreased = {
            name: {"initial_mse": first[name]["mse"], "final_mse": last[name]["mse"]}
            for name in first
            if name in last
        }
        check(
            "bounded optimisation lowers training MSE (trainability/wiring)",
            last["train"]["mse"] < first["train"]["mse"],
            decreased,
        )
        check(
            "validation MSE also decreases on held-out later dates",
            "validation" in last and last["validation"]["mse"] < first["validation"]["mse"],
            decreased.get("validation"),
        )

        checkpoint = workdir / "run" / "checkpoint_last.pt"
        export_path = workdir / "feature_export.pt"
        export_feature(checkpoint, export_path)
        feature_only, info = load_feature_export(export_path)
        full = model_from_checkpoint(load_checkpoint(checkpoint)).eval()
        with torch.no_grad():
            reference = full.feature(batch["x"], batch["x_mask"])
            reloaded = feature_only(batch["x"], batch["x_mask"])
        check(
            "feature-only export reproduces feature outputs without a predictor",
            torch.equal(reference, reloaded),
            f"max |diff| = {float((reference - reloaded).abs().max()):.3g}",
        )
        manifest = extract_features(export_path=export_path, dataset_path=dataset_dir, output_dir=workdir / "features")
        check(
            "feature extraction writes [W,1,N,C] features with masks and window metadata",
            manifest["features_shape"][1:] == [1, net.N, net.C],
            {"features_shape": manifest["features_shape"], "windows": manifest["windows"]},
        )
        evaluation = evaluate_checkpoint(checkpoint, dataset_path=dataset_dir, partitions=["test"])
        aggregate = evaluation["results"]["test"]["aggregate"]
        check(
            "checkpoint evaluation on the later test partition is finite",
            aggregate["mse"] is not None and np.isfinite(aggregate["mse"]),
            aggregate,
        )
    finally:
        report = {
            "purpose": "EXPLICITLY SYNTHETIC smoke test (wiring/trainability only)",
            "config": str(Path(args.config or DEFAULT_SMOKE_CONFIG).resolve()),
            "workdir": str(workdir),
            "checks": checks,
            "elapsed_seconds": round(time.time() - started, 2),
            "torch_version": str(torch.__version__),
            "library_version": __version__,
        }
        if not temporary or args.keep:
            (workdir / "smoke_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        if temporary and not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
    _write_report(args.report, report)
    failed = [c["check"] for c in checks if not c["passed"]]
    print(f"smoke test {'FAILED' if failed else 'PASSED'}: {len(checks) - len(failed)}/{len(checks)} checks in {report['elapsed_seconds']} s")
    if not temporary or args.keep:
        print(f"artifacts kept in {workdir}")
    return 1 if failed else 0


def cmd_train(args: argparse.Namespace) -> int:
    from .runconfig import load_run_config
    from .training import run_training

    config = load_run_config(args.config)
    summary = run_training(config, args.output_dir, dataset_path=args.dataset, resume=args.resume)
    print(f"training finished: epochs={summary['epochs_completed']} steps={summary['global_step']} best={summary['best']}")
    for name, result in summary["final_evaluation"].items():
        agg = result["aggregate"]
        print(f"  final {name}: observed targets={agg['observed_targets']} mse={_fmt(agg['mse'])} (raw scale)")
    print(f"outputs: {summary['output_dir']} (checkpoint_last.pt, checkpoint_best.pt if validation, metrics.jsonl, summary.json)")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .training import evaluate_checkpoint
    from .windows import DateRange

    date_range = None
    if args.first_target_date or args.last_target_date:
        if not (args.first_target_date and args.last_target_date):
            raise ValueError("--first-target-date and --last-target-date must be given together")
        if args.partition:
            raise ValueError("use either --partition or an explicit target-date range, not both")
        date_range = DateRange(_parse_date(args.first_target_date), _parse_date(args.last_target_date))
    report = evaluate_checkpoint(
        args.checkpoint,
        dataset_path=args.dataset,
        partitions=args.partition,
        date_range=date_range,
        batch_size=args.batch_size,
        device=args.device,
    )
    compat = report["compatibility"]
    print(
        f"dataset {compat['dataset_fingerprint']['path']} (manifest {compat['dataset_fingerprint']['manifest_sha256'][:12]}..., "
        f"same generation as training: {compat['same_dataset_generation_as_training']}); feature schema compatible"
    )
    _print_windows(report["window_report"])
    for name, result in report["results"].items():
        agg = result["aggregate"]
        print(f"  {name}: windows={agg['windows']} observed targets={agg['observed_targets']} mse={_fmt(agg['mse'])} (raw scale)")
        range_report = result.get("output_range_report")
        if range_report and range_report.get("compatible") is False:
            print(f"    WARNING: {range_report['message']}")
    _write_report(args.report, report)
    return 0


def cmd_export_feature(args: argparse.Namespace) -> int:
    from .checkpoint import export_feature

    info = export_feature(args.checkpoint, args.output)
    print(
        f"feature-only export written to {args.output}: ACHGateFeature with T={info['history_T']}, S={info['signal_S']}, "
        f"N={info['tokens_N']}, C={info['latent_C']}; feature schema {info['feature_schema']['sha256'][:12]}..."
    )
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .extract import extract_features

    manifest = extract_features(
        export_path=args.export,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        stride=args.stride,
        batch_size=args.batch_size,
        layout=args.layout,
        first_origin_date=_parse_date(args.first_origin_date),
        last_origin_date=_parse_date(args.last_origin_date),
        skip_empty_histories=args.skip_empty_histories,
        device=args.device,
    )
    print(
        f"extracted {manifest['windows']} window(s) -> {args.output_dir}: features {manifest['features_shape']} "
        f"({manifest['layout']} layout), masks, windows.csv, signals.csv, tokens.csv"
    )
    print(f"note: {manifest['semantics']}")
    return 0


def cmd_resources(args: argparse.Namespace) -> int:
    from .config import NetworkConfig
    from .dataset import load_dataset
    from .model import PatternMashNetwork
    from .resources import (
        attention_cost,
        count_trainable_parameters,
        expected_parameter_counts,
    )
    from .runconfig import load_run_config

    config = load_run_config(args.config)
    if args.dataset:
        signal = load_dataset(args.dataset).S
    elif args.signal:
        signal = args.signal
    elif config.model.get("signal") != "infer":
        signal = int(config.model["signal"])
    else:
        raise ValueError("the configuration infers S: pass --dataset or --signal")
    net = config.resolve_network(signal)
    batch_size = args.batch_size or config.training.batch_size
    counts = expected_parameter_counts(net)
    model = PatternMashNetwork(net)
    actual = count_trainable_parameters(model)
    print(f"model: {net.describe()}")
    print(f"parameters: feature={counts['feature']} predictor={counts['predictor']} total={counts['total']} (instantiated: {actual})")
    report: dict[str, Any] = {"network": net.to_dict(), "parameters": counts, "instantiated_total": actual}
    cost = attention_cost(net, batch_size=batch_size, dtype=config.runtime.dtype)
    report["attention_cost"] = cost
    _print_cost(cost)
    if args.history_values:
        table = []
        for t in args.history_values:
            variant = NetworkConfig.from_dict({**net.to_dict(), "d_model": t})
            row = attention_cost(variant, batch_size=batch_size, dtype=config.runtime.dtype)
            params = expected_parameter_counts(variant)["total"]
            table.append({"d_model": t, "N": row["N_tokens"], "parameters": params, **row["human"]})
            print(
                f"  T={t:>4}: N={row['N_tokens']:>7} params={params:>9} score matrix/batch={row['human']['score_matrix_per_batch']:>10} "
                f"training peak est.={row['human']['training_attention_peak_estimate']:>10}"
            )
        report["history_table"] = table
    _write_report(args.report, report)
    return 0


def cmd_synthetic_data(args: argparse.Namespace) -> int:
    from .runconfig import load_run_config
    from .synthetic import SyntheticSpec, write_synthetic_dataset

    if args.config:
        spec = load_run_config(args.config).synthetic_data
        if spec is None:
            raise ValueError("the configuration has no synthetic_data section")
    else:
        spec = SyntheticSpec(
            days=args.days,
            signals=args.signals,
            seed=args.seed,
            observe_probability=args.observe_probability,
            start_date=dt.date.fromisoformat(args.start_date),
        )
    path = write_synthetic_dataset(args.output, spec)
    print(f"EXPLICITLY SYNTHETIC patternmash.dataset.v1 generation written to {path} ({spec.to_dict()})")
    return 0


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m patternmash_network",
        description="PatternMash network: joint feature/prediction training, evaluation and feature-only extraction.",
    )
    parser.add_argument("--version", action="version", version=f"patternmash_network {__version__}")
    parser.add_argument("--debug", action="store_true", help="show full tracebacks on errors")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("validate-data", help="validate a patternmash.dataset.v1 generation read-only (optionally dry-run)")
    p.add_argument("--dataset", required=True, help="published generation directory")
    p.add_argument("--config", help="run configuration: report usable windows/targets and attention cost for it")
    p.add_argument("--dry-run", action="store_true", help="bounded forward pass with seeded random weights (needs --config)")
    p.add_argument("--max-batches", type=int, default=2, help="dry-run batch limit (default: 2)")
    p.add_argument("--batch-size", type=int, help="dry-run batch size (default: training.batch_size)")
    p.add_argument("--device", help="dry-run device (default: runtime.device)")
    p.add_argument("--backward-check", action="store_true", help="also compute gradients in the dry run (no optimizer step)")
    p.add_argument("--report", help="write the full JSON report to this new file")
    p.set_defaults(func=cmd_validate_data)

    p = sub.add_parser("smoke-test", help="EXPLICITLY SYNTHETIC end-to-end wiring/trainability check")
    p.add_argument("--config", help=f"synthetic run configuration (default: {DEFAULT_SMOKE_CONFIG})")
    p.add_argument("--workdir", help="new/empty directory for artifacts (default: temporary, deleted)")
    p.add_argument("--keep", action="store_true", help="keep the temporary working directory")
    p.add_argument("--report", help="write the JSON report to this new file")
    p.set_defaults(func=cmd_smoke_test)

    p = sub.add_parser("train", help="jointly train both subnets from an explicit run configuration")
    p.add_argument("--config", required=True, help="run configuration (.json or .toml)")
    p.add_argument("--output-dir", required=True, help="new/empty run directory (or the existing one with --resume)")
    p.add_argument("--dataset", help="override dataset.path from the configuration")
    p.add_argument("--resume", help="training checkpoint to resume from")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate a training checkpoint (per-signal and aggregate raw-scale errors)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", help="generation to evaluate on (default: the checkpoint's training dataset path)")
    p.add_argument("--partition", action="append", choices=["train", "validation", "test"], help="repeatable; default: all defined")
    p.add_argument("--first-target-date", help="ad-hoc evaluation range start (YYYY-MM-DD) instead of --partition")
    p.add_argument("--last-target-date", help="ad-hoc evaluation range end (YYYY-MM-DD)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--report", help="write the full JSON report to this new file")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export-feature", help="write a feature-only export (ACHGateFeature state + configuration)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, help="new export file (.pt)")
    p.set_defaults(func=cmd_export_feature)

    p = sub.add_parser("extract", help="extract window-context features with ACHGateFeature only")
    p.add_argument("--export", required=True, help="feature-only export file")
    p.add_argument("--dataset", required=True, help="published generation directory (new dates/values allowed)")
    p.add_argument("--output-dir", required=True, help="new output directory")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--layout", choices=["tokens", "signal_time"], default="tokens", help="[W,1,N,C] or [W,1,S,T,C]")
    p.add_argument("--first-origin-date", help="earliest origin date (YYYY-MM-DD)")
    p.add_argument("--last-origin-date", help="latest origin date (YYYY-MM-DD)")
    p.add_argument("--skip-empty-histories", action="store_true", help="omit windows without any observed history")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("resources", help="report parameter counts and attention cost for a configuration")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", help="take S from this generation")
    p.add_argument("--signal", type=int, help="S when the configuration infers it")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--history-values", type=int, nargs="*", help="also tabulate cost for these d_model values")
    p.add_argument("--report", help="write the JSON report to this new file")
    p.set_defaults(func=cmd_resources)

    p = sub.add_parser("synthetic-data", help="write an EXPLICITLY SYNTHETIC contract-compliant generation")
    p.add_argument("--output", required=True, help="new generation directory")
    p.add_argument("--config", help="take parameters from the configuration's synthetic_data section")
    p.add_argument("--days", type=int, default=160)
    p.add_argument("--signals", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--observe-probability", type=float, default=0.75)
    p.add_argument("--start-date", default="2024-01-01")
    p.set_defaults(func=cmd_synthetic_data)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, TypeError, OSError, RuntimeError, pickle.UnpicklingError) as exc:
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 2
