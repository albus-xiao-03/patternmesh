"""Command-line interface: ``python -m patternmash_network <command> ...``.

Commands: ``validate-data``, ``inspect-versions``, ``smoke-test``, ``train``,
``evaluate``, ``export-feature``, ``extract``, ``resources``, ``synthetic-data``.

Terminal output carries counts, shapes, hashes, error metrics and - unless
``--counts-only`` is given - calendar dates. Observation values are never printed.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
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

# Per-version columns that carry no calendar date (used by --counts-only).
_COUNT_COLUMNS = (
    "version_id",
    "prediction_origin_row",
    "context_valid_slots",
    "context_visible_slots",
    "context_padding_slots",
    "target_valid_slots",
    "target_padding_slots",
    "visible_observed_cells",
    "empty_history",
    "observed_target_cells",
    "partition",
    "eligible",
    "eligible_target_cells",
)


# ----------------------------------------------------------------------------- output helpers
def _new_file(path: str | Path) -> Path:
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"{target} already exists; choose a new path")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _write_report(path: str | None, payload: dict[str, Any]) -> None:
    if path:
        target = _new_file(path)
        target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"report written to {target}")


def _write_rows_csv(path: str, rows: list[dict[str, Any]]) -> None:
    target = _new_file(path)
    buffer = io.StringIO(newline="")
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    target.write_bytes(buffer.getvalue().encode("utf-8"))
    print(f"per-version table written to {target} ({len(rows)} rows)")


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return "-" if value is None else str(value)


def _print_table(rows: list[dict[str, Any]], columns: Sequence[str]) -> None:
    cells = [[_fmt(row.get(col)) for col in columns] for row in rows]
    widths = [max(len(col), *(len(r[i]) for r in cells)) if cells else len(col) for i, col in enumerate(columns)]
    print("  " + "  ".join(col.rjust(w) for col, w in zip(columns, widths, strict=True)))
    for r in cells:
        print("  " + "  ".join(c.rjust(w) for c, w in zip(r, widths, strict=True)))


def _print_plan(summary: dict[str, Any], *, counts_only: bool) -> None:
    policy = summary["version_policy"]
    print(f"version plan [{policy['status']}]: " + ", ".join(f"{k}={v}" for k, v in policy["schedule"].items()))
    print(
        f"  D={summary['D_days']} days, T={summary['T_context_slots']} context slots, "
        f"P={summary['P_prediction_slots']} -> V={summary['V_derived']} versions "
        "(derived from the timeline and prediction schedule; not configured)"
    )
    vis = summary["visible_slots_per_version"]
    line = (
        f"  versions with context padding={summary['versions_with_context_padding']}, "
        f"with boundary-padded targets={summary['versions_with_boundary_padded_targets']}, "
        f"visible slots per version {vis['min']}..{vis['max']}"
    )
    if "empty_history_versions" in summary:
        line += f", empty-history versions={summary['empty_history_versions']} (retained, not scored)"
    print(line)
    if not counts_only:
        print(
            f"  prediction origins {summary['first_prediction_origin_date']}..{summary['last_prediction_origin_date']} "
            f"(cutoffs {summary['first_cutoff_date']}..{summary['last_cutoff_date']})"
        )
    for name, part in summary.get("partitions", {}).items():
        line = f"  {name:<10} versions={part['versions']}"
        if "eligible_versions" in part:
            line += (
                f" eligible={part['eligible_versions']} empty-history={part['empty_history_versions']} "
                f"eligible observed targets={part['eligible_observed_targets']}"
            )
        if not counts_only and part.get("first_prediction_origin_date"):
            line += f" origins {part['first_prediction_origin_date']}..{part['last_prediction_origin_date']}"
        print(line)
    if "partitions" in summary:
        print(
            f"  crossing a partition boundary (excluded)={summary['versions_crossing_partition_boundary']}, "
            f"outside all partitions={summary['versions_outside_all_partitions']}"
        )
    print(f"  plan fingerprint {summary['plan_fingerprint'][:16]}")


def _print_cost(cost: dict[str, Any], *, pairs_per_update: int | None = None) -> None:
    human = cost["human"]
    print(
        f"attention: N={cost['N_tokens']} tokens per version, C={cost['C_latent']}, h={cost['heads']}: "
        f"score matrix {human['score_matrix_per_pair']} and {human['forward_gflops_per_pair']} GFLOP forward "
        "per (b,v) pair"
    )
    print(
        f"  execution chunk of {cost['pairs_per_chunk']} pair(s): score matrices {human['score_matrix_per_chunk']}; "
        f"peak estimate forward {human['forward_attention_peak_estimate']}, "
        f"training {human['training_attention_peak_estimate']} (math backend)"
    )
    if pairs_per_update is not None:
        tflop = 3 * pairs_per_update * cost["forward_flops_per_pair"] / 1e12
        print(f"  one logical training update executes {pairs_per_update} pair(s): ~{tflop:.3g} TFLOP incl. backward")
    print(f"  backend: {cost['sdpa_backend_note']}")


def _parse_date(text: str | None) -> dt.date | None:
    return None if text is None else dt.date.fromisoformat(text)


def _chunk_pairs(chunk: int | None, total: int) -> int:
    total = max(int(total), 1)
    return total if chunk is None else max(1, min(int(chunk), total))


# ----------------------------------------------------------------------------- commands
def cmd_validate_data(args: argparse.Namespace) -> int:
    from .activations import output_range_compatibility
    from .dataset import load_dataset
    from .resources import attention_cost
    from .runconfig import load_run_config
    from .training import _scored_target_values, build_timeline, forward_dry_run
    from .versions import VersionBatch, plan_summary

    if args.dry_run and not args.config:
        raise ValueError("--dry-run requires --config")
    dataset = load_dataset(args.dataset)
    summary = dataset.summary()
    report: dict[str, Any] = {"contract": "patternmash.dataset.v1", "valid": True, "dataset": summary}
    print(f"VALID patternmash.dataset.v1 generation: {dataset.root}")
    span = "" if args.counts_only else f" ({summary['first_date']}..{summary['last_date']})"
    print(
        f"  D={dataset.D} days{span}, S={dataset.S} signals, observed cells={summary['observed_cells']} "
        f"({summary['observed_fraction']:.4%}), observed zeros={summary['observed_zero_values']}, "
        f"empty days={summary['days_without_observations']}"
    )
    print(f"  manifest sha256={dataset.manifest_sha256}  feature schema sha256={dataset.feature_schema_sha256}")
    prov = summary["provenance"]
    print(
        f"  provenance: {prov['n_records']} records cover all {prov['n_observed_cells']} observed cells "
        f"({prov['n_duplicate_records']} consolidated duplicates)"
    )
    for warning in dataset.warnings:
        print(f"  warning: {warning}")
    if args.config:
        config = load_run_config(args.config)
        net = config.resolve_network(dataset.S)
        print(f"model: {net.describe()}")
        timeline = build_timeline(dataset, net, config.schedule, config.splits, config.runtime.torch_dtype)
        plan_report = plan_summary(timeline.plan, timeline.stats, timeline.assignment)
        report["network"] = net.to_dict()
        report["version_plan"] = plan_report
        _print_plan(plan_report, counts_only=args.counts_only)
        chunk = args.version_chunk_size or config.execution.version_chunk_size
        has_train = "train" in timeline.assignment.names
        train_pairs = len(VersionBatch([timeline]).pairs("train", scored_only=True)) if has_train else 0
        cost = attention_cost(net, pairs=_chunk_pairs(chunk, train_pairs), dtype=config.runtime.dtype)
        report["attention_cost"] = cost
        report["pairs_per_training_update"] = train_pairs
        _print_cost(cost, pairs_per_update=train_pairs)
        ranges: dict[str, Any] = {}
        for name in timeline.assignment.names:
            if timeline.valid_target_counts(name).sum() > 0:
                ranges[name] = output_range_compatibility(
                    net.prediction.fc_combine_activation, _scored_target_values(timeline, name)
                )
                if ranges[name].get("compatible") is False:
                    print(f"  WARNING ({name}): {ranges[name]['message']}")
        report["output_range_report"] = ranges
        if args.dry_run:
            dry = forward_dry_run(
                config,
                dataset,
                max_versions=args.max_versions,
                version_chunk_size=chunk,
                device=args.device,
                backward_check=args.backward_check,
            )
            report["dry_run"] = dry
            finite = all(c["Z_finite"] and c["y_hat_finite"] for c in dry["chunks"])
            grads = all(c.get("all_gradients_finite", True) for c in dry["chunks"])
            first = dry["chunks"][0]
            per_version = dry["elapsed_seconds"] / max(dry["versions_executed"], 1)
            print(
                f"dry run: {dry['versions_executed']} of V={plan_report['V_derived']} versions in "
                f"{len(dry['chunks'])} chunk(s): x {first['x_shape']} -> Z {first['Z_shape']}, "
                f"y_hat {first['y_hat_shape']}; finite={finite}"
                + (f", gradients finite={grads}" if args.backward_check else "")
                + f"; {dry['elapsed_seconds']} s ({per_version:.3g} s/version), "
                f"peak RSS {dry['peak_rss_bytes_after'] / 2**20:.0f} MiB"
            )
            if not (finite and grads):
                _write_report(args.report, report)
                return 1
    _write_report(args.report, report)
    return 0


def _candidate_table(dataset: Any, T: int, P: int, splits: Any) -> list[dict[str, Any]]:  # noqa: N803
    from .versions import (
        CONTEXT_PLACEMENTS,
        FINAL_INTERVAL_POLICIES,
        FIRST_ORIGINS,
        ORIGIN_STEPS,
        SchedulePolicy,
        assign_partitions,
        plan_versions,
        version_statistics,
    )

    table = []
    for first in FIRST_ORIGINS:
        for step in ORIGIN_STEPS:
            for placement in CONTEXT_PLACEMENTS:
                for final in FINAL_INTERVAL_POLICIES:
                    policy = SchedulePolicy(first, step, placement, final)
                    entry: dict[str, Any] = {
                        "first_origin": first,
                        "step": step,
                        "context": placement,
                        "final_interval": final,
                    }
                    try:
                        plan = plan_versions(dataset.dates, T=T, P=P, policy=policy)
                    except ValueError as exc:
                        entry["V"] = None
                        entry["error"] = str(exc)
                        table.append(entry)
                        continue
                    stats = version_statistics(plan, dataset.mask)
                    assignment = assign_partitions(plan, splits)
                    entry["V"] = plan.V
                    entry["empty_history"] = int(stats.empty_history.sum())
                    entry["padded_target_versions"] = int((~plan.target_valid).any(axis=1).sum())
                    for name in assignment.names:
                        eligible = assignment.versions_in(name) & stats.history_eligible
                        entry[f"{name}_eligible"] = int(eligible.sum())
                        entry[f"{name}_targets"] = int(stats.target_observed[eligible].sum())
                    entry["crossing"] = int((assignment.block == -2).sum())
                    table.append(entry)
    return table


def cmd_inspect_versions(args: argparse.Namespace) -> int:
    from .dataset import load_dataset
    from .runconfig import load_run_config
    from .versions import assign_partitions, plan_summary, plan_versions, version_rows, version_statistics

    dataset = load_dataset(args.dataset)
    config = load_run_config(args.config)
    net = config.resolve_network(dataset.S)
    T, P = net.d_model, net.prediction.d_p  # noqa: N806
    plan = plan_versions(dataset.dates, T=T, P=P, policy=config.schedule)
    stats = version_statistics(plan, dataset.mask)
    assignment = assign_partitions(plan, config.splits)
    summary = plan_summary(plan, stats, assignment)
    report: dict[str, Any] = {"dataset": dataset.identity(), "version_plan": summary}
    print(f"dataset {dataset.root}: D={dataset.D} days, S={dataset.S} signals")
    _print_plan(summary, counts_only=args.counts_only)
    rows = version_rows(plan, stats, assignment)
    if args.show:
        shown = rows if len(rows) <= 2 * args.show else rows[: args.show] + rows[-args.show :]
        columns = [c for c in (_COUNT_COLUMNS if args.counts_only else rows[0]) if c in rows[0]]
        what = "all" if len(shown) == len(rows) else f"first and last {args.show} of {len(rows)}"
        print(f"versions ({what}; counts and dates only, never values):")
        _print_table(shown, columns)
    if args.csv:
        _write_rows_csv(args.csv, rows)
    if args.compare_candidates:
        table = _candidate_table(dataset, T, P, config.splits)
        report["candidate_schedules"] = table
        print(
            f"candidate schedules (the scheduling rule is unconfirmed; T={T}, P={P}; counts only). "
            "'train_eligible'/'train_targets' = versions/observed target cells scorable for training:"
        )
        columns = ["first_origin", "step", "context", "final_interval", "V", "empty_history", "padded_target_versions"]
        columns += [f"{name}_{kind}" for name in assignment.names for kind in ("eligible", "targets")] + ["crossing"]
        _print_table([e for e in table if e["V"] is not None], columns)
        for entry in table:
            if entry["V"] is None:
                print(
                    f"  not plannable: {entry['first_origin']}/{entry['step']}/{entry['context']}/"
                    f"{entry['final_interval']}: {entry['error']}"
                )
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
    from .training import build_timeline, evaluate_checkpoint, run_training
    from .versions import VersionBatch, VersionedTimeline, plan_versions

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
    if not config.schedule.confirmed:
        print(f"version schedule [{config.schedule.describe()}] is {config.schedule.status}")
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
        timeline = build_timeline(dataset, net, config.schedule, config.splits, torch.float32)
        plan = timeline.plan
        wider = plan_versions(dataset.dates, T=net.d_model + 7, P=net.P, policy=config.schedule)
        check(
            "V is derived from the timeline and P (independent of T and of execution chunking)",
            wider.V == plan.V and np.array_equal(wider.prediction_origin, plan.prediction_origin),
            {"V": plan.V, "D": plan.D, "P": plan.P},
        )
        short_dates = dataset.dates[:-20]
        short = VersionedTimeline(
            timeline.values[:-20],
            timeline.mask[:-20],
            plan_versions(short_dates, T=net.d_model, P=net.P, policy=config.schedule),
        )
        batch = VersionBatch([timeline, short])
        tensors = batch.materialize(0, 3)
        z = probe.feature(tensors["x"], tensors["x_mask"])
        y_hat = probe.prediction(z)
        check(
            "forward shapes Z=[B,V,N,C], y_hat=[B,V,S,P] for B=2 timelines with different V_b",
            tuple(z.shape) == (2, 3, net.N, net.C)
            and tuple(y_hat.shape) == (2, 3, net.S, net.P)
            and batch.version_counts == [plan.V, short.V],
            {"Z": list(z.shape), "y_hat": list(y_hat.shape), "V_b": batch.version_counts},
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
        feature_only, _ = load_feature_export(export_path)
        full = model_from_checkpoint(load_checkpoint(checkpoint)).eval()
        with torch.no_grad():
            reference = full.feature(tensors["x"], tensors["x_mask"])
            reloaded = feature_only(tensors["x"], tensors["x_mask"])
        check(
            "feature-only export reproduces feature outputs without a predictor",
            torch.equal(reference, reloaded),
            f"max |diff| = {float((reference - reloaded).abs().max()):.3g}",
        )
        manifest = extract_features(
            export_path=export_path,
            dataset_path=dataset_dir,
            output_dir=workdir / "features",
            version_chunk_size=config.execution.version_chunk_size,
        )
        check(
            "feature extraction writes [1,V,N,C] features with masks, version ids, cutoffs and slot mappings",
            manifest["features_shape"] == [1, plan.V, net.N, net.C]
            and manifest["version_plan"]["plan_fingerprint"] == plan.fingerprint(),
            {"features_shape": manifest["features_shape"], "V_derived": manifest["version_plan"]["V_derived"]},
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
            "version_schedule": config.schedule.to_dict(),
            "version_schedule_status": config.schedule.status,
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
    print(
        f"smoke test {'FAILED' if failed else 'PASSED'}: {len(checks) - len(failed)}/{len(checks)} checks "
        f"in {report['elapsed_seconds']} s"
    )
    if not temporary or args.keep:
        print(f"artifacts kept in {workdir}")
    return 1 if failed else 0


def cmd_train(args: argparse.Namespace) -> int:
    from .runconfig import load_run_config
    from .training import run_training

    config = load_run_config(args.config)
    summary = run_training(config, args.output_dir, dataset_path=args.dataset, resume=args.resume)
    plan = summary["version_plan"]
    print(
        f"training finished: epochs={summary['epochs_completed']} optimizer steps={summary['global_step']} "
        f"skipped empty updates={summary['skipped_empty_updates']} best={summary['best']}"
    )
    print(f"  version plan: V={plan['V_derived']} [{plan['version_policy']['status']}]")
    for name, result in summary["final_evaluation"].items():
        agg = result["aggregate"]
        print(
            f"  final {name}: versions={agg['versions']} observed targets={agg['observed_targets']} "
            f"mse={_fmt(agg['mse'])} (raw scale)"
        )
    print(
        f"outputs: {summary['output_dir']} (run_config.resolved.json, version_plan.json, versions.csv, metrics.jsonl, "
        "checkpoint_last.pt, checkpoint_best.pt if validation improved, summary.json)"
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .splits import DateRange
    from .training import evaluate_checkpoint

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
        version_chunk_size=args.version_chunk_size,
        device=args.device,
    )
    compat = report["compatibility"]
    print(
        f"dataset {compat['dataset_fingerprint']['path']} (manifest {compat['dataset_fingerprint']['manifest_sha256'][:12]}, "
        f"same generation as training: {compat['same_dataset_generation_as_training']}); feature schema compatible"
    )
    _print_plan(report["version_plan"], counts_only=args.counts_only)
    for name, result in report["results"].items():
        agg = result["aggregate"]
        print(
            f"  {name}: versions={agg['versions']} observed targets={agg['observed_targets']} "
            f"mse={_fmt(agg['mse'])} (raw scale)"
        )
        range_report = result.get("output_range_report")
        if range_report and range_report.get("compatible") is False:
            print(f"    WARNING: {range_report['message']}")
    _write_report(args.report, report)
    return 0


def cmd_export_feature(args: argparse.Namespace) -> int:
    from .checkpoint import export_feature

    info = export_feature(args.checkpoint, args.output)
    print(
        f"feature-only export written to {args.output}: ACHGateFeature with T={info['history_T']}, "
        f"S={info['signal_S']}, N={info['tokens_N']}, C={info['latent_C']}, P={info['prediction_P']}; "
        f"feature schema {info['feature_schema']['sha256'][:12]}; "
        f"version schedule {info['version_policy']['status']}"
    )
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .extract import extract_features

    manifest = extract_features(
        export_path=args.export,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        version_chunk_size=args.version_chunk_size,
        layout=args.layout,
        first_origin_date=_parse_date(args.first_origin_date),
        last_origin_date=_parse_date(args.last_origin_date),
        device=args.device,
    )
    plan = manifest["version_plan"]
    print(
        f"extracted {plan['versions_extracted']} of V={plan['V_derived']} version(s) -> {args.output_dir}: "
        f"features {manifest['features_shape']} ({manifest['layout']} layout), input/token masks, version ids, "
        "prediction origins, slot mappings, versions.csv, signals.csv, tokens.csv"
    )
    print(f"version schedule: {manifest['version_policy']['status']}")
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
    pairs = args.pairs or config.execution.version_chunk_size or 1
    counts = expected_parameter_counts(net)
    model = PatternMashNetwork(net)
    actual = count_trainable_parameters(model)
    print(f"model: {net.describe()}")
    print(
        f"parameters: feature={counts['feature']} predictor={counts['predictor']} total={counts['total']} "
        f"(instantiated: {actual})"
    )
    report: dict[str, Any] = {"network": net.to_dict(), "parameters": counts, "instantiated_total": actual}
    cost = attention_cost(net, pairs=pairs, dtype=config.runtime.dtype)
    report["attention_cost"] = cost
    _print_cost(cost)
    if args.history_values:
        table = []
        for t in args.history_values:
            variant = NetworkConfig.from_dict({**net.to_dict(), "d_model": t})
            row = attention_cost(variant, pairs=pairs, dtype=config.runtime.dtype)
            params = expected_parameter_counts(variant)["total"]
            table.append({"d_model": t, "N": row["N_tokens"], "parameters": params, **row["human"]})
            print(
                f"  T={t:>4}: N={row['N_tokens']:>7} params={params:>9} "
                f"score matrix/pair={row['human']['score_matrix_per_pair']:>10} "
                f"training peak est. per chunk={row['human']['training_attention_peak_estimate']:>10}"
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
def _positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m patternmash_network",
        description="PatternMash network: joint feature/prediction training over logical forecast versions, "
        "evaluation and feature-only extraction.",
    )
    parser.add_argument("--version", action="version", version=f"patternmash_network {__version__}")
    parser.add_argument("--debug", action="store_true", help="show full tracebacks on errors")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    counts_help = "print counts only (omit calendar dates from the terminal output)"

    p = sub.add_parser("validate-data", help="validate a patternmash.dataset.v1 generation read-only (optionally dry-run)")
    p.add_argument("--dataset", required=True, help="published generation directory")
    p.add_argument("--config", help="run configuration: report the version plan, scorable targets and attention cost")
    p.add_argument("--dry-run", action="store_true", help="bounded forward pass with seeded random weights (needs --config)")
    p.add_argument(
        "--max-versions",
        type=_positive,
        default=4,
        help="dry run: number of evenly spaced versions of the FULL plan to execute (default: 4; V is not capped)",
    )
    p.add_argument(
        "--version-chunk-size",
        type=_positive,
        help="(b,v) pairs per execution chunk, memory only (default: execution.version_chunk_size)",
    )
    p.add_argument("--device", help="dry-run device (default: runtime.device)")
    p.add_argument("--backward-check", action="store_true", help="also compute gradients in the dry run (no optimizer step)")
    p.add_argument("--counts-only", action="store_true", help=counts_help)
    p.add_argument("--report", help="write the full JSON report to this new file")
    p.set_defaults(func=cmd_validate_data)

    p = sub.add_parser("inspect-versions", help="show the derived logical version plan of a generation (read-only)")
    p.add_argument("--dataset", required=True, help="published generation directory")
    p.add_argument("--config", required=True, help="run configuration (T, P, version schedule, partitions)")
    p.add_argument("--show", type=_positive, help="print the first and last N versions (dates and counts, no values)")
    p.add_argument("--csv", help="write the per-version table (dates and counts) to this new CSV file")
    p.add_argument(
        "--compare-candidates",
        action="store_true",
        help="tabulate V and scorable counts under every candidate of the unconfirmed scheduling rule",
    )
    p.add_argument("--counts-only", action="store_true", help=counts_help)
    p.add_argument("--report", help="write the JSON report to this new file")
    p.set_defaults(func=cmd_inspect_versions)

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
    p.add_argument("--version-chunk-size", type=_positive, help="(b,v) pairs per execution chunk, memory only")
    p.add_argument("--device", default="cpu")
    p.add_argument("--counts-only", action="store_true", help=counts_help)
    p.add_argument("--report", help="write the full JSON report to this new file")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export-feature", help="write a feature-only export (ACHGateFeature state + configuration)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, help="new export file (.pt)")
    p.set_defaults(func=cmd_export_feature)

    p = sub.add_parser("extract", help="extract version-context features with ACHGateFeature only")
    p.add_argument("--export", required=True, help="feature-only export file")
    p.add_argument("--dataset", required=True, help="published generation directory (new dates/values allowed)")
    p.add_argument("--output-dir", required=True, help="new output directory")
    p.add_argument("--version-chunk-size", type=_positive, help="versions per execution chunk, memory only")
    p.add_argument("--layout", choices=["tokens", "signal_time"], default="tokens", help="[1,V,N,C] or [1,V,S,T,C]")
    p.add_argument("--first-origin-date", help="earliest prediction-origin date to extract (YYYY-MM-DD)")
    p.add_argument("--last-origin-date", help="latest prediction-origin date to extract (YYYY-MM-DD)")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("resources", help="report parameter counts and attention cost for a configuration")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", help="take S from this generation")
    p.add_argument("--signal", type=_positive, help="S when the configuration infers it")
    p.add_argument("--pairs", type=_positive, help="(b,v) pairs per execution chunk (default: execution.version_chunk_size or 1)")
    p.add_argument("--history-values", type=_positive, nargs="*", help="also tabulate cost for these d_model values")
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
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, pickle.UnpicklingError) as exc:
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 2
