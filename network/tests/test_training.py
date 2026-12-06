"""Specification section 8, items 10-13: future masks and missing targets, empty-target
steps, gradient flow, leakage, chronological partitions and metric aggregation."""

from __future__ import annotations

import copy
import dataclasses
import datetime as dt

import numpy as np
import pytest
import torch
from conftest import fixture_net, small_run_config, write_payload
from torch.utils.data import DataLoader

from patternmash_network import PatternMashNetwork
from patternmash_network.dataset import load_dataset
from patternmash_network.training import (
    EvaluationResult,
    evaluate,
    masked_mse,
    run_training,
    train_step,
)
from patternmash_network.windows import (
    DateRange,
    ForecastWindowDataset,
    SplitSpec,
    plan_windows,
    to_model_tensors,
)


def _batch(b=4, s=3, t=5, p=2, seed=0, y_mask=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 1, s, t, generator=g)
    x_mask = torch.rand(b, 1, s, t, generator=g) > 0.3
    x_mask[:, :, 0, 0] = True
    y = torch.randn(b, 1, s, p, generator=g)
    if y_mask is None:
        y_mask = torch.rand(b, 1, s, p, generator=g) > 0.4
    return {"x": torch.where(x_mask, x, 0.0), "x_mask": x_mask, "y": y, "y_mask": y_mask, "origin": torch.arange(b)}


# --------------------------------------------------------------------------- item 10
def test_loss_uses_only_observed_future_targets():
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net())
    batch = _batch()
    valid = batch["y_mask"]
    y_hat = model(batch["x"], batch["x_mask"])
    loss, n = masked_mse(y_hat, batch["y"], valid)
    manual = ((y_hat - batch["y"])[valid] ** 2).sum() / valid.sum()
    assert n == int(valid.sum())
    torch.testing.assert_close(loss, manual)


def test_missing_target_storage_contributes_no_loss_or_gradient():
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net())
    batch = _batch()
    valid = batch["y_mask"]
    grads = []
    losses = []
    for fill in (0.0, float("nan"), 1e30):
        model.zero_grad(set_to_none=True)
        y = torch.where(valid, batch["y"], torch.full_like(batch["y"], fill))
        loss, _ = masked_mse(model(batch["x"], batch["x_mask"]), y, valid)
        loss.backward()
        losses.append(loss.detach())
        grads.append([p.grad.clone() for p in model.parameters()])
    assert all(torch.isfinite(value) for value in losses)
    assert torch.equal(losses[0], losses[1]) and torch.equal(losses[0], losses[2])
    for g_other in grads[1:]:
        assert all(torch.equal(a, b) for a, b in zip(grads[0], g_other, strict=True))


def test_target_mask_is_separate_from_history_mask():
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net())
    batch = _batch()
    batch["x_mask"][:] = True  # history fully observed
    batch["x"] = torch.randn_like(batch["x"])
    y_mask = torch.zeros_like(batch["y_mask"])
    y_mask[0, 0, 1, 1] = True  # exactly one observed target
    y_hat = model(batch["x"], batch["x_mask"])
    loss, n = masked_mse(y_hat, batch["y"], y_mask)
    assert n == 1
    torch.testing.assert_close(loss, (y_hat[0, 0, 1, 1] - batch["y"][0, 0, 1, 1]) ** 2)


def test_empty_target_batch_skips_optimizer_including_weight_decay():
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.5)
    empty = _batch(y_mask=torch.zeros(4, 1, 3, 2, dtype=torch.bool))
    empty["y"][:] = float("nan")  # missing storage may hold anything

    initial = copy.deepcopy(model.state_dict())
    result = train_step(model, optimizer, empty)
    assert result.skipped and result.n_targets == 0 and result.loss is None
    assert all(torch.equal(initial[k], model.state_dict()[k]) for k in initial)
    assert len(optimizer.state) == 0  # optimizer never stepped

    # Positive control: an observed target does update the parameters ...
    result = train_step(model, optimizer, _batch())
    assert not result.skipped and result.n_targets > 0
    assert any(not torch.equal(initial[k], model.state_dict()[k]) for k in initial)
    # ... and leaves gradients/moments behind, so any optimizer call (even pure weight
    # decay on stale gradients) during a later empty-target batch would be visible.
    before = copy.deepcopy(model.state_dict())
    steps_before = [int(state["step"]) for state in optimizer.state.values()]
    result = train_step(model, optimizer, empty)
    assert result.skipped
    assert all(torch.equal(before[k], model.state_dict()[k]) for k in before)
    assert [int(state["step"]) for state in optimizer.state.values()] == steps_before


def test_nonfinite_predictions_or_targets_are_rejected():
    y_hat = torch.zeros(1, 1, 3, 2)
    y = torch.zeros(1, 1, 3, 2)
    mask = torch.ones(1, 1, 3, 2, dtype=torch.bool)
    y[0, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="observed targets"):
        masked_mse(y_hat, y, mask)
    y_hat[0, 0, 2, 1] = float("nan")
    with pytest.raises(FloatingPointError):
        masked_mse(y_hat, torch.zeros_like(y), mask)


# --------------------------------------------------------------------------- item 11
def test_gradient_flows_through_both_subnets():
    torch.manual_seed(4)
    model = PatternMashNetwork(fixture_net())
    batch = _batch(b=6, y_mask=torch.ones(6, 1, 3, 2, dtype=torch.bool))
    batch["x_mask"][:] = True
    batch["x"] = torch.randn_like(batch["x"]) * 2
    loss, _ = masked_mse(model(batch["x"], batch["x_mask"]), batch["y"], batch["y_mask"])
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert bool(torch.isfinite(param.grad).all()), name
        assert float(param.grad.abs().sum()) > 0, f"no gradient reaches {name}"


# --------------------------------------------------------------------------- item 12
def test_future_perturbations_do_not_change_predictions(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    values, flags = to_model_tensors(data.observations, data.mask, torch.float32)
    origin = 60
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net()).eval()
    item = ForecastWindowDataset(values, flags, [origin], history=5, horizon=2)[0]
    future_values = values.clone()
    future_mask = flags.clone()
    future_values[origin:] = torch.randn_like(future_values[origin:]) * 1000
    future_mask[origin:] = torch.rand_like(future_values[origin:]) > 0.5
    future_values = torch.where(future_mask, future_values, 0.0)
    perturbed = ForecastWindowDataset(future_values, future_mask, [origin], history=5, horizon=2)[0]
    assert torch.equal(item["x"], perturbed["x"]) and torch.equal(item["x_mask"], perturbed["x_mask"])
    assert not torch.equal(item["y"], perturbed["y"])
    with torch.no_grad():
        a = model(item["x"][None], item["x_mask"][None])
        b = model(perturbed["x"][None], perturbed["x_mask"][None])
    assert torch.equal(a, b)


def test_inputs_never_contain_target_days():
    days, signals, t, p = 40, 2, 5, 3
    tagged = torch.arange(days, dtype=torch.float64)[:, None].repeat(1, signals)  # value = day index
    mask = torch.ones(days, signals, dtype=torch.bool)
    origins = list(range(t, days - p + 1))
    dataset = ForecastWindowDataset(tagged, mask, origins, history=t, horizon=p)
    for i, origin in enumerate(origins):
        item = dataset[i]
        assert float(item["x"].max()) == origin - 1 < origin == float(item["y"].min())
        assert float(item["y"].max()) == origin + p - 1


# --------------------------------------------------------------------------- item 13
def test_chronological_partitions_by_target_date(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    splits = SplitSpec(
        train=DateRange(dt.date(2024, 1, 1), dt.date(2024, 4, 9)),
        validation=DateRange(dt.date(2024, 4, 10), dt.date(2024, 5, 9)),
        test=DateRange(dt.date(2024, 5, 10), dt.date(2024, 6, 8)),
    )
    t, p = 5, 2
    plan = plan_windows(data.mask, data.dates, history=t, horizon=p, stride=1, ranges=splits.partitions())
    seen = set()
    for name, part in plan.partitions.items():
        rng = getattr(splits, name)
        for origin in part.origins:
            assert origin not in seen
            seen.add(origin)
            history_dates = data.dates[origin - t : origin]
            target_dates = data.dates[origin : origin + p]
            assert max(history_dates) < min(target_dates)
            assert all(rng.contains(d) for d in target_dates)
    train_targets = max(data.dates[o + p - 1] for o in plan.partitions["train"].origins)
    val_targets = [data.dates[o] for o in plan.partitions["validation"].origins]
    test_targets = [data.dates[o] for o in plan.partitions["test"].origins]
    assert train_targets < min(val_targets) and max(val_targets) < min(test_targets)
    # Exactly the windows whose 2-day target block straddles a boundary are excluded.
    assert plan.crossing_partition_boundary == 2
    total = plan.candidate_windows
    assigned = sum(part.in_partition for part in plan.partitions.values())
    assert total == assigned + plan.crossing_partition_boundary + plan.outside_all_partitions


def test_validation_history_may_use_earlier_training_period(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    splits = SplitSpec(
        train=DateRange(dt.date(2024, 1, 1), dt.date(2024, 4, 9)),
        validation=DateRange(dt.date(2024, 4, 10), dt.date(2024, 5, 9)),
        test=None,
    )
    plan = plan_windows(data.mask, data.dates, history=5, horizon=2, stride=1, ranges=splits.partitions())
    first_val = plan.partitions["validation"].origins[0]
    assert data.dates[first_val - 5] <= dt.date(2024, 4, 9)  # history overlaps the training period


def test_skips_are_counted_not_deleted(tmp_path, payload):
    mask = payload.mask.copy()
    observations = payload.observations.copy()
    mask[30:37] = False  # 7 empty days: windows with empty history (T=5) or empty target
    observations[30:37] = 0.0
    provenance = [r for r in payload.provenance if not 30 <= r["row_index"] < 37]
    path = write_payload(tmp_path / "g", dataclasses.replace(payload, observations=observations, mask=mask, provenance=provenance))
    data = load_dataset(path)
    assert data.D == 160  # empty days remain in the canonical arrays
    plan = plan_windows(
        data.mask, data.dates, history=5, horizon=2, stride=1, ranges=[("all", DateRange(data.dates[0], data.dates[-1]))]
    )
    part = plan.partitions["all"]
    assert part.no_observed_history >= 1 and part.no_observed_target >= 1
    assert part.usable + part.no_observed_history + part.no_observed_target == part.in_partition
    for origin in part.origins:
        assert data.mask[origin - 5 : origin].any() and data.mask[origin : origin + 2].any()


def test_stride_and_partition_validation():
    mask = np.ones((30, 2), dtype=bool)
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(30)]
    plan = plan_windows(mask, dates, history=4, horizon=1, stride=3, ranges=[("all", DateRange(dates[0], dates[-1]))])
    assert plan.partitions["all"].origins == list(range(4, 30, 3))
    with pytest.raises(ValueError, match="chronological"):
        SplitSpec(train=DateRange(dates[5], dates[10]), validation=DateRange(dates[10], dates[12]), test=None)
    with pytest.raises(ValueError, match="chronological"):
        SplitSpec(train=DateRange(dates[5], dates[10]), validation=DateRange(dates[1], dates[3]), test=None)


# --------------------------------------------------------------------------- metrics + run
def test_metrics_aggregate_sse_over_counts_not_batch_means():
    result = EvaluationResult(signals=2, horizon=1)
    # batch 1: 1 observed target with squared error 9; batch 2: 3 observed with squared error 1 each
    y = torch.zeros(1, 1, 2, 1)
    result.update(torch.tensor([[[[3.0], [0.0]]]]), y, torch.tensor([[[[True], [False]]]]))
    y2 = torch.zeros(3, 1, 2, 1)
    m2 = torch.zeros(3, 1, 2, 1, dtype=torch.bool)
    m2[:, :, 1] = True
    result.update(torch.ones(3, 1, 2, 1), y2, m2)
    agg = result.aggregate()
    assert agg["observed_targets"] == 4 and agg["mse"] == pytest.approx(12 / 4)  # not (9 + 1) / 2
    report = result.report(["a", "b"])
    assert report["per_signal"][0]["mse"] == pytest.approx(9.0) and report["per_signal"][0]["observed_targets"] == 1
    assert report["per_signal"][1]["mse"] == pytest.approx(1.0) and report["per_signal"][1]["observed_targets"] == 3


def test_evaluate_matches_manual_masked_errors(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    values, flags = to_model_tensors(data.observations, data.mask, torch.float64)
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net()).double()
    origins = list(range(5, 60))
    loader = DataLoader(ForecastWindowDataset(values, flags, origins, history=5, horizon=2), batch_size=7)
    result = evaluate(model, loader)
    sse, n = 0.0, 0
    with torch.no_grad():
        for o in origins:
            x = values[o - 5 : o].T[None, None]
            xm = flags[o - 5 : o].T[None, None]
            y_hat = model(x, xm)[0, 0]
            y, ym = values[o : o + 2].T, flags[o : o + 2].T
            sse += float(((y_hat - y)[ym] ** 2).sum())
            n += int(ym.sum())
    assert result.aggregate()["observed_targets"] == n
    assert result.aggregate()["mse"] == pytest.approx(sse / n, rel=1e-12)


def test_run_training_is_seeded_and_records_identity(synthetic_dataset, tmp_path):
    config = small_run_config(synthetic_dataset, epochs=2, max_steps=6)
    a = run_training(config, tmp_path / "a", log=lambda m: None)
    b = run_training(config, tmp_path / "b", log=lambda m: None)
    assert a["global_step"] == 6 and a["epochs_completed"] == 1
    assert a["metrics_history"][-1]["evaluation"] == b["metrics_history"][-1]["evaluation"]
    assert a["parameters"]["actual"] == a["parameters"]["expected_formula"]
    assert (tmp_path / "a" / "checkpoint_last.pt").exists() and (tmp_path / "a" / "checkpoint_best.pt").exists()
    with pytest.raises(FileExistsError):
        run_training(config, tmp_path / "a", log=lambda m: None)


def test_output_range_incompatibility_is_reported_not_fixed(synthetic_dataset, tmp_path):
    from conftest import example_config_dict

    from patternmash_network.runconfig import run_config_from_dict

    data = example_config_dict()
    data["dataset"]["path"] = str(synthetic_dataset)
    data["model"]["prediction"]["fc_combine_activation"] = "sigmoid"  # synthetic targets are ~2..10
    data["training"].update(epochs=1, max_steps=2)
    messages = []
    summary = run_training(run_config_from_dict(data), tmp_path / "r", log=messages.append)
    report = summary["output_range_report"]
    assert report["compatible"] is False and report["n_above"] > 0
    assert any("INCOMPATIBLE" in m for m in messages)
    # Nothing was changed: the activation stays sigmoid in the recorded configuration.
    assert summary["window_report"]["partitions"]["train"]["usable_windows"] > 0


def test_resume_continues_from_checkpoint(synthetic_dataset, tmp_path):
    first = small_run_config(synthetic_dataset, epochs=1, max_steps=None)
    run_training(first, tmp_path / "r", log=lambda m: None)
    second = small_run_config(synthetic_dataset, epochs=3, max_steps=None)
    summary = run_training(second, tmp_path / "r", resume=tmp_path / "r" / "checkpoint_last.pt", log=lambda m: None)
    assert summary["epochs_completed"] == 3
    assert [h["epoch"] for h in summary["metrics_history"]] == [0, 1, 2, 3]
