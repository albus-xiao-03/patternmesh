"""Training objective and logical updates over versions.

Acceptance items 8 (both subnets receive gradients; empty-target updates leave
parameters unchanged), 9 (chunked == unchunked outputs, loss and gradients with
unequal valid-target counts) and 10 (held-out targets never contribute training
gradients), plus metric aggregation and the training run itself.
"""

from __future__ import annotations

import copy
import datetime as dt
import json

import numpy as np
import pytest
import torch
from conftest import fixture_net, make_timeline, random_series, small_run_config

from patternmash_network import PatternMashNetwork
from patternmash_network.checkpoint import load_checkpoint
from patternmash_network.dataset import load_dataset
from patternmash_network.splits import DateRange, SplitSpec
from patternmash_network.training import (
    EvaluationResult,
    build_timeline,
    evaluate,
    masked_mse,
    run_training,
    train_update,
)
from patternmash_network.versions import VersionBatch, schedule_metadata


def _tensors(b=4, v=3, s=3, t=5, p=2, seed=0, y_mask=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, v, s, t, generator=g)
    x_mask = torch.rand(b, v, s, t, generator=g) > 0.3
    x_mask[:, :, 0, 0] = True
    y = torch.randn(b, v, s, p, generator=g)
    if y_mask is None:
        y_mask = torch.rand(b, v, s, p, generator=g) > 0.4
    return {"x": torch.where(x_mask, x, 0.0), "x_mask": x_mask, "y": y, "y_mask": y_mask}


def _splits(train_last: str = "2024-01-20", val_last: str = "2024-02-05", test_last: str = "2024-02-29") -> SplitSpec:
    day = dt.date.fromisoformat
    return SplitSpec(
        train=DateRange(dt.date(2024, 1, 1), day(train_last)),
        validation=DateRange(day(train_last) + dt.timedelta(days=1), day(val_last)),
        test=DateRange(day(val_last) + dt.timedelta(days=1), day(test_last)),
    )


def _batch(rng, days=(40, 33), signals=3, observe=0.6, splits=None):
    splits = splits or _splits()
    return VersionBatch(
        [make_timeline(*random_series(rng, d, signals, observe), T=5, P=2, splits=splits) for d in days]
    )


class RecordingSGD(torch.optim.SGD):
    """Plain SGD that records the gradients it is stepped with."""

    def __init__(self, params, lr=0.1):
        super().__init__(params, lr=lr)
        self.recorded: list[list[torch.Tensor]] = []

    def step(self, closure=None):
        self.recorded.append([p.grad.detach().clone() for group in self.param_groups for p in group["params"]])
        return super().step(closure)


def _model(seed=0):
    torch.manual_seed(seed)
    return PatternMashNetwork(fixture_net()).double()


# --------------------------------------------------------------------------- objective
def test_loss_uses_only_valid_targets():
    model = _model().float()
    batch = _tensors()
    valid = batch["y_mask"]
    y_hat = model(batch["x"], batch["x_mask"])
    loss, n = masked_mse(y_hat, batch["y"], valid)
    manual = ((y_hat - batch["y"])[valid] ** 2).sum() / valid.sum()
    assert n == int(valid.sum())
    torch.testing.assert_close(loss, manual)


def test_missing_target_storage_contributes_no_loss_or_gradient():
    model = _model().float()
    batch = _tensors()
    valid = batch["y_mask"]
    grads, losses = [], []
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


def test_target_mask_is_separate_from_input_mask():
    model = _model().float()
    batch = _tensors()
    batch["x_mask"][:] = True  # inputs fully observed
    batch["x"] = torch.randn_like(batch["x"])
    y_mask = torch.zeros_like(batch["y_mask"])
    y_mask[0, 2, 1, 1] = True  # exactly one observed target, in the third version
    y_hat = model(batch["x"], batch["x_mask"])
    loss, n = masked_mse(y_hat, batch["y"], y_mask)
    assert n == 1
    torch.testing.assert_close(loss, (y_hat[0, 2, 1, 1] - batch["y"][0, 2, 1, 1]) ** 2)


def test_nonfinite_predictions_or_targets_are_rejected():
    y_hat = torch.zeros(1, 2, 3, 2)
    y = torch.zeros(1, 2, 3, 2)
    mask = torch.ones(1, 2, 3, 2, dtype=torch.bool)
    y[0, 1, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="observed targets"):
        masked_mse(y_hat, y, mask)
    y_hat[0, 0, 2, 1] = float("nan")
    with pytest.raises(FloatingPointError):
        masked_mse(y_hat, torch.zeros_like(y), mask)


def test_update_loss_is_global_sum_over_count_of_valid_entries(rng):
    batch = _batch(rng)
    model = _model()
    expected_model = copy.deepcopy(model)
    result = train_update(model, RecordingSGD(model.parameters()), batch, partition="train")
    full = batch.materialize()
    sse, count = 0.0, 0
    with torch.no_grad():
        y_hat = expected_model(full["x"], full["x_mask"])
    for b, item in enumerate(batch.items):
        slots = torch.from_numpy(item.target_slot_validity("train"))  # [V_b, P]
        valid = full["y_mask"][b, : item.V] & slots[:, None, :]
        sse += float(((y_hat[b, : item.V] - full["y"][b, : item.V])[valid] ** 2).sum())
        count += int(valid.sum())
    assert result.n_targets == count > 0
    assert result.loss == pytest.approx(sse / count, rel=1e-12)


# --------------------------------------------------------------------------- item 8
def test_gradient_flows_through_both_subnets():
    model = _model(4).float()
    batch = _tensors(b=6, y_mask=torch.ones(6, 3, 3, 2, dtype=torch.bool))
    batch["x_mask"][:] = True
    batch["x"] = torch.randn_like(batch["x"]) * 2
    loss, _ = masked_mse(model(batch["x"], batch["x_mask"]), batch["y"], batch["y_mask"])
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert bool(torch.isfinite(param.grad).all()), name
        assert float(param.grad.abs().sum()) > 0, f"no gradient reaches {name}"


def test_empty_target_update_skips_optimizer_including_weight_decay(rng):
    values, mask = random_series(rng, 40, 3)
    empty_values, empty_mask = values.copy(), mask.copy()
    empty_mask[:20] = False  # no observed target inside the training range (2024-01-01..20)
    empty_values[:20] = np.nan  # missing storage may hold anything at the tensor boundary
    empty = VersionBatch([make_timeline(empty_values, empty_mask, T=5, P=2, splits=_splits())])
    assert empty.items[0].valid_target_counts("train").sum() == 0
    full = VersionBatch([make_timeline(values, mask, T=5, P=2, splits=_splits())])

    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.5)
    initial = copy.deepcopy(model.state_dict())
    result = train_update(model, optimizer, empty, partition="train")
    assert result.skipped and result.n_targets == 0 and result.loss is None
    assert all(torch.equal(initial[k], model.state_dict()[k]) for k in initial)
    assert len(optimizer.state) == 0

    result = train_update(model, optimizer, full, partition="train")  # positive control
    assert not result.skipped and result.n_targets > 0
    assert any(not torch.equal(initial[k], model.state_dict()[k]) for k in initial)
    before = copy.deepcopy(model.state_dict())
    steps_before = [int(state["step"]) for state in optimizer.state.values()]
    assert train_update(model, optimizer, empty, partition="train").skipped  # stale gradients exist now
    assert all(torch.equal(before[k], model.state_dict()[k]) for k in before)
    assert [int(state["step"]) for state in optimizer.state.values()] == steps_before


def test_empty_versions_do_not_enter_updates_but_keep_their_ids(rng):
    values, mask = random_series(rng, 40, 3)
    values[:6], mask[:6] = 0.0, False
    timeline = make_timeline(values, mask, T=5, P=2, splits=_splits())
    empty = np.nonzero(timeline.stats.empty_history)[0]
    assert empty.size > 0 and timeline.valid_target_counts("train")[empty].sum() == 0
    model = _model()
    result = train_update(model, RecordingSGD(model.parameters()), VersionBatch([timeline]), partition="train")
    eligible = timeline.assignment.versions_in("train") & timeline.stats.history_eligible
    assert result.pairs_executed == int((eligible & (timeline.valid_target_counts("train") > 0)).sum())
    np.testing.assert_array_equal(timeline.plan.version_ids, np.arange(timeline.V))


# --------------------------------------------------------------------------- item 9
@pytest.mark.parametrize("clip", [None, 0.05])
def test_chunked_and_unchunked_updates_agree_with_unequal_valid_counts(rng, clip):
    batch = _batch(rng, days=(41, 29), observe=0.5)
    counts = np.concatenate([item.valid_target_counts("train") for item in batch.items])
    assert len(set(counts[counts > 0].tolist())) > 2  # unequal valid-target counts per version
    reference_model = _model(7)
    results, grads, params = [], [], []
    for chunk in (None, 1, 3, 8):
        model = copy.deepcopy(reference_model)
        optimizer = RecordingSGD(model.parameters(), lr=0.05)
        results.append(train_update(model, optimizer, batch, partition="train", version_chunk_size=chunk, grad_clip_norm=clip))
        assert len(optimizer.recorded) == 1  # one optimizer step per logical update, whatever the chunking
        grads.append(optimizer.recorded[0])
        params.append([p.detach().clone() for p in model.parameters()])
    assert results[1].chunks == results[0].pairs_executed and results[0].chunks == 1
    for result, grad, param in zip(results[1:], grads[1:], params[1:], strict=True):
        assert result.n_targets == results[0].n_targets
        assert result.loss == pytest.approx(results[0].loss, rel=1e-12)
        for a, b in zip(grads[0], grad, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-13)
        for a, b in zip(params[0], param, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-13)
    if clip is not None:
        norm = torch.sqrt(sum(g.square().sum() for g in grads[0]))
        # clip_grad_norm_ scales by clip / (norm + 1e-6): the accumulated gradient was clipped.
        assert float(norm) == pytest.approx(clip, rel=1e-5)


def test_chunked_evaluation_sums_agree(rng):
    batch = _batch(rng, days=(41, 29), observe=0.5)
    model = _model(2)
    reports = [evaluate(model, batch, "train", version_chunk_size=c) for c in (None, 1, 4)]
    for other in reports[1:]:
        np.testing.assert_array_equal(other.count, reports[0].count)
        np.testing.assert_allclose(other.sse, reports[0].sse, rtol=1e-12)
        np.testing.assert_allclose(other.sae, reports[0].sae, rtol=1e-12)
        assert other.n_versions == reports[0].n_versions


def test_chunked_execution_outputs_equal_unchunked_outputs(rng):
    """Z and Y_hat of every (b, v) pair do not depend on how pairs are grouped into chunks."""
    batch = _batch(rng, days=(41, 29), observe=0.5)
    model = _model(3).eval()
    pairs = batch.pairs()  # every real pair, including empty-history and unscored versions
    assert batch.version_counts[0] != batch.version_counts[1]
    full = batch.gather_pairs(pairs, targets=False)
    with torch.no_grad():
        z_full = model.feature(full["x"], full["x_mask"])
        y_full = model.prediction(z_full)
        for size in (1, 3, 8):
            z_parts, y_parts = [], []
            for start in range(0, len(pairs), size):
                part = batch.gather_pairs(pairs[start:start + size], targets=False)
                z = model.feature(part["x"], part["x_mask"])
                z_parts.append(z)
                y_parts.append(model.prediction(z))
            torch.testing.assert_close(torch.cat(z_parts, dim=1), z_full, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(torch.cat(y_parts, dim=1), y_full, rtol=1e-12, atol=1e-12)
        tensors = batch.materialize(targets=False)  # the public [B, V] layout gives the same outputs
        z_bv = model.feature(tensors["x"], tensors["x_mask"])
    for i, (b, v) in enumerate(pairs):
        torch.testing.assert_close(z_bv[b, v], z_full[0, i], rtol=1e-12, atol=1e-12)
    assert not z_bv[~tensors["version_valid"]].any()  # collation padding stays exactly zero


# --------------------------------------------------------------------------- item 10
def test_held_out_targets_never_contribute_training_gradients(rng):
    values, mask = random_series(rng, 60, 3, observe=0.8)
    splits = _splits()
    first_held_out = 20  # row of 2024-01-21, the first validation target date
    changed = values.copy()
    changed[first_held_out:][mask[first_held_out:]] += rng.normal(size=int(mask[first_held_out:].sum())) * 50
    reference_model = _model(5)
    grads = []
    evaluations = []
    for source in (values, changed):
        batch = VersionBatch([make_timeline(source, mask, T=5, P=2, splits=splits)])
        model = copy.deepcopy(reference_model)
        optimizer = RecordingSGD(model.parameters())
        train_update(model, optimizer, batch, partition="train")
        grads.append(optimizer.recorded[0])
        evaluations.append(evaluate(reference_model, batch, "validation").aggregate()["mse"])
    for a, b in zip(*grads, strict=True):
        assert torch.equal(a, b)
    assert evaluations[0] != evaluations[1]  # positive control: the held-out values did change


def test_training_targets_lie_in_the_training_range(rng):
    timeline = make_timeline(*random_series(rng, 60, 2), T=5, P=2, splits=_splits())
    slots = timeline.target_slot_validity("train")
    rows = timeline.plan.target_rows[slots]
    assert rows.size and timeline.plan.calendar_date(int(rows.max())) <= dt.date(2024, 1, 20)


# --------------------------------------------------------------------------- metrics
def test_metrics_aggregate_sse_over_counts_not_chunk_means():
    result = EvaluationResult(signals=2, horizon=1)
    y = torch.zeros(1, 1, 2, 1)
    result.update(torch.tensor([[[[3.0], [0.0]]]]), y, torch.tensor([[[[True], [False]]]]))
    y2 = torch.zeros(1, 3, 2, 1)
    m2 = torch.zeros(1, 3, 2, 1, dtype=torch.bool)
    m2[:, :, 1] = True
    result.update(torch.ones(1, 3, 2, 1), y2, m2)
    agg = result.aggregate()
    assert agg["observed_targets"] == 4 and agg["mse"] == pytest.approx(12 / 4)  # not (9 + 1) / 2
    assert agg["versions"] == 4
    report = result.report(["a", "b"])
    assert report["per_signal"][0]["mse"] == pytest.approx(9.0) and report["per_signal"][0]["observed_targets"] == 1
    assert report["per_signal"][1]["mse"] == pytest.approx(1.0) and report["per_signal"][1]["observed_targets"] == 3


def test_evaluate_matches_manual_per_version_errors(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    net = fixture_net()
    timeline = build_timeline(data, net, None, torch.float64)
    model = _model()
    result = evaluate(model, VersionBatch([timeline]), None, version_chunk_size=17)
    values, mask = data.observations, data.mask
    D = len(values)  # noqa: N806
    assert timeline.V == D - 2
    sse = np.zeros(3)
    count = np.zeros(3, dtype=np.int64)
    with torch.no_grad():
        for o in range(2, D):  # the confirmed rule, written out: origins P..D-1
            rows = np.arange(max(0, o - 5), o)  # rolling history, left-aligned from slot 0
            x = np.zeros((3, 5))
            xm = np.zeros((3, 5), dtype=bool)
            x[:, : rows.size] = np.where(mask[rows], values[rows], 0.0).T
            xm[:, : rows.size] = mask[rows].T
            if not xm.any():
                continue  # empty-history versions are not scored
            y_hat = model(torch.from_numpy(x)[None, None], torch.from_numpy(xm)[None, None])[0, 0].numpy()
            trows = np.arange(o, min(o + 2, D))  # the final interval is padded past the timeline end
            y = np.zeros((3, 2))
            ym = np.zeros((3, 2), dtype=bool)
            y[:, : trows.size] = values[trows].T
            ym[:, : trows.size] = mask[trows].T
            sse += np.where(ym, (y_hat - y) ** 2, 0.0).sum(axis=1)
            count += ym.sum(axis=1)
    np.testing.assert_array_equal(result.count, count)
    np.testing.assert_allclose(result.sse, sse, rtol=1e-10)


# --------------------------------------------------------------------------- run
def test_run_training_is_seeded_and_records_the_version_plan(synthetic_dataset, tmp_path):
    config = small_run_config(synthetic_dataset, epochs=3, max_steps=None)
    a = run_training(config, tmp_path / "a", log=lambda m: None)
    b = run_training(config, tmp_path / "b", log=lambda m: None)
    assert a["global_step"] == 3 and a["epochs_completed"] == 3  # one logical update per epoch
    assert a["metrics_history"][-1]["evaluation"] == b["metrics_history"][-1]["evaluation"]
    assert a["parameters"]["actual"] == a["parameters"]["expected_formula"]
    for name in ("checkpoint_last.pt", "checkpoint_best.pt", "versions.csv", "version_plan.json", "metrics.jsonl"):
        assert (tmp_path / "a" / name).exists(), name
    plan = json.loads((tmp_path / "a" / "version_plan.json").read_text())
    assert plan["V_derived"] == 160 - 2 and plan["version_policy"] == schedule_metadata(5, 2)
    assert plan["first_prediction_origin_date"] == "2024-01-03" and plan["last_prediction_origin_date"] == "2024-06-08"
    assert a["metrics_history"][-1]["versions_executed_per_update"] > 0
    ckpt = load_checkpoint(tmp_path / "a" / "checkpoint_last.pt")
    assert ckpt["version_policy"] == schedule_metadata(5, 2) and ckpt["version_policy"]["confirmed"] is True
    assert ckpt["version_plan_run_metadata"]["V_derived_for_training_timeline"] == 158
    with pytest.raises(FileExistsError):
        run_training(config, tmp_path / "a", log=lambda m: None)


def test_max_steps_bounds_the_number_of_updates(synthetic_dataset, tmp_path):
    summary = run_training(small_run_config(synthetic_dataset, epochs=10, max_steps=2), tmp_path / "r", log=lambda m: None)
    assert summary["global_step"] == 2 and summary["epochs_completed"] == 2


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
    assert "target_min" not in report and "target_max" not in report  # counts only, never values
    assert any("INCOMPATIBLE" in m for m in messages)
    assert summary["version_plan"]["partitions"]["train"]["eligible_versions"] > 0


def test_resume_continues_from_checkpoint(synthetic_dataset, tmp_path):
    first = small_run_config(synthetic_dataset, epochs=1, max_steps=None)
    run_training(first, tmp_path / "r", log=lambda m: None)
    second = small_run_config(synthetic_dataset, epochs=3, max_steps=None)
    summary = run_training(second, tmp_path / "r", resume=tmp_path / "r" / "checkpoint_last.pt", log=lambda m: None)
    assert summary["epochs_completed"] == 3 and summary["global_step"] == 3
    assert [h["epoch"] for h in summary["metrics_history"]] == [0, 1, 2, 3]


def test_resume_rejects_a_checkpoint_recorded_under_another_version_rule(synthetic_dataset, tmp_path):
    run_training(small_run_config(synthetic_dataset, epochs=1, max_steps=None), tmp_path / "r", log=lambda m: None)
    payload = torch.load(tmp_path / "r" / "checkpoint_last.pt", map_location="cpu", weights_only=True)
    payload["version_policy"] = dict(payload["version_policy"], rule="origins_1_to_D-P.daily.right_aligned")
    torch.save(payload, tmp_path / "other_rule.pt")
    second = small_run_config(synthetic_dataset, epochs=2, max_steps=None)
    with pytest.raises(ValueError, match="different version schedule"):
        run_training(second, tmp_path / "r", resume=tmp_path / "other_rule.pt", log=lambda m: None)
