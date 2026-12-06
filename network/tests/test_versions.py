"""Logical version planner and per-version tensors under the CONFIRMED rule.

Acceptance items 2 (scheduler counts/mappings and boundary cases), 3 (aligned
per-version tensors with stable identity, B=2/V=3 fixture), 6 (poisoning at the
tensor boundary, including source values forbidden by the cutoff), 8 (empty
versions keep their identities) and 10 (future availability never enters the
forward inputs; chronological partitions).

The rule (user decision, 2026-12-06; zero-based rows): prediction origins
``o = P, ..., D-1`` one calendar day apart, so ``V = max(0, D - P)``; the history
``[max(0, o - T), o)`` is placed from input slot 0 with the remaining slots padded
and masked (rolling once ``o > T``); the targets are ``[o, o + P)`` with positions
past the timeline end padded and ``M_Y = False``. The planner is compared with an
independent calendar enumeration (``reference.reference_plan``).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json

import numpy as np
import pytest
import reference as ref
import torch
from conftest import START, calendar, fixture_net, make_timeline, random_series

from patternmash_network import PatternMashNetwork
from patternmash_network.splits import DateRange, SplitSpec
from patternmash_network.versions import (
    SCHEDULE_FORMAT,
    SCHEDULE_RULE,
    VersionBatch,
    assign_partitions,
    check_schedule_metadata,
    plan_summary,
    plan_versions,
    schedule_metadata,
    verify_plan,
    version_rows,
)


# =========================================================================== the rule is fixed
def test_the_confirmed_rule_is_fixed_and_recorded():
    meta = schedule_metadata(5, 2)
    assert meta["confirmed"] is True and meta["rule"] == SCHEDULE_RULE and meta["format"] == SCHEDULE_FORMAT
    assert (meta["T"], meta["P"]) == (5, 2) and "max(0, D - P)" in meta["definitions"]["V"]
    check_schedule_metadata(meta, T=5, P=2, source="file")
    with pytest.raises(TypeError):
        plan_versions(calendar(5), T=2, P=1, policy={})  # nothing to choose: there is no schedule argument
    others = (
        {**meta, "rule": "origins_1_to_D-P.daily"},
        {**meta, "format": "patternmash_network.version_schedule.v1"},
        {"schedule": "unconfirmed_candidate", "confirmed": False},
        None,
    )
    for other in others:
        with pytest.raises(ValueError, match="different version schedule"):
            check_schedule_metadata(other, T=5, P=2, source="file")
    for t, p in ((6, 2), (5, 3)):
        with pytest.raises(ValueError, match="disagree"):
            check_schedule_metadata(meta, T=t, P=p, source="file")


# =========================================================================== item 2
_SIZES = [  # (D, T, P): no version, one version, T < P, T = 1, D < T, rolling, padded final intervals
    (1, 1, 1), (2, 3, 2), (3, 3, 3), (2, 1, 1), (4, 5, 3), (3, 2, 1), (5, 5, 2), (6, 3, 4),
    (9, 4, 2), (10, 7, 3), (12, 12, 1), (17, 5, 2), (17, 2, 5), (31, 90, 7), (40, 1, 1), (40, 3, 9),
]


def _compare_with_reference(D, T, P):  # noqa: N803
    dates = calendar(D)
    expected = ref.reference_plan(dates, T, P)
    plan = plan_versions(dates, T=T, P=P)
    assert plan.V == len(expected) == max(0, D - P)
    assert plan.input_rows.shape == (plan.V, T) and plan.target_rows.shape == (plan.V, P)
    np.testing.assert_array_equal(plan.version_ids, np.arange(plan.V))
    for v, version in enumerate(expected):
        rows = [-1 if r is None else r for _, r in version["inputs"]]
        assert plan.origin_date(v) == version["origin"] and plan.cutoff_date(v) == version["cutoff"]
        assert plan.input_rows[v].tolist() == rows
        assert plan.input_valid[v].tolist() == plan.input_visible[v].tolist() == [r >= 0 for r in rows]
        assert [plan.calendar_date(r) if r >= 0 else None for r in rows] == [d for d, _ in version["inputs"]]
        assert plan.target_rows[v].tolist() == [-1 if r is None else r for _, r in version["targets"]]
        assert plan.target_valid[v].tolist() == [r is not None for _, r in version["targets"]]


@pytest.mark.parametrize("size", _SIZES, ids=lambda s: f"D{s[0]}-T{s[1]}-P{s[2]}")
def test_planner_matches_independent_calendar_enumeration(size):
    _compare_with_reference(*size)


def test_planner_matches_the_enumeration_on_a_grid_of_small_timelines():
    for D in range(1, 13):  # noqa: N806
        for T in range(1, 6):  # noqa: N806
            for P in range(1, 5):  # noqa: N806
                _compare_with_reference(D, T, P)


def test_V_is_max_0_D_minus_P_and_independent_of_T_sparsity_batch_and_chunking(rng):  # noqa: N802
    for D in range(1, 26):  # noqa: N806
        for P in range(1, 7):  # noqa: N806
            for T in (1, 3, P + 1, 90):  # noqa: N806
                plan = plan_versions(calendar(D), T=T, P=P)
                assert plan.V == max(0, D - P)
                np.testing.assert_array_equal(plan.prediction_origin, np.arange(P, D))
    with pytest.raises(ValueError, match="empty"):
        plan_versions((), T=3, P=1)
    # Observation sparsity: an all-unobserved timeline has the same plan (every version empty, none dropped).
    values, mask = random_series(rng, 30, 3)
    dense = make_timeline(values, mask, T=6, P=2)
    blank = make_timeline(np.zeros_like(values), np.zeros_like(mask), T=6, P=2)
    assert dense.V == blank.V == 28 and dense.plan.fingerprint() == blank.plan.fingerprint()
    assert blank.stats.empty_history.all()
    # Batch size: each item keeps its own V.
    other = make_timeline(*random_series(rng, 30, 3), T=6, P=2)
    assert VersionBatch([dense]).version_counts == [28]
    batch = VersionBatch([dense, other, blank])
    assert batch.version_counts == [28, 28, 28] and batch.V == 28
    # Execution chunking: chunks of any size reassemble the full per-version tensors.
    full = batch.materialize()
    for chunk in (1, 5, 28):
        pieces = [batch.materialize(v0, min(v0 + chunk, batch.V)) for v0 in range(0, batch.V, chunk)]
        for key, value in full.items():
            assert torch.equal(torch.cat([piece[key] for piece in pieces], dim=1), value), (chunk, key)


def test_prediction_origin_is_first_predicted_day_not_last_visible_day():
    plan = plan_versions(calendar(25), T=6, P=3)
    for v in range(plan.V):
        assert plan.origin_date(v) == START + dt.timedelta(days=int(plan.target_rows[v, 0]))
        assert plan.cutoff_date(v) == plan.origin_date(v) - dt.timedelta(days=1)
        visible = plan.input_rows[v][plan.input_visible[v]]
        assert visible.size  # every version sees min(T, origin) >= 1 days
        assert plan.calendar_date(int(visible.max())) == plan.cutoff_date(v)  # last visible day = cutoff
        assert all(plan.calendar_date(int(r)) < plan.origin_date(v) for r in visible)


def test_history_is_left_aligned_from_slot_zero_and_rolls_once_longer_than_T():  # noqa: N802
    plan = plan_versions(calendar(12), T=4, P=2)
    assert plan.prediction_origin.tolist() == list(range(2, 12))
    assert plan.input_rows.tolist()[:4] == [
        [0, 1, -1, -1],  # origin 2: the first version observes the first P days ...
        [0, 1, 2, -1],
        [0, 1, 2, 3],  # origin 4 = T: the history fills the window
        [1, 2, 3, 4],  # origin 5: rolling, only the most recent T days are kept
    ]
    assert plan.target_rows[0].tolist() == [2, 3]  # ... and predicts the next P days
    assert plan.input_rows[-1].tolist() == [7, 8, 9, 10]
    assert plan.history_length.tolist() == [2, 3] + [4] * 8
    # A slot is a position in the history window, not a calendar offset from the cutoff:
    # day 1 sits in slot 1 while the window grows and in slot 0 once it rolls.
    assert [int(np.nonzero(plan.input_rows[v] == 1)[0][0]) for v in range(4)] == [1, 1, 1, 0]
    # T < P: the first version (origin P) sees the T most recent of its P past days.
    narrow = plan_versions(calendar(17), T=2, P=5)
    assert narrow.input_rows[0].tolist() == [3, 4] and narrow.target_rows[0].tolist() == [5, 6, 7, 8, 9]


def test_incomplete_final_interval_is_retained_with_padded_masked_targets(rng):
    values, mask = random_series(rng, 10, 3, observe=1.0)
    timeline = make_timeline(values, mask, T=4, P=3)
    plan = timeline.plan
    assert plan.V == 7  # D - P: origins 3..9; the last two intervals run past the end
    assert plan.target_rows[-3:].tolist() == [[7, 8, 9], [8, 9, -1], [9, -1, -1]]
    assert plan.target_valid[-3:].tolist() == [[True] * 3, [True, True, False], [True, False, False]]
    out = timeline.tensors(range(plan.V))
    padded = ~torch.from_numpy(plan.target_valid.copy())[:, None, :].expand(-1, 3, -1)
    assert not out["y_mask"][padded].any() and bool((out["y"][padded] == 0).all())
    assert out["y_mask"][~padded].all()  # real target positions keep their (here complete) masks
    torch.testing.assert_close(out["y"][-1, :, 0], torch.as_tensor(values[9]))
    assert timeline.stats.target_slots.tolist() == [3, 3, 3, 3, 3, 2, 1]
    np.testing.assert_array_equal(timeline.valid_target_counts(None), timeline.stats.target_slots * 3)


def test_timelines_not_longer_than_P_have_no_versions_and_one_more_day_gives_one(rng):
    for D, P in ((1, 1), (2, 3), (3, 3)):  # noqa: N806
        plan = plan_versions(calendar(D), T=4, P=P)
        assert plan.V == 0 and plan.input_rows.shape == (0, 4) and plan.target_rows.shape == (0, P)
        summary = plan_summary(plan)
        assert summary["V_derived"] == 0 and summary["first_prediction_origin_date"] is None
        assert summary["visible_slots_per_version"] == {"min": None, "max": None}
        assert version_rows(plan) == []
    one = plan_versions(calendar(4), T=5, P=3)  # D = P + 1
    assert one.V == 1 and one.prediction_origin.tolist() == [3]
    assert one.input_rows[0].tolist() == [0, 1, 2, -1, -1] and one.target_rows[0].tolist() == [3, -1, -1]
    # A batch may mix such timelines: the item without versions contributes padding only.
    short = make_timeline(*random_series(rng, 2, 3), T=5, P=2)
    longer = make_timeline(*random_series(rng, 6, 3), T=5, P=2)
    batch = VersionBatch([short, longer])
    assert batch.version_counts == [0, 4] and batch.V == 4
    assert not batch.version_valid()[0].any() and batch.pairs()[:, 0].tolist() == [1, 1, 1, 1]
    out = batch.materialize()
    assert not out["x_mask"][0].any() and not out["y_mask"][0].any() and (out["version_id"][0] == -1).all()


def test_overlapping_versions_are_independent_and_targets_are_never_deduplicated(rng):
    values, mask = random_series(rng, 10, 2, observe=1.0)
    timeline = make_timeline(values, mask, T=4, P=3)
    plan = timeline.plan
    # Calendar row 5 is a target of the versions with origins 3, 4 and 5 (target positions 2, 1, 0).
    holders = [(v, p) for v in range(plan.V) for p in range(plan.P) if plan.target_rows[v, p] == 5]
    assert holders == [(0, 2), (1, 1), (2, 0)]
    # Each version keeps its own targets: 5 complete intervals + 2 + 1 = 18 slots over 7 distinct days.
    assert int(plan.target_valid.sum()) == 18 and len(set(plan.target_rows[plan.target_valid].tolist())) == 7
    assert int(timeline.stats.target_observed.sum()) == 18 * 2
    assert int(timeline.valid_target_counts(None).sum()) == 18 * 2
    out = timeline.tensors(range(plan.V))
    for v, p in holders:
        torch.testing.assert_close(out["y"][v, :, p], torch.as_tensor(values[5]))
    # The same history day appears in different slots under different visibility states.
    assert [plan.input_rows[v].tolist() for v in range(4)] == [[0, 1, 2, -1], [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]]
    # Forward: every version is computed on its own (b, v) slice; together == alone.
    torch.manual_seed(1)
    model = PatternMashNetwork(fixture_net(signal=2, d_model=4, prediction=dict(d_p=3))).double().eval()
    with torch.no_grad():
        together = model(out["x"][None], out["x_mask"][None])[0]
        for v in range(plan.V):
            alone = model(out["x"][v][None, None], out["x_mask"][v][None, None])[0, 0]
            torch.testing.assert_close(together[v], alone, rtol=1e-12, atol=1e-12)


def test_independent_validation_rejects_corrupted_mappings():
    plan = plan_versions(calendar(20), T=6, P=2)
    verify_plan(plan)

    def expect(message, source=plan, **arrays):
        corrupted = dataclasses.replace(source, **{k: np.array(v) for k, v in arrays.items()})
        with pytest.raises(AssertionError, match=message):
            verify_plan(corrupted)

    def first(n):  # the plan restricted to its first n versions
        names = ("prediction_origin", "input_rows", "input_valid", "input_visible", "target_rows", "target_valid")
        return {name: getattr(plan, name)[:n] for name in names}

    expect("max\\(0, D - P\\)", **first(plan.V - 1))  # the incomplete final interval dropped
    expect("consecutive days from the", prediction_origin=plan.prediction_origin - 1)  # first origin on day 1
    right = plan.input_rows.copy()
    right[0] = [-1, -1, -1, -1, 0, 1]  # padding before the history (right alignment)
    expect("not left-aligned", input_rows=right, input_valid=right >= 0, input_visible=right >= 0)
    short = plan.input_rows.copy()
    short[10, -1] = -1  # one history day too few
    expect("history length", input_rows=short, input_valid=short >= 0, input_visible=short >= 0)
    late = plan.input_rows.copy()
    late[10] += 1  # the window ends on the origin day
    expect("consecutive days ending at the cutoff", input_rows=late)
    swapped = plan.input_rows.copy()
    swapped[10, [1, 2]] = swapped[10, [2, 1]]
    expect("consecutive days ending at the cutoff", input_rows=swapped)
    shown = plan.input_visible.copy()
    shown[0, 4] = True  # a padding slot marked visible
    expect("padding slot is marked visible", input_visible=shown)
    hidden = plan.input_visible.copy()
    hidden[5, 3] = False  # an in-range past day hidden
    expect("hidden", input_visible=hidden)
    shifted = np.where(plan.target_valid, plan.target_rows - 1, -1)  # targets start at the cutoff
    expect("P consecutive days starting at the origin", target_rows=shifted)
    dropped = plan.target_rows.copy()
    dropped[-1] = -1  # the final interval masked away entirely
    expect("target padding does not match", target_rows=dropped, target_valid=dropped >= 0)
    unmasked = plan.target_valid.copy()
    unmasked[-1, 1] = True  # boundary padding left valid
    expect("target_valid disagrees", target_valid=unmasked)
    past = plan.target_rows.copy()
    past[-1, 1] = plan.D
    expect("maps past the timeline end", target_rows=past, target_valid=past >= 0)
    with pytest.raises(ValueError, match="consecutive calendar days"):
        plan_versions(calendar(5)[:2] + calendar(5)[3:], T=2, P=1)  # a missing calendar day


# =========================================================================== item 3
def _brute_force(values, mask, origin, T, P):  # noqa: N803
    """Per-version tensors from the source arrays by explicit loops (the confirmed rule)."""
    D, S = values.shape  # noqa: N806
    x = np.zeros((S, T))
    xm = np.zeros((S, T), dtype=bool)
    y = np.zeros((S, P))
    ym = np.zeros((S, P), dtype=bool)
    for t, row in enumerate(range(max(0, origin - T), origin)):  # chronological, from slot 0
        for s in range(S):
            if mask[row, s]:
                x[s, t], xm[s, t] = values[row, s], True
    for p in range(P):
        row = origin + p
        for s in range(S):
            if row < D and mask[row, s]:
                y[s, p], ym[s, p] = values[row, s], True
    return x, xm, y, ym


def test_B2_V3_fixture_has_aligned_distinct_versions_and_stable_identity(rng):  # noqa: N802
    sources = [random_series(rng, 5, 3, observe=0.6) for _ in range(2)]
    batch = VersionBatch([make_timeline(v, m, T=5, P=2) for v, m in sources])
    out = batch.materialize()
    assert batch.B == 2 and batch.V == 3 and batch.version_counts == [3, 3]  # V = D - P = 5 - 2
    assert out["x"].shape == (2, 3, 3, 5) and out["x_mask"].shape == (2, 3, 3, 5)
    assert out["y"].shape == (2, 3, 3, 2) and out["y_mask"].shape == (2, 3, 3, 2)
    assert out["x_mask"].dtype == torch.bool and out["y_mask"].dtype == torch.bool
    assert out["version_valid"].all()
    assert out["version_id"].tolist() == [[0, 1, 2], [0, 1, 2]]
    assert out["prediction_origin"].tolist() == [[2, 3, 4], [2, 3, 4]]
    assert batch.materialize(1, 3)["version_id"].tolist() == [[1, 2], [1, 2]]  # identity survives chunking
    for b, (values, mask) in enumerate(sources):
        for v, origin in enumerate((2, 3, 4)):
            x, xm, y, ym = _brute_force(values, mask, origin, 5, 2)
            np.testing.assert_array_equal(out["x"][b, v].numpy(), x)
            np.testing.assert_array_equal(out["x_mask"][b, v].numpy(), xm)
            np.testing.assert_array_equal(out["y"][b, v].numpy(), y)
            np.testing.assert_array_equal(out["y_mask"][b, v].numpy(), ym)
    # Left-aligned partial histories of 2, 3 and 4 days; the final interval is retained with padding.
    for v, days in enumerate((2, 3, 4)):
        assert not out["x_mask"][:, v, :, days:].any()
    assert not out["y_mask"][:, 2, :, 1].any()
    # No broadcasting: masks and targets differ across versions and across batch items.
    assert not torch.equal(out["x_mask"][0, 0], out["x_mask"][0, 2])
    assert not torch.equal(out["x_mask"][0, 2], out["x_mask"][1, 2])
    assert not torch.equal(out["y_mask"][0, 0], out["y_mask"][0, 1])
    # Forward keeps the axes: Z [B,V,N,C], Y_hat [B,V,S,P]; each pair equals its own forward.
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net()).double().eval()
    with torch.no_grad():
        z = model.feature(out["x"], out["x_mask"])
        y_hat = model.prediction(z)
        assert z.shape == (2, 3, 15, 6) and y_hat.shape == (2, 3, 3, 2)
        for b in range(2):
            for v in range(3):
                alone = model.feature(out["x"][b : b + 1, v : v + 1], out["x_mask"][b : b + 1, v : v + 1])
                torch.testing.assert_close(z[b, v], alone[0, 0], rtol=1e-12, atol=1e-12)


def test_collation_padding_is_marked_and_never_becomes_an_example(rng):
    long_tl = make_timeline(*random_series(rng, 9, 3), T=5, P=2)
    short_tl = make_timeline(*random_series(rng, 5, 3), T=5, P=2)
    batch = VersionBatch([long_tl, short_tl])
    assert batch.version_counts == [7, 3] and batch.V == 7
    out = batch.materialize()
    valid = out["version_valid"]
    assert valid[0].all() and valid[1, :3].all() and not valid[1, 3:].any()
    assert not out["x_mask"][1, 3:].any() and not out["y_mask"][1, 3:].any()
    assert (out["version_id"][1, 3:] == -1).all() and (out["prediction_origin"][1, 3:] == -1).all()
    assert torch.equal(out["x"][1, 3:], torch.zeros(4, 3, 5))
    pairs = batch.pairs()
    assert len(pairs) == 10 and not any(b == 1 and v >= 3 for b, v in pairs.tolist())
    scored = batch.pairs(None, scored_only=True)
    assert set(map(tuple, scored.tolist())) <= set(map(tuple, pairs.tolist()))
    torch.testing.assert_close(torch.from_numpy(batch.version_valid().numpy()), valid)


def test_execution_packing_preserves_pair_identity(rng):
    batch = VersionBatch([make_timeline(*random_series(rng, 9, 3), T=5, P=2) for _ in range(2)])
    full = batch.materialize()
    order = np.array([[1, 4], [0, 0], [1, 1], [0, 6], [1, 0]])
    packed = batch.gather_pairs(order)
    assert packed["x"].shape == (1, 5, 3, 5)
    assert packed["pair_b"].tolist() == order[:, 0].tolist() and packed["pair_v"].tolist() == order[:, 1].tolist()
    for i, (b, v) in enumerate(order.tolist()):
        for key in ("x", "x_mask", "y", "y_mask"):
            assert torch.equal(packed[key][0, i], full[key][b, v]), (key, b, v)
        assert int(packed["version_id"][0, i]) == v


# =========================================================================== items 6 and 10
@pytest.mark.parametrize("v", [0, 12])  # a padded (left-aligned) history and a rolling one
@pytest.mark.parametrize("poison", [float("nan"), 1e30, -7.5])
def test_source_values_beyond_the_cutoff_and_masked_storage_never_reach_the_model(rng, v, poison):
    """Tensor-boundary poisoning (in memory only; serialised fixtures stay contract-compliant)."""
    values, mask = random_series(rng, 30, 3, observe=0.8)
    clean = make_timeline(values, mask, T=8, P=3)
    origin = int(clean.plan.prediction_origin[v])
    assert mask[origin:].any()  # the forbidden measurements really exist in the source
    poisoned_values = values.copy()
    poisoned_values[origin:][mask[origin:]] = poison  # observed, but after this version's cutoff
    poisoned_values[~mask] = float("nan")  # unobserved storage
    poisoned = make_timeline(poisoned_values, mask, T=8, P=3)
    a, b = clean.tensors([v]), poisoned.tensors([v])
    assert torch.equal(a["x"], b["x"]) and torch.equal(a["x_mask"], b["x_mask"])
    assert bool(torch.isfinite(b["x"]).all())
    assert not b["x_mask"][0, :, min(origin, 8) :].any()  # padding after the history stays masked
    torch.manual_seed(3)
    model = PatternMashNetwork(fixture_net(d_model=8, prediction=dict(d_p=3))).double().eval()
    with torch.no_grad():
        assert torch.equal(model(a["x"][None], a["x_mask"][None]), model(b["x"][None], b["x_mask"][None]))


def test_future_targets_and_availability_do_not_enter_forward_inputs(rng):
    values, mask = random_series(rng, 40, 2)
    base = make_timeline(values, mask, T=6, P=3)
    for v in (0, 7, 20, base.V - 1):
        origin = int(base.plan.prediction_origin[v])
        future_values, future_mask = values.copy(), mask.copy()
        future_mask[origin:] = rng.random(future_mask[origin:].shape) < 0.5
        future_values[origin:] = np.where(future_mask[origin:], rng.normal(size=future_mask[origin:].shape) * 1e3, 0.0)
        changed = make_timeline(future_values, future_mask, T=6, P=3)
        a, b = base.tensors([v]), changed.tensors([v])
        assert torch.equal(a["x"], b["x"]) and torch.equal(a["x_mask"], b["x_mask"])
        assert not (torch.equal(a["y"], b["y"]) and torch.equal(a["y_mask"], b["y_mask"]))


def test_inputs_never_contain_target_days():
    days, t, p = 30, 7, 3
    tagged = np.arange(1, days + 1, dtype=np.float64)[:, None].repeat(2, axis=1)  # value = row + 1
    timeline = make_timeline(tagged, np.ones((days, 2), dtype=bool), T=t, P=p)
    out = timeline.tensors(range(timeline.V))
    for v in range(timeline.V):
        origin = int(timeline.plan.prediction_origin[v])
        start = max(0, origin - t)
        seen = out["x"][v][out["x_mask"][v]]
        targets = out["y"][v][out["y_mask"][v]]
        assert float(seen.max()) == origin  # row origin - 1, i.e. the cutoff
        assert float(seen.min()) == start + 1  # the rolling window start
        assert bool((out["x"][v][:, 0] == start + 1).all())  # the earliest history day sits in slot 0
        assert float(targets.min()) == origin + 1  # the first predicted day
        assert float(targets.max()) == min(origin + p, days)


# =========================================================================== calendar gaps / empty versions
def test_calendar_gaps_are_slots_and_never_change_the_schedule(rng):
    values, mask = random_series(rng, 40, 3, observe=0.9)
    gap_values, gap_mask = values.copy(), mask.copy()
    for lo, hi in ((2, 4), (15, 22)):
        gap_mask[lo:hi] = False
        gap_values[lo:hi] = 0.0
    full = make_timeline(values, mask, T=10, P=2)
    gappy = make_timeline(gap_values, gap_mask, T=10, P=2)
    assert full.plan.fingerprint() == gappy.plan.fingerprint()  # missing days never renumber versions
    assert gappy.V == 38
    v = int(np.nonzero(gappy.plan.prediction_origin == 25)[0][0])
    out = gappy.tensors([v])
    assert out["x"].shape == (1, 3, 10)  # 10 calendar days, not the last 10 observed records
    slot_dates = [gappy.plan.calendar_date(r) for r in gappy.plan.input_rows[v]]
    assert slot_dates[0] == START + dt.timedelta(days=15) and slot_dates[-1] == START + dt.timedelta(days=24)
    assert not out["x_mask"][0, :, :7].any() and out["x_mask"][0, :, 7:].any()
    # In a growing (left-aligned) window the empty days keep their calendar slots too.
    early = int(np.nonzero(gappy.plan.prediction_origin == 7)[0][0])
    assert gappy.plan.input_rows[early].tolist() == [0, 1, 2, 3, 4, 5, 6, -1, -1, -1]
    x_mask = gappy.tensors([early])["x_mask"][0]
    assert not x_mask[:, 2:4].any() and not x_mask[:, 7:].any() and x_mask[:, 4:7].any()


def test_empty_versions_are_retained_with_identities_but_not_scored(rng):
    values, mask = random_series(rng, 30, 3)
    values[:8], mask[:8] = 0.0, False  # nothing observed during the first 8 days
    values[8], mask[8] = 1.5, True  # day 8 is observed
    timeline = make_timeline(values, mask, T=5, P=2)
    assert timeline.V == 28  # V = D - P: empty versions keep their place
    empty = np.nonzero(timeline.stats.empty_history)[0]
    assert empty.tolist() == list(range(7))  # origins 2..8 see only the unobserved days 0..7
    np.testing.assert_array_equal(timeline.plan.version_ids, np.arange(timeline.V))
    assert (timeline.valid_target_counts(None)[empty] == 0).all()
    assert (timeline.valid_target_counts(None)[7:] > 0).any()
    scored = VersionBatch([timeline]).pairs(None, scored_only=True)
    assert not set(scored[:, 1].tolist()) & set(empty.tolist())
    out = timeline.tensors(empty)
    assert not out["x_mask"].any() and out["version_id"].tolist() == empty.tolist()
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net()).double()
    z = model.feature(out["x"][None], out["x_mask"][None])
    assert torch.equal(z, torch.zeros_like(z))  # finite exact zeros for every empty version


def test_single_version_timelines_run_through_the_network(rng):
    values, mask = random_series(rng, 3, 3, observe=1.0)
    timeline = make_timeline(values, mask, T=5, P=2)  # D = P + 1
    assert timeline.V == 1 and timeline.plan.prediction_origin.tolist() == [2]
    out = VersionBatch([timeline]).materialize()
    assert out["x"].shape == (1, 1, 3, 5)
    assert out["x_mask"][0, 0, :, :2].all() and not out["x_mask"][0, 0, :, 2:].any()
    assert out["y_mask"][0, 0, :, 0].all() and not out["y_mask"][0, 0, :, 1].any()
    torch.manual_seed(0)
    y_hat = PatternMashNetwork(fixture_net()).double()(out["x"], out["x_mask"])
    assert y_hat.shape == (1, 1, 3, 2) and bool(torch.isfinite(y_hat).all())


# =========================================================================== partitions (item 10)
def _splits() -> SplitSpec:
    return SplitSpec(
        train=DateRange(dt.date(2024, 1, 1), dt.date(2024, 1, 31)),
        validation=DateRange(dt.date(2024, 2, 1), dt.date(2024, 2, 15)),
        test=DateRange(dt.date(2024, 2, 16), dt.date(2024, 3, 1)),
    )


def test_partitions_follow_target_dates_and_exclude_crossing_blocks():
    plan = plan_versions(calendar(70), T=6, P=3)
    splits = _splits()
    assignment = assign_partitions(plan, splits)
    ranges = dict(splits.partitions())
    for v in range(plan.V):
        dates = [plan.calendar_date(int(r)) for r in plan.target_rows[v][plan.target_valid[v]]]
        label = assignment.block_label(v)
        inside = {name for name, rng in ranges.items() if all(rng.contains(d) for d in dates)}
        touched = {name for name, rng in ranges.items() if any(rng.contains(d) for d in dates)}
        if label in ranges:
            assert inside == {label}
        elif label == "crossing_boundary":
            assert not inside and touched
        else:
            assert label == "outside" and not touched
    counts = {name: int(assignment.versions_in(name).sum()) for name in ranges}
    other = int((assignment.block < 0).sum())
    assert sum(counts.values()) + other == plan.V
    # P - 1 straddling blocks at each of the three boundaries (train|validation,
    # validation|test and the end of the test range inside the timeline).
    assert int((assignment.block == -2).sum()) == 3 * (3 - 1)
    # A timeline ending on the last test day: the retained final intervals are padded,
    # and their valid target days alone decide the block.
    end = plan_versions(calendar(61), T=6, P=3)
    tail = assign_partitions(end, splits)
    assert end.target_rows[-2:].tolist() == [[59, 60, -1], [60, -1, -1]]
    assert [tail.block_label(end.V - 2), tail.block_label(end.V - 1)] == ["test", "test"]
    assert int((tail.block == -2).sum()) == 2 * (3 - 1)


def test_training_validity_mask_is_target_mask_and_eligibility_and_partition(rng):
    """valid = M_Y & version eligible & target in the training partition, for EVERY real pair."""
    values, mask = random_series(rng, 70, 3, observe=0.7)
    values[:6], mask[:6] = 0.0, False  # empty-history versions at the start
    timeline = make_timeline(values, mask, T=5, P=3, splits=_splits())
    batch = VersionBatch([timeline])
    pairs = batch.pairs()  # all real pairs, not only the scored ones
    for partition in ("train", "validation", None):
        packed = batch.gather_pairs(pairs, partition=partition)
        block = timeline.assignment.block
        for i, (_, v) in enumerate(pairs.tolist()):
            eligible = bool(timeline.stats.history_eligible[v])
            in_part = True if partition is None else int(block[v]) == timeline.assignment.index(partition)
            expected = packed["y_mask"][0, i] & eligible & in_part
            assert torch.equal(packed["valid"][0, i], expected), (partition, v)
        counts = packed["valid"][0].sum(dim=(1, 2)).numpy()
        np.testing.assert_array_equal(counts, timeline.valid_target_counts(partition))
    crossing = np.nonzero(timeline.assignment.block == -2)[0]
    assert crossing.size and not batch.gather_pairs(np.stack([np.zeros_like(crossing), crossing], 1), partition="train")["valid"].any()


def test_rolling_validation_may_use_training_period_history():
    plan = plan_versions(calendar(70), T=10, P=2)
    assignment = assign_partitions(plan, _splits())
    first_val = int(np.nonzero(assignment.versions_in("validation"))[0][0])
    visible = plan.input_rows[first_val][plan.input_visible[first_val]]
    assert plan.calendar_date(int(visible.min())) <= dt.date(2024, 1, 31)


# =========================================================================== inspection reports
def test_reports_carry_dates_and_counts_but_never_values(rng):
    values, mask = random_series(rng, 50, 3)
    values[mask] = 4242.4242  # sentinel measurement value
    timeline = make_timeline(values, mask, T=7, P=2, splits=_splits())
    summary = plan_summary(timeline.plan, timeline.stats, timeline.assignment)
    rows = version_rows(timeline.plan, timeline.stats, timeline.assignment)
    text = json.dumps(summary) + json.dumps(rows)
    assert "4242.42" not in text
    assert summary["V_derived"] == timeline.V == len(rows) == 48
    assert summary["version_policy"]["confirmed"] is True and summary["version_policy"]["rule"] == SCHEDULE_RULE
    assert summary["partitions"]["train"]["eligible_observed_targets"] == int(timeline.valid_target_counts("train").sum())
    assert summary["versions_with_context_padding"] == 5  # origins 2..6 have fewer than T = 7 history days
    assert summary["versions_with_boundary_padded_targets"] == 1
    head, tail = rows[0], rows[-1]
    assert head["prediction_origin_date"] == "2024-01-03" and head["cutoff_date"] == "2024-01-02"
    assert (head["context_first_date"], head["context_last_date"]) == ("2024-01-01", "2024-01-02")
    assert (head["context_valid_slots"], head["context_padding_slots"]) == (2, 5)
    assert tail["prediction_origin_date"] == "2024-02-19" and tail["target_padding_slots"] == 1
    assert tail["target_last_valid_date"] == "2024-02-19"
