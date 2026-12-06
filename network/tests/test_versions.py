"""Logical version planner and per-version tensors.

Acceptance items 2 (scheduler counts/mappings and boundary cases), 3 (aligned
per-version tensors with stable identity, B=2/V=3 fixture), 6 (poisoning at the
tensor boundary, including source values forbidden by the cutoff), 8 (empty
versions keep their identities) and 10 (future availability never enters the
forward inputs; chronological partitions).

The exact scheduling rule is UNCONFIRMED, so the planner is checked for EVERY
documented candidate against an independent calendar enumeration
(``reference.reference_plan``) instead of pinning one guessed formula.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json

import numpy as np
import pytest
import reference as ref
import torch
from conftest import ALL_POLICIES, CANDIDATE, START, calendar, fixture_net, make_timeline, policy_id, random_series

from patternmash_network import PatternMashNetwork
from patternmash_network.splits import DateRange, SplitSpec
from patternmash_network.versions import (
    CONFIRMED_SCHEDULE,
    SchedulePolicy,
    VersionBatch,
    assign_partitions,
    plan_summary,
    plan_versions,
    verify_plan,
    version_rows,
)

PLACEMENTS = ("ending_at_cutoff", "ending_at_interval_end")


def _policy(**changes) -> SchedulePolicy:
    return dataclasses.replace(CANDIDATE, **changes)


# =========================================================================== status of the rule
def test_scheduling_rule_is_unconfirmed_and_has_no_defaults():
    assert CONFIRMED_SCHEDULE is None  # flip only together with a test pinning the user-confirmed rule
    assert all(not p.confirmed and p.status.startswith("UNCONFIRMED") for p in ALL_POLICIES)
    with pytest.raises(TypeError):
        SchedulePolicy()  # every choice is mandatory
    with pytest.raises(ValueError, match="missing"):
        SchedulePolicy.from_dict({"first_prediction_origin": "day_1", "origin_step": "daily"})
    with pytest.raises(ValueError, match="no stride or count"):
        SchedulePolicy.from_dict({**CANDIDATE.to_dict(), "stride": 1})
    with pytest.raises(ValueError, match="one of"):
        _policy(origin_step="weekly")
    assert len(ALL_POLICIES) == 24 and len(set(ALL_POLICIES)) == 24


# =========================================================================== item 2
_SIZES = [  # (D, T, P): short, equal, partial-context and partial-final-interval cases
    (1, 1, 1), (2, 1, 1), (2, 3, 2), (3, 2, 1), (5, 5, 2), (6, 3, 4),
    (9, 4, 2), (10, 7, 3), (17, 5, 2), (17, 2, 5), (31, 90, 7),
]


@pytest.mark.parametrize("policy", ALL_POLICIES, ids=policy_id)
@pytest.mark.parametrize("size", _SIZES, ids=lambda s: f"D{s[0]}-T{s[1]}-P{s[2]}")
def test_candidate_planner_matches_independent_calendar_enumeration(policy, size):
    D, T, P = size  # noqa: N806
    dates = calendar(D)
    expected = ref.reference_plan(dates, T, P, policy.to_dict())
    if policy.context_placement == "ending_at_interval_end" and T <= P:
        with pytest.raises(ValueError, match="T > P"):
            plan_versions(dates, T=T, P=P, policy=policy)
        return
    if not expected:
        with pytest.raises(ValueError, match="generates no versions"):
            plan_versions(dates, T=T, P=P, policy=policy)
        return
    plan = plan_versions(dates, T=T, P=P, policy=policy)
    assert plan.V == len(expected)
    np.testing.assert_array_equal(plan.version_ids, np.arange(len(expected)))
    for v, version in enumerate(expected):
        assert plan.origin_date(v) == version["origin"]
        assert plan.cutoff_date(v) == version["cutoff"]
        assert [plan.calendar_date(r) for r in plan.input_slot_rows(v)] == [d for d, _, _ in version["inputs"]]
        assert plan.input_rows[v].tolist() == [-1 if r is None else r for _, r, _ in version["inputs"]]
        assert plan.input_visible[v].tolist() == [vis for _, _, vis in version["inputs"]]
        assert plan.target_rows[v].tolist() == [-1 if r is None else r for _, r in version["targets"]]
        assert plan.target_valid[v].tolist() == [r is not None for _, r in version["targets"]]


@pytest.mark.parametrize("policy", ALL_POLICIES, ids=policy_id)
def test_V_depends_on_timeline_and_P_not_on_T(policy):  # noqa: N802
    P = 3  # noqa: N806
    counts = []
    for D in (12, 13, 40, 41):  # noqa: N806
        plans = [plan_versions(calendar(D), T=T, P=P, policy=policy) for T in (P + 1, 2 * P + 5, 90)]
        assert len({p.V for p in plans}) == 1  # T limits the context only: never a stride or a cap on V
        assert all(np.array_equal(p.prediction_origin, plans[0].prediction_origin) for p in plans)
        counts.append(plans[0].V)
    assert counts == sorted(counts) and counts[0] < counts[-1]  # longer timelines give more versions
    other_p = plan_versions(calendar(40), T=10, P=5, policy=policy)
    if policy.origin_step == "P_days" or policy.first_prediction_origin == "day_P" or policy.incomplete_final_interval == "drop":
        assert other_p.V != counts[2]  # the schedule depends on P


@pytest.mark.parametrize("policy", ALL_POLICIES, ids=policy_id)
def test_prediction_origin_is_first_predicted_day_not_last_visible_day(policy):
    plan = plan_versions(calendar(25), T=6, P=3, policy=policy)
    for v in range(plan.V):
        assert plan.origin_date(v) == START + dt.timedelta(days=int(plan.target_rows[v, 0]))
        assert plan.cutoff_date(v) == plan.origin_date(v) - dt.timedelta(days=1)
        visible = plan.input_rows[v][plan.input_visible[v]]
        if visible.size:
            assert plan.calendar_date(int(visible.max())) == plan.cutoff_date(v)  # last visible day = cutoff
            assert all(plan.calendar_date(int(r)) < plan.origin_date(v) for r in visible)


def test_boundary_cases_follow_the_documented_candidates():
    # Timeline shorter than the prediction interval: nothing to predict under "drop".
    for first in ("day_0", "day_1", "day_P"):
        with pytest.raises(ValueError, match="generates no versions"):
            plan_versions(calendar(2), T=4, P=3, policy=_policy(first_prediction_origin=first, incomplete_final_interval="drop"))
    # D == P with day_0/drop: exactly one version, whose context has no visible day (an empty version).
    plan = plan_versions(calendar(3), T=4, P=3, policy=_policy(first_prediction_origin="day_0"))
    assert plan.V == 1 and not plan.input_visible.any() and plan.target_rows[0].tolist() == [0, 1, 2]
    # "pad" keeps versions whose interval runs past the end, with explicit boundary padding.
    padded = plan_versions(calendar(10), T=4, P=3, policy=_policy(incomplete_final_interval="pad"))
    dropped = plan_versions(calendar(10), T=4, P=3, policy=_policy(incomplete_final_interval="drop"))
    assert padded.V == dropped.V + 2
    assert padded.target_rows[-1].tolist() == [9, -1, -1] and padded.target_rows[-2].tolist() == [8, 9, -1]
    assert dropped.target_valid.all()
    # Partial contexts at the start are explicit padding; in-range days are never padded.
    slot_rows = plan.input_slot_rows(0)
    assert (plan.input_rows[0][slot_rows < 0] == -1).all()
    for v in range(dropped.V):
        in_range = dropped.input_slot_rows(v) >= 0
        assert (dropped.input_rows[v][in_range] >= 0).all() and (dropped.input_rows[v][~in_range] == -1).all()
    # "ending_at_interval_end": the prediction interval occupies the last P slots and is never visible.
    late = plan_versions(calendar(12), T=5, P=2, policy=_policy(context_placement="ending_at_interval_end"))
    assert late.input_rows[4].tolist()[-2:] == late.target_rows[4].tolist()
    assert not late.input_visible[:, -2:].any()


def test_independent_validation_rejects_corrupted_mappings():
    plan = plan_versions(calendar(20), T=6, P=2, policy=_policy(context_placement="ending_at_interval_end"))
    verify_plan(plan)

    def corrupt(**arrays):
        return dataclasses.replace(plan, **{k: np.array(v) for k, v in arrays.items()})

    leaked = plan.input_visible.copy()
    leaked[5, -2] = True  # the origin day itself marked visible
    with pytest.raises(AssertionError, match="at or after"):
        verify_plan(corrupt(input_visible=leaked))
    hidden = plan.input_visible.copy()
    hidden[5, 3] = False  # an in-range past day hidden
    with pytest.raises(AssertionError, match="hidden"):
        verify_plan(corrupt(input_visible=hidden))
    shifted = np.where(plan.target_valid, plan.target_rows - 1, -1)  # targets start at the cutoff
    with pytest.raises(AssertionError, match="consecutive days starting at the origin"):
        verify_plan(corrupt(target_rows=shifted))
    swapped = plan.input_rows.copy()
    swapped[10, [1, 2]] = swapped[10, [2, 1]]
    with pytest.raises(AssertionError, match="consecutive calendar days"):
        verify_plan(corrupt(input_rows=swapped))
    with pytest.raises(ValueError, match="consecutive calendar days"):
        plan_versions(calendar(5)[:2] + calendar(5)[3:], T=2, P=1, policy=CANDIDATE)  # a missing calendar day


# =========================================================================== item 3
def _brute_force(values, mask, origin, T, P):  # noqa: N803
    """Per-version tensors from the source arrays by explicit loops (ending_at_cutoff)."""
    D, S = values.shape  # noqa: N806
    x = np.zeros((S, T))
    xm = np.zeros((S, T), dtype=bool)
    y = np.zeros((S, P))
    ym = np.zeros((S, P), dtype=bool)
    for t in range(T):
        row = origin - T + t
        for s in range(S):
            if 0 <= row < origin and mask[row, s]:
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
    assert batch.B == 2 and batch.V == 3 and batch.version_counts == [3, 3]
    assert out["x"].shape == (2, 3, 3, 5) and out["x_mask"].shape == (2, 3, 3, 5)
    assert out["y"].shape == (2, 3, 3, 2) and out["y_mask"].shape == (2, 3, 3, 2)
    assert out["x_mask"].dtype == torch.bool and out["y_mask"].dtype == torch.bool
    assert out["version_valid"].all()
    assert out["version_id"].tolist() == [[0, 1, 2], [0, 1, 2]]
    assert out["prediction_origin"].tolist() == [[1, 2, 3], [1, 2, 3]]
    for b, (values, mask) in enumerate(sources):
        for v, origin in enumerate((1, 2, 3)):
            x, xm, y, ym = _brute_force(values, mask, origin, 5, 2)
            np.testing.assert_array_equal(out["x"][b, v].numpy(), x)
            np.testing.assert_array_equal(out["x_mask"][b, v].numpy(), xm)
            np.testing.assert_array_equal(out["y"][b, v].numpy(), y)
            np.testing.assert_array_equal(out["y_mask"][b, v].numpy(), ym)
    # No broadcasting: masks and targets differ across versions and across batch items.
    assert not torch.equal(out["x_mask"][0, 0], out["x_mask"][0, 1])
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
@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("poison", [float("nan"), 1e30, -7.5])
def test_source_values_beyond_the_cutoff_and_masked_storage_never_reach_the_model(rng, placement, poison):
    """Tensor-boundary poisoning (in memory only; serialised fixtures stay contract-compliant)."""
    values, mask = random_series(rng, 30, 3, observe=0.8)
    policy = _policy(context_placement=placement)
    clean = make_timeline(values, mask, T=8, P=3, policy=policy)
    v = 12
    origin = int(clean.plan.prediction_origin[v])
    assert mask[origin:].any()  # the forbidden measurements really exist in the source
    poisoned_values = values.copy()
    poisoned_values[origin:][mask[origin:]] = poison  # observed, but after this version's cutoff
    poisoned_values[~mask] = float("nan")  # unobserved storage
    poisoned = make_timeline(poisoned_values, mask, T=8, P=3, policy=policy)
    a, b = clean.tensors([v]), poisoned.tensors([v])
    assert torch.equal(a["x"], b["x"]) and torch.equal(a["x_mask"], b["x_mask"])
    assert bool(torch.isfinite(b["x"]).all())
    torch.manual_seed(3)
    model = PatternMashNetwork(fixture_net(d_model=8, prediction=dict(d_p=3))).double().eval()
    with torch.no_grad():
        assert torch.equal(model(a["x"][None], a["x_mask"][None]), model(b["x"][None], b["x_mask"][None]))


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_future_targets_and_availability_do_not_enter_forward_inputs(rng, placement):
    values, mask = random_series(rng, 40, 2)
    policy = _policy(context_placement=placement)
    base = make_timeline(values, mask, T=6, P=3, policy=policy)
    for v in (0, 7, 20, base.V - 1):
        origin = int(base.plan.prediction_origin[v])
        future_values, future_mask = values.copy(), mask.copy()
        future_mask[origin:] = rng.random(future_mask[origin:].shape) < 0.5
        future_values[origin:] = np.where(future_mask[origin:], rng.normal(size=future_mask[origin:].shape) * 1e3, 0.0)
        changed = make_timeline(future_values, future_mask, T=6, P=3, policy=policy)
        a, b = base.tensors([v]), changed.tensors([v])
        assert torch.equal(a["x"], b["x"]) and torch.equal(a["x_mask"], b["x_mask"])
        assert not (torch.equal(a["y"], b["y"]) and torch.equal(a["y_mask"], b["y_mask"]))


@pytest.mark.parametrize("policy", ALL_POLICIES, ids=policy_id)
def test_inputs_never_contain_target_days(policy):
    days, t, p = 30, 7, 3
    tagged = np.arange(1, days + 1, dtype=np.float64)[:, None].repeat(2, axis=1)  # value = row + 1
    timeline = make_timeline(tagged, np.ones((days, 2), dtype=bool), T=t, P=p, policy=policy)
    out = timeline.tensors(range(timeline.V))
    for v in range(timeline.V):
        origin = int(timeline.plan.prediction_origin[v])
        seen = out["x"][v][out["x_mask"][v]]
        targets = out["y"][v][out["y_mask"][v]]
        if seen.numel():
            assert float(seen.max()) == origin  # row origin-1, i.e. the cutoff
        assert float(targets.min()) == origin + 1  # the first predicted day
        assert float(targets.max()) == min(origin + p, days)


# =========================================================================== calendar gaps / empty versions
def test_calendar_gaps_are_slots_and_never_change_the_schedule(rng):
    values, mask = random_series(rng, 40, 3, observe=0.9)
    gap_values, gap_mask = values.copy(), mask.copy()
    gap_mask[15:22] = False
    gap_values[15:22] = 0.0
    full = make_timeline(values, mask, T=10, P=2)
    gappy = make_timeline(gap_values, gap_mask, T=10, P=2)
    assert full.plan.fingerprint() == gappy.plan.fingerprint()  # missing days never renumber versions
    v = int(np.nonzero(gappy.plan.prediction_origin == 25)[0][0])
    out = gappy.tensors([v])
    assert out["x"].shape == (1, 3, 10)  # 10 calendar days, not the last 10 observed records
    slot_dates = [gappy.plan.calendar_date(r) for r in gappy.plan.input_slot_rows(v)]
    assert slot_dates[0] == START + dt.timedelta(days=15) and slot_dates[-1] == START + dt.timedelta(days=24)
    assert not out["x_mask"][0, :, :7].any() and out["x_mask"][0, :, 7:].any()


def test_empty_versions_are_retained_with_identities_but_not_scored(rng):
    values, mask = random_series(rng, 30, 3)
    values[:8], mask[:8] = 0.0, False  # nothing observed during the first 8 days
    timeline = make_timeline(values, mask, T=5, P=2)
    stats = timeline.stats
    empty = np.nonzero(stats.empty_history)[0]
    assert empty.tolist() == list(range(8))  # versions with origins 1..8 see no observation
    np.testing.assert_array_equal(timeline.plan.version_ids, np.arange(timeline.V))
    assert (timeline.valid_target_counts(None)[empty] == 0).all()
    assert (timeline.valid_target_counts(None)[8:] > 0).any()
    scored = VersionBatch([timeline]).pairs(None, scored_only=True)
    assert not set(scored[:, 1].tolist()) & set(empty.tolist())
    out = timeline.tensors(empty)
    assert not out["x_mask"].any() and out["version_id"].tolist() == empty.tolist()
    torch.manual_seed(0)
    model = PatternMashNetwork(fixture_net()).double()
    z = model.feature(out["x"][None], out["x_mask"][None])
    assert torch.equal(z, torch.zeros_like(z))  # finite exact zeros for every empty version


def test_single_version_timelines_are_supported(rng):
    values, mask = random_series(rng, 4, 3, observe=1.0)
    policy = _policy(first_prediction_origin="day_P", origin_step="P_days")
    timeline = make_timeline(values, mask, T=5, P=2, policy=policy)
    assert timeline.V == 1 and timeline.plan.prediction_origin.tolist() == [2]
    out = VersionBatch([timeline]).materialize()
    assert out["x"].shape == (1, 1, 3, 5)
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


@pytest.mark.parametrize("policy", ALL_POLICIES, ids=policy_id)
def test_partitions_follow_target_dates_and_exclude_crossing_blocks(policy):
    plan = plan_versions(calendar(70), T=6, P=3, policy=policy)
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
    if policy.origin_step == "daily":
        # P-1 straddling blocks at each of the three boundaries (train|validation,
        # validation|test and the end of the test range inside the timeline).
        assert int((assignment.block == -2).sum()) == 3 * (3 - 1)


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
    plan = plan_versions(calendar(70), T=10, P=2, policy=CANDIDATE)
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
    assert "4242" not in text
    assert summary["V_derived"] == timeline.V == len(rows)
    assert summary["version_policy"]["confirmed"] is False
    assert summary["partitions"]["train"]["eligible_observed_targets"] == int(timeline.valid_target_counts("train").sum())
    assert rows[0]["cutoff_date"] == "2024-01-01" and rows[0]["prediction_origin_date"] == "2024-01-02"
