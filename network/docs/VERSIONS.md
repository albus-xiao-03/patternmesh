# Logical versions (`V`) and the version planner

This document defines the version axis of the public tensor contract and records
the status of the scheduling rule. Implementation: `patternmash_network/versions.py`.

## 1. Dimensions

| Symbol | Meaning |
|---|---|
| `D` | calendar-day positions of the canonical `[D, S]` timeline (empty days included) |
| `S` | signal columns, in `features.csv` order |
| `T = d_model` | the maximum number of calendar days ONE version can see (90 for real data) |
| `P = d_p` | prediction length in daily positions |
| `V` | number of logical observation versions **generated** from the timeline and the prediction schedule |
| `B` | number of independent timelines in a batch (the CLI trains on one timeline, `B = 1`) |
| `N = T*S`, `C = h*d_v` | tokens per version, feature width |

```
X, M_X: [B, V, S, T]     Y, M_Y: [B, V, S, P]     Z: [B, V, N, C]     Y_hat: [B, V, S, P]
```

`V` is never a configuration value, a batch size, a window count or a copy of
`B`, and it has no stride. `T` only limits a version's context; it is never used
as a version stride or a cap on `V`. A timeline that legitimately generates one
version (`V = 1`) is supported.

## 2. The authoritative planner

`plan_versions(dates, T=..., P=..., policy=SchedulePolicy(...))` is the only place
where versions are generated. `V = len(plan)`; it is exposed for inspection
(`inspect-versions`, `validate-data --config`, run reports) but never accepted as
input. For every version `v` the plan records:

| Field | Meaning |
|---|---|
| `version_id` | stable position in the deterministic plan (`0..V-1`); filters never renumber |
| `prediction_origin[v]` | row of the **first predicted day** |
| cutoff | the last visible day = the calendar day before `prediction_origin` |
| `input_rows[v, t]` | canonical row of input slot `t`, `-1` for explicit padding before the timeline |
| `input_visible[v, t]` | the slot's date precedes `prediction_origin` |
| `target_rows[v, p]` | row of prediction slot `p` (`origin + p`), `-1` for explicit boundary padding |
| dates, partition | slot dates (`calendar_date`), target-date partition block (`assign_partitions`) |

Per-version tensors are built from the plan — never broadcast across versions:

```
M_X[b,v,s,t] = valid_input_slot[b,v,t] AND visible_at_cutoff[b,v,t] AND observed[row, s]
X[b,v,s,t]   = source value if M_X else 0
M_Y[b,v,s,p] = valid_target_slot[b,v,p] AND observed[row, s]          (built separately)
Y[b,v,s,p]   = source value if M_Y else 0
```

Future measurements that exist in the source are zero and masked in every
version whose cutoff precedes them. Calendar gaps are slots (a 90-day context
means 90 calendar days, not the last 90 records). Missing observations never
change or renumber the schedule.

**Independent validation.** `verify_plan` re-derives everything from calendar
ordinals (not from the planner's masks): visible inputs precede the origin,
hidden in-range inputs do not exist, input slots are consecutive days, targets
are the `P` consecutive days starting at the origin, padded targets lie after the
timeline end. `VersionedTimeline.tensors` additionally refuses any observed input
dated at or after its version's origin.

## 3. Batches, execution and updates

* `VersionBatch` holds `B` timelines with their own plans. `materialize()` pads to
  the largest `V_b`; `version_valid [B, V]` marks real versions, padded versions
  have all-False masks, zero storage and `version_id = -1`, and never become
  training or evaluation examples.
* Execution packs independent `(b, v)` pairs as `[1, n, ...]` (`gather_pairs`) —
  vectorisation only; `pair_b`/`pair_v` restore identities. Attention never mixes
  pairs.
* `execution.version_chunk_size` bounds memory only. A logical update counts all
  scorable targets first, clears gradients once, backpropagates each chunk's
  squared-error sum divided by that global count, clips after accumulation and
  takes exactly one optimizer step. It cannot change `V`, masks, targets or the
  update meaning.
* Training validity: `valid = M_Y AND version eligible AND target slot in the
  training partition`; entries are selected before errors are computed; an update
  with no valid target skips `zero_grad`, backward and the optimizer step. One
  logical update per epoch covers every training-eligible version.

## 4. Accepted policies (recovered from the user's Session B specification)

* **Empty history**: versions with no visible observation are retained (stable
  IDs, exact-zero features, finite predictions) but are not training- or
  evaluation-eligible — "skip empty-history training examples instead of forcing
  the predictions to zero". (`train_on_empty_history` therefore does not exist as
  an option: an accepted policy is preserved.)
* **Partition boundaries**: chronological partitions are inclusive target-date
  ranges; a version belongs to a partition only when every valid target date lies
  inside it; target blocks crossing a boundary are excluded — "exclude target
  blocks crossing partition boundaries". This is an evaluation choice, separate
  from the logical schedule. Validation/test versions may see earlier
  training-period measurements available at their cutoff (rolling-origin
  evaluation with fixed weights).

## 5. Scheduling rule: UNCONFIRMED

The exact first prediction origin, progression of origins, placement of the
context in the `T` slots and treatment of an incomplete final interval could not
be recovered. Searched: the history and contents of every local branch and
worktree (commit messages, code, docs), recorded session transcripts and prompt
history, and the data directory. No user-authored scheduling implementation or
recorded decision exists; the only earlier schedule was an AI-generated sliding
window loader (`origins T, T+stride, ...`, fixed `V = 1`), which the task rules
out as evidence.

The planner therefore takes the four choices as **mandatory explicit fields
without defaults**, `CONFIRMED_SCHEDULE = None`, and every report, checkpoint,
export and extraction records `confirmed: false`. A run configuration must set
`versions.acknowledge_unconfirmed_schedule: true` to use a candidate.

| Choice | Candidates |
|---|---|
| `first_prediction_origin` | `day_0` (first version predicts the first `P` days; empty context), `day_1` (sees one day), `day_P` (sees the first `P` days) |
| `origin_step` | `daily` (origins one day apart; overlapping intervals), `P_days` (contiguous, non-overlapping intervals) |
| `context_placement` | `ending_at_cutoff` (slots `[o-T, o)`, all in-range slots visible), `ending_at_interval_end` (slots `[o+P-T, o+P)`, the last `P` slots invisible; needs `T > P`) |
| `incomplete_final_interval` | `drop` (origins `o <= D-P`), `pad` (origins `o <= D-1`, padded target slots with `M_Y = False`) |

`origin_step` changes `V` by roughly a factor `P`; the others change `V` by at most
`P` versions or (context placement) not at all. `inspect-versions
--compare-candidates` tabulates `V` and scorable counts for all 24 candidates on a
given generation (counts only).

**Confirming the rule:** set `CONFIRMED_SCHEDULE = SchedulePolicy(...)` in
`versions.py` (extending the candidate sets first if the confirmed rule is not
among them), add a test that pins it, and use it in the configurations; the
acknowledgement flag is then no longer required for that policy.
