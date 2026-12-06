# Logical versions (`V`) and the version planner

This document defines the version axis of the public tensor contract and the
confirmed scheduling rule. Implementation: `patternmash_network/versions.py`.

## 1. Dimensions

| Symbol | Meaning |
|---|---|
| `D` | calendar-day positions of the canonical `[D, S]` timeline (empty days included) |
| `S` | signal columns, in `features.csv` order |
| `T = d_model` | the maximum number of calendar days ONE version can see (90 for real data) |
| `P = d_p` | prediction length in daily positions |
| `V` | number of logical observation versions **generated** from the timeline and `P`: `V = max(0, D - P)` |
| `B` | number of independent timelines in a batch (the CLI trains on one timeline, `B = 1`) |
| `N = T*S`, `C = h*d_v` | tokens per version, feature width |

```
X, M_X: [B, V, S, T]     Y, M_Y: [B, V, S, P]     Z: [B, V, N, C]     Y_hat: [B, V, S, P]
```

`V` is never a configuration value, a batch size, a window count or a copy of
`B`, and it has no stride. `T` only limits a version's history; it is never used
as a version stride or a cap on `V`. `V` does not depend on `d_model`,
observation sparsity, batch size or execution chunk size, and empty or
training-ineligible versions keep their place in the plan. A timeline that
generates one version (`D = P + 1`) is supported; a timeline with `D <= P`
generates none (`V = 0`; training, dry runs and extraction then stop with an
explanation).

## 2. The confirmed scheduling rule

Confirmed by the user on 2026-12-06. Zero-based rows, `D` calendar-day positions,
`P = d_p`, `T = d_model`:

```
prediction origins   o = P, P+1, ..., D-1   (one calendar day apart)        V = max(0, D - P)
history              rows [max(0, o - T), o), chronological, starting at input slot 0
                     (left-aligned); remaining slots zero-padded with M_X = False;
                     once o > T only the most recent T rows are kept (rolling context)
ground truth         rows [o, o + P); positions past row D-1 zero-padded with M_Y = False
                     (the incomplete final prediction interval is retained)
```

1. **First prediction origin `day_P`.** The first version observes the first `P`
   calendar-day positions and predicts the following `P`.
2. **Origin step: exactly one calendar day.** Observation windows and prediction
   intervals of consecutive versions overlap by design. Each version is an
   independent feature reveal under its own temporal visibility state, and
   overlapping prediction targets are **never deduplicated** across versions: a
   calendar day is scored once in every version whose interval contains it.
3. **Context placement.** The available history is placed in chronological order
   from slot 0; the remaining slots are padding. Slot `t` is therefore a position
   within the version's history window, not a fixed calendar offset from the
   cutoff (while the window grows, day 0 stays in slot 0).
4. **Incomplete final interval retained.** Target positions past the timeline end
   are zero and masked; the element-wise availability masks inside the history and
   target intervals are preserved.

Worked example, `D = 10`, `T = 4`, `P = 2` (`·` = padding), `V = 10 - 2 = 8`:

| v | origin `o` | history rows in slots 0..3 | target rows |
|---|---|---|---|
| 0 | 2 | `0 1 · ·` | `2 3` |
| 1 | 3 | `0 1 2 ·` | `3 4` |
| 2 | 4 | `0 1 2 3` | `4 5` |
| 3 | 5 | `1 2 3 4` (rolling) | `5 6` |
| ... | ... | ... | ... |
| 7 | 9 | `5 6 7 8` | `9 ·` |

The overlapping versions remain computationally independent during forward
propagation: depth-wise convolution, multi-head self-attention and prediction act
on each `(batch, version)` pair separately while sharing trainable parameters. The
`B*V` reshape is vectorisation only; this is not conventional independent-window
batching.

## 3. The authoritative planner

`plan_versions(dates, T=..., P=...)` is the only place where versions are
generated; it takes no schedule argument. `V = len(plan)` is exposed for
inspection (`inspect-versions`, `validate-data --config`, run reports) but never
accepted as input. For every version `v` the plan records:

| Field | Meaning |
|---|---|
| `version_id` | stable position in the deterministic plan (`0..V-1`); filters never renumber |
| `prediction_origin[v]` | row of the **first predicted day** (`v + P`) |
| cutoff | the last visible day = the calendar day before `prediction_origin` |
| `input_rows[v, t]` | canonical row of input slot `t`, `-1` for the padding after a shorter history |
| `input_valid[v, t]`, `input_visible[v, t]` | the slot holds a history row; the row precedes the origin (always both for real rows) |
| `target_rows[v, p]` | row of prediction slot `p` (`origin + p`), `-1` for boundary padding past the timeline end |
| dates, partition | slot dates (`calendar_date`), target-date partition block (`assign_partitions`) |

Per-version tensors are built from the plan — never broadcast across versions:

```
M_X[b,v,s,t] = valid_input_slot[b,v,t] AND visible_at_cutoff[b,v,t] AND observed[row, s]
X[b,v,s,t]   = source value if M_X else 0
M_Y[b,v,s,p] = valid_target_slot[b,v,p] AND observed[row, s]          (built separately)
Y[b,v,s,p]   = source value if M_Y else 0
```

Future measurements that exist in the source are zero and masked in every
version whose cutoff precedes them. Calendar gaps are slots (a 90-day history
means 90 calendar days, not the last 90 records). Missing observations never
change or renumber the schedule.

**Independent validation.** `verify_plan` (run by the planner) re-derives
everything from calendar ordinals rather than from the planner's arithmetic:
`V = max(0, D - P)`; the origins are the consecutive days from the `(P+1)`-th day
to the last day; each version's valid input slots form a prefix (left alignment)
of `min(T, days before the origin)` consecutive days ending on the cutoff, all
visible and none dated at or after the origin; valid targets are the `P`
consecutive days from the origin; padded target slots are exactly those after the
last day. `VersionedTimeline.tensors` additionally refuses any observed input
dated at or after its version's origin and any observed target outside its
interval.

## 4. Batches, execution and updates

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
  logical update per epoch covers every training-eligible version, and an
  observed target day contributes once per version that predicts it.

## 5. Accepted policies (recovered from the user's Session B specification)

* **Empty history**: versions with no visible observation are retained (stable
  IDs, exact-zero features, finite predictions) but are not training- or
  evaluation-eligible — "skip empty-history training examples instead of forcing
  the predictions to zero". (`train_on_empty_history` therefore does not exist as
  an option: an accepted policy is preserved.)
* **Partition boundaries**: chronological partitions are inclusive target-date
  ranges; a version belongs to a partition only when every valid target date lies
  inside it; target blocks crossing a boundary are excluded — "exclude target
  blocks crossing partition boundaries". A retained final interval is assigned by
  its valid (non-padded) target days. This is an evaluation choice, separate from
  the logical schedule. Validation/test versions may see earlier training-period
  measurements available at their cutoff (rolling-origin evaluation with fixed
  weights).

## 6. Recorded policy and superseded formats

Every report, checkpoint, feature export and extraction records
`version_policy = schedule_metadata(T, P)`: format
`patternmash_network.version_schedule.v2`, rule id
`origins_P_to_D-1_daily.left_aligned_rolling_history.padded_final_targets`,
`confirmed: true`, the decision date, `T`, `P`, the definitions above and the two
accepted policies. Loading a checkpoint or feature export requires exactly this
rule with the network's `T` and `P`.

| File | Current | Rejected with an explanation (never reinterpreted) |
|---|---|---|
| run configuration | `run_config.v3` (no `versions` section) | `v1` (sliding-window loader), `v2` (selected an unconfirmed candidate schedule) |
| checkpoint / feature export | `checkpoint.v3` / `feature_export.v3` | `v1` (one window per batch item, fixed `V = 1`), `v2` (trained on versions from the unconfirmed candidate schedule) |
| extraction manifest | `extraction.v3` | — |

Before the decision the planner exposed 24 documented candidate schedules behind
mandatory explicit choices and an acknowledgement flag; that machinery and the
`inspect-versions --compare-candidates` table were removed when the rule was
confirmed. Weights trained on candidate-schedule versions are
architecture-compatible but were fitted to different inputs (other origins, a
right-aligned context, dropped final intervals), so they must be retrained.
