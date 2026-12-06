# Conformance report

Generated 2026-12-06 in the PatternMash integration worktree: Python 3.14.10,
torch 2.15.0+cu132 (run on CPU), numpy 2.5.5, linux/aarch64, 10 CPUs, 11 GB RAM.
Every number below can be reproduced with the commands shown; nothing is
compared against the unavailable original source files. All results that depend
on the version schedule use the **confirmed rule** (user decision 2026-12-06,
[`VERSIONS.md`](VERSIONS.md) §2): origins `P..D-1` one day apart, `V = max(0, D - P)`,
left-aligned rolling history, retained final intervals with padded targets.

## 1. Parameters and shapes

Reproduce: `.venv/bin/python -m pytest -q tests/test_architecture.py` and
`.venv/bin/python -m patternmash_network resources --config configs/synthetic_example.json`.

General counts (parameter-free activations), verified for the fixture and three
further dimension sets (`test_general_parameter_formula`):

```
feature   = S*f*(k+1) + 2*h*d_k*(f+1) + C*(f+1) + C*(C+1)
predictor = T*P*C + S*P*C + C + S*P
```

**Section-6 synthetic fixture** — S=3, T=5, P=2, k=3, f=4, h=2, d_k=2, d_v=3,
gelu/gelu/identity/identity → N=15, C=6

| Parameter | Shape | Count |
|---|---|---:|
| `feature.conv.weight` | [12, 1, 3] | 36 |
| `feature.conv.bias` | [12] | 12 |
| `feature.W_q.weight` | [4, 4] | 16 |
| `feature.W_q.bias` | [4] | 4 |
| `feature.W_k.weight` | [4, 4] | 16 |
| `feature.W_k.bias` | [4] | 4 |
| `feature.W_v.weight` | [6, 4] | 24 |
| `feature.W_v.bias` | [6] | 6 |
| `feature.W_o.weight` | [6, 6] | 36 |
| `feature.W_o.bias` | [6] | 6 |
| `prediction.P_channel` | [5, 2, 6] | 60 |
| `prediction.B_channel` | [3, 2, 6] | 36 |
| `prediction.P_combine` | [6] | 6 |
| `prediction.B_combine` | [3, 2] | 6 |
| **feature total** (spec: 160) | | **160** |
| **predictor total** (spec: 108) | | **108** |
| **total** (spec: 268) | | **268** |

Forward shapes: `Z = ACHGateFeature(x, x_mask)` → `[B, V, 15, 6]`;
`y_hat = ACHGatePrediction(Z)` → `[B, V, 3, 2]`, checked with a B=2/V=3 fixture
(tests) and with two synthetic timelines of different length (`V_b = 158, 138`,
smoke test).

**Real-data configuration** (`configs/real_data_dry_run.json`, S inferred from
the published generation = 399) — T=90, P=1, k=3, f=4, h=2, d_k=4, d_v=4 → N=35,910, C=8

| Parameter | Shape | Count |
|---|---|---:|
| `feature.conv.weight` | [1596, 1, 3] | 4788 |
| `feature.conv.bias` | [1596] | 1596 |
| `feature.W_q.weight` / `W_k.weight` | [8, 4] each | 32 each |
| `feature.W_q.bias` / `W_k.bias` | [8] each | 8 each |
| `feature.W_v.weight` | [8, 4] | 32 |
| `feature.W_v.bias` | [8] | 8 |
| `feature.W_o.weight` | [8, 8] | 64 |
| `feature.W_o.bias` | [8] | 8 |
| `prediction.P_channel` | [90, 1, 8] | 720 |
| `prediction.B_channel` | [399, 1, 8] | 3192 |
| `prediction.P_combine` | [8] | 8 |
| `prediction.B_combine` | [399, 1] | 399 |
| **feature / predictor / total** (formula 6576 / 4319 / 10895) | | **6576 / 4319 / 10895** |

## 2. Acceptance tests

`.venv/bin/python -m pytest -q` → **237 passed** (≈5 s on CPU): 62 in
`test_config.py`, 51 `test_dataset_contract.py`, 43 `test_versions.py`, 22
`test_architecture.py`, 21 `test_training.py`, 18 `test_checkpoint.py`, 14
`test_masking.py`, 4 `test_cli.py`, 2 `test_end_to_end.py`. (The count fell from
566 because the planner tests no longer run once per candidate schedule; the
confirmed rule is compared with the reference on 16 named sizes plus a grid of
240 small timelines.) References are
written independently of the production path: NumPy/float64 loops for the
convolution and predictor, per-head matrix algebra for attention
(`tests/reference.py`), and a calendar enumeration with dictionary lookups for
the version plan (`reference_plan`), with dense nonzero asymmetric weights,
nonzero biases, `S != T` and `d_k != d_v`.

| Item | Tests |
|---|---|
| 1 actual preparation output satisfies the contract (holes, genuine zeros, no reordering) | `test_end_to_end.py::test_actual_preparation_output_satisfies_the_contract` runs `baseline/reorganize.py` and its `--validate` on fabricated raw tables with a 7-day calendar hole, then checks consecutive dates, empty hole rows, `timestamps.csv`/`features.csv` order and a genuine observed zero; 51 reader tests in `test_dataset_contract.py` (hashes, dtypes, transposed/pickled/non-finite arrays, malformed manifests/timestamps/features/provenance, staging directories, read-only loading, signal order) |
| 2 scheduler counts and mappings for several D/P and boundary cases | `test_planner_matches_independent_calendar_enumeration` (16 `(D,T,P)` sizes incl. `D < P`, `D = P` (V = 0), `D = P + 1` (V = 1), `D < T`, `D = T`, `T = 1`, `T < P`, `D ≫ T`) and `test_planner_matches_the_enumeration_on_a_grid_of_small_timelines` (every `D ≤ 12, T ≤ 5, P ≤ 4`), `test_V_is_max_0_D_minus_P_and_independent_of_T_sparsity_batch_and_chunking`, `test_prediction_origin_is_first_predicted_day_not_last_visible_day`, `test_history_is_left_aligned_from_slot_zero_and_rolls_once_longer_than_T`, `test_incomplete_final_interval_is_retained_with_padded_masked_targets`, `test_timelines_not_longer_than_P_have_no_versions_and_one_more_day_gives_one`, `test_overlapping_versions_are_independent_and_targets_are_never_deduplicated`, `test_independent_validation_rejects_corrupted_mappings` (12 corruptions incl. right alignment, a dropped final interval, a first origin on day 1), `test_calendar_gaps_are_slots_and_never_change_the_schedule`, `test_single_version_timelines_run_through_the_network`, `test_the_confirmed_rule_is_fixed_and_recorded` |
| 3 aligned per-version tensors, stable identity, no broadcasting | `test_B2_V3_fixture_has_aligned_distinct_versions_and_stable_identity` (brute-force reconstruction of every slot), `test_collation_padding_is_marked_and_never_becomes_an_example`, `test_execution_packing_preserves_pair_identity`, `test_version_tensor_and_batch_shapes`, `test_output_shapes_with_version_axis` |
| 4 convolution, tokens, attention, predictor vs independent references | `test_convolution_matches_explicit_loop[k=3,5]` (reversed-kernel negative control), `test_convolution_does_not_mix_signals`, `test_convolution_activation_applied_at_specified_layout`, `test_token_order_time_major_signal_fastest`, `test_inverse_signal_time_view`, `test_attention_matches_independent_calculation[gelu,tanh]`, `test_attention_uses_full_width_projections` (split-before-projection negative control), `test_predictor_matches_explicit_sums` ×3, `test_predictor_activation_placement_is_distinguishable`, `test_predictor_initialisation_bounds`, `test_predictor_biases_give_nonzero_output_for_zero_features`, parameter shape/count tests |
| 5 vectorised = per-`(b,v)` execution; perturbation isolated; gradients agree | `test_vectorized_execution_matches_explicit_per_pair_execution` (B=2, V=3, an empty pair, summed gradients, perturbation of one pair changes only that pair), `test_registry_activations_never_couple_batch_or_version_items` ×9, `test_chunked_execution_outputs_equal_unchunked_outputs` |
| 6 masked poisoning at the tensor boundary, incl. source values hidden by the cutoff | `test_source_values_beyond_the_cutoff_and_masked_storage_never_reach_the_model` (a padded and a rolling history × NaN / 1e30 / −7.5 written into the *source* after the cutoff and into masked storage), `test_masked_storage_does_not_change_outputs` ×5 (NaN, ±Inf, 1e30, −7.25), `test_random_masked_values_do_not_change_outputs`, `test_observed_nonfinite_values_are_rejected`, `test_serialised_fixtures_obey_finite_zero_contract`, `test_missing_target_storage_contributes_no_loss_or_gradient` |
| 7 invalid keys excluded; masked queries and empty histories are finite zeros | `test_invalid_keys_are_excluded` (no-key-mask negative control), `test_masked_queries_are_exact_zero_after_activation`, `test_masking_order_with_nonzero_activation_at_zero` (sigmoid, nonzero `W_o` bias), `test_empty_history_slices_are_finite_zeros_and_independent`, `test_all_empty_batch`, `test_mixed_empty_nonempty_batch_forward_backward_is_finite` |
| 8 both subnets learn; empty-target updates change nothing; empty versions keep identities | `test_gradient_flows_through_both_subnets`, `test_empty_target_update_skips_optimizer_including_weight_decay` (AdamW, weight decay 0.5, stale gradients present), `test_empty_versions_do_not_enter_updates_but_keep_their_ids`, `test_empty_versions_are_retained_with_identities_but_not_scored` |
| 9 chunked = unchunked with unequal valid counts | `test_chunked_and_unchunked_updates_agree_with_unequal_valid_counts[clip None, 0.05]` (chunk sizes whole/1/3/8: one optimizer step, equal loss, gradients and updated parameters; clipping after accumulation), `test_chunked_execution_outputs_equal_unchunked_outputs` (Z and Y_hat per pair), `test_chunked_evaluation_sums_agree`, `test_update_loss_is_global_sum_over_count_of_valid_entries`, `test_metrics_aggregate_sse_over_counts_not_chunk_means`, `test_execution_chunk_size_is_validated_and_only_controls_memory` |
| 10 chronological partitions; no held-out or future information in training inputs | `test_partitions_follow_target_dates_and_exclude_crossing_blocks` (incl. padded final intervals judged by their valid days), `test_held_out_targets_never_contribute_training_gradients` (with a positive control), `test_training_targets_lie_in_the_training_range`, `test_training_validity_mask_is_target_mask_and_eligibility_and_partition`, `test_future_targets_and_availability_do_not_enter_forward_inputs`, `test_inputs_never_contain_target_days` (also checks the rolling window start and slot 0), `test_rolling_validation_may_use_training_period_history` |
| 11 feature-only export/reload reproduces features and mappings without a predictor | `test_feature_only_export_reproduces_outputs_without_predictor` and `test_extraction_reproduces_features_and_mappings_without_predictor` (predictor constructor patched to raise; bit-identical features; masks, IDs, origins and slot mappings equal the plan, incl. the padded final interval; filtered extraction keeps IDs; `[1,V,S,T,C]` layout), `test_extraction_replans_new_timelines_with_the_recorded_policy`, plus 15 checkpoint compatibility/format tests (schema, preprocessing, signal count, new dates, superseded v1 and v2 files, checkpoints/exports whose recorded version policy names another rule or other `T`/`P`, no overwrite) |
| 12 end-to-end through the actual preparation entry point | `test_end_to_end.py::test_prepared_data_trains_reloads_and_extracts`: `reorganize.py` subprocess → preparation validator → network reader → derived plan (`V = max(0, D − P) = D − 2`) → 30 bounded updates (training MSE decreases) → checkpoint reload and evaluation (equal to the run's final evaluation) → feature-only export → extraction `[1,78,7·S,6]` equal to the reloaded feature subnet, IDs `0..77`, exact zeros for empty contexts, the confirmed rule recorded. `test_cli.py::test_full_command_workflow` runs every command. |

Beyond the items: `test_config.py` (keyword-only fields, bool rejection, odd k,
`f % h`, activation registry and argument validation, no expression evaluation,
rejected custom callables, output-range reporting, strict JSON/TOML v3 run
configs, shipped configs without a `versions` section, rejected `versions` /
schedule / V / stride / count keys, rejected v1 and v2 configurations and
window-batch keys); `test_training.py` seeded runs, `max_steps`, resume, resume
refusing a checkpoint recorded under another version rule, a manual
left-aligned/padded evaluation reference, range reporting;
`test_reports_carry_dates_and_counts_but_never_values`; CLI error exits (v1/v2
configurations, the removed `--compare-candidates`) and the `python -m` entry point.

### Mutation check

`.venv/bin/python tools/mutation_check.py` applies each defect to an isolated copy
of `network/` (with `baseline/` alongside for the end-to-end test); an unmutated
control copy must pass first. **35 / 35 detected**: reversed temporal kernel,
signal-major token order, masked inputs not cleared, no key mask, scale by `d_v`,
query mask before activation, non-zero empty slices, direct
`[B,V,N,C]→[B,V,S,T,C]` reshape, channel activation after combination,
predictor biases dropped, reader sorting signals, hash check disabled; planner
defects with the planner's own `verify_plan` call removed (so the tests'
expectations must catch them): first origin on day 1, origins `P` days apart,
incomplete final intervals dropped, right-aligned history, no rolling (first `T`
days kept), history ending on the origin day, targets starting at the cutoff,
final-interval padding repeating the last day; a weakened verifier accepting any
`V`, right-aligned histories or wrong target padding; padding slots unmasked,
overlapping targets deduplicated across versions, empty-history versions
eligible, crossing blocks joining a partition, the first item's versions
broadcast across the batch, partition/eligibility ignored in the training mask,
loss ignoring the target mask, optimizer stepped on an empty update, chunk means
instead of the global count, optimizer step per chunk, clipping per chunk,
extraction renumbering filtered versions.

## 3. Synthetic smoke test

`.venv/bin/python -m patternmash_network smoke-test` → **11/11 checks passed**
(≈1–4 s, deterministic). Purpose: implementation wiring and trainability only —
not real-data generalisation or biomedical usefulness. Synthetic generation
D=160, S=3 (sinusoids + noise, 25 % missing, 3 forced empty days, a genuine
observed zero, a consolidated duplicate provenance record). Derived plan
`V = max(0, 160 − 2) = 158` (origins 2024-01-03..2024-06-08, independent of T and
chunking; 3 versions with a left-aligned partial history, 1 retained final
interval with a padded target); eligible versions train/validation/test
97/29/30 with 431/135/137 observed targets, 2 boundary-crossing versions
excluded. A B=2 forward over the first three versions of two timelines with
`V_b = 158, 138` gives `Z [2,3,15,6]`, `y_hat [2,3,3,2]`. 150 logical
AdamW updates (chunks of 64 versions): training MSE 33.99 → 1.590, later-dated
validation MSE 34.04 → 1.588, test MSE 1.475 over 30 versions / 137 targets (raw
scale). The feature-only export reproduces feature outputs exactly
(max |Δ| = 0); extraction wrote `[1, 158, 15, 6]` features with masks, version
IDs, origins and slot mappings.

## 4. Resources (S = 399)

Attention runs over `N = T*S` tokens **per version**; `V` adds versions, not
tokens. Theoretical figures from
`.venv/bin/python -m patternmash_network resources --config configs/real_data_dry_run.json --signal 399 --pairs 1 --history-values 7 14 30 60 90`
(score matrix = pairs × h × N² × 4 bytes; the training figure is the
conservative 4× math-backend bound):

| T | N | parameters | score matrix per pair | math-backend training bound per pair |
|---:|---:|---:|---:|---:|
| 7 | 2,793 | 10,231 | 59.5 MiB | 238 MiB |
| 14 | 5,586 | 10,287 | 238 MiB | 952 MiB |
| 30 | 11,970 | 10,415 | 1.1 GiB | 4.3 GiB |
| 60 | 23,940 | 10,655 | 4.3 GiB | 17.1 GiB |
| 90 | 35,910 | 10,895 | 9.6 GiB | 38.4 GiB |

At the real configuration (T = 90) one version costs ≈41.3 GFLOP forward
(≈124 GFLOP with backward).

Measured forward + backward of one version (synthetic random tensors, S=399, one
process per case, peak-RSS increase over the post-construction baseline of
≈562 MiB):

| case | N | backend | theoretical score matrix | measured increase | time |
|---|---:|---|---:|---:|---:|
| T=7, d_k=2, d_v=3 | 2,793 | math | 60 MiB | +209 MiB | 0.04 s |
| T=14, d_k=2, d_v=3 | 5,586 | math | 238 MiB | +733 MiB | 0.27 s |
| T=14, d_k=d_v=4 | 5,586 | CPU flash | 238 MiB | +22 MiB | 0.09 s |
| T=90, d_k=d_v=4 (real configuration) | 35,910 | CPU flash | 9.6 GiB | +31 MiB | 3.06 s (forward alone 0.62 s) |

PyTorch's CPU flash kernel serves the Boolean key mask with O(N) memory when
`d_k == d_v`; the theoretical score tensor is then never materialised. With
`d_k != d_v` SDPA falls back to the math backend, which materialises ≈3× the
score matrix: at T=90 that is ≈30–38 GiB per version and exceeds this sandbox.
This is reported, not worked around — no pooling, signal pruning or
architecture change. A logical training update runs one forward + backward per
version with scorable training targets (≈3 s each at T=90 on this machine,
sequentially); the per-partition counts for the real generation are in the
local reports listed below.

## 5. Real-data compatibility (read-only)

The published generation `outputs/datasets/dataset-v1-9b037dee5a4941c1`
(manifest SHA-256 `8c32a494…469c0f`) was used **read-only**: SHA-256 checksums of
the raw data directory and of every generation file were identical before and
after all runs.

* **Valid `patternmash.dataset.v1`** — hashes, dtypes, `[D,S]` shape, finite
  zero-filled values, consecutive dates, unique ordered feature identifiers and
  full provenance coverage all pass; S = 399 is inferred from `features.csv`.
  The preparation output needed no change.
* **Version plan inspected** under the confirmed rule at T = 90, P = 1:
  `V = max(0, D − P) = D − 1`, origins from the second day to the last day, the
  first 89 versions (origins 1..89) with a left-aligned partial history, no
  padded targets (P = 1) and no boundary-crossing versions. `V` is derived from
  the timeline and P; T never changes it.
* **Bounded dry run passed** at the intended T = 90 without shrinking T or
  capping V: three evenly spaced eligible versions of the full plan, one version
  per execution chunk, seeded random weights, no optimizer:
  `x [1,1,399,90]` → `Z [1,1,35910,8]` → `y_hat [1,1,399,1]`, all finite; the
  backward check gave finite gradients for every parameter; 1.42 s per version
  including the backward check; peak RSS 732 → 782 MiB.
* **Full patient training was not launched.**
* Counts (D, V, empty-history versions, per-partition eligible versions and
  targets, pairs per update) are patient-derived and stay in the gitignored
  local reports `runs/real_data/dataset-v1-9b037dee5a4941c1/{validate_plan.json,
  inspect_versions.json, versions.csv, dry_run_T90.json}`. The reports directly
  under `runs/real_data/` were produced under the superseded candidate schedule
  and are kept only for the record.

Re-run when a new generation is published (from `network/`; report paths must
be new, existing files are never overwritten):

```bash
REPO=/path/to/patternmesh
GEN="$REPO/outputs/datasets/$(cat "$REPO/outputs/datasets/LATEST")"
OUT="runs/real_data/$(basename "$GEN")"
.venv/bin/python -m patternmash_network validate-data --dataset "$GEN" --config configs/real_data_dry_run.json \
    --counts-only --report "$OUT/validate_plan.json"
.venv/bin/python -m patternmash_network inspect-versions --dataset "$GEN" --config configs/real_data_dry_run.json \
    --counts-only --csv "$OUT/versions.csv" --report "$OUT/inspect_versions.json"
.venv/bin/python -m patternmash_network validate-data --dataset "$GEN" --config configs/real_data_dry_run.json \
    --counts-only --dry-run --max-versions 3 --version-chunk-size 1 --backward-check \
    --report "$OUT/dry_run_T90.json"
```
