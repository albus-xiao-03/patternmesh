# Parameter / shape conformance report

Generated 2026-12-06 in the Session B sandbox: Python 3.14.10, torch
2.15.0+cu132 (run on CPU), numpy 2.5.5, linux/aarch64. Every number below can be
reproduced with the commands shown; nothing is compared against the unavailable
original source files.

## 1. Parameters and shapes

Reproduce: `.venv/bin/python -m pytest -q tests/test_architecture.py` and
`.venv/bin/python -m patternmash_network resources --config configs/synthetic_example.json`.

General counts (parameter-free activations), verified for the fixture and three
further dimension sets (`test_general_parameter_formula`):

```
feature   = S*f*(k+1) + 2*h*d_k*(f+1) + C*(f+1) + C*(C+1)
predictor = T*P*C + S*P*C + C + S*P
```

**Section-6 synthetic fixture** — S=3, T=5, P=2, k=3, f=4, h=2, d_k=2, d_v=3 → N=15, C=6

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
`y_hat = ACHGatePrediction(Z)` → `[B, V, 3, 2]` (checked with V = 1 and V = 2).

**Real-data dry-run configuration** (`configs/real_data_dry_run.json`, S inferred
from the published generation = 399) — T=7, P=1, k=3, f=4, h=2, d_k=4, d_v=4 → N=2793, C=8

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
| `prediction.P_channel` | [7, 1, 8] | 56 |
| `prediction.B_channel` | [399, 1, 8] | 3192 |
| `prediction.P_combine` | [8] | 8 |
| `prediction.B_combine` | [399, 1] | 399 |
| **feature / predictor / total** (formula 6576 / 3655 / 10231) | | **6576 / 3655 / 10231** |

## 2. Independent conformance tests (specification section 8)

`.venv/bin/python -m pytest -q` → **156 passed** (≈4 s on CPU). References are
written independently of the production forward path (NumPy, float64; explicit
loops for the convolution and predictor, per-head matrix algebra for attention),
with dense nonzero asymmetric weights and `d_k != d_v`.

| § 8 item | Tests (file) |
|---|---|
| 1 contract validation, genuine zeros, missing values, stable order, malformed manifests, item/batch shapes | 51 tests in `test_dataset_contract.py` (valid load is read-only and never writes; 14 malformed-manifest and 4 unparseable-manifest cases; hash mismatch; staging names; float32 / non-bool / transposed / non-zero-unobserved / non-finite / pickled arrays; float32 conversion overflow; malformed timestamps, features, provenance; item `[1,S,T]`/`[1,S,P]` and batch `[B,1,S,T]`/`[B,1,S,P]`) |
| 2 parameter shapes and counts | `test_fixture_parameter_counts_and_dimensions`, `test_exact_parameter_shapes`, `test_general_parameter_formula` ×3, `test_output_shapes_with_version_axis` |
| 3 convolution vs explicit loop | `test_convolution_matches_explicit_loop[k=3,5]` (asymmetric kernels, biases, padding, 3 signals; reversed-kernel negative control), `test_convolution_does_not_mix_signals`, `test_convolution_activation_applied_at_specified_layout` |
| 4 token order and inverse | `test_token_order_time_major_signal_fastest` (S=3 ≠ T=4, tagged values, mask flattening), `test_inverse_signal_time_view` |
| 5 attention vs independent calculation | `test_attention_matches_independent_calculation[gelu,tanh]` (includes an empty slice), `test_attention_uses_full_width_projections` (split-before-projection negative control) |
| 6 predictor vs explicit sums | `test_predictor_matches_explicit_sums` ×3 activation pairs (both biases, both activations, V=2), `test_predictor_activation_placement_is_distinguishable`, `test_predictor_initialisation_bounds`, `test_predictor_biases_give_nonzero_output_for_zero_features` |
| 7 masked-input invariance | `test_masked_storage_does_not_change_outputs` ×5 (NaN, ±Inf, 1e30, −7.25), `test_random_masked_values_do_not_change_outputs`, `test_observed_nonfinite_values_are_rejected`, `test_serialised_fixtures_obey_finite_zero_contract` |
| 8 key exclusion, exact-zero masked queries, empty histories | `test_invalid_keys_are_excluded` (no-key-mask negative control), `test_masked_queries_are_exact_zero_after_activation` and `test_masking_order_with_nonzero_activation_at_zero` (sigmoid, nonzero `W_o` bias), `test_empty_history_slices_are_finite_zeros_and_independent`, `test_all_empty_batch` |
| 9 mixed empty/nonempty forward/backward | `test_mixed_empty_nonempty_batch_forward_backward_is_finite` (masked storage NaN) |
| 10 future masks, missing targets, empty-target batch | `test_loss_uses_only_observed_future_targets`, `test_missing_target_storage_contributes_no_loss_or_gradient` (0 / NaN / 1e30 storage give identical loss and gradients), `test_target_mask_is_separate_from_history_mask`, `test_empty_target_batch_skips_optimizer_including_weight_decay` (AdamW, weight decay 0.5, stale gradients present), `test_nonfinite_predictions_or_targets_are_rejected` |
| 11 gradient flow through both subnets | `test_gradient_flows_through_both_subnets` (every parameter tensor receives a finite nonzero gradient) |
| 12 future perturbations | `test_future_perturbations_do_not_change_predictions`, `test_inputs_never_contain_target_days` |
| 13 chronological partitions | `test_chronological_partitions_by_target_date` (exactly the 2 boundary-crossing blocks excluded), `test_validation_history_may_use_earlier_training_period`, `test_skips_are_counted_not_deleted`, `test_stride_and_partition_validation` |
| 14 feature-only save/load | `test_feature_only_export_reproduces_outputs_without_predictor` (predictor constructor patched to raise; outputs bit-identical) plus 9 checkpoint/compatibility tests in `test_checkpoint.py` |
| beyond § 8 | `test_config.py` (39: keyword-only fields, bool rejection, odd k, f % h, no `FeatureConfig.d_p`, activation whitelist and argument validation, no expression evaluation, numerically verified activation minima, output-range reporting, strict JSON/TOML run configs, `signal: "infer"`); `test_training.py` metric aggregation, seeded reproducibility, resume, range reporting; `test_cli.py` (all commands end-to-end, error exits, `python -m` entry point, smoke test) |

### Mutation check

`.venv/bin/python tools/mutation_check.py` applies each defect to an isolated copy
of the package; the suite must fail. **17 / 17 detected**: reversed temporal
kernel, signal-major token order, masked inputs not cleared, no key mask, scale
by `d_v`, query mask before activation, non-zero empty slices, direct
`[B,V,N,C]→[B,V,S,T,C]` reshape, channel activation moved after combination,
loss ignoring the target mask, optimizer called on empty-target batches, history
window shifted into the future, partition by first target date only, reader
sorting signals, hash check disabled, predictor bias dropped, history mask used
as target mask.

## 3. Synthetic smoke test

`.venv/bin/python -m patternmash_network smoke-test` → **10/10 checks passed**
(≈1 s, deterministic). Purpose: implementation wiring and trainability only —
not real-data generalisation or biomedical usefulness. Synthetic generation
D=160, S=3 (sinusoids + noise, 25 % missing, 3 forced empty days, a genuine
observed zero, a consolidated duplicate provenance record); 93/29/29 usable
train/validation/test windows, 2 boundary-crossing windows excluded. Bounded
AdamW optimisation (240 steps): training MSE 33.66 → 1.27, later-dated
validation MSE 34.04 → 1.21, test MSE 1.25 (raw scale). The feature-only export
reproduces feature outputs exactly (max |Δ| = 0); extraction wrote
`[156, 1, 15, 6]` features with masks and window metadata.

## 4. Resources (S = 399)

Attention runs over `N = T*S` tokens. Estimates from
`.venv/bin/python -m patternmash_network resources --config configs/real_data_dry_run.json --signal 399 --batch-size 4 --history-values 7 14 30 60 90`
(score matrix = batch × h × N² × 4 bytes; the training figure is a conservative
4× math-backend bound):

| T | N | parameters | score matrix / batch of 4 | math-backend training bound |
|---:|---:|---:|---:|---:|
| 7 | 2,793 | 10,231 | 238 MiB | 952 MiB |
| 14 | 5,586 | 10,287 | 952 MiB | 3.7 GiB |
| 30 | 11,970 | 10,415 | 4.3 GiB | 17.1 GiB |
| 60 | 23,940 | 10,655 | 17.1 GiB | 68.3 GiB |
| 90 | 35,910 | 10,895 | 38.4 GiB | 153.7 GiB |

Measured forward + backward (no optimizer) on **real-scale synthetic** data
(S=399, with the published generation's day count; attention cost does not
depend on D), one process per case, peak RSS increase over the post-import
baseline (~728 MiB):

| case | batch | N | measured increase | backend |
|---|---:|---:|---:|---|
| T=7, d_k=d_v=4 | 4 | 2,793 | +31 MiB | CPU flash (O(N) memory) |
| T=7, d_k=2, d_v=3 | 4 | 2,793 | +735 MiB (≈3.1× score matrix) | math (materialises scores) |
| T=14, d_k=2, d_v=3 | 1 | 5,586 | +732 MiB | math |
| T=30, d_k=d_v=4 | 4 | 11,970 | +47 MiB | CPU flash |

PyTorch's CPU flash kernel requires equal query/value widths. With `d_k != d_v`
(as in the section-6 fixture) SDPA falls back to the math backend, whose memory
grows with `(T*S)^2`: at S = 399 a math-backend configuration with T ≈ 30 and
batch 4 would need ≈13 GiB and exceeds this 11 GiB sandbox. This is reported,
not worked around — no pooling, signal pruning or architecture change.

## 5. Real-data compatibility

Session A's published generation `outputs/datasets/dataset-v1-9b037dee5a4941c1`
(manifest SHA-256 `8c32a494…469c0f`) was validated **read-only** (file names,
sizes and modification times identical before and after):

* **Valid `patternmash.dataset.v1`** — hashes, dtypes, `[D,S]` shape, finite
  zero-filled values, consecutive dates, unique ordered feature identifiers and
  full provenance coverage all pass; S = 399 is inferred from `features.csv`.
* **Bounded forward dry run passed** with `configs/real_data_dry_run.json`
  (seeded random weights, no optimizer, 2 batches × 4 windows):
  `Z [4, 1, 2793, 8]`, `y_hat [4, 1, 399, 1]`, all finite.
* Per-partition window/target counts and the full report are kept in the
  gitignored local file
  `runs/real_data_validation_dataset-v1-9b037dee5a4941c1.json` (patient-derived
  statistics are not committed).

Re-run when a new generation is published:

```bash
REPO=/path/to/patternmesh
GEN="$REPO/outputs/datasets/$(cat "$REPO/outputs/datasets/LATEST")"
.venv/bin/python -m patternmash_network validate-data --dataset "$GEN" \
    --config configs/real_data_dry_run.json --dry-run --max-batches 2 \
    --report "runs/real_data_validation_$(basename "$GEN").json"
```
