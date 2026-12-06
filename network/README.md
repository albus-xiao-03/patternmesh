# patternmash_network — PatternMash network library

Jointly trains a **Feature Reveal Subnet** (`ACHGateFeature`) and a **Prediction
Subnet** (`ACHGatePrediction`) by predictive self-supervision on
`patternmash.dataset.v1` generations, then supports **feature-only** export and
extraction (only `ACHGateFeature` is constructed).

* Inputs are **logical forecast versions** of each canonical timeline:
  `X, M_X: [B,V,S,T]`, `Y, M_Y: [B,V,S,P]`, `Z: [B,V,N,C]`, `Y_hat: [B,V,S,P]`.
  `V` is derived by one authoritative planner from the timeline and `P = d_p` —
  it is not configured. See [`docs/VERSIONS.md`](docs/VERSIONS.md).
* **Confirmed scheduling rule** (user decision, 2026-12-06): prediction origins
  `o = P, ..., D-1` one calendar day apart, so `V = max(0, D - P)`; each version's
  history `[max(0, o - T), o)` is left-aligned from input slot 0 (padding after
  it, rolling once longer than `T`); its targets `[o, o + P)` are padded and
  masked past the timeline end. Overlapping versions are independent reveals and
  overlapping targets are never deduplicated. Every output records the rule with
  `confirmed: true`.
* Read-only consumer of the dataset contract; never writes to, reorders,
  normalises or regenerates canonical data. Raw values throughout (normalisation
  is deferred by the contract): no hidden scaler, log transform, clipping or
  imputation. Imports only `torch` and `numpy` (plus `pytest` for tests).

See [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md) for what was
transcribed, adapted and reconstructed, and [`docs/CONFORMANCE.md`](docs/CONFORMANCE.md)
for the conformance report, test mapping, resource measurements and real-data status.

## Layout

```
network/
  patternmash_network/   package (python -m patternmash_network ...)
    config.py            FeatureConfig / PredictionConfig / NetworkConfig (keyword-only)
    activations.py       named, parameter-free, element-wise activations (no expression evaluation)
    feature.py           ACHGateFeature   [B,V,S,T] -> [B,V,N,C]
    prediction.py        ACHGatePrediction [B,V,N,C] -> [B,V,S,P]  (declared reconstruction)
    model.py             PatternMashNetwork (feature -> predictor) for joint training
    layout.py            token order n = t*S + s and the inverse [B,V,S,T,C] view
    dataset.py           read-only patternmash.dataset.v1 reader + validation
    versions.py          authoritative version planner, per-version tensors, [B,V] batches
    splits.py            chronological target-date partitions
    training.py          masked objective, chunked logical updates, evaluation, dry run
    checkpoint.py        checkpoints, feature-only exports, compatibility checks
    extract.py           feature-only extraction over the version plan
    synthetic.py         EXPLICITLY SYNTHETIC contract-compliant fixtures
    runconfig.py         explicit JSON/TOML run configuration (run_config.v3)
    resources.py         parameter counts, attention cost estimates
    cli.py               command-line interface
  configs/
    synthetic_example.json   section-6 fixture (synthetic; test values, not defaults)
    real_data_dry_run.json   real-data plan inspection and bounded dry run (T = 90, S inferred)
  docs/                  VERSIONS.md, IMPLEMENTATION_NOTES.md, CONFORMANCE.md
  tests/                 independent conformance tests (NumPy / calendar references)
  tools/mutation_check.py  confirms the tests fail for plausible implementation errors
  runs/                  local outputs (gitignored; may hold patient-derived artifacts)
```

## Setup (isolated, network-specific environment)

```bash
cd network
uv venv .venv --python 3.14
uv pip install --python .venv/bin/python -r requirements.lock.txt   # exact tested versions
```

Everything runs from `network/` without installing the package. The shared root
`.gitignore`, lockfiles and `.venv` are not touched.

> Sandbox note: on linux/aarch64 the only PyPI wheels for Python 3.14 are CUDA
> builds (`torch 2.15.0+cu132`); the library runs on CPU with that build.

## Commands

All commands: `.venv/bin/python -m patternmash_network <command> [arguments]`.
Errors (contract violations, incompatible schemas, superseded formats, existing
outputs) exit with status 2 and a one-line message; `--debug` shows tracebacks.
Terminal output never prints observation values; `--counts-only` also omits dates.

### `validate-data` — read-only contract validation (+ version plan, cost, dry run)

```bash
.venv/bin/python -m patternmash_network validate-data --dataset DIR \
    [--config RUN.json] [--dry-run] [--max-versions 4] [--version-chunk-size K] \
    [--device cpu] [--backward-check] [--counts-only] [--report NEW.json]
```

* `--dataset` a **published** generation (all payload hashes, dtypes, shapes,
  finite zero-filled values, consecutive dates, ordered unique feature
  identifiers and provenance coverage are checked).
* `--config` adds the derived version plan (V, cutoffs, padding, empty-history
  versions, per-partition eligible versions and observed targets), the number of
  pairs per logical training update, the output-range report and the attention cost.
* `--dry-run` executes `--max-versions` evenly spaced eligible versions of the
  **full, uncapped** plan with seeded random weights (no optimizer, no training);
  `--backward-check` also computes gradients.

### `inspect-versions` — the derived version plan (read-only)

```bash
.venv/bin/python -m patternmash_network inspect-versions --dataset DIR --config RUN.json \
    [--show N] [--csv NEW.csv] [--counts-only] [--report NEW.json]
```

Prints `V = max(0, D - P)`, origin/cutoff date ranges, context and target
padding, visible-slot counts, empty-history versions and per-partition eligible
versions/targets. `--show` prints the first and last N versions, `--csv` writes
one row per version (dates and counts, never values).

### `smoke-test` — EXPLICITLY SYNTHETIC end-to-end check

```bash
.venv/bin/python -m patternmash_network smoke-test [--config configs/synthetic_example.json] \
    [--workdir NEW_DIR] [--keep] [--report NEW.json]
```

Synthetic generation → parameter counts/shapes (160 + 108 = 268) → derived plan →
B=2 forward with different `V_b` → bounded training → feature-only export reload →
`[1,V,N,C]` extraction → test-partition evaluation. Verifies **wiring and
trainability only**.

### `train` — joint training from an explicit configuration

```bash
.venv/bin/python -m patternmash_network train --config RUN.json --output-dir NEW_DIR \
    [--dataset DIR] [--resume NEW_DIR/checkpoint_last.pt]
```

One logical optimizer update per epoch over every training-eligible version
(executed in `execution.version_chunk_size` chunks). Writes
`run_config.resolved.json`, `version_plan.json`, `versions.csv`, `metrics.jsonl`,
`checkpoint_last.pt`, `checkpoint_best.pt` (best validation MSE) and
`summary.json`. Output directories are never overwritten.

### `evaluate` — per-signal and aggregate raw-scale errors

```bash
.venv/bin/python -m patternmash_network evaluate --checkpoint CKPT.pt \
    [--dataset DIR] [--partition train|validation|test ...] \
    [--first-target-date YYYY-MM-DD --last-target-date YYYY-MM-DD] \
    [--version-chunk-size K] [--device cpu] [--counts-only] [--report NEW.json]
```

Rolling-origin evaluation with fixed weights: every eligible version of a
partition predicts its own interval from the observations visible at its
cutoff. Aggregates are total SSE ÷ total scored targets.

### `export-feature` and `extract` — feature-only

```bash
.venv/bin/python -m patternmash_network export-feature --checkpoint CKPT.pt --output NEW.pt
.venv/bin/python -m patternmash_network extract --export EXPORT.pt --dataset DIR --output-dir NEW_DIR \
    [--version-chunk-size K] [--layout tokens|signal_time] \
    [--first-origin-date YYYY-MM-DD] [--last-origin-date YYYY-MM-DD] [--device cpu]
```

The export holds the `ACHGateFeature` state and configuration, the ordered feature
schema, preprocessing mode and the recorded version policy (the confirmed rule
with its `T` and `P`). Extraction re-plans versions on the given generation under
that rule (`V = max(0, D - P)` for the new timeline) and writes (staged,
then atomically renamed) `features.npy` `[1,V,N,C]` (or `[1,V,S,T,C]`),
`input_mask.npy`, `token_mask.npy`, `version_id.npy`, `prediction_origin.npy`,
`input_rows.npy`, `input_visible.npy`, `versions.csv`, `signals.csv`, `tokens.csv`
and `extraction_manifest.json`. These are **version-context features**, not
values available at each token's own timestamp and not corrected clinical values.

### Helpers

```bash
.venv/bin/python -m patternmash_network resources --config RUN.json [--dataset DIR | --signal S] \
    [--pairs K] [--history-values 7 14 30 60 90] [--report NEW.json]
.venv/bin/python -m patternmash_network synthetic-data --output NEW_DIR [--config RUN.json]
```

### Typical workflow (from the repository root and `network/`)

```bash
# 1. prepare data (writes outputs/datasets/dataset-v1-<hash> and LATEST)
python baseline/reorganize.py --data-dir data --datasets-dir outputs/datasets
GEN="$PWD/outputs/datasets/$(cat outputs/datasets/LATEST)"
cd network
OUT="runs/real_data/$(basename "$GEN")"   # reports are never overwritten: use new paths
# 2. validate and inspect versions (read-only; counts only on the terminal)
.venv/bin/python -m patternmash_network validate-data --dataset "$GEN" --config configs/real_data_dry_run.json --counts-only
.venv/bin/python -m patternmash_network inspect-versions --dataset "$GEN" --config configs/real_data_dry_run.json \
    --counts-only --csv "$OUT/versions.csv" --report "$OUT/inspect_versions.json"
# 3. bounded dry run at T = 90 (no training)
.venv/bin/python -m patternmash_network validate-data --dataset "$GEN" --config configs/real_data_dry_run.json \
    --counts-only --dry-run --max-versions 3 --version-chunk-size 1 --backward-check --report "$OUT/dry_run_T90.json"
# 4. bounded synthetic training, export and extraction
.venv/bin/python -m patternmash_network synthetic-data --config configs/synthetic_example.json --output runs/synthetic_dataset
.venv/bin/python -m patternmash_network train --config configs/synthetic_example.json --output-dir runs/synthetic_run
.venv/bin/python -m patternmash_network export-feature --checkpoint runs/synthetic_run/checkpoint_best.pt --output runs/synthetic_feature.pt
.venv/bin/python -m patternmash_network extract --export runs/synthetic_feature.pt --dataset runs/synthetic_dataset --output-dir runs/synthetic_features
```

Reports derived from patient data stay under `runs/` (gitignored).

## Run configuration (`patternmash_network.run_config.v3`)

Every run parameter is explicit — missing keys are errors, not defaults:

| Section | Keys |
|---|---|
| `dataset` | `path` (relative to the config file; `null` ⇒ pass `--dataset`) |
| `model` | `signal` (int or `"infer"`), `d_model` (= T), `feature{k,f,conv_activation,d_k,d_v,h,atte_activation}`, `prediction{d_p,fc_channel_activation,fc_combine_activation}` |
| `splits` | `train`, `validation`, `test`: `{first_target_date,last_target_date}` or `null`; chronological and disjoint |
| `training` | `epochs` (one logical update each), `max_steps`, `eval_interval`, `grad_clip_norm`, `optimizer{name: adamw\|adam\|sgd, lr, weight_decay, betas, eps \| momentum}` |
| `execution` | `version_chunk_size` (pairs per execution chunk; memory only; `null` = whole update) |
| `runtime` | `device`, `dtype` (`float32`\|`float64`), `seed`, `deterministic` |
| `synthetic_data` | optional, for synthetic runs only |

There is no `versions` section and no schedule, `V`, stride or count key: the
confirmed rule is fixed, and such keys are rejected with an explanation. Superseded
files are rejected with an explanation, never reinterpreted: `run_config.v1`
(window stride, batch sizes), `run_config.v2` (selected an unconfirmed candidate
schedule), `checkpoint/feature_export.v1` (V=1 window loader) and
`checkpoint/feature_export.v2` (trained on candidate-schedule versions; retrain).
Activations are registry names (`identity`, `relu`, `gelu`, `silu`, `leaky_relu`,
`tanh`, `sigmoid`, `elu`, `softplus`) or `{"name": ..., "args": {...}}`; custom
callables are rejected because they could couple batch/version items.

## Tests

```bash
.venv/bin/python -m pytest -q             # 237 tests, a few seconds on CPU
.venv/bin/python tools/mutation_check.py  # 35 deliberate defects must each fail the suite
```
