# patternmash_network — Session B network library

Jointly trains a **Feature Reveal Subnet** (`ACHGateFeature`) and a **Prediction
Subnet** (`ACHGatePrediction`) by predictive self-supervision on
`patternmash.dataset.v1` generations, then supports **feature-only** export and
extraction (only `ACHGateFeature` is constructed).

* Self-contained: imports only `torch` and `numpy` (plus `pytest` for tests).
  Nothing is imported from the unavailable original projects.
* Read-only consumer of Session A's dataset contract; never writes to, reorders,
  normalises or regenerates canonical data.
* Raw values throughout (normalisation is deferred by the contract): no hidden
  scaler, log transform, clipping or imputation.

See [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md) for what was
transcribed, adapted and reconstructed, and
[`docs/CONFORMANCE.md`](docs/CONFORMANCE.md) for the parameter/shape conformance
report, test results, resource measurements and integration status.

## Layout

```
network/
  patternmash_network/   package (python -m patternmash_network ...)
    config.py            FeatureConfig / PredictionConfig / NetworkConfig (keyword-only)
    activations.py       whitelisted named activations (no expression evaluation)
    feature.py           ACHGateFeature   [B,V,S,T] -> [B,V,N,C]
    prediction.py        ACHGatePrediction [B,V,N,C] -> [B,V,S,P]  (declared reconstruction)
    model.py             PatternMashNetwork (feature -> predictor) for joint training
    layout.py            token order n = t*S + s and the inverse [B,V,S,T,C] view
    dataset.py           read-only patternmash.dataset.v1 reader + validation
    windows.py           forecast windows, chronological target-date partitions
    training.py          masked objective, train/evaluate/dry-run orchestration
    checkpoint.py        checkpoints, feature-only exports, compatibility checks
    extract.py           feature-only extraction
    synthetic.py         EXPLICITLY SYNTHETIC contract-compliant fixtures
    runconfig.py         explicit JSON/TOML run configuration
    resources.py         parameter counts, attention cost estimates
    cli.py               command-line interface
  configs/
    synthetic_example.json   section-6 fixture (synthetic; test values, not defaults)
    real_data_dry_run.json   bounded real-data compatibility dry run (S inferred)
  tests/                 independent conformance tests (NumPy references)
  tools/mutation_check.py  confirms the tests fail for plausible implementation errors
  runs/                  local outputs (gitignored; may hold patient-derived artifacts)
```

## Setup (isolated, network-specific environment)

```bash
cd network
uv venv .venv --python 3.14
uv pip install --python .venv/bin/python -r requirements.lock.txt   # exact tested versions
# or the direct requirements:  uv pip install --python .venv/bin/python -r requirements.txt
```

Everything runs from `network/` without installing the package
(`uv pip install --python .venv/bin/python -e .` is optional). The shared root
`.gitignore`, lockfiles and `.venv` are not touched.

> Sandbox note: on linux/aarch64 the only PyPI wheels for Python 3.14 are CUDA
> builds (`torch 2.15.0+cu132`, ~4 GB with dependencies); the CPU-only index is
> blocked by the sandbox firewall. The library runs on CPU with that build.

## Commands

All commands: `.venv/bin/python -m patternmash_network <command> [arguments]`.
Errors (contract violations, incompatible schemas, existing outputs) exit with
status 2 and a one-line message; `--debug` shows tracebacks.

### `validate-data` — read-only contract validation (+ windows, cost, dry run)

```bash
.venv/bin/python -m patternmash_network validate-data --dataset DIR \
    [--config RUN.json] [--dry-run] [--max-batches 2] [--batch-size B] \
    [--device cpu] [--backward-check] [--report NEW.json]
```

* `--dataset` a **published** generation directory (manifest present, not a
  staging/hidden directory). All five payload hashes, dtypes, shapes, finite /
  zero-filled values, consecutive dates, unique ordered feature identifiers and
  provenance coverage are checked before use.
* `--config` adds usable window/target counts per partition, the output-range
  report and the attention cost for that configuration (`model.signal` may be
  `"infer"`).
* `--dry-run` runs a bounded forward pass (`--max-batches` × batch size windows,
  evenly spaced over the usable windows) with seeded random weights — no
  optimizer, no training. `--backward-check` additionally computes gradients
  (still no optimizer step).

### `smoke-test` — EXPLICITLY SYNTHETIC end-to-end check

```bash
.venv/bin/python -m patternmash_network smoke-test [--config configs/synthetic_example.json] \
    [--workdir NEW_DIR] [--keep] [--report NEW.json]
```

Writes a synthetic generation (staging → manifest last → atomic rename), checks
parameter counts/shapes (160 + 108 = 268 for the fixture), runs the bounded
optimisation in the config, exports the feature subnet, reloads it without a
predictor, extracts features and evaluates the later test partition. It verifies
**wiring and trainability only**, not real-data generalisation.

### `train` — joint training from an explicit configuration

```bash
.venv/bin/python -m patternmash_network train --config RUN.json --output-dir NEW_DIR \
    [--dataset DIR] [--resume NEW_DIR/checkpoint_last.pt]
```

Writes `run_config.resolved.json`, `window_report.json`, `metrics.jsonl`,
`checkpoint_last.pt` (every epoch), `checkpoint_best.pt` (best validation
aggregate MSE) and `summary.json`. Output directories are never overwritten;
`--resume` continues in the same directory from its checkpoint.

### `evaluate` — per-signal and aggregate raw-scale errors

```bash
.venv/bin/python -m patternmash_network evaluate --checkpoint CKPT.pt \
    [--dataset DIR] [--partition train|validation|test ...] \
    [--first-target-date YYYY-MM-DD --last-target-date YYYY-MM-DD] \
    [--batch-size 64] [--device cpu] [--report NEW.json]
```

Default dataset: the checkpoint's training generation. A newer generation is
accepted when its ordered feature schema and preprocessing match; its fingerprint
is reported. Aggregates are total squared error ÷ total observed targets across
batches (never an average of batch means).

### `export-feature` — feature-only export

```bash
.venv/bin/python -m patternmash_network export-feature --checkpoint CKPT.pt --output NEW.pt
```

Contains the `ACHGateFeature` state, its configuration (activation names and
arguments), harmless shared network configuration, ordered feature schema,
preprocessing mode, model dtype, seed and the source checkpoint/dataset identity.

### `extract` — window-context features with `ACHGateFeature` only

```bash
.venv/bin/python -m patternmash_network extract --export EXPORT.pt --dataset DIR --output-dir NEW_DIR \
    [--stride 1] [--batch-size 16] [--layout tokens|signal_time] \
    [--first-origin-date YYYY-MM-DD] [--last-origin-date YYYY-MM-DD] \
    [--skip-empty-histories] [--device cpu]
```

Outputs (staged, then atomically renamed): `features.npy` (`[W,1,N,C]`, or
`[W,1,S,T,C]` with `--layout signal_time`), `history_mask.npy` (`[W,1,S,T]`),
`token_mask.npy` (`[W,1,N]`), `windows.csv` (origin index/date, history span,
empty flag), `signals.csv` (ordered signal mapping), `tokens.csv`
(`n -> (t, s, feature_id)`), and `extraction_manifest.json` (export and dataset
fingerprints, compatibility result, semantics, SHA-256 of every output).
Origins run up to `o = D` (history = the final T days); no targets are needed.

### Helpers

```bash
.venv/bin/python -m patternmash_network resources --config RUN.json [--dataset DIR | --signal S] \
    [--batch-size B] [--history-values 7 14 30] [--report NEW.json]
.venv/bin/python -m patternmash_network synthetic-data --output NEW_DIR [--config RUN.json] \
    [--days 160 --signals 3 --seed 7 --observe-probability 0.75 --start-date 2024-01-01]
```

### Typical synthetic workflow

```bash
.venv/bin/python -m patternmash_network synthetic-data --config configs/synthetic_example.json --output runs/synthetic_dataset
.venv/bin/python -m patternmash_network train --config configs/synthetic_example.json --output-dir runs/synthetic_run
.venv/bin/python -m patternmash_network evaluate --checkpoint runs/synthetic_run/checkpoint_best.pt --partition test
.venv/bin/python -m patternmash_network export-feature --checkpoint runs/synthetic_run/checkpoint_best.pt --output runs/synthetic_feature.pt
.venv/bin/python -m patternmash_network extract --export runs/synthetic_feature.pt --dataset runs/synthetic_dataset --output-dir runs/synthetic_features
```

### Real-data integration (read-only validation + bounded dry run)

```bash
REPO=/path/to/patternmesh            # the shared checkout that holds Session A's outputs/
GEN="$REPO/outputs/datasets/$(cat "$REPO/outputs/datasets/LATEST")"
.venv/bin/python -m patternmash_network validate-data --dataset "$GEN" \
    --config configs/real_data_dry_run.json --dry-run --max-batches 2 \
    --report "runs/real_data_validation_$(basename "$GEN").json"
```

Reports derived from patient data stay under `runs/` (gitignored).

## Run configuration (`patternmash_network.run_config.v1`)

Every run parameter is explicit — missing keys are errors, not defaults:

| Section | Keys |
|---|---|
| `dataset` | `path` (relative to the config file; `null` ⇒ pass `--dataset`) |
| `model` | `signal` (int, or `"infer"` from `features.csv`; an int is validated), `d_model` (= T), `feature{k,f,conv_activation,d_k,d_v,h,atte_activation}`, `prediction{d_p,fc_channel_activation,fc_combine_activation}` |
| `windows` | `stride` (T = `d_model`, P = `d_p`) |
| `splits` | `train`, `validation`, `test`: `{first_target_date,last_target_date}` or `null`; chronological and disjoint |
| `training` | `epochs`, `batch_size`, `eval_batch_size`, `shuffle`, `max_steps`, `grad_clip_norm`, `optimizer{name: adamw\|adam\|sgd, lr, weight_decay, betas, eps \| momentum}` |
| `runtime` | `device`, `dtype` (`float32`\|`float64`), `seed`, `deterministic` |
| `synthetic_data` | optional, for synthetic runs only |

Activations are names (`identity`, `relu`, `gelu`, `silu`, `leaky_relu`, `tanh`,
`sigmoid`, `elu`, `softplus`) or `{"name": ..., "args": {...}}` (e.g.
`{"name": "leaky_relu", "args": {"negative_slope": 0.1}}`). Names are resolved
through a fixed whitelist; nothing is evaluated. If the output activation cannot
reach observed target values (e.g. `sigmoid` with targets > 1), training and
evaluation **report** the incompatibility; nothing is changed or clipped.

## Tests

```bash
.venv/bin/python -m pytest -q             # 156 tests, a few seconds on CPU
.venv/bin/python tools/mutation_check.py  # 17 deliberate defects must each fail the suite
```
