# PatternMash data preparation (`baseline/`)

`reorganize.py` turns the selected temporal tables of the case dataset into one immutable, validated dataset
generation that follows the shared contract **`patternmash.dataset.v1`**. It prepares structure only: raw values,
no normalization, no modelling. `test_reorganize.py` tests it on fabricated data.

## Run

```bash
python baseline/reorganize.py                                # data/ -> outputs/datasets/dataset-v1-<hash>/
python baseline/reorganize.py --validate outputs/datasets/"$(cat outputs/datasets/LATEST)"
python baseline/test_reorganize.py                           # or: python -m pytest baseline -q
```

Options: `--data-dir DIR` (read-only input, default `<repo>/data`), `--datasets-dir DIR` (parent of the
generations, default `<repo>/outputs/datasets`), `--export-csv` (also `observations.csv`/`mask.csv`),
`--no-plots`, `--plot-renderer {auto,matplotlib,builtin}`, `--validate GENERATION_DIR`.
Exit codes: 0 success, 2 unsupported input structure or arguments, 3 contract validation failed.

Requirements: Python 3.8+ and NumPy (tested with 3.8/NumPy 1.24, 3.9/NumPy 1.24/PyTorch 2.5, 3.14/NumPy 2.5).
matplotlib is optional; without it the heatmaps come from a built-in PNG writer. The payload files are
byte-identical across these environments.

## What a generation contains

| File | Contract |
|---|---|
| `observations.npy` | `X`, float64 `[D, S]`, axes `[calendar_day, signal]`; raw values; exactly 0 where `M` is False |
| `mask.npy` | `M`, bool `[D, S]`; True = observed, usable numerical value (a genuine 0 has `M` True) |
| `timestamps.csv` | `row_index,date` (+ `n_observed`, `groups_observed`); D consecutive days, empty days included |
| `features.csv` | `column_index,feature_id,group_id,variable_name,unit,assay_id,assay_version` (+ identity extras, missingness) |
| `provenance.csv` | `row_index,column_index,source_file,source_locator,original_timestamp,timestamp_precision` (+ value, raw value, disposition, record context); every record behind every `M` True cell |
| `manifest.json` | schema, axes, shape, dtypes, `time_step: calendar_day`, `normalization: none`, SHA-256 of the five files above |

Audit sidecars (not needed to read the dataset): `preprocessing_report.md`, `generation.json` (generator hash,
environment, input hashes, validation results), `collisions.csv`, `quarantined_observations.csv`,
`non_numeric_observations.csv`, `undated_observations.csv`, `record_reconciliation.csv`, `review_items.csv`,
`reference_metadata.csv`, `reference_coverage_observations.csv`, `reference_coverage_features.csv`,
`reference_inventory.csv`, `mask_heatmap.png`, `mask_heatmap_observed_days.png`.

## Publication

1. All inputs are read and validated before anything is written; their SHA-256 is taken first.
2. Files are written to `<datasets-dir>/.staging-*`, the payloads are validated against the contract, the
   manifest content is validated against the payloads, `manifest.json` is written **last**, and the directory is
   validated again from disk.
3. Inputs are re-hashed; if any changed, nothing is published.
4. The staging directory is renamed atomically to `dataset-v1-<first 16 hex of the content hash>` and
   `<datasets-dir>/LATEST` is replaced atomically with that name.

A published generation is never modified. An identical rerun finds the existing generation and leaves it alone;
changed inputs, script or environment give a new directory. A failed run leaves no generation and removes its
staging directory. Outputs carry no wall-clock time.

## Preparation rules

- **Selection** (unchanged): B per-scan volumes, C lab results, D ECG, F ctDNA tests, F′ ctDNA variants. Excluded:
  A (MRI/PET volume arrays) and E (vaccine T-cell tensors).
- **Calendar axis**: every day from the earliest to the latest *accepted* observation. Only full `YYYY-MM-DD`
  observation/collection dates are placed; partial or invalid dates go to `undated_observations.csv`.
- **Signal axis**: one column per measurement identity (group, variable, unit, lab/assay, assay version,
  site/device, ECG lead, LOINC, variant fields), never merged by name or dimension. `feature_id` =
  `<group_id>-<first 12 hex of SHA-256(canonical identity JSON)>`, stable across dates and runs. Columns are ordered
  by group (B, C, D, F, Fp), then by identity. A column exists for every identity with a dated numerical
  observation, even when all of its cells end up masked.
- **Values**: only plain decimal numbers enter `X`. Censored values (`<0.5`, `>2000`), text and categorical values
  are never encoded or read as their limit; they are listed with their reason (and comparator/limit for censored
  values). No unit conversion, interpolation, imputation, aggregation or ordinal encoding.
- **Same-day repeats of one signal**: identical values share one cell and all records stay in `provenance.csv`
  (`consolidated`); different values, or a number together with a censored/text value, make the cell ambiguous: it
  stays masked and its records go to `quarantined_observations.csv`. No averaging, last-value or replicate columns.
- **Accounting**: every non-empty observation cell of the inputs is in exactly one of `provenance.csv`,
  `quarantined_observations.csv`, `non_numeric_observations.csv` or `undated_observations.csv`;
  `record_reconciliation.csv` balances the counts per group.
- **References** (audit only, never change `M`, never block publication): `reference_metadata.csv` has one row per
  observed cell with `reference_kind`, `reference_status` (BOTH, UPPER_ONLY, LOWER_ONLY, NONE, INVALID), bounds,
  inclusivity where stated, unit, source locator and reason; unavailable bounds are blank. The rules reuse the
  completed reference investigation (`reference/investigate_references.py` v1.0.0, `outputs/reference_coverage/`);
  ranges that look like decision thresholds are kind `unknown` with a flag, the F′ assay LOD is a
  `detection_limit`. Nothing is looked up or invented.

## For the network session (reading a generation)

- Read `<datasets-dir>/LATEST`, or pin a generation directory by name; never read `.staging-*` directories.
  Check the manifest hashes (or run `--validate`), and load the arrays with `np.load(..., allow_pickle=False)`.
- `group_id` codes are `B`, `C`, `D`, `F`, `Fp` (display name F′ in `group_label`). `variable_name` is the lab
  test name for C and the source column name otherwise; `assay_id` is the lab (C), the ECG type (D) or the assay
  (F, F′); `assay_version` is filled for F only. Unknown metadata is blank.
- `X` holds raw values in mixed units (`normalization: none`); 0 is both a genuine value and padding, so always
  use `M`. Some columns can be entirely masked (all of their cells quarantined); many columns are observed on one
  day only.
- `provenance.csv` can hold several rows for one cell (consolidated duplicates).
- `column_index` order is defined per generation; join across generations on `feature_id`.
- Rows are calendar days, including empty days; history windows are not part of the stored shape.

```python
import hashlib, json, os, numpy as np
gen = os.path.join("outputs/datasets", open("outputs/datasets/LATEST").read().strip())
manifest = json.load(open(os.path.join(gen, "manifest.json")))
assert manifest["schema_version"] == "patternmash.dataset.v1"
for name, digest in manifest["sha256"].items():
    assert hashlib.sha256(open(os.path.join(gen, name), "rb").read()).hexdigest() == digest, name
X = np.load(os.path.join(gen, "observations.npy"), allow_pickle=False)
M = np.load(os.path.join(gen, "mask.npy"), allow_pickle=False)
```

## Privacy

Inputs and generations stay in the local, git-ignored `data/` and `outputs/` directories; nothing is uploaded.
Terminal output carries counts only. Do not commit generated arrays or audit files.
