# Training, loss plot and hotspot maps

Three scripts in the **repository root** sit on top of `network/patternmash_network` (they add no model code).
Run every command below from the repository root (`patternmesh/`).

| Script | Purpose |
|---|---|
| `train.py` | Joint self-supervised training of the Feature Reveal + Prediction subnets (library `train_update`: chunked logical updates, one optimizer step each). |
| `plot_training.py` | `training_history.csv` → `training_loss.png` (Matplotlib only; never loads the network). |
| `hotspot.py` | One logical version → feature-only extraction → `hotspot.png`, `raw_features.png`, arrays, `metadata.json`. |

The scripts add `network/` to the import path themselves; no install of the package and no `PYTHONPATH` is needed.

## Setup (once, root virtual environment, Python >= 3.11)

Use `network/requirements.txt`, not `network/requirements.lock.txt`: the lock file pins the Linux CUDA wheels of
the development sandbox.

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r network/requirements.txt -r network/requirements-visualization.txt
.venv/bin/python -m pytest -q network/tests
```

### CUDA workstation

One command for the whole pipeline on the GPU (Python 3.15 - override with `--python-version X.Y` - and an NVIDIA driver): `./run_workstation.sh`
(= `./run_pipeline.sh --device cuda --version-chunk-size 1`, plus an `nvidia-smi` GPU listing; every
`run_pipeline.sh` option is accepted, e.g. `--device cuda:1`, `--version-chunk-size 8`, `--epochs 60`).

* Linux x86_64: the default PyPI `torch` wheel installed above already includes CUDA.
* Windows: PyPI `torch` is CPU-only. Install the CUDA build first, matching your driver
  (pytorch.org "Get Started"), e.g. `.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126`,
  then `.venv\Scripts\python -m pip install -r network\requirements.txt -r network\requirements-visualization.txt`.
* Check: `.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"`.
* Use `--device cuda` (or `cuda:1` for the second GPU) on `train.py` and `hotspot.py`. An unavailable or
  out-of-range GPU is an error; nothing falls back to the CPU automatically.
* `pytest` runs an extra CUDA train/resume/hotspot test when a GPU is visible (skipped otherwise).
* `train.py` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` (unless already set) for deterministic cuBLAS.
* Checkpoints are device-independent: a run started on CUDA can be resumed with `--device cpu`/`mps` and vice versa.

## Commands (from the repository root)

Keep experiments under `outputs/` (git-ignored): checkpoints, features and figures are patient-derived.

```bash
# 0. build the dataset from data/ (writes outputs/datasets/dataset-v1-<hash>/ and outputs/datasets/LATEST),
#    validate it with both the preparation script and the network library, and remember its directory
.venv/bin/python baseline/reorganize.py --data-dir data --datasets-dir outputs/datasets
GEN="outputs/datasets/$(cat outputs/datasets/LATEST)"; echo "$GEN"
.venv/bin/python baseline/reorganize.py --validate "$GEN"
PYTHONPATH=network .venv/bin/python -m patternmash_network validate-data --dataset "$GEN" --config network/configs/real_data_dry_run.json --counts-only
#    (with the current data/ this is outputs/datasets/dataset-v1-9b037dee5a4941c1; "$GEN" works either way)

# 1. start training (T = 90; S from features.csv; V = max(0, D - P) from the planner)
.venv/bin/python train.py --config network/configs/train_real_T90.json --dataset outputs/datasets/dataset-v1-9b037dee5a4941c1 --output outputs/experiments/exp_T90
#    on a CUDA workstation add:  --device cuda      (the config's default device is mps)

# 2. resume (only --epochs, --device, --version-chunk-size may change)
.venv/bin/python train.py --resume outputs/experiments/exp_T90 --epochs 60

# 3. training results (standalone; add --headless to only save the PNG)
.venv/bin/python plot_training.py outputs/experiments/exp_T90

# 4. hotspot map for logical version 500 (zero-based, 0..V-1 of the original plan; V = 1118 for this dataset)
.venv/bin/python hotspot.py --checkpoint outputs/experiments/exp_T90/feature.pt --dataset outputs/datasets/dataset-v1-9b037dee5a4941c1 --version-index 500 --output outputs/experiments/exp_T90/hotspots
```

Synthetic demo (seconds, no patient data):

```bash
PYTHONPATH=network .venv/bin/python -m patternmash_network synthetic-data --config network/configs/synthetic_example.json --output outputs/synthetic/dataset
.venv/bin/python train.py --config network/configs/train_synthetic.json --dataset outputs/synthetic/dataset --output outputs/synthetic/exp
.venv/bin/python hotspot.py --checkpoint outputs/synthetic/exp/feature.pt --dataset outputs/synthetic/dataset --version-index 100 --output outputs/synthetic/exp/hotspots
```

## Configuration

`train.py` reads a `run_config.v3` file (see `network/README.md`) plus an optional
`train_script` section: `batch_size` (independent sequences, i.e. `--dataset`
directories, per logical update) and `preprocessing` (only `raw` exists; no
approved normalisation is available). Command-line overrides: `--d-model`,
`--d-p`, `--k`, `--f`, `--h`, `--d-k`, `--d-v`, `--conv-activation`,
`--atte-activation`, `--batch-size`, `--version-chunk-size`, `--epochs`, `--lr`,
`--weight-decay`, `--seed`, `--device` (`cpu`/`mps`/`cuda[:N]`; an unavailable
device is an error, never silently replaced), `--preprocessing`. All resolved
values are written to `run_config.json`. Existing experiment directories are never overwritten.

## Outputs

* `training_history.csv`: one row per epoch (epoch 0 = initial evaluation) with `epoch, optimizer_step,
  train_loss, validation_loss, learning_rate, elapsed_seconds, train_targets, validation_targets,
  skipped_updates`. Losses = total squared error / total valid targets. Validation is evaluated every
  `training.eval_interval` epochs and at the end; a checkpoint is saved at the same times.
* `training_checkpoint.pt`: library checkpoint format, resumable (both subnets, optimizer, RNG, epoch/step).
* `feature.pt`: library feature-only export (no predictor state) + `preprocessing_policy`, `signal_ids`, epoch/step.
* `run_config.json`, `training_loss.png`.
* `hotspots/version_<i>/`: `hotspot.png`, `raw_features.png`, `features.npy` `[T*S, C]` (token `n = t*S + s`),
  `hotspot_values.npy` `[S, T]`, `observation_mask.npy` `[S, T]`, `metadata.json` (signals, slot→date mapping,
  origin, history range, horizon, checkpoint hash, preprocessing, colour scale).

Hotspot options: `--vmin/--vmax` fixed colour scale (default: local scale over unmasked cells),
`--rows observed|all` (default draws only signals observed in the version's window; arrays always hold all
S), `--batch-index` (selects among several `--dataset` sequences), `--overwrite`, `--headless`, `--device`.

Colours are learned feature activations, not medical severity or validated clinical significance.

## Resource notes (real dataset: S = 399, T = 90, N = 35,910 tokens per version)

* With `train_real_T90.json`: 91 scored training versions per logical update, 15 validation versions.
* Measured on the sandbox CPU (10 cores): about 1.5 s per version for forward + backward at
  `version_chunk_size = 1`, so about 2.5 min per epoch including validation.
* The math-backend attention estimate is 9.6 GiB of score matrices per version. On Apple Silicon start with
  `--device mps --version-chunk-size 1`. If MPS runs out of memory, the script stops with a clear message
  (checkpoints so far are kept); continue with `--resume outputs/experiments/exp_T90 --device cpu`. MPS was not
  available in the development sandbox, so it is untested.
* On CUDA, start with `--device cuda --version-chunk-size 1`. If GPU memory allows, a larger chunk (e.g. 4 or 8)
  runs faster and does not change the logical update or the result. On out-of-memory, resume with a smaller
  `--version-chunk-size`. No GPU was available in the development sandbox, so CUDA is untested.
