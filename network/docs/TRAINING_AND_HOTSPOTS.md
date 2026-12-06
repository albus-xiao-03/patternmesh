# Training, loss plot and hotspot maps

Three scripts in `network/` sit on top of `patternmash_network` (they add no model code):

| Script | Purpose |
|---|---|
| `train.py` | Joint self-supervised training of the Feature Reveal + Prediction subnets (library `train_update`: chunked logical updates, one optimizer step each). |
| `plot_training.py` | `training_history.csv` → `training_loss.png` (Matplotlib only; never loads the network). |
| `hotspot.py` | One logical version → feature-only extraction → `hotspot.png`, `raw_features.png`, arrays, `metadata.json`. |

Setup with a plain virtual environment (Python >= 3.11). On macOS use `requirements.txt`, not
`requirements.lock.txt`: the lock file pins the Linux CUDA wheels of the sandbox.

```bash
cd network
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt -r requirements-visualization.txt
```

### CUDA workstation

* Linux x86_64: the default PyPI `torch` wheel installed by the commands above already includes CUDA.
* Windows: PyPI `torch` is CPU-only. Install the CUDA build first, matching your driver
  (see pytorch.org "Get Started"), e.g. `.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126`,
  then `.venv\Scripts\python -m pip install -r requirements.txt -r requirements-visualization.txt`.
* Check: `.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"`.
* Run with `--device cuda` (or `cuda:1` for the second GPU) on `train.py` and `hotspot.py`. An unavailable or
  out-of-range GPU is an error; nothing falls back to the CPU automatically.
* `pytest` runs an extra CUDA train/resume/hotspot test when a GPU is visible (skipped otherwise).
* `train.py` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` (unless already set) for deterministic cuBLAS.
* Checkpoints are device-independent: a run started on CUDA can be resumed with `--device cpu`/`mps` and vice versa.

## Commands (run from `network/`)

```bash
GEN=../outputs/datasets/dataset-v1-9b037dee5a4941c1   # current LATEST generation

# 1. start training (T = 90; S from features.csv; V = max(0, D - P) from the planner)
.venv/bin/python train.py --config configs/train_real_T90.json --dataset "$GEN" --output runs/exp_T90

# 2. resume (only --epochs, --device, --version-chunk-size may change)
.venv/bin/python train.py --resume runs/exp_T90 --epochs 60

# 3. training results (standalone; add --headless to only save the PNG)
.venv/bin/python plot_training.py runs/exp_T90

# 4. hotspot map for logical version 500 (zero-based, 0..V-1 of the original plan)
.venv/bin/python hotspot.py --checkpoint runs/exp_T90/feature.pt --dataset "$GEN" \
    --version-index 500 --output runs/exp_T90/hotspots
```

Synthetic demo: generate data with
`.venv/bin/python -m patternmash_network synthetic-data --config configs/synthetic_example.json --output runs/synthetic_dataset`, then use
`configs/train_synthetic.json` with `--dataset runs/synthetic_dataset`.

## Configuration

`train.py` reads a `run_config.v3` file (see `README.md`) plus an optional
`train_script` section: `batch_size` (independent sequences, i.e. `--dataset`
directories, per logical update) and `preprocessing` (only `raw` exists; no
approved normalisation is available). Command-line overrides: `--d-model`,
`--d-p`, `--k`, `--f`, `--h`, `--d-k`, `--d-v`, `--conv-activation`,
`--atte-activation`, `--batch-size`, `--version-chunk-size`, `--epochs`, `--lr`,
`--weight-decay`, `--seed`, `--device` (`cpu`/`mps`/`cuda`; an unavailable
device is an error, never silently replaced), `--preprocessing`. All resolved
values are written to `run_config.json`.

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
`runs/` is gitignored: real-data checkpoints, features and figures are patient-derived and must stay local.

## Resource notes (real dataset: S = 399, T = 90, N = 35,910 tokens per version)

* With `train_real_T90.json`: 91 scored training versions per logical update, 15 validation versions.
* Measured on the sandbox CPU (10 cores): about 1.5 s per version for forward + backward at
  `version_chunk_size = 1`, so about 2.5 min per epoch including validation.
* The math-backend attention estimate is 9.6 GiB of score matrices per version. On Apple Silicon start with
  `--device mps --version-chunk-size 1`. If MPS runs out of memory, the script stops with a clear message
  (checkpoints so far are kept); continue with `--resume runs/exp_T90 --device cpu`. MPS was not available in
  this sandbox, so it is untested here.
* On CUDA, start with `--device cuda --version-chunk-size 1`. If GPU memory allows, a larger chunk (e.g. 4 or 8)
  runs faster and does not change the logical update or the result. On out-of-memory, resume with a smaller
  `--version-chunk-size`. No GPU was available in this sandbox, so CUDA is untested here.
