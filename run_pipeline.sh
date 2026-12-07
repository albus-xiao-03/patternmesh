#!/usr/bin/env bash
# PatternMash end-to-end pipeline, run from anywhere (it works in the repository root):
#
#   environment -> dataset preparation -> validation -> training (or resume) -> loss plot -> hotspot map
#
# Examples:
#   ./run_pipeline.sh                                   # mps (config default), version 500
#   ./run_pipeline.sh --device cuda --version-chunk-size 4
#   ./run_pipeline.sh --epochs 60                       # continue an existing experiment to epoch 60
#   ./run_pipeline.sh --version-index 800 --skip-train  # only another hotspot map from the trained model
#
# Every step is safe to repeat: the venv is created once, an unchanged dataset is reused, an existing experiment
# is resumed (never overwritten). Outputs stay under the git-ignored outputs/ directory.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./run_pipeline.sh [options]

  --device DEV              cpu | mps | cuda | cuda:N   (default: config value, mps)
  --epochs N                total epochs to train up to (default: config value, 30)
  --version-chunk-size K    versions per execution chunk, memory only (default: config value, 1)
  --experiment NAME         outputs/experiments/NAME (default: exp_T90)
  --version-index I         logical version for the hotspot map (default: 500)
  --config FILE             training config (default: network/configs/train_real_T90.json)
  --data-dir DIR            raw input data (default: data)
  --dataset DIR             use this prepared dataset; skip preparation
  --python-version X.Y      required Python version of .venv (default: 3.14, or $PATTERNMASH_PYTHON_VERSION)
  --python EXE              interpreter used to create .venv
                            (default: pythonX.Y, else python3 if it is X.Y)
  --skip-install            do not pip-install requirements
  --with-tests              run the test suite after installing
  --skip-train              do not train; plot + hotspot from the existing experiment
  --headless                never open figure windows (figures are saved either way)
  -h, --help                show this help
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

DEVICE=""; EPOCHS=""; CHUNK=""; EXPERIMENT="exp_T90"; VERSION_INDEX="500"
CONFIG="network/configs/train_real_T90.json"; DATA_DIR="data"; DATASET=""; PYTHON_BOOT=""
SKIP_INSTALL=0; WITH_TESTS=0; SKIP_TRAIN=0; HEADLESS=0
REQUIRED_PYTHON="${PATTERNMASH_PYTHON_VERSION:-3.14}"

while [ $# -gt 0 ]; do
    case "$1" in
        --device) DEVICE="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --version-chunk-size) CHUNK="$2"; shift 2 ;;
        --experiment) EXPERIMENT="$2"; shift 2 ;;
        --version-index) VERSION_INDEX="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --python) PYTHON_BOOT="$2"; shift 2 ;;
        --python-version) REQUIRED_PYTHON="$2"; shift 2 ;;
        --skip-install) SKIP_INSTALL=1; shift ;;
        --with-tests) WITH_TESTS=1; shift ;;
        --skip-train) SKIP_TRAIN=1; shift ;;
        --headless) HEADLESS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

step() { printf '\n==> %s\n' "$*"; }

case "$REQUIRED_PYTHON" in
    3.[0-9]|3.[0-9][0-9]) ;;
    *) echo "error: --python-version must look like 3.14 or 3.15, got '$REQUIRED_PYTHON'" >&2; exit 2 ;;
esac
python_version() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "unknown"; }
is_required_python() { [ "$(python_version "$1")" = "$REQUIRED_PYTHON" ]; }
die() { echo "error: $*" >&2; exit 2; }

for f in train.py plot_training.py hotspot.py baseline/reorganize.py network/requirements.txt; do
    [ -f "$f" ] || die "$f not found in $ROOT - check out the branch that contains the pipeline: git switch main"
done
[ -f "$CONFIG" ] || die "config $CONFIG not found"

PY="$ROOT/.venv/bin/python"
EXP_DIR="outputs/experiments/$EXPERIMENT"

# ------------------------------------------------------------------ 1. environment
step "1/6 Python environment (.venv)"
if [ ! -x "$PY" ]; then
    if [ -z "$PYTHON_BOOT" ]; then
        for candidate in "python$REQUIRED_PYTHON" python3; do
            if command -v "$candidate" >/dev/null 2>&1 && is_required_python "$candidate"; then
                PYTHON_BOOT="$candidate"; break
            fi
        done
        [ -n "$PYTHON_BOOT" ] || die "Python $REQUIRED_PYTHON not found (python$REQUIRED_PYTHON / python3); install it or pass --python /path/to/python$REQUIRED_PYTHON"
    fi
    command -v "$PYTHON_BOOT" >/dev/null 2>&1 || die "$PYTHON_BOOT not found"
    is_required_python "$PYTHON_BOOT" || die "$PYTHON_BOOT is Python $(python_version "$PYTHON_BOOT"), not $REQUIRED_PYTHON"
    echo "creating .venv with $PYTHON_BOOT ($(python_version "$PYTHON_BOOT"))"
    "$PYTHON_BOOT" -m venv .venv
fi
is_required_python "$PY" || die ".venv uses Python $(python_version "$PY"), not $REQUIRED_PYTHON. Rebuild it: rm -rf .venv, then run the script again"
echo "python: $(python_version "$PY") (.venv)"
if [ "$SKIP_INSTALL" -eq 0 ]; then
    "$PY" -m pip install --quiet --upgrade pip
    "$PY" -m pip install --quiet -r network/requirements.txt -r network/requirements-visualization.txt
fi
"$PY" -c 'import torch, numpy, matplotlib
cuda = torch.cuda.is_available()
mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
print(f"torch {torch.__version__} | cuda available: {cuda} ({torch.cuda.device_count()} device(s)) | mps available: {mps}")'
if [ "$WITH_TESTS" -eq 1 ]; then
    "$PY" -m pytest -q network/tests
fi

# ------------------------------------------------------------------ 2. dataset
if [ -n "$DATASET" ]; then
    step "2/6 dataset: using $DATASET (preparation skipped)"
    GEN="$DATASET"
else
    step "2/6 dataset preparation ($DATA_DIR -> outputs/datasets)"
    [ -d "$DATA_DIR" ] || die "input data directory $DATA_DIR not found"
    "$PY" baseline/reorganize.py --data-dir "$DATA_DIR" --datasets-dir outputs/datasets
    GEN="outputs/datasets/$(cat outputs/datasets/LATEST)"
fi
[ -d "$GEN" ] || die "dataset directory $GEN not found"
echo "dataset: $GEN"

# ------------------------------------------------------------------ 3. validation
step "3/6 validation"
if [ -f "$GEN/generation.json" ]; then
    "$PY" baseline/reorganize.py --validate "$GEN"
fi
PYTHONPATH=network "$PY" -m patternmash_network validate-data --dataset "$GEN" --counts-only

# ------------------------------------------------------------------ 4. training
SHOW_ARGS=()
[ "$HEADLESS" -eq 1 ] && SHOW_ARGS=(--headless)
if [ "$SKIP_TRAIN" -eq 1 ]; then
    step "4/6 training skipped"
    [ -f "$EXP_DIR/feature.pt" ] || die "--skip-train needs an existing $EXP_DIR/feature.pt"
else
    TRAIN_ARGS=()
    [ -n "$EPOCHS" ] && TRAIN_ARGS+=(--epochs "$EPOCHS")
    [ -n "$DEVICE" ] && TRAIN_ARGS+=(--device "$DEVICE")
    [ -n "$CHUNK" ] && TRAIN_ARGS+=(--version-chunk-size "$CHUNK")
    if [ -f "$EXP_DIR/training_checkpoint.pt" ]; then
        # Resumes on the dataset recorded in the experiment's run_config.json (not a newer generation).
        step "4/6 resuming $EXP_DIR"
        "$PY" train.py --resume "$EXP_DIR" --headless ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"}
    else
        if [ -d "$EXP_DIR" ] && [ -n "$(ls -A "$EXP_DIR")" ]; then
            # An earlier run stopped before its first checkpoint: nothing trained to keep. Set it aside, never delete.
            ASIDE="$EXP_DIR.incomplete-$(date +%Y%m%d-%H%M%S)"
            mv "$EXP_DIR" "$ASIDE"
            echo "note: $EXP_DIR had no checkpoint (an earlier run stopped early); moved it to $ASIDE and starting fresh"
        fi
        step "4/6 training -> $EXP_DIR"
        "$PY" train.py --config "$CONFIG" --dataset "$GEN" --output "$EXP_DIR" --headless ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"}
    fi
fi

# ------------------------------------------------------------------ 5. loss plot
step "5/6 training loss figure"
"$PY" plot_training.py "$EXP_DIR" ${SHOW_ARGS[@]+"${SHOW_ARGS[@]}"}

# ------------------------------------------------------------------ 6. hotspot map
step "6/6 hotspot map for logical version $VERSION_INDEX"
HOT_ARGS=(--checkpoint "$EXP_DIR/feature.pt" --dataset "$GEN" --version-index "$VERSION_INDEX" --output "$EXP_DIR/hotspots" --overwrite)
[ -n "$DEVICE" ] && HOT_ARGS+=(--device "$DEVICE")
"$PY" hotspot.py "${HOT_ARGS[@]}" ${SHOW_ARGS[@]+"${SHOW_ARGS[@]}"}

step "done"
echo "experiment: $EXP_DIR"
echo "  training_history.csv, training_loss.png, training_checkpoint.pt, feature.pt, run_config.json"
echo "  hotspots/version_${VERSION_INDEX}/ (hotspot.png, raw_features.png, arrays, metadata.json)"
