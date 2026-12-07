#!/usr/bin/env bash
# CUDA workstation entry point: the full PatternMash pipeline (run_pipeline.sh) on the GPU.
#
#   ./run_workstation.sh                              # GPU 0 (cuda), version chunk 1, hotspot for version 500
#   ./run_workstation.sh --version-chunk-size 8       # faster when GPU memory allows (same result)
#   ./run_workstation.sh --device cuda:1              # second GPU
#   ./run_workstation.sh --epochs 60                  # continue the same experiment to epoch 60
#   ./run_workstation.sh --skip-train --version-index 800
#
# All run_pipeline.sh options are accepted (see ./run_pipeline.sh --help); a later --device overrides cuda.
# Requires Python 3.15 (override: --python-version X.Y) and an NVIDIA driver. A missing GPU is an error; nothing falls back to the CPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$(uname -s)" = "Darwin" ]; then
    echo "error: run_workstation.sh is for the CUDA workstation; Macs have no CUDA." >&2
    echo "On this Mac run:  ./run_pipeline.sh            (Apple GPU, mps)" >&2
    echo "             or:  ./run_pipeline.sh --device cpu" >&2
    exit 2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPUs:"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/  /'
else
    echo "warning: nvidia-smi not found - is the NVIDIA driver installed? (training will stop if CUDA is unavailable)" >&2
fi

exec "$ROOT/run_pipeline.sh" --python-version 3.15 --device cuda --version-chunk-size 1 "$@"
