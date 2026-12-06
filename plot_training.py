#!/usr/bin/env python
"""Plot PatternMash training progress from ``training_history.csv`` (Matplotlib only).

Never imports or loads the network. Saves ``training_loss.png`` next to the
history (or at ``--output``) before trying to open a window.

Usage::

    python plot_training.py outputs/experiments/NAME/training_history.csv [--headless] [--output FIG.png]
    python plot_training.py outputs/experiments/NAME                       # directory form
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

BACKGROUND = "#0d1117"
PANEL = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
TRAIN_COLOR = "#58a6ff"
VALIDATION_COLOR = "#f78166"


def gui_available() -> bool:
    """Best-effort check for a graphical session (never raises)."""
    if os.environ.get("PATTERNMASH_HEADLESS"):
        return False
    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def pyplot(show: bool):
    """Import pyplot with a non-interactive backend when no window will be shown."""
    import matplotlib

    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def finish(plt, fig, path: Path, show: bool, dpi: int = 200) -> Path:
    """Save first, then display if requested and possible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    if show:
        try:
            plt.show()
        except Exception as exc:  # noqa: BLE001 - display failure must not lose the saved figure
            print(f"could not display the figure ({exc}); it was saved to {path}", file=sys.stderr)
    plt.close(fig)
    return path


def _float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def read_history(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no training records")
    for row in rows:
        row["epoch"] = int(row["epoch"])
        for key in ("train_loss", "validation_loss", "learning_rate", "elapsed_seconds"):
            row[key] = _float(row.get(key))
    return rows


def _act(value: Any) -> str:
    return value.get("name", str(value)) if isinstance(value, dict) else str(value)


def _config_text(run_config_path: Path) -> list[str]:
    if not run_config_path.exists():
        return []
    run = json.loads(run_config_path.read_text(encoding="utf-8"))
    cfg = run.get("run_config", {})
    model, feature = cfg.get("model", {}), cfg.get("model", {}).get("feature", {})
    derived, opt = run.get("derived", {}), cfg.get("training", {}).get("optimizer", {})
    return [
        f"S={derived.get('S')}  T={derived.get('T')}  P={derived.get('P')}  C={derived.get('C')}  "
        f"V/seq={derived.get('V_per_sequence')}",
        f"k={feature.get('k')} f={feature.get('f')} h={feature.get('h')} d_k={feature.get('d_k')} "
        f"d_v={feature.get('d_v')}  act={_act(feature.get('conv_activation'))}/{_act(feature.get('atte_activation'))}",
        f"{opt.get('name')} lr={opt.get('lr')}  chunk={cfg.get('execution', {}).get('version_chunk_size')}  "
        f"device={cfg.get('runtime', {}).get('device')}  seed={cfg.get('runtime', {}).get('seed')}",
        f"preprocessing: {run.get('preprocessing', {}).get('policy', model.get('preprocessing', 'n/a'))}",
    ]


def plot_history(history: str | Path, *, output: str | Path | None = None, show: bool | None = None) -> Path:
    """Render ``training_loss.png``; ``show=None`` opens a window only when a display is available."""
    history = Path(history)
    if history.is_dir():
        history = history / "training_history.csv"
    rows = read_history(history)
    output = Path(output) if output is not None else history.with_name("training_loss.png")
    show = gui_available() if show is None else (show and gui_available())
    plt = pyplot(show)

    train = [(r["epoch"], r["train_loss"]) for r in rows if r["train_loss"] is not None]
    val = [(r["epoch"], r["validation_loss"]) for r in rows if r["validation_loss"] is not None]
    values = [v for _, v in train + val]

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BACKGROUND)
    ax.set_facecolor(PANEL)
    if train:
        ax.plot(*zip(*train), color=TRAIN_COLOR, lw=2, marker="o" if len(train) <= 30 else None, ms=3,
                label="training loss (masked MSE)")
    if val:
        ax.plot(*zip(*val), color=VALIDATION_COLOR, lw=2, marker="s", ms=4 if len(val) <= 30 else 2,
                label="validation loss (masked MSE)")
        best_epoch, best = min(val, key=lambda item: item[1])
        ax.scatter([best_epoch], [best], s=90, facecolors="none", edgecolors=VALIDATION_COLOR, lw=1.5, zorder=5,
                   label=f"best validation {best:.4g} (epoch {best_epoch})")
    if values and min(values) > 0 and max(values) / min(values) > 100:
        ax.set_yscale("log")
    ax.set_xlabel("epoch", color=TEXT)
    ax.set_ylabel("masked mean squared error (raw scale)", color=TEXT)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_color(MUTED)
    ax.grid(True, color="#30363d", lw=0.6, alpha=0.8)
    legend = ax.legend(facecolor=BACKGROUND, edgecolor=MUTED, labelcolor=TEXT, loc="upper right")
    legend.get_frame().set_alpha(0.9)

    last = rows[-1]
    final_train = train[-1][1] if train else None
    final_val = val[-1][1] if val else None
    lines = [
        f"epochs {last['epoch']}  |  optimizer steps {last.get('optimizer_step')}  |  "
        f"elapsed {last['elapsed_seconds'] or 0:.1f}s",
        f"final train {final_train:.5g}" if final_train is not None else "final train n/a",
        f"final validation {final_val:.5g}" if final_val is not None else "final validation n/a",
        *_config_text(history.with_name("run_config.json")),
    ]
    ax.annotate("\n".join(lines), xy=(0, 0), xycoords="axes fraction", xytext=(0, -42), textcoords="offset points",
                fontsize=8, color=TEXT, family="monospace", va="top", ha="left",
                bbox={"facecolor": BACKGROUND, "edgecolor": MUTED, "alpha": 0.9, "pad": 6})
    fig.suptitle("PatternMash — joint self-supervised training", color=TEXT, fontsize=14, fontweight="bold")
    ax.set_title(f"{history.parent.name}  ·  loss = total squared error / total valid targets", color=MUTED, fontsize=9)
    return finish(plt, fig, output, show)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot training_history.csv as training_loss.png")
    p.add_argument("history", type=Path, help="training_history.csv or the experiment directory")
    p.add_argument("--output", type=Path, help="figure path (default: training_loss.png next to the history)")
    p.add_argument("--headless", action="store_true", help="save without opening a window")
    args = p.parse_args(argv)
    try:
        path = plot_history(args.history, output=args.output, show=False if args.headless else None)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
