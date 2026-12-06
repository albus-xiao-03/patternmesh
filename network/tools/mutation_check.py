"""Mutation check: confirm the conformance tests fail for plausible implementation errors.

Each mutation is applied to an isolated copy of the network directory (with the
preparation directory alongside it, which the end-to-end test invokes); the
working tree is never modified. An unmutated control copy must pass first, so a
mutation only counts as detected when the suite fails because of it.

Planner mutations also remove the planner's own ``verify_plan`` call, so they are
detected by the tests' expectations (calendar reference, brute-force tensors,
pinned counts) rather than by the library's internal self-check; separate
mutations weaken ``verify_plan`` itself. A mutation may replace several anchors
(tuples of old and new texts).

    .venv/bin/python tools/mutation_check.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NETWORK_DIR = Path(__file__).resolve().parents[1]
BASELINE_DIR = NETWORK_DIR.parent / "baseline"
_IGNORE = shutil.ignore_patterns(".venv", "runs", "__pycache__", ".pytest_cache", "*.pyc")

_VERIFY = "    verify_plan(plan)\n    return plan"  # the planner's self-check, removed by planner mutations
_UNVERIFIED = "    return plan"


def _planner(old: str | tuple[str, ...], new: str | tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    olds = (old,) if isinstance(old, str) else old
    news = (new,) if isinstance(new, str) else new
    return (*olds, _VERIFY), (*news, _UNVERIFIED)


# (name, relative file, old text(s), new text(s))
MUTATIONS = [
    # ---------------------------------------------------------------- feature / prediction subnets
    ("reversed temporal kernel", "patternmash_network/feature.py",
     "q = self.conv(x_safe.reshape(b * v, s, t))",
     "q = F.conv1d(x_safe.reshape(b * v, s, t), self.conv.weight.flip(-1), self.conv.bias, padding='same', groups=s)"),
    ("signal-major token order", "patternmash_network/feature.py",
     "q = q.reshape(b, v, s, f, t).permute(0, 1, 3, 4, 2)",
     "q = q.reshape(b, v, s, f, t).permute(0, 1, 3, 2, 4)"),
    ("masked inputs not cleared", "patternmash_network/feature.py",
     "x_safe = torch.where(x_mask, x, torch.zeros_like(x))", "x_safe = x"),
    ("no key mask", "patternmash_network/feature.py", "attn_mask=key_mask,", "attn_mask=None,"),
    ("scale by d_v", "patternmash_network/feature.py", "scale=1.0 / math.sqrt(d_k)", "scale=1.0 / math.sqrt(d_v)"),
    ("query mask before activation", "patternmash_network/feature.py",
     "z = self.atte_activation(z)\n        # Mask queries after projection and activation so biases/activation offsets\n"
     "        # cannot revive unavailable tokens.\n        return torch.where(token_mask.unsqueeze(-1), z, torch.zeros_like(z))",
     "z = torch.where(token_mask.unsqueeze(-1), z, torch.zeros_like(z))\n        return self.atte_activation(z)"),
    ("empty slices not zero", "patternmash_network/feature.py",
     "z = flat_tokens.new_zeros((b * v, n, c))", "z = flat_tokens.new_full((b * v, n, c), 0.5)"),
    ("direct [B,V,N,C]->[B,V,S,T,C] reshape", "patternmash_network/layout.py",
     "return z.reshape(b, v, d_model, signal, c).permute(0, 1, 3, 2, 4)", "return z.reshape(b, v, signal, d_model, c)"),
    ("channel activation after combination", "patternmash_network/prediction.py",
     "u = self.fc_channel_activation(u)  # [B, V, S, P, C]", "u = u  # moved"),
    ("predictor biases dropped", "patternmash_network/prediction.py",
     "y_hat = y_hat + self.B_combine", "y_hat = y_hat"),
    # ---------------------------------------------------------------- dataset reader
    ("reader sorts signals", "patternmash_network/dataset.py",
     "    return tuple(records)\n\n\ndef _parse_provenance",
     "    return tuple(sorted(records, key=lambda r: r.feature_id))\n\n\ndef _parse_provenance"),
    ("hash check disabled", "patternmash_network/dataset.py",
     "if digest != manifest[\"sha256\"][name]:", "if False:"),
    # ---------------------------------------------------------------- version planner (confirmed rule)
    ("first origin on day 1 instead of day P", "patternmash_network/versions.py",
     *_planner("origins = np.arange(P, D, dtype=np.int64)", "origins = np.arange(1, D, dtype=np.int64)")),
    ("origins P days apart instead of daily", "patternmash_network/versions.py",
     *_planner("origins = np.arange(P, D, dtype=np.int64)", "origins = np.arange(P, D, P, dtype=np.int64)")),
    ("incomplete final intervals dropped", "patternmash_network/versions.py",
     *_planner("origins = np.arange(P, D, dtype=np.int64)", "origins = np.arange(P, D - P + 1, dtype=np.int64)")),
    ("history right-aligned (padding before it)", "patternmash_network/versions.py",
     *_planner(
         ("input_valid = slots < (origins - start)[:, None]", "rows = start[:, None] + slots"),
         ("input_valid = slots >= T - (origins - start)[:, None]", "rows = origins[:, None] - T + slots"),
     )),
    ("no rolling: the first T days kept", "patternmash_network/versions.py",
     *_planner("start = np.maximum(origins - T, 0)", "start = np.zeros_like(origins)")),
    ("history ends on the origin day (target leak)", "patternmash_network/versions.py",
     *_planner(
         ("rows = start[:, None] + slots", "input_visible = input_valid & (rows < origins[:, None])"),
         ("rows = start[:, None] + 1 + slots", "input_visible = input_valid & (rows <= origins[:, None])"),
     )),
    ("targets start at the cutoff", "patternmash_network/versions.py",
     *_planner("trows = origins[:, None] + np.arange(P, dtype=np.int64)[None, :]",
               "trows = origins[:, None] - 1 + np.arange(P, dtype=np.int64)[None, :]")),
    ("final-interval padding repeats the last day", "patternmash_network/versions.py",
     *_planner(
         ("target_valid = trows < D", "target_rows = np.where(target_valid, trows, _NO_ROW)"),
         ("target_valid = trows >= 0", "target_rows = np.minimum(trows, D - 1)"),
     )),
    # ---------------------------------------------------------------- independent plan verification
    ("verifier accepts any V", "patternmash_network/versions.py", "if V != max(0, D - P):", "if False:"),
    ("verifier accepts right-aligned histories", "patternmash_network/versions.py",
     "if np.any(~valid[:, :-1] & valid[:, 1:]):", "if False:"),
    ("verifier ignores target padding", "patternmash_network/versions.py",
     "if not np.array_equal(t_valid, expected_t <= last):", "if False:"),
    # ---------------------------------------------------------------- per-version tensors, partitions, batches
    ("padding slots unmasked (clamped rows leak in)", "patternmash_network/versions.py",
     "x_mask = slot_valid[..., None] & slot_visible[..., None] & observed", "x_mask = observed"),
    ("overlapping targets deduplicated across versions", "patternmash_network/versions.py",
     "        return slots & self.stats.history_eligible[:, None]",
     "        slots = slots.copy()\n        slots[1:, :-1] = False  # score each target day once\n"
     "        return slots & self.stats.history_eligible[:, None]"),
    ("empty-history versions eligible", "patternmash_network/versions.py",
     "        return ~self.empty_history", "        return np.ones_like(self.empty_history)"),
    ("crossing blocks join a partition", "patternmash_network/versions.py",
     "elif (slots == slots[0]).all() and slots[0] >= 0:", "elif slots[0] >= 0:"),
    ("first item's versions broadcast across the batch", "patternmash_network/versions.py",
     "            part = item.tensors(range(v0, stop), targets=targets)",
     "            part = self.items[0].tensors(range(v0, stop), targets=targets)"),
    ("partition/eligibility ignored in the training mask", "patternmash_network/versions.py",
     'got["valid"] = got["y_mask"] & slots[:, None, :]', 'got["valid"] = got["y_mask"]'),
    # ---------------------------------------------------------------- objective / logical updates
    ("loss ignores target mask", "patternmash_network/training.py",
     "    valid = valid.bool()\n    if not bool(valid.any()):\n        return None, 0",
     "    valid = torch.ones_like(valid, dtype=torch.bool)\n    if not bool(valid.any()):\n        return None, 0"),
    ("optimizer stepped on an empty update", "patternmash_network/training.py",
     "        return UpdateResult(skipped=True, n_targets=0, loss=None)",
     "        optimizer.step()\n        return UpdateResult(skipped=True, n_targets=0, loss=None)"),
    ("chunk means instead of the global count", "patternmash_network/training.py",
     "        (sse / total).backward()", "        (sse / max(int(valid.sum()), 1)).backward()"),
    ("optimizer step per chunk", "patternmash_network/training.py",
     "        counted += int(valid.sum())\n", "        counted += int(valid.sum())\n        optimizer.step()\n"),
    ("clipping per chunk", "patternmash_network/training.py",
     "        (sse / total).backward()\n",
     "        (sse / total).backward()\n        if grad_clip_norm is not None:\n"
     "            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)\n"),
    # ---------------------------------------------------------------- extraction
    ("extraction renumbers filtered versions", "patternmash_network/extract.py",
     'np.save(staging / "version_id.npy", selected[None, :].astype(np.int64), allow_pickle=False)',
     'np.save(staging / "version_id.npy", np.arange(n_sel)[None, :], allow_pickle=False)'),
]


def _copy(tmp: str) -> Path:
    copy = Path(tmp) / "network"
    shutil.copytree(NETWORK_DIR, copy, ignore=_IGNORE)
    shutil.copytree(BASELINE_DIR, Path(tmp) / "baseline", ignore=_IGNORE)
    return copy


def _pytest(copy: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"],
        cwd=copy, capture_output=True, text=True, timeout=1800,
        env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin", "TMPDIR": tempfile.gettempdir()},
    )


def run(mutation: tuple[str, str, str | tuple[str, ...], str | tuple[str, ...]]) -> tuple[str, bool, str]:
    name, rel, old, new = mutation
    olds = (old,) if isinstance(old, str) else old
    news = (new,) if isinstance(new, str) else new
    with tempfile.TemporaryDirectory(prefix="mut-") as tmp:
        copy = _copy(tmp)
        target = copy / rel
        text = target.read_text()
        for anchor, replacement in zip(olds, news, strict=True):
            if text.count(anchor) != 1:
                return name, False, f"mutation anchor {anchor[:48]!r} found {text.count(anchor)} times"
            text = text.replace(anchor, replacement)
        target.write_text(text)
        result = _pytest(copy)
        killed = result.returncode != 0
        failing = [line for line in result.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
        return name, killed, failing[0] if failing else result.stdout.strip().splitlines()[-1]


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="mut-control-") as tmp:
        control = _pytest(_copy(tmp))
    if control.returncode != 0:
        print("control copy FAILED without any mutation; fix the suite first:")
        print("\n".join(control.stdout.strip().splitlines()[-15:]))
        return 2
    print(f"control copy passes: {control.stdout.strip().splitlines()[-1]}")
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, MUTATIONS))
    survived = 0
    for name, killed, detail in results:
        survived += not killed
        print(f"{'KILLED  ' if killed else 'SURVIVED'} {name}: {detail}")
    print(f"{len(results) - survived}/{len(results)} mutations detected by the test suite")
    return 1 if survived else 0


if __name__ == "__main__":
    raise SystemExit(main())
