"""Mutation check: confirm the conformance tests fail for plausible implementation errors.

Each mutation is applied to an isolated copy of the network directory (the
working tree is never modified); the copied test suite must then FAIL.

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

# (name, relative file, old text, new text)
MUTATIONS = [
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
    ("loss ignores target mask", "patternmash_network/training.py",
     "    valid = y_mask.bool()\n    if not bool(valid.any()):\n        return None, 0",
     "    valid = torch.ones_like(y_mask, dtype=torch.bool)\n    if not bool(y_mask.bool().any()):\n        return None, 0"),
    ("optimizer called on empty-target batch", "patternmash_network/training.py",
     "        return StepResult(skipped=True, n_targets=0, loss=None)",
     "        optimizer.step()\n        return StepResult(skipped=True, n_targets=0, loss=None)"),
    ("history window shifted into the future", "patternmash_network/windows.py",
     '"x": self.values[o - t : o].transpose(0, 1).unsqueeze(0),\n'
     '            "x_mask": self.mask[o - t : o].transpose(0, 1).unsqueeze(0),\n'
     '            "y": self.values[o : o + p]',
     '"x": self.values[o - t + 1 : o + 1].transpose(0, 1).unsqueeze(0),\n'
     '            "x_mask": self.mask[o - t + 1 : o + 1].transpose(0, 1).unsqueeze(0),\n'
     '            "y": self.values[o : o + p]'),
    ("partition by first target date only", "patternmash_network/windows.py",
     "if rng.first <= first and last <= rng.last:", "if rng.contains(first):"),
    ("reader sorts signals", "patternmash_network/dataset.py",
     "    return tuple(records)\n\n\ndef _parse_provenance",
     "    return tuple(sorted(records, key=lambda r: r.feature_id))\n\n\ndef _parse_provenance"),
    ("hash check disabled", "patternmash_network/dataset.py",
     "if digest != manifest[\"sha256\"][name]:", "if False:"),
    ("predictor biases dropped", "patternmash_network/prediction.py",
     "y_hat = y_hat + self.B_combine", "y_hat = y_hat"),
    ("history mask used as target mask", "patternmash_network/training.py",
     "    y_mask = batch[\"y_mask\"].to(device)\n    valid = y_mask.bool()",
     "    y_mask = batch[\"x_mask\"][..., -batch[\"y\"].shape[-1]:].to(device)\n    valid = y_mask.bool()"),
]


def run(mutation: tuple[str, str, str, str]) -> tuple[str, bool, str]:
    name, rel, old, new = mutation
    with tempfile.TemporaryDirectory(prefix="mut-") as tmp:
        copy = Path(tmp) / "network"
        shutil.copytree(NETWORK_DIR, copy, ignore=shutil.ignore_patterns(".venv", "runs", "__pycache__", ".pytest_cache"))
        target = copy / rel
        text = target.read_text()
        if text.count(old) != 1:
            return name, False, f"mutation anchor found {text.count(old)} times"
        target.write_text(text.replace(old, new))
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"],
            cwd=copy, capture_output=True, text=True, timeout=900,
        )
        killed = result.returncode != 0
        failing = [line for line in result.stdout.splitlines() if line.startswith("FAILED")]
        return name, killed, failing[0] if failing else result.stdout.strip().splitlines()[-1]


def main() -> int:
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
