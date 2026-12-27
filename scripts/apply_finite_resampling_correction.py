"""
scripts/apply_finite_resampling_correction.py

One-off, exact conversion of the bootstrap p-values stored in
results/canonical_results.json (and the per-repository resume checkpoints)
from b / n to (b + 1) / (n + 1).

The original run stored p = b / n rounded to 4 decimals with n = 10,000 resamples, so
the exceedance count b = round(p * n) is recovered exactly and no experiment is rerun.
Holm-Bonferroni values are recomputed from the converted raw p-values with the same
functions and families as scripts/run_all_experiments.py. Before anything is written,
the script checks that those families reproduce every stored Holm value. Effect sizes,
confidence intervals and exact McNemar p-values are not touched.

New runs use the (b + 1) / (n + 1) formula directly (src/evaluation/dataset_utils.py).

Usage:
    python scripts/apply_finite_resampling_correction.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import apply_holm_bonferroni

FILES = ("canonical_results.json", "canonical_checkpoint_core.json", "canonical_checkpoint_eclipse.json")
CONVENTION = "(b + 1) / (n + 1)"
METRICS = ("delta_top1_pp", "delta_mrr")


def families(node, metric: str):
    """Yield {comparator: metric entry} for every sibling group carrying Holm-adjusted values."""
    if not isinstance(node, dict):
        return
    group = {}
    for key, val in node.items():
        if isinstance(val, dict) and key != "paired_bootstrap":
            entry = val.get("paired_bootstrap", val).get(metric)
            if isinstance(entry, dict) and "p_value_holm_two_tailed" in entry:
                group[key] = entry
    if group:
        yield group
    for val in node.values():
        yield from families(val, metric)


def convert_raw(node, n: int | None = None) -> int:
    done = 0
    if isinstance(node, dict):
        n = node.get("n_resamples", n)
        if "p_value_two_tailed" in node:
            for side in ("p_value_one_tailed", "p_value_two_tailed"):
                b = node[side] * n
                assert abs(b - round(b)) < 1e-6, f"cannot recover the resample count from {node[side]}"
                node[side] = round((round(b) + 1) / (n + 1), 6)
            node["significant_at_0.05"] = node["p_value_two_tailed"] < 0.05
            done += 1
        for val in node.values():
            done += convert_raw(val, n)
    elif isinstance(node, list):
        for val in node:
            done += convert_raw(val, n)
    return done


def is_converted(node) -> bool:
    """True if any two-tailed p-value is not a multiple of 1/10,000, i.e. already (b + 1) / (n + 1)."""
    if isinstance(node, dict):
        p = node.get("p_value_two_tailed")
        if p is not None and abs(p * 10_000 - round(p * 10_000)) > 1e-6:
            return True
        return any(is_converted(v) for v in node.values())
    return isinstance(node, list) and any(is_converted(v) for v in node)


def convert_file(path: Path) -> None:
    raw = path.read_bytes()
    data = json.loads(raw)
    if is_converted(data):
        print(f"{path.name}: already converted; nothing to do.")
        return

    fams = [f for m in METRICS for f in families(data, m)]
    old = []
    for fam in fams:
        stored = {k: e["p_value_holm_two_tailed"] for k, e in fam.items()}
        assert apply_holm_bonferroni({k: e["p_value_two_tailed"] for k, e in fam.items()}) == stored, "Holm family mismatch"
        old.append(stored)

    n_raw = convert_raw(data)
    flips = 0
    for fam, before in zip(fams, old):
        adj = apply_holm_bonferroni({k: e["p_value_two_tailed"] for k, e in fam.items()})
        for k, e in fam.items():
            e["p_value_holm_two_tailed"] = adj[k]
            e["significant_holm_at_0.05"] = adj[k] < 0.05
            flips += (before[k] < 0.05) != (adj[k] < 0.05)
    if "metadata" in data:
        data["metadata"]["bootstrap_p_value_convention"] = CONVENTION

    text = json.dumps(data, indent=2, ensure_ascii=raw.isascii())
    path.write_bytes(text.replace("\n", "\r\n" if b"\r\n" in raw else "\n").encode("utf-8"))
    print(f"{path.name}: converted {n_raw} raw p-value pairs and {sum(map(len, fams))} Holm values in {len(fams)} "
          f"families (sizes {sorted({len(f) for f in fams})}); conclusions changed at 0.05: {flips}")


if __name__ == "__main__":
    for name in FILES:
        convert_file(REPO_ROOT / "results" / name)
