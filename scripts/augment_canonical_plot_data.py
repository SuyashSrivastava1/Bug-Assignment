"""
scripts/augment_canonical_plot_data.py

Non-destructively augments results/canonical_results.json with:
1. `dev_fix_counts_sorted` under `datasets[ds]["dataset_characteristics"]`
2. `stage1_recall_by_retriever` (Dense-only, Sparse-only, Hybrid for K=5..30)
   under `datasets[ds]`

Modifies ZERO existing values and asserts exact parity with
`hyperparameter_sensitivity["k"]` and `verify_canonical_consistency()`.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.dataset_utils import DATASETS, load_canonical_split
from src.models.assigner import BugAssigner
from scripts.run_stage1_diagnostics import compute_recall_at_k
from scripts.run_all_experiments import verify_canonical_consistency, K_VALUES


def main() -> None:
    canon_path = Path("results") / "canonical_results.json"
    with open(canon_path, "r", encoding="utf-8") as f:
        canonical = json.load(f)

    for key, cfg in DATASETS.items():
        ds_name = cfg["name"]
        split = load_canonical_split(key)
        all_bugs = split["all_bugs"]
        train_bugs = split["train_bugs"]
        test_bugs = split["test_bugs"]
        resolutions = split["resolutions"]

        # 1. Clean human developer fix counts (sorted descending)
        counts = Counter(resolutions[b.id] for b in all_bugs)
        sorted_counts = sorted(counts.values(), reverse=True)
        canonical["datasets"][ds_name]["dataset_characteristics"]["dev_fix_counts_sorted"] = sorted_counts

        # 2. Stage-1 Recall@K for Dense-only, Sparse-only, Hybrid
        assigner = BugAssigner(alpha=0.5)
        assigner.fit(train_bugs, split["train_devs"], resolutions)

        recall_by_ret = {
            "Dense-only (alpha=1.0)": compute_recall_at_k(assigner, test_bugs, resolutions, K_VALUES, alpha=1.0),
            "Sparse-only (alpha=0.0)": compute_recall_at_k(assigner, test_bugs, resolutions, K_VALUES, alpha=0.0),
            "Hybrid (alpha=0.50)": compute_recall_at_k(assigner, test_bugs, resolutions, K_VALUES, alpha=0.50),
        }

        # Hard assertion: Hybrid Recall@K must match hyperparameter_sensitivity["k"]
        hk = canonical["datasets"][ds_name]["hyperparameter_sensitivity"]["k"]
        for k in K_VALUES:
            r_new = recall_by_ret["Hybrid (alpha=0.50)"]["by_k"][str(k)]["recall_pct"]
            r_old = hk[str(k)]["stage1_recall"]["recall_pct"]
            assert r_new == r_old, f"[{ds_name}] Hybrid R@{k} mismatch: {r_new} != {r_old}"

        canonical["datasets"][ds_name]["stage1_recall_by_retriever"] = recall_by_ret
        print(f"  [OK] Augmented {ds_name}: {len(sorted_counts)} devs, Hybrid R@20={hk['20']['stage1_recall']['recall_pct']:.2f}%", flush=True)

    assertions = verify_canonical_consistency(canonical)
    canonical["consistency_assertions"] = assertions

    with open(canon_path, "w", encoding="utf-8") as f:
        json.dump(canonical, f, indent=2)
    print(f"\n[DONE] Augmented {canon_path} and verified all consistency assertions.", flush=True)


if __name__ == "__main__":
    main()
