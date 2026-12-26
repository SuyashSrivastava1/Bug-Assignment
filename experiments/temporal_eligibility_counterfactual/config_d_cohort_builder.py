"""
experiments/temporal_eligibility_counterfactual/config_d_cohort_builder.py

Clean-Slate Opening-Time Product Cohort Reconstruction & Audit (Requirement #2)
for Access-2026-58588 (Config D Phase).

Design guarantees:
  - Strictly READ-ONLY toward all official repository data, scripts, canonical results,
    tables, figures, submission PDFs, AND existing Config A/B/C modules and outputs.
  - Selects Mozilla repository cohorts strictly by opening-time `Product` (`when == reports.opening`
    in `product.json`) rather than final CSV `Product`.
  - Uses strictly opening-time `Component`, `Product`, `Severity`, and `Summary` (`short_desc.json`
    at `when == reports.opening`), NEVER filtering on final `Summary` and NEVER falling back to CSV.
  - Preserves chronological ordering `(opening_ts, str(bug_id))` and applies the exact documented
    split policy (`test_size=200`, `val_size=200`, 5-fold expanding-window CV `fold_size=N//5`,
    `test_per_fold=min(500, max(100, fold_size//4))`).
  - Explicitly distinguishes and reports:
      1. Full Opening-Time Product Cohort (`opening_product_full`): all bugs opened under Product P
         with valid non-empty opening Summary, valid final joint FIXED+closed state, and valid
         non-placeholder final human assignee — used for exact entering/leaving accounting vs.
         canonical final-Product CSV cohorts.
      2. Config D Strictly-Valid Pre-FIXED Opening-Product Cohort (`config_d_strict_cohort`):
         restricts to bugs with strictly valid pre-FIXED human resolver attribution (Categories 1 & 2:
         unambiguous human established strictly `< t_last_fixed`, zero cross-stream same-timestamp
         `assigned_to == t_last_fixed` ties, zero post-FIXED placeholder-to-human, zero post-FIXED
         human-to-other-human, zero conflicting ties).
  - Never forces old train/test membership to remain fixed when the cohort definition changes.
  - Zero local machine paths or usernames written into JSON outputs.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import DATASETS, load_canonical_split
from src.loaders.base import build_developers_for_subset, is_placeholder_assignee, map_severity
from src.models.bug import Bug
from src.models.developer import Developer
from experiments.temporal_eligibility_counterfactual.assignment_history_audit import (
    get_git_provenance,
)
from experiments.temporal_eligibility_counterfactual.config_d_assignment_audit import (
    classify_bug_assignment_history_strict,
    verify_eclipse_msr_coverage,
)
from experiments.temporal_eligibility_counterfactual.fix_time_and_c2_audit import (
    ExtendedMSRCache,
    extract_opening_field_value,
)
from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    REDACTED_MSR_LABEL,
    build_independent_piecewise_timeline,
    check_privacy_clean,
    sha256_file,
    validate_and_group_events_by_timestamp,
)

BUILDER_VERSION = "1.0.0-config-d-opening-product-cohort-builder"

OPENING_PRODUCT_TARGETS = (
    ("firefox", "Firefox", "Mozilla Firefox"),
    ("core", "Core", "Mozilla Core"),
    ("thunderbird", "Thunderbird", "Thunderbird"),
)


def _hash_bug_ids(bugs: list[Bug]) -> str:
    h = hashlib.sha256("\n".join(str(b.id) for b in bugs).encode("utf-8"))
    return h.hexdigest()[:12]


def _last_event_value_order_invariant(evs: Any) -> tuple[str, str]:
    """Return ('ok', val) | ('ambig', '') | ('missing', '') for the final timestamp in `evs`."""
    if not isinstance(evs, list) or not evs:
        return "missing", ""
    by_t: dict[float, list[str]] = {}
    for e in evs:
        if not isinstance(e, dict) or not isinstance(e.get("when"), (int, float)) or isinstance(e.get("when"), bool):
            return "malformed", ""
        v = "" if e.get("what") is None else str(e.get("what")).strip()
        by_t.setdefault(float(e["when"]), []).append(v)
    if not by_t:
        return "missing", ""
    t_max = max(by_t.keys())
    uniq = sorted(set(by_t[t_max]))
    if len(uniq) > 1:
        return "ambig", ""
    return "ok", uniq[0]


def _compute_cohort_distribution_stats(
    bugs: list[Bug],
    resolutions: dict,
    test_size: int = 200,
) -> dict[str, Any]:
    """Compute developer population, class concentration, singleton %, and split overlap metrics."""
    n_all = len(bugs)
    train_bugs = bugs[:-test_size] if n_all > test_size else bugs
    test_bugs = bugs[-test_size:] if n_all > test_size else []

    all_counts = Counter(resolutions[b.id] for b in bugs)
    tr_counts = Counter(resolutions[b.id] for b in train_bugs)
    te_counts = Counter(resolutions[b.id] for b in test_bugs)

    n_devs_all = len(all_counts)
    n_devs_tr = len(tr_counts)
    n_devs_te = len(te_counts)
    singletons = sum(1 for c in all_counts.values() if c == 1)
    top1_c = all_counts.most_common(1)[0][1] if all_counts else 0
    top10_c = sum(c for _, c in all_counts.most_common(10)) if all_counts else 0
    test_in_train_dev = sum(1 for b in test_bugs if resolutions[b.id] in tr_counts)

    # 5-fold CV layout under the exact documented policy
    n_folds = 5
    fold_size = n_all // n_folds
    test_per_fold = min(500, max(100, fold_size // 4)) if fold_size > 0 else 0

    return {
        "n_all_bugs": n_all,
        "n_train_bugs": len(train_bugs),
        "n_test_bugs": len(test_bugs),
        "n_unique_devs_all": n_devs_all,
        "n_unique_devs_train": n_devs_tr,
        "n_unique_devs_test": n_devs_te,
        "n_unique_components_opening": len({b.module for b in bugs if b.module}),
        "singleton_dev_count": singletons,
        "singleton_dev_pct": round(100.0 * singletons / max(1, n_devs_all), 2),
        "top1_dev_share_pct": round(100.0 * top1_c / max(1, n_all), 2),
        "top10_dev_share_pct": round(100.0 * top10_c / max(1, n_all), 2),
        "test_bugs_with_resolver_seen_in_train": test_in_train_dev,
        "test_bugs_with_resolver_seen_in_train_pct": round(100.0 * test_in_train_dev / max(1, len(test_bugs)), 2),
        "cv_5fold_policy_layout": {
            "n_folds": n_folds,
            "fold_size": fold_size,
            "test_per_fold": test_per_fold,
            "total_pooled_cv_queries": n_folds * test_per_fold,
        },
        "opening_utc_range": [
            datetime.datetime.fromtimestamp(float(bugs[0].created_at), tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            if bugs else None,
            datetime.datetime.fromtimestamp(float(bugs[-1].created_at), tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            if bugs else None,
        ],
    }


def build_opening_product_cohorts(
    msr_cache: ExtendedMSRCache,
    *,
    test_size: int = 200,
    val_size: int = 200,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Scan ALL raw MSR 2013 Mozilla bugs and construct clean-slate opening-time Product
    cohorts for Firefox, Core, and Thunderbird.

    Returns:
      - `splits_by_key`: dict[key -> split dict] ready for Config D evaluation
        (contains `strict_split` for Config D AND `full_opening_split` for audit/sensitivity).
      - `audit_report`: JSON-serializable accounting of entering/leaving bugs, filtering reasons,
        cohort size changes, developer populations, class distributions, and split overlap vs.
        canonical final-Product CSV cohorts.
    """
    target_names = {prod_name for _, prod_name, _ in OPENING_PRODUCT_TARGETS}
    key_by_prod = {prod_name: key for key, prod_name, _ in OPENING_PRODUCT_TARGETS}

    # Accumulators per opening product
    funnel_counts: dict[str, Counter] = {p: Counter() for p in target_names}
    full_records: dict[str, list[dict[str, Any]]] = {p: [] for p in target_names}
    strict_records: dict[str, list[dict[str, Any]]] = {p: [] for p in target_names}
    excluded_empty_open_summary_ids: dict[str, list[str]] = {p: [] for p in target_names}
    rescued_empty_final_summary_ids: dict[str, list[str]] = {p: [] for p in target_names}
    ambig_opening_product_ids: list[str] = []

    for bid, rep in msr_cache.reports.items():
        if not isinstance(rep, dict) or not isinstance(rep.get("opening"), (int, float)) or isinstance(rep.get("opening"), bool):
            continue
        open_ts = float(rep["opening"])

        st_p, op_prod = extract_opening_field_value(msr_cache.product.get(bid), open_ts)
        if st_p == "ambiguous_tie_at_opening":
            ambig_opening_product_ids.append(str(bid))
            continue
        if st_p != "ok" or op_prod not in target_names:
            continue

        fc = funnel_counts[op_prod]
        fc["01_all_opened_in_product"] += 1

        # 1. Joint resolution + bug_status validity (final state must be FIXED + closed; no ties)
        rf, rg = validate_and_group_events_by_timestamp(
            msr_cache.resolution.get(bid), utc_offset=0.0, require_valid_status=False
        )
        sf, sg = validate_and_group_events_by_timestamp(
            msr_cache.bug_status.get(bid), utc_offset=0.0, require_valid_status=True
        )
        if rf != "ok" or sf != "ok":
            fc["excl_malformed_or_missing_res_status"] += 1
            continue
        tl_rs = build_independent_piecewise_timeline(rg, sg)
        if tl_rs["res_ties"][1] > 0 or tl_rs["st_ties"][2] > 0:
            fc["excl_conflicting_res_status_tie"] += 1
            continue
        if not tl_rs["segments"] or tl_rs["segments"][-1][5] != "fixed":
            # Distinguish bugs whose final resolution was FIXED but status remained unclosed (e.g. #8184)
            st_fr, fin_r = _last_event_value_order_invariant(msr_cache.resolution.get(bid))
            if st_fr == "ok" and fin_r == "FIXED":
                fc["excl_final_fixed_but_unclosed_status"] += 1
            else:
                fc["excl_not_finally_fixed"] += 1
            continue
        fc["02_joint_finally_fixed_and_closed"] += 1

        # 2. Final human assignee (matching parse_msr2013 human filter, order-invariant)
        st_fa, fin_asgn = _last_event_value_order_invariant(msr_cache.assigned_to.get(bid))
        if st_fa != "ok":
            fc["excl_final_assignee_missing_or_tie"] += 1
            continue
        if is_placeholder_assignee(fin_asgn, fin_asgn):
            fc["excl_final_assignee_placeholder"] += 1
            continue
        fc["03_final_human_assignee"] += 1

        # 3. Opening-time metadata reconstruction (when == opening; zero final-CSV fallback!)
        st_d, op_desc = extract_opening_field_value(msr_cache.short_desc.get(bid), open_ts)
        if st_d == "empty_at_opening":
            fc["excl_empty_opening_summary"] += 1
            excluded_empty_open_summary_ids[op_prod].append(str(bid))
            continue
        if st_d != "ok" or not op_desc:
            fc["excl_missing_or_ambig_opening_summary"] += 1
            continue
        fc["04_valid_nonempty_opening_summary"] += 1

        # Track whether final summary was empty/ambiguous (bugs rescued by opening-time filtering!)
        st_fd, fin_desc = _last_event_value_order_invariant(msr_cache.short_desc.get(bid))
        if st_fd != "ok" or not fin_desc:
            rescued_empty_final_summary_ids[op_prod].append(str(bid))

        st_c, op_comp = extract_opening_field_value(msr_cache.component.get(bid), open_ts)
        if st_c not in ("ok", "empty_at_opening"):
            op_comp = ""
        st_s, op_sev_raw = extract_opening_field_value(msr_cache.severity.get(bid), open_ts)
        op_sev = map_severity(op_sev_raw) if (st_s == "ok" and op_sev_raw) else "normal"

        # 4. Strict assignment-history classification
        cls = classify_bug_assignment_history_strict(
            msr_cache.assigned_to.get(bid),
            msr_cache.resolution.get(bid),
            fin_asgn,
            raw_status_events=msr_cache.status_raw.get(bid),
            opening_ts=open_ts,
            utc_offset=0.0,
        )
        cat = cls["category"]
        fc[f"asgn_cat__{cat}"] += 1

        # Compute CSV-style max change timestamp (for opening-time reference comparison only)
        all_ts = [open_ts]
        for evs in (msr_cache.assigned_to.get(bid), msr_cache.bug_status.get(bid), msr_cache.resolution.get(bid)):
            if isinstance(evs, list):
                for e in evs:
                    if isinstance(e, dict) and isinstance(e.get("when"), (int, float)):
                        all_ts.append(float(e["when"]))
        changed_ts = max(all_ts)
        csv_ft_hours = max(0.1, (changed_ts - open_ts) / 3600.0)

        # Also extract final product for migration accounting
        _, fin_prod = _last_event_value_order_invariant(msr_cache.product.get(bid))
        _, fin_comp = _last_event_value_order_invariant(msr_cache.component.get(bid))
        _, fin_sev_raw = _last_event_value_order_invariant(msr_cache.severity.get(bid))
        fin_sev = map_severity(fin_sev_raw) if fin_sev_raw else "normal"

        bug_open = Bug(
            id=str(bid),
            description=op_desc,
            severity=op_sev,
            module=op_comp,
            created_at=open_ts,
            closed_at=changed_ts,
            fix_time_hours=csv_ft_hours,
            product=op_prod,
        )
        bug_final_meta = Bug(
            id=str(bid),
            description=fin_desc if (st_fd == "ok" and fin_desc) else op_desc,
            severity=fin_sev,
            module=fin_comp if fin_comp else op_comp,
            created_at=open_ts,
            closed_at=changed_ts,
            fix_time_hours=csv_ft_hours,
            product=fin_prod if fin_prod else op_prod,
        )

        rec = {
            "bug_id": str(bid),
            "opening_ts": open_ts,
            "bug_open": bug_open,
            "bug_final_meta": bug_final_meta,
            "final_product": fin_prod,
            "final_assignee": fin_asgn,
            "asgn_category": cat,
            "is_strict_pre_fixed_valid": cls["is_strict_pre_fixed_resolver_valid"],
            "strict_resolver_email": cls["strict_resolver_email"],
            "has_earlier_fixed_same_ts": bool(cls["earlier_fixed_same_ts_timestamps"]),
        }
        full_records[op_prod].append(rec)
        if cls["is_strict_pre_fixed_resolver_valid"]:
            fc["05_strict_pre_fixed_valid_config_d"] += 1
            strict_records[op_prod].append(rec)

    # Sort chronologically by (opening_ts, str(bug_id)) and assemble splits + audit comparisons
    splits_by_key: dict[str, dict[str, Any]] = {}
    audit_datasets: dict[str, Any] = {}

    for key, prod_name, ds_name in OPENING_PRODUCT_TARGETS:
        full_recs = sorted(full_records[prod_name], key=lambda r: (r["opening_ts"], r["bug_id"]))
        strict_recs = sorted(strict_records[prod_name], key=lambda r: (r["opening_ts"], r["bug_id"]))

        # Build deterministic developer ID maps (sorted by email for 100% determinism!)
        def _pack_split(recs: list[dict[str, Any]], use_strict_email: bool) -> dict[str, Any]:
            emails = sorted({
                (r["strict_resolver_email"] if use_strict_email else r["final_assignee"])
                for r in recs
            })
            email_to_id = {em: idx + 1 for idx, em in enumerate(emails)}
            id_to_name = {idx + 1: em for idx, em in enumerate(emails)}

            bugs_open = [r["bug_open"] for r in recs]
            bugs_final = [r["bug_final_meta"] for r in recs]
            resolutions = {
                r["bug_id"]: email_to_id[r["strict_resolver_email"] if use_strict_email else r["final_assignee"]]
                for r in recs
            }
            if len(bugs_open) <= test_size + val_size:
                raise ValueError(f"Opening-Product cohort {prod_name} too small ({len(bugs_open)})")

            train_open = bugs_open[:-test_size]
            test_open = bugs_open[-test_size:]
            val_open = bugs_open[-(test_size + val_size):-test_size]
            train_sub_open = bugs_open[:-(test_size + val_size)]

            train_final = bugs_final[:-test_size]
            test_final = bugs_final[-test_size:]

            train_devs = build_developers_for_subset(train_open, resolutions, id_to_name)
            all_devs = build_developers_for_subset(bugs_open, resolutions, id_to_name)

            return {
                "key": key,
                "name": ds_name,
                "opening_product": prod_name,
                "utc_offset_seconds": 0.0,
                "all_bugs": bugs_open,
                "train_bugs": train_open,
                "test_bugs": test_open,
                "val_bugs": val_open,
                "train_sub_bugs": train_sub_open,
                "all_bugs_final_meta": bugs_final,
                "train_bugs_final_meta": train_final,
                "test_bugs_final_meta": test_final,
                "resolutions": resolutions,
                "id_to_name": id_to_name,
                "train_devs": train_devs,
                "all_devs": all_devs,
                "data_hash": _hash_bug_ids(train_open),
                "test_hash": _hash_bug_ids(test_open),
                "all_hash": _hash_bug_ids(bugs_open),
                "records": recs,
            }

        full_sp = _pack_split(full_recs, use_strict_email=False)
        strict_sp = _pack_split(strict_recs, use_strict_email=True)

        # Reconcile against canonical final-Product CSV cohort!
        canon_sp = load_canonical_split(key)
        canon_all_ids = {str(b.id) for b in canon_sp["all_bugs"]}
        canon_tr_ids = {str(b.id) for b in canon_sp["train_bugs"]}
        canon_te_ids = {str(b.id) for b in canon_sp["test_bugs"]}

        full_open_ids = {r["bug_id"] for r in full_recs}
        strict_open_ids = {r["bug_id"] for r in strict_recs}
        strict_tr_ids = {str(b.id) for b in strict_sp["train_bugs"]}
        strict_te_ids = {str(b.id) for b in strict_sp["test_bugs"]}

        # Entering & leaving breakdowns (Full Opening-Product vs Canonical Final-Product)
        entering_full = full_open_ids - canon_all_ids
        leaving_full = canon_all_ids - full_open_ids

        entering_by_final_prod = Counter(
            r["final_product"] for r in full_recs if r["bug_id"] in entering_full
        )
        leaving_by_open_prod = Counter()
        leaving_reason_counter = Counter()
        for b in canon_sp["all_bugs"]:
            bid = str(b.id)
            if bid not in leaving_full:
                continue
            rep = msr_cache.reports.get(bid, {})
            op = rep.get("opening")
            st_op, op_p = extract_opening_field_value(msr_cache.product.get(bid), op) if isinstance(op, (int, float)) else ("missing", "")
            if op_p != prod_name:
                leaving_by_open_prod[op_p if op_p else f"<{st_op}>"] += 1
                leaving_reason_counter["migrated_from_other_opening_product"] += 1
            else:
                # Same opening product, so excluded by empty opening summary or unclosed final status
                st_od, _ = extract_opening_field_value(msr_cache.short_desc.get(bid), op)
                if st_od == "empty_at_opening":
                    leaving_reason_counter["empty_opening_summary_excluded"] += 1
                else:
                    leaving_reason_counter["unclosed_final_status_or_tie_excluded"] += 1

        # Taxonomy of last-200 in Full Opening-Product cohort (shows why strict Config D filtering is needed!)
        last200_full_tax = Counter(r["asgn_category"] for r in full_recs[-test_size:])

        # Developer overlap between canonical train devs and Config D train devs
        canon_tr_emails = {canon_sp["id_to_name"][canon_sp["resolutions"][b.id]] for b in canon_sp["train_bugs"]}
        strict_tr_emails = {strict_sp["id_to_name"][strict_sp["resolutions"][b.id]] for b in strict_sp["train_bugs"]}

        canon_stats = _compute_cohort_distribution_stats(canon_sp["all_bugs"], canon_sp["resolutions"], test_size=test_size)
        full_open_stats = _compute_cohort_distribution_stats(full_sp["all_bugs"], full_sp["resolutions"], test_size=test_size)
        strict_d_stats = _compute_cohort_distribution_stats(strict_sp["all_bugs"], strict_sp["resolutions"], test_size=test_size)

        splits_by_key[key] = {
            "full_opening_split": full_sp,
            "config_d_strict_split": strict_sp,
        }

        audit_datasets[ds_name] = {
            "dataset_key": key,
            "opening_product_name": prod_name,
            "selection_funnel": dict(sorted(funnel_counts[prod_name].items())),
            "n_empty_opening_summary_excluded": len(excluded_empty_open_summary_ids[prod_name]),
            "sample_empty_opening_summary_bug_ids": sorted(excluded_empty_open_summary_ids[prod_name])[:15],
            "n_rescued_empty_or_tied_final_summary_valid_opening": len(rescued_empty_final_summary_ids[prod_name]),
            "rescued_empty_or_tied_final_summary_bug_ids": sorted(rescued_empty_final_summary_ids[prod_name]),
            "cohort_membership_transition_full_opening_vs_canonical_final": {
                "canonical_final_product_count": len(canon_all_ids),
                "full_opening_product_count": len(full_open_ids),
                "net_change": len(full_open_ids) - len(canon_all_ids),
                "retained_bugs": len(canon_all_ids & full_open_ids),
                "entering_bugs_count": len(entering_full),
                "leaving_bugs_count": len(leaving_full),
                "entering_by_final_product": dict(entering_by_final_prod.most_common()),
                "leaving_reason_breakdown": dict(leaving_reason_counter.most_common()),
                "leaving_by_original_opening_product": dict(leaving_by_open_prod.most_common()),
            },
            "full_opening_last_200_assignment_taxonomy": dict(sorted(last200_full_tax.items())),
            "cohort_membership_transition_config_d_strict_vs_canonical_final": {
                "canonical_final_product_count": len(canon_all_ids),
                "config_d_strict_count": len(strict_open_ids),
                "net_change": len(strict_open_ids) - len(canon_all_ids),
                "retained_bugs": len(canon_all_ids & strict_open_ids),
                "entering_bugs_count": len(strict_open_ids - canon_all_ids),
                "leaving_bugs_count": len(canon_all_ids - strict_open_ids),
                "test_200_overlap_with_canonical_test_200": len(strict_te_ids & canon_te_ids),
                "test_200_new_bugs_not_in_canonical_test_200": len(strict_te_ids - canon_te_ids),
                "test_200_old_bugs_dropped_from_canonical_test_200": len(canon_te_ids - strict_te_ids),
                "train_overlap_with_canonical_train": len(strict_tr_ids & canon_tr_ids),
                "train_devs_canonical": len(canon_tr_emails),
                "train_devs_config_d_strict": len(strict_tr_emails),
                "train_devs_shared": len(canon_tr_emails & strict_tr_emails),
                "train_devs_entering": len(strict_tr_emails - canon_tr_emails),
                "train_devs_leaving": len(canon_tr_emails - strict_tr_emails),
            },
            "split_hashes": {
                "config_d_strict_all_hash": strict_sp["all_hash"],
                "config_d_strict_train_hash": strict_sp["data_hash"],
                "config_d_strict_test_hash": strict_sp["test_hash"],
                "full_opening_all_hash": full_sp["all_hash"],
            },
            "distribution_comparison": {
                "canonical_final_product_cohort": canon_stats,
                "full_opening_product_cohort": full_open_stats,
                "config_d_strict_opening_product_cohort": strict_d_stats,
            },
        }

    audit_report = {
        "ambiguous_opening_product_bugs_in_raw_msr": len(ambig_opening_product_ids),
        "datasets": audit_datasets,
        "eclipse_msr_coverage_verification": verify_eclipse_msr_coverage(msr_cache.msr_dir),
    }
    return splits_by_key, audit_report


def run_opening_product_cohort_audit(
    msr_dir: Path,
    *,
    msr_cache: ExtendedMSRCache | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run full Opening-Time Product Cohort Audit with complete provenance."""
    t0 = time.time()
    git_prov = get_git_provenance(REPO_ROOT)
    cache = msr_cache if msr_cache is not None else ExtendedMSRCache(msr_dir)

    splits_by_key, report_body = build_opening_product_cohorts(cache)

    input_hashes: dict[str, Any] = {
        "script": {
            "path": "experiments/temporal_eligibility_counterfactual/config_d_cohort_builder.py",
            "sha256": sha256_file(Path(__file__)),
        },
        **{f"msr_raw_{fn}": info for fn, info in cache.input_hashes.items()},
    }
    for key in ("eclipse", "firefox", "core", "thunderbird"):
        rel = DATASETS[key]["csv"]
        p = REPO_ROOT / rel
        input_hashes[f"csv_{key}"] = {"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    audit_obj = {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/config_d_cohort_builder.py",
            "version": BUILDER_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "msr_archive_label": REDACTED_MSR_LABEL,
            "elapsed_seconds": round(time.time() - t0, 2),
            **git_prov,
        },
        "input_hashes": input_hashes,
        **report_body,
    }
    return splits_by_key, audit_obj


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean-Slate Opening-Time Product Cohort Audit (Access-2026-58588)")
    ap.add_argument("--msr-dir", type=Path, required=True, help="Local raw MSR 2013 Mozilla directory (required; fails closed).")
    ap.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/temporal_eligibility_counterfactual/opening_product_cohort_audit.json",
    )
    args = ap.parse_args()

    _, audit_obj = run_opening_product_cohort_audit(args.msr_dir)
    txt = json.dumps(audit_obj, indent=2)
    leaks = check_privacy_clean(txt)
    if leaks:
        raise RuntimeError(f"Privacy leak detected in opening_product_cohort_audit.json: {leaks}")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(txt, encoding="utf-8")
    print(f"[OK] Wrote {args.output_json} (sha256={sha256_file(args.output_json)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
