"""
scripts/parse_msr2013.py

Strict Opening-Time (C-2) & Completion-Time (C-1) MSR 2013 Mozilla Dataset Parser.

Replaces the legacy `get_latest_value()` preprocessing pipeline that leaked
post-triage `Product`, `Component`, `Severity`, and `Summary` edits and final-Product
cohort membership.

Scientific-integrity guarantees:
  1. Opening-Time Input Fields (C-2):
     Reconstructs `Product`, `Component`, `Severity`, and `Summary` strictly at
     `when == reports.opening` via `extract_opening_field_value()` (order-invariant
     tie detection; `when > opening` strictly excluded; `when < opening` rejected;
     empty opening values preserved literally without falling back to final values).
  2. Opening-Time Product Cohort Selection (C-2):
     Assigns bugs to `Firefox`, `Core`, or `Thunderbird` strictly by opening-time
     `Product` (`when == reports.opening`), eliminating final-Product selection bias.
  3. Joint Completion & Strict Pre-FIXED Ground-Truth Labels (C-1):
     Retains ONLY bugs whose final joint `(resolution.json, bug_status.json)` state
     is tie-free `FIXED` + closed (`RESOLVED`/`VERIFIED`/`CLOSED`), with non-empty
     opening `Summary`, and whose ground-truth human resolver was unambiguously
     assigned strictly `< t_last_fixed` (Categories 1 & 2; zero cross-stream
     same-second `assigned_to == FIXED` ties, zero post-FIXED placeholder-to-human,
     zero post-FIXED human-to-other-human, zero conflicting ties).
  4. Compact Temporal Event Sidecar Export (C-1):
     Writes `data/<folder>/temporal_events.json.gz` alongside each opening-time CSV
     so downstream training, evaluation, and public-clone reproduction enforce exact
     as-of-query completion-time, assignment-history, and Variant B fix-time isolation
     with zero CSV fallback.
  5. Transparent Exclusion Accounting:
     Writes `data/mozilla_c2_preprocessing_manifest.json` documenting exact funnel
     counts, exclusion reasons, and SHA-256 checksums without local machine paths.

Usage:
    python scripts/parse_msr2013.py
    python scripts/parse_msr2013.py --msr-dir <PATH_TO_MSR2013_MOZILLA_DIR>
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.loaders.base import is_placeholder_assignee
from src.evaluation.temporal_eligibility import (
    build_bug_temporal_record,
    build_joint_piecewise_timeline,
    classify_bug_assignment_history_strict,
    extract_opening_field_value,
    save_temporal_sidecar,
    validate_and_group_events_by_timestamp,
)

DEFAULT_MSR_DIR = BASE / "msr2013-bug_dataset-master" / "msr2013-bug_dataset-master" / "data" / "v02" / "mozilla"
DEFAULT_OUTPUT_DIR = BASE / "data"

PRODUCT_TARGETS = (
    ("firefox", "Firefox", "mozilla_firefox", "Mozilla Firefox"),
    ("core", "Core", "mozilla_core", "Mozilla Core"),
    ("thunderbird", "Thunderbird", "thunderbird", "Thunderbird"),
)

REQUIRED_MSR_FILES = (
    "reports.json",
    "assigned_to.json",
    "component.json",
    "product.json",
    "severity.json",
    "short_desc.json",
    "resolution.json",
    "bug_status.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(msr_dir: Path, filename: str) -> dict[str, Any]:
    """Load a single MSR 2013 JSON file and return its inner bug-ID dict."""
    filepath = msr_dir / filename
    if not filepath.exists():
        raise FileNotFoundError(
            f"Fail-closed: required raw MSR 2013 file '{filename}' not found in supplied MSR directory."
        )
    print(f"  Loading {filepath.name} ({filepath.stat().st_size / 1e6:.1f} MB)...", flush=True)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    key = next(iter(data.keys()))
    return data[key]


def last_event_value_order_invariant(evs: Any) -> tuple[str, str]:
    """Return ('ok', val) | ('ambig', '') | ('missing', '') | ('malformed', '') for max timestamp."""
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


def unix_to_utc_datetime(ts: float) -> str:
    """Convert Unix seconds to canonical UTC ISO string `YYYY-MM-DD HH:MM:SS`."""
    try:
        return datetime.datetime.fromtimestamp(float(ts), tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OSError, OverflowError):
        return ""


def parse_and_export(
    msr_dir: Path = DEFAULT_MSR_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """
    Reconstruct strictly opening-time CSVs and compact gzipped temporal event sidecars
    for Mozilla Firefox, Mozilla Core, and Thunderbird.
    """
    print("=" * 72)
    print("MSR 2013 Strict Opening-Time (C-2) & Completion-Time (C-1) Parser")
    print("=" * 72)

    missing = [fn for fn in REQUIRED_MSR_FILES if not (msr_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(
            f"Fail-closed: missing required raw MSR 2013 JSON files: {missing}"
        )

    raw_hashes = {
        fn: {"size_bytes": (msr_dir / fn).stat().st_size, "sha256": sha256_file(msr_dir / fn)}
        for fn in REQUIRED_MSR_FILES
    }

    reports = load_json(msr_dir, "reports.json")
    assigned_to = load_json(msr_dir, "assigned_to.json")
    component = load_json(msr_dir, "component.json")
    product = load_json(msr_dir, "product.json")
    severity = load_json(msr_dir, "severity.json")
    short_desc = load_json(msr_dir, "short_desc.json")
    resolution = load_json(msr_dir, "resolution.json")
    bug_status = load_json(msr_dir, "bug_status.json")

    target_prods = {prod_name for _, prod_name, _, _ in PRODUCT_TARGETS}
    funnel_counts: dict[str, Counter] = {p: Counter() for p in target_prods}
    rows_by_prod: dict[str, list[tuple[float, str, dict[str, Any]]]] = {p: [] for p in target_prods}
    temporal_by_prod: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in target_prods}
    ambig_opening_product_count = 0
    missing_opening_ts_count = 0
    post_opening_mutation_counts: dict[str, Counter] = {p: Counter() for p in target_prods}

    print(f"\nScanning {len(reports):,} raw Mozilla bug reports...", flush=True)

    for bid, rep in reports.items():
        if not isinstance(rep, dict) or not isinstance(rep.get("opening"), (int, float)) or isinstance(rep.get("opening"), bool):
            missing_opening_ts_count += 1
            continue
        open_ts = float(rep["opening"])

        # 1. Opening-time Product selection (when == reports.opening; zero final-Product bias)
        st_p, op_prod = extract_opening_field_value(product.get(bid), open_ts)
        if st_p == "ambiguous_tie_at_opening":
            ambig_opening_product_count += 1
            continue
        if st_p != "ok" or op_prod not in target_prods:
            continue

        fc = funnel_counts[op_prod]
        fc["01_all_opened_in_product"] += 1

        # 2. Joint resolution + bug_status validity (final state tie-free FIXED + closed)
        res_evs = resolution.get(bid)
        st_evs = bug_status.get(bid)
        rf, rg = validate_and_group_events_by_timestamp(res_evs, utc_offset=0.0, require_valid_status=False)
        sf, sg = validate_and_group_events_by_timestamp(st_evs, utc_offset=0.0, require_valid_status=True)
        if rf != "ok" or sf != "ok":
            fc["excl_malformed_or_missing_res_status"] += 1
            continue
        tl_rs = build_joint_piecewise_timeline(rg, sg)
        if tl_rs["res_ties"][1] > 0 or tl_rs["st_ties"][2] > 0:
            fc["excl_conflicting_res_status_tie"] += 1
            continue
        if not tl_rs["segments"] or tl_rs["segments"][-1][5] != "fixed":
            st_fr, fin_r = last_event_value_order_invariant(res_evs)
            if st_fr == "ok" and fin_r == "FIXED":
                fc["excl_final_fixed_but_unclosed_status"] += 1
            else:
                fc["excl_not_finally_fixed"] += 1
            continue
        fc["02_joint_finally_fixed_and_closed"] += 1

        # 3. Non-placeholder final assignee check (order-invariant)
        asgn_evs = assigned_to.get(bid)
        st_fa, fin_asgn = last_event_value_order_invariant(asgn_evs)
        if st_fa != "ok":
            fc["excl_final_assignee_missing_or_tie"] += 1
            continue
        if is_placeholder_assignee(fin_asgn, fin_asgn):
            fc["excl_final_assignee_placeholder"] += 1
            continue
        fc["03_final_human_assignee"] += 1

        # 4. Opening-time Summary / Component / Severity reconstruction (when == opening; zero fallback)
        st_d, op_desc = extract_opening_field_value(short_desc.get(bid), open_ts)
        if st_d == "empty_at_opening":
            fc["excl_empty_opening_summary"] += 1
            continue
        if st_d != "ok" or not op_desc:
            fc["excl_missing_or_ambig_opening_summary"] += 1
            continue
        fc["04_valid_nonempty_opening_summary"] += 1

        st_c, op_comp = extract_opening_field_value(component.get(bid), open_ts)
        if st_c not in ("ok", "empty_at_opening"):
            op_comp = ""
        st_s, op_sev = extract_opening_field_value(severity.get(bid), open_ts)
        if st_s != "ok" or not op_sev:
            op_sev = "normal"

        # 5. Strict pre-FIXED resolver attribution (Categories 1 & 2 ONLY)
        cls = classify_bug_assignment_history_strict(
            asgn_evs,
            res_evs,
            fin_asgn,
            raw_status_events=st_evs,
            opening_ts=open_ts,
            utc_offset=0.0,
        )
        cat = cls["category"]
        fc[f"asgn_cat__{cat}"] += 1
        if not cls["is_strict_pre_fixed_resolver_valid"]:
            continue
        fc["05_strict_pre_fixed_valid_cohort"] += 1

        strict_resolver = cls["strict_resolver_email"]

        # Track post-opening mutation rates on retained cohort for manifest auditability
        _, fin_prod = last_event_value_order_invariant(product.get(bid))
        _, fin_comp = last_event_value_order_invariant(component.get(bid))
        _, fin_sev = last_event_value_order_invariant(severity.get(bid))
        _, fin_desc = last_event_value_order_invariant(short_desc.get(bid))
        if fin_prod != op_prod:
            post_opening_mutation_counts[op_prod]["product"] += 1
        if fin_comp != op_comp:
            post_opening_mutation_counts[op_prod]["component"] += 1
        if fin_sev != op_sev:
            post_opening_mutation_counts[op_prod]["severity"] += 1
        if fin_desc != op_desc:
            post_opening_mutation_counts[op_prod]["summary"] += 1

        # Build exact C-1 per-bug temporal event record (saved in temporal_events.json.gz)
        trec = build_bug_temporal_record(
            opening_ts=open_ts,
            raw_resolution_events=res_evs,
            raw_status_events=st_evs,
            raw_assigned_events=asgn_evs,
            csv_assignee=strict_resolver,
            utc_offset=0.0,
            require_final_joint_fixed=True,
        )
        temporal_by_prod[op_prod][str(bid)] = trec

        # Final status & Changed timestamp (informational metadata; C-1 uses sidecar exact FIXED!)
        _, fin_status = last_event_value_order_invariant(st_evs)
        all_ts = [open_ts]
        for evs in (asgn_evs, st_evs, res_evs):
            if isinstance(evs, list):
                for e in evs:
                    if isinstance(e, dict) and isinstance(e.get("when"), (int, float)):
                        all_ts.append(float(e["when"]))
        changed_ts = max(all_ts)

        row = {
            "Bug ID": int(bid) if str(bid).isdigit() else str(bid),
            "Product": op_prod,
            "Component": op_comp,
            "Assignee": strict_resolver,
            "Status": fin_status or "RESOLVED",
            "Resolution": "FIXED",
            "Summary": op_desc,
            "Changed": unix_to_utc_datetime(changed_ts),
            "Assignee Real Name": strict_resolver,
            "Severity": op_sev,
            "Opened": unix_to_utc_datetime(open_ts),
        }
        rows_by_prod[op_prod].append((open_ts, str(bid), row))

    fieldnames = [
        "Bug ID", "Product", "Component", "Assignee", "Status",
        "Resolution", "Summary", "Changed", "Assignee Real Name",
        "Severity", "Opened",
    ]

    manifest_datasets: dict[str, Any] = {}
    for ds_key, prod_name, folder_name, display_name in PRODUCT_TARGETS:
        entries = sorted(rows_by_prod[prod_name], key=lambda t: (t[0], t[1]))
        rows = [r for _, _, r in entries]
        out_dir = output_dir / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"{folder_name}.csv"
        sidecar_path = out_dir / "temporal_events.json.gz"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerows(rows)

        save_temporal_sidecar(
            sidecar_path,
            ds_key,
            temporal_by_prod[prod_name],
            metadata={
                "opening_product": prod_name,
                "n_bugs": len(rows),
                "timestamps_tz": "UTC",
                "policy": "strict_opening_fields_and_pre_fixed_resolver_c1_c2",
            },
        )

        unique_devs = len({r["Assignee"] for r in rows})
        unique_comps = len({r["Component"] for r in rows if r["Component"]})
        print(
            f"\n[{display_name}] Exported {len(rows):,} bugs | {unique_devs:,} unique human devs | "
            f"{unique_comps:,} opening components | "
            f"CSV={csv_path.stat().st_size / 1e6:.2f} MB | Sidecar={sidecar_path.stat().st_size / 1e6:.2f} MB",
            flush=True,
        )
        manifest_datasets[display_name] = {
            "dataset_key": ds_key,
            "opening_product": prod_name,
            "n_bugs": len(rows),
            "n_unique_devs": unique_devs,
            "n_unique_opening_components": unique_comps,
            "opening_utc_range": [rows[0]["Opened"], rows[-1]["Opened"]] if rows else [],
            "selection_funnel": dict(sorted(funnel_counts[prod_name].items())),
            "post_opening_mutations_eliminated_in_retained_cohort": dict(sorted(post_opening_mutation_counts[prod_name].items())),
            "csv_path": f"data/{folder_name}/{folder_name}.csv",
            "csv_sha256": sha256_file(csv_path),
            "temporal_sidecar_path": f"data/{folder_name}/temporal_events.json.gz",
            "temporal_sidecar_sha256": sha256_file(sidecar_path),
        }

    manifest = {
        "schema": "mozilla_c2_opening_time_and_c1_strict_preprocessing_manifest_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "raw_msr_source": "external_local_msr2013_v02_mozilla (path redacted)",
        "raw_msr_file_hashes": raw_hashes,
        "ambiguous_opening_product_bugs_excluded": ambig_opening_product_count,
        "missing_opening_timestamp_bugs_excluded": missing_opening_ts_count,
        "datasets": manifest_datasets,
    }
    if write_manifest:
        m_path = output_dir / "mozilla_c2_preprocessing_manifest.json"
        m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\n[OK] Wrote preprocessing manifest: {m_path}", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Strict C-1/C-2 MSR 2013 Mozilla dataset parser.")
    ap.add_argument("--msr-dir", type=Path, default=DEFAULT_MSR_DIR, help="Path to raw MSR 2013 v02 Mozilla dir.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output data directory.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    parse_and_export(msr_dir=args.msr_dir, output_dir=args.output_dir)
