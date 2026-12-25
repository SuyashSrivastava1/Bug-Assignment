"""
experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py

Phase 1 — 100% Independent Discrepancy Reproduction Script.

Independently reproduces and cross-checks the Mozilla status-vs-resolution
discrepancy inventory (616 Mozilla Core bugs: 72 legacy Bugzilla 1.x REOPENED
without resolution clear, 470 delayed resolution clears, 38 post-FIXED NEW/ASSIGNED
without clear, 35 initial-FIXED-while-open migration bugs, and 1 unclosed final
status log Bug #8184) WITHOUT importing or reusing any helper functions from
`scripts/verify_scientific_integrity_audit.py`.

Strict safeguards:
- Strictly READ-ONLY toward all official repository artifacts (data/, results/,
  tables/, figures/, final_revised_submission/Main_Manuscript.pdf, models/).
- Requires `--msr-dir` explicitly (fails closed with exit code 1 if omitted or
  if any required raw MSR 2013 JSON file is missing/corrupt).
- Preserves strict timestamp boundaries (`when < query_ts`) and marks conflicting
  equal-timestamp histories as `"ambiguous"` independent of JSON array order.
- Never writes local machine paths or private raw records into outputs.

Usage:
    python experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py \
        --msr-dir msr2013-bug_dataset-master/msr2013-bug_dataset-master/data/v02/mozilla
"""

from __future__ import annotations

import argparse
import bisect
import datetime
import hashlib
import json
import math
import pickle
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import load_canonical_split

SCRIPT_VERSION = "1.0.0-independent-phase1"
REDACTED_MSR_LABEL = "external_local_msr2013_archive (path redacted)"

CLOSED_STATES = frozenset({"RESOLVED", "VERIFIED", "CLOSED"})
OPEN_STATES = frozenset({"UNCONFIRMED", "NEW", "ASSIGNED", "REOPENED"})
ALL_VALID_STATUSES = CLOSED_STATES | OPEN_STATES

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\+Users\\+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"/Users/[^/\s\"']+/"),
    re.compile(r"/home/[^/\s\"']+/"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_sha(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def check_privacy_clean(text: str) -> list[str]:
    hits: list[str] = []
    for pat in FORBIDDEN_PATH_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0))
    return sorted(set(hits))


def load_raw_msr_object(msr_dir: Path, filename: str) -> dict[str, Any]:
    fp = msr_dir / filename
    if not fp.exists() or not fp.is_file():
        raise FileNotFoundError(f"Required raw MSR 2013 file missing: {filename}")
    raw = json.loads(fp.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Raw MSR file {filename} is not a non-empty JSON object")
    first_val = next(iter(raw.values()))
    if not isinstance(first_val, dict):
        raise ValueError(f"Raw MSR file {filename} top-level payload is not a dict")
    return first_val


# ---------------------------------------------------------------------------
# Completely Independent Event-Driven Timeline State Machine
# ---------------------------------------------------------------------------

def validate_and_group_events_by_timestamp(
    raw_entries: Any,
    *,
    utc_offset: float,
    require_valid_status: bool,
) -> tuple[str, dict[float, list[str]]]:
    """
    Independently validate a raw MSR event list and group values by local timestamp.
    Does NOT rely on JSON array ordering: all values sharing a timestamp are
    collected together as an unordered multiset for exact tie analysis.

    Returns (flag, ts_to_values):
      - "ok"         : valid non-empty timeline
      - "missing"    : None or []
      - "incomplete" : missing 'when'/'what', None/non-finite timestamp, or empty status string
      - "malformed"  : wrong types or unrecognized status string
    """
    if raw_entries is None:
        return ("missing", {})
    if not isinstance(raw_entries, list):
        return ("malformed", {})
    if len(raw_entries) == 0:
        return ("missing", {})

    grouped: dict[float, list[str]] = defaultdict(list)
    for item in raw_entries:
        if not isinstance(item, dict):
            return ("malformed", {})
        if "when" not in item or "what" not in item:
            return ("incomplete", {})
        w = item["when"]
        val = item["what"]
        if w is None or val is None:
            return ("incomplete", {})
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            return ("malformed", {})
        ts = float(w)
        if not math.isfinite(ts):
            return ("incomplete", {})
        if not isinstance(val, str):
            return ("malformed", {})
        v_norm = val.strip().upper()
        if require_valid_status:
            if v_norm == "":
                return ("incomplete", {})
            if v_norm not in ALL_VALID_STATUSES:
                return ("malformed", {})
        grouped[ts + utc_offset].append(v_norm)
    return ("ok", dict(grouped))


def build_independent_piecewise_timeline(
    res_grouped: dict[float, list[str]],
    st_grouped: dict[float, list[str]],
) -> dict[str, Any]:
    """
    Reconstruct the joint state machine across every distinct event timestamp
    T_0 < T_1 < ... < T_{m-1}.

    Because strict isolation requires `when < query_ts`, the state established by
    events at timestamp T_k governs the half-open query interval `(T_k, T_{k+1}]`
    (with T_m = +inf).

    Returns:
      - segments: list of (t_start, t_end, res_state, st_state, res_only_elig, joint_elig)
      - discrepant_segments: subset where res_only_elig != joint_elig
      - res_tie_counts: (identical_ties, conflicting_ties)
      - st_tie_counts: (identical_ties, same_class_ties, conflicting_ties)
      - final_res_state, final_st_state (order-invariant)
    """
    res_ident_ties = res_conf_ties = 0
    for vals in res_grouped.values():
        if len(vals) > 1:
            if len(set(vals)) == 1:
                res_ident_ties += 1
            else:
                res_conf_ties += 1

    st_ident_ties = st_same_class_ties = st_conf_ties = 0
    for vals in st_grouped.values():
        if len(vals) > 1:
            u = set(vals)
            if len(u) == 1:
                st_ident_ties += 1
            elif u <= CLOSED_STATES or u <= OPEN_STATES:
                st_same_class_ties += 1
            else:
                st_conf_ties += 1

    all_ts = sorted(set(res_grouped.keys()) | set(st_grouped.keys()))
    cur_res = "NONE"       # "FIXED", "NON_FIXED", "AMBIGUOUS", "NONE"
    cur_st = "OPEN"        # "CLOSED", "OPEN", "AMBIGUOUS"
    cur_st_raw: set[str] = set()

    segments: list[tuple[float, float, str, str, str, str]] = []
    discrepant: list[tuple[float, float, str, str, set[str]]] = []

    for idx_t, t in enumerate(all_ts):
        if t in res_grouped:
            u_r = set(res_grouped[t])
            if len(u_r) > 1:
                cur_res = "AMBIGUOUS"
            elif next(iter(u_r)) == "FIXED":
                cur_res = "FIXED"
            else:
                cur_res = "NON_FIXED"

        if t in st_grouped:
            u_s = set(st_grouped[t])
            cur_st_raw = u_s
            if u_s <= CLOSED_STATES:
                cur_st = "CLOSED"
            elif u_s <= OPEN_STATES:
                cur_st = "OPEN"
            else:
                cur_st = "AMBIGUOUS"

        t_next = all_ts[idx_t + 1] if idx_t + 1 < len(all_ts) else float("inf")

        res_only_elig = (
            "ambiguous" if cur_res == "AMBIGUOUS"
            else ("fixed" if cur_res == "FIXED" else "not_fixed")
        )
        if cur_res == "AMBIGUOUS" or cur_st == "AMBIGUOUS":
            joint_elig = "ambiguous"
        elif cur_res == "FIXED" and cur_st == "CLOSED":
            joint_elig = "fixed"
        else:
            joint_elig = "not_fixed"

        segments.append((t, t_next, cur_res, cur_st, res_only_elig, joint_elig))
        if res_only_elig != joint_elig:
            discrepant.append((t, t_next, res_only_elig, joint_elig, set(cur_st_raw)))

    return {
        "segments": segments,
        "discrepant_segments": discrepant,
        "res_ties": (res_ident_ties, res_conf_ties),
        "st_ties": (st_ident_ties, st_same_class_ties, st_conf_ties),
        "final_res_state": cur_res,
        "final_st_state": cur_st,
        "final_st_raw": sorted(cur_st_raw),
    }


def eval_timeline_at_query(segments: list[tuple[float, float, str, str, str, str]], qts: float, *, joint: bool) -> str:
    """Evaluate independent piecewise timeline strictly at `when < qts` (interval t_start < qts <= t_end)."""
    if not segments:
        return "not_fixed"
    # Find rightmost segment with t_start < qts
    starts = [seg[0] for seg in segments]
    pos = bisect.bisect_left(starts, qts)
    if pos <= 0:
        return "not_fixed"
    seg = segments[pos - 1]
    return seg[5] if joint else seg[4]


def run_phase1_reproduction(msr_dir: Path, output_json: Path | None) -> dict[str, Any]:
    req_files = ["resolution.json", "bug_status.json", "reports.json", "assigned_to.json"]
    missing = [fn for fn in req_files if not (msr_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(f"Fail-closed: missing required raw MSR 2013 files in --msr-dir: {missing}")

    input_hashes: dict[str, dict[str, Any]] = {}
    for fn in req_files:
        p = msr_dir / fn
        input_hashes[f"msr_raw_{fn}"] = {
            "path": f"{REDACTED_MSR_LABEL}/{fn}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    res_raw = load_raw_msr_object(msr_dir, "resolution.json")
    st_raw = load_raw_msr_object(msr_dir, "bug_status.json")
    rep_raw = load_raw_msr_object(msr_dir, "reports.json")

    # Load verifier JSON solely for post-hoc independent cross-check comparison
    verifier_json_path = REPO_ROOT / "final_revised_submission/scientific_integrity_audit_validation.json"
    verifier_ref = json.loads(verifier_json_path.read_text(encoding="utf-8")) if verifier_json_path.exists() else None
    if verifier_json_path.exists():
        input_hashes["verifier_reference_json"] = {
            "path": "final_revised_submission/scientific_integrity_audit_validation.json",
            "size_bytes": verifier_json_path.stat().st_size,
            "sha256": sha256_file(verifier_json_path),
        }

    datasets_out: dict[str, Any] = {}
    cross_check_assertions: dict[str, bool] = {}

    for key in ["firefox", "core", "thunderbird"]:
        sp = load_canonical_split(key)
        csv_path = REPO_ROOT / sp["csv"]
        input_hashes[f"csv_{key}"] = {
            "path": sp["csv"],
            "size_bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
        }
        tr = sp["train_bugs"]
        te = sp["test_bugs"]
        res_map = sp["resolutions"]
        id_to_name = sp["id_to_name"]
        tr_cr = np.array([float(b.created_at) for b in tr], dtype=np.float64)

        first_rep = rep_raw.get(str(tr[0].id))
        if not isinstance(first_rep, dict) or first_rep.get("opening") is None:
            raise ValueError(f"Missing opening timestamp in reports.json for {sp['name']} bug {tr[0].id}")
        utc_offset = float(tr[0].created_at) - float(first_rep["opening"])

        res_flags = Counter()
        st_flags = Counter()
        res_ident_bugs = res_conf_bugs = 0
        st_ident_bugs = st_same_cls_bugs = st_conf_bugs = 0
        st_same_cls_ids: list[str] = []
        st_ident_ids: list[str] = []

        timelines: list[dict[str, Any] | None] = []
        # Five mutually exclusive category sets (store train indices)
        cat_sets: dict[str, set[int]] = {
            "1_legacy_reopened_without_res_clear": set(),
            "2_unclosed_final_bug_status_log": set(),
            "3_initial_res_fixed_while_open_migration": set(),
            "4_delayed_res_clear_after_open_status": set(),
            "5_post_fixed_new_or_assigned_without_res_clear": set(),
            "6_conflicting_equal_ts_ambiguous": set(),
        }
        all_discrepant_idxs: set[int] = set()
        legacy_72_records: list[dict[str, Any]] = []
        bug_8184_detail: dict[str, Any] | None = None

        for idx, b in enumerate(tr):
            bid = str(b.id)
            rf, rg = validate_and_group_events_by_timestamp(
                res_raw.get(bid), utc_offset=utc_offset, require_valid_status=False
            )
            sf, sg = validate_and_group_events_by_timestamp(
                st_raw.get(bid), utc_offset=utc_offset, require_valid_status=True
            )
            res_flags[rf] += 1
            st_flags[sf] += 1
            if rf != "ok" or sf != "ok":
                timelines.append(None)
                continue

            tl = build_independent_piecewise_timeline(rg, sg)
            timelines.append(tl)

            if tl["res_ties"][1] > 0:
                res_conf_bugs += 1
            elif tl["res_ties"][0] > 0:
                res_ident_bugs += 1

            if tl["st_ties"][2] > 0:
                st_conf_bugs += 1
            if tl["st_ties"][1] > 0:
                st_same_cls_bugs += 1
                st_same_cls_ids.append(bid)
            if tl["st_ties"][0] > 0:
                st_ident_bugs += 1
                st_ident_ids.append(bid)

            disc = tl["discrepant_segments"]
            if not disc:
                continue

            all_discrepant_idxs.add(idx)

            # Classify into exact mutually exclusive categories using independent event-map logic
            has_ambig = any(seg[3] == "ambiguous" for seg in disc)
            sorted_res_ts = sorted(rg.keys())
            first_res_vals = set(rg[sorted_res_ts[0]])
            fixed_ts_list = [t for t in sorted_res_ts if "FIXED" in rg[t]]
            first_fixed_t = fixed_ts_list[0] if fixed_ts_list else None
            has_non_fixed_res_after_first = bool(
                first_fixed_t is not None
                and any(t > first_fixed_t and any(v != "FIXED" for v in rg[t]) for t in sorted_res_ts)
            )
            has_reopened_status_after_first = bool(
                first_fixed_t is not None
                and any(t > first_fixed_t and "REOPENED" in sg[t] for t in sg.keys())
            )

            if has_ambig:
                cat_sets["6_conflicting_equal_ts_ambiguous"].add(idx)
            elif has_reopened_status_after_first and not has_non_fixed_res_after_first:
                cat_sets["1_legacy_reopened_without_res_clear"].add(idx)
                open_hrs = sum((seg[1] - seg[0]) / 3600.0 for seg in disc if math.isfinite(seg[1]))
                legacy_72_records.append({
                    "bug_id": int(bid),
                    "train_idx": idx,
                    "opened_utc": datetime.datetime.fromtimestamp(
                        tr_cr[idx] - utc_offset, datetime.timezone.utc
                    ).strftime("%Y-%m-%d"),
                    "discrepant_interval_count": len(disc),
                    "open_duration_hours": round(open_hrs, 2),
                    "final_status": tl["final_st_raw"][0] if tl["final_st_raw"] else "UNKNOWN",
                })
            elif tl["final_st_state"] == "OPEN":
                cat_sets["2_unclosed_final_bug_status_log"].add(idx)
                if bid == "8184":
                    last_st_t = max(sg.keys())
                    bug_8184_detail = {
                        "bug_id": 8184,
                        "train_idx": idx,
                        "resolver_id": res_map[b.id],
                        "resolver_name": id_to_name.get(res_map[b.id], str(res_map[b.id])),
                        "opened_utc": datetime.datetime.fromtimestamp(
                            tr_cr[idx] - utc_offset, datetime.timezone.utc
                        ).isoformat(),
                        "last_status_transition_utc": datetime.datetime.fromtimestamp(
                            last_st_t - utc_offset, datetime.timezone.utc
                        ).isoformat(),
                        "last_status_values": sg[last_st_t],
                        "reports_current_status": rep_raw[bid].get("current_status"),
                        "reports_current_resolution": rep_raw[bid].get("current_resolution"),
                        "resolution_event_count": sum(len(v) for v in rg.values()),
                        "bug_status_event_count": sum(len(v) for v in sg.values()),
                    }
            elif first_res_vals == {"FIXED"}:
                cat_sets["3_initial_res_fixed_while_open_migration"].add(idx)
            elif has_non_fixed_res_after_first:
                cat_sets["4_delayed_res_clear_after_open_status"].add(idx)
            else:
                cat_sets["5_post_fixed_new_or_assigned_without_res_clear"].add(idx)

        # Formally verify exhaustiveness & mutual exclusivity of the partition!
        cat_keys = list(cat_sets.keys())
        pairwise_overlaps = 0
        for i_c in range(len(cat_keys)):
            for j_c in range(i_c + 1, len(cat_keys)):
                pairwise_overlaps += len(cat_sets[cat_keys[i_c]] & cat_sets[cat_keys[j_c]])
        union_all_cats = set().union(*cat_sets.values())
        partition_exhaustive = (union_all_cats == all_discrepant_idxs)
        partition_disjoint = (pairwise_overlaps == 0)
        partition_sum_matches = (sum(len(s) for s in cat_sets.values()) == len(all_discrepant_idxs))

        # Quantify historical training, feature, and test impacts per subset
        def _measure_subset(sub_idxs: set[int]) -> dict[str, Any]:
            q_hit: set[int] = set()
            pair_cnt = 0
            dev_exp: set[tuple[int, Any]] = set()
            dev_comp: set[tuple[int, Any]] = set()
            dev_r30: set[tuple[int, Any]] = set()
            dev_r90: set[tuple[int, Any]] = set()
            bugs_ge1 = 0
            te_30 = te_90 = te_all = 0

            for idx_b in sorted(sub_idxs):
                tl = timelines[idx_b]
                assert tl is not None
                h_cr = tr_cr[idx_b]
                h_mod = tr[idx_b].module
                did = res_map[tr[idx_b].id]
                bug_hit = False
                for (t_s, t_e, _, _, _) in tl["discrepant_segments"]:
                    lo_i = bisect.bisect_right(tr_cr, max(h_cr, t_s))
                    hi_i = len(tr) if not math.isfinite(t_e) else bisect.bisect_right(tr_cr, t_e)
                    for qi in range(lo_i, hi_i):
                        if qi == idx_b:
                            continue
                        tq = tr_cr[qi]
                        r_st = eval_timeline_at_query(tl["segments"], tq, joint=False)
                        j_st = eval_timeline_at_query(tl["segments"], tq, joint=True)
                        if r_st == j_st:
                            continue
                        bug_hit = True
                        pair_cnt += 1
                        q_hit.add(qi)
                        dev_exp.add((qi, did))
                        if tr[qi].module == h_mod:
                            dev_comp.add((qi, did))
                        if h_cr >= tq - 30.0 * 86400.0:
                            dev_r30.add((qi, did))
                        if h_cr >= tq - 90.0 * 86400.0:
                            dev_r90.add((qi, did))
                if bug_hit:
                    bugs_ge1 += 1
                for tb in te:
                    tq = float(tb.created_at)
                    if h_cr >= tq:
                        continue
                    if eval_timeline_at_query(tl["segments"], tq, joint=False) != eval_timeline_at_query(tl["segments"], tq, joint=True):
                        te_all += 1
                        if h_cr >= tq - 30.0 * 86400.0:
                            te_30 += 1
                        if h_cr >= tq - 90.0 * 86400.0:
                            te_90 += 1

            return {
                "bug_count": len(sub_idxs),
                "bugs_overlapping_ge1_train_query": bugs_ge1,
                "affected_train_queries_count": len(q_hit),
                "affected_train_queries_pct": round(len(q_hit) / max(len(tr), 1) * 100.0, 2),
                "affected_train_query_prior_bug_pairs": pair_cnt,
                "affected_dev_experience_query_dev_pairs": len(dev_exp),
                "affected_dev_same_component_query_dev_pairs": len(dev_comp),
                "affected_dev_recency_30d_query_dev_pairs": len(dev_r30),
                "affected_dev_recency_90d_query_dev_pairs": len(dev_r90),
                "test_200_prior_30d_changed_pairs": te_30,
                "test_200_prior_90d_changed_pairs": te_90,
                "test_200_all_prior_changed_pairs": te_all,
            }

        finite_idxs = all_discrepant_idxs - cat_sets["2_unclosed_final_bug_status_log"]
        subset_impacts = {
            "all_discrepant_bugs_combined": _measure_subset(all_discrepant_idxs),
            "all_finite_interval_discrepant_bugs_excl_unclosed_tail": _measure_subset(finite_idxs),
            "legacy_reopened_without_res_clear_only": _measure_subset(cat_sets["1_legacy_reopened_without_res_clear"]),
            "unclosed_final_status_bugs_only": _measure_subset(cat_sets["2_unclosed_final_bug_status_log"]),
        }

        # Independent Stage-1 Top-20 & LTRDataBuilder candidate-feature check (read-only cache if present)
        hist_stage1_out: dict[str, Any] = {"status": "not_applicable_zero_discrepant_bugs"}
        if all_discrepant_idxs:
            cache_p = REPO_ROOT / "models" / f"embeddings_cache_{len(tr)}_{sp['data_hash']}.pkl"
            if cache_p.exists():
                with open(cache_p, "rb") as f:
                    cd = pickle.load(f)
                H_dense = cd["dense"].astype(np.float32, copy=False)
                H_dense_norm = H_dense / np.maximum(np.linalg.norm(H_dense, axis=1, keepdims=True), 1e-9)
                H_sparse = cd["sparse"]

                aff_q_fin: dict[int, set[int]] = defaultdict(set)
                aff_q_72: dict[int, set[int]] = defaultdict(set)
                aff_dev_fin: dict[int, set[Any]] = defaultdict(set)
                aff_dev_72: dict[int, set[Any]] = defaultdict(set)
                for idx_b in sorted(finite_idxs):
                    tl = timelines[idx_b]
                    assert tl is not None
                    did_b = res_map[tr[idx_b].id]
                    for (t_s, t_e, _, _, _) in tl["discrepant_segments"]:
                        lo_i = bisect.bisect_right(tr_cr, max(tr_cr[idx_b], t_s))
                        hi_i = len(tr) if not math.isfinite(t_e) else bisect.bisect_right(tr_cr, t_e)
                        for qi in range(lo_i, hi_i):
                            if qi == idx_b:
                                continue
                            aff_q_fin[qi].add(idx_b)
                            aff_dev_fin[qi].add(did_b)
                            if idx_b in cat_sets["1_legacy_reopened_without_res_clear"]:
                                aff_q_72[qi].add(idx_b)
                                aff_dev_72[qi].add(did_b)

                q_list = sorted(aff_q_fin.keys())
                max_q = max(q_list) + 1
                k_eff = min(20, max_q)
                pub_slots_fin = pub_q_fin = pub_slots_72 = pub_q_72 = 0
                filt_pool_fin = filt_pool_72 = 0
                ltr_groups_win = 0
                ltr_t20_fin = ltr_sole_fin = ltr_t20_72 = ltr_sole_72 = 0
                ltr_df_g_fin = ltr_df_r_fin = ltr_df_g_72 = ltr_df_r_72 = 0

                for b0 in range(0, len(q_list), 256):
                    bq = q_list[b0:b0 + 256]
                    sb = 0.5 * (H_dense_norm[bq] @ H_dense_norm[:max_q].T) + 0.5 * (H_sparse[bq] @ H_sparse[:max_q].T).toarray().astype(np.float32)
                    for off, qi in enumerate(bq):
                        tq = tr_cr[qi]
                        actual = res_map[tr[qi].id]
                        rs = sb[off].copy()
                        rs[tr_cr[:max_q] >= tq] = -1.0
                        rs[qi] = -1.0
                        tk = [int(j) for j in np.argsort(rs)[-k_eff:][::-1] if rs[j] >= 0]
                        cands = {res_map[tr[j].id] for j in tk}
                        af = aff_q_fin[qi]
                        a72 = aff_q_72.get(qi, set())
                        hf = [j for j in tk if j in af]
                        h72 = [j for j in tk if j in a72]
                        if hf:
                            pub_slots_fin += len(hf)
                            pub_q_fin += 1
                        if h72:
                            pub_slots_72 += len(h72)
                            pub_q_72 += 1

                        # Filtered res_only vs joint
                        m_ro = np.array([
                            (tr_cr[j] >= tq) or (timelines[j] is None)
                            or (eval_timeline_at_query(timelines[j]["segments"], tq, joint=False) != "fixed")
                            for j in range(max_q)
                        ], dtype=bool)
                        sr = sb[off].copy()
                        sr[m_ro] = -1.0
                        sr[qi] = -1.0
                        tk_r = [int(j) for j in np.argsort(sr)[-k_eff:][::-1] if sr[j] >= 0]
                        if any(j in af for j in tk_r):
                            sj = sr.copy()
                            for j in af:
                                if j < max_q:
                                    sj[j] = -1.0
                            tk_j = [int(j) for j in np.argsort(sj)[-k_eff:][::-1] if sj[j] >= 0]
                            cr_set = {res_map[tr[j].id] for j in tk_r}
                            if cr_set != {res_map[tr[j].id] for j in tk_j}:
                                filt_pool_fin += 1
                            if a72 and any(j in a72 for j in tk_r):
                                sj72 = sr.copy()
                                for j in a72:
                                    if j < max_q:
                                        sj72[j] = -1.0
                                tk_j72 = [int(j) for j in np.argsort(sj72)[-k_eff:][::-1] if sj72[j] >= 0]
                                if cr_set != {res_map[tr[j].id] for j in tk_j72}:
                                    filt_pool_72 += 1

                        if actual in cands:
                            ltr_groups_win += 1
                            if hf:
                                ltr_t20_fin += 1
                                if actual not in {res_map[tr[j].id] for j in tk if j not in af}:
                                    ltr_sole_fin += 1
                            if h72:
                                ltr_t20_72 += 1
                                if actual not in {res_map[tr[j].id] for j in tk if j not in a72}:
                                    ltr_sole_72 += 1
                            df_i = cands & aff_dev_fin[qi]
                            if df_i:
                                ltr_df_g_fin += 1
                                ltr_df_r_fin += len(df_i)
                            d72_i = cands & aff_dev_72.get(qi, set())
                            if d72_i:
                                ltr_df_g_72 += 1
                                ltr_df_r_72 += len(d72_i)

                # Unclosed tail Bug #8184 Stage-1 check
                tail_s1: dict[str, Any] = {}
                for t_idx in sorted(cat_sets["2_unclosed_final_bug_status_log"]):
                    t_bid = str(tr[t_idx].id)
                    t_did = res_map[tr[t_idx].id]
                    tl = timelines[t_idx]
                    assert tl is not None
                    t_start_open = tl["discrepant_segments"][-1][0]
                    lo_t = bisect.bisect_right(tr_cr, max(tr_cr[t_idx], t_start_open))
                    b_pub = b_ltr = d_pub = d_ltr = 0
                    for sb0 in range(lo_t, len(tr), 512):
                        sb1 = min(len(tr), sb0 + 512)
                        smat = 0.5 * (H_dense_norm[sb0:sb1] @ H_dense_norm.T) + 0.5 * (H_sparse[sb0:sb1] @ H_sparse.T).toarray().astype(np.float32)
                        for off, qi in enumerate(range(sb0, sb1)):
                            sr = smat[off]
                            sr[tr_cr >= tr_cr[qi]] = -1.0
                            sr[qi] = -1.0
                            kt = min(20, len(tr))
                            part = np.argpartition(sr, -kt)[-kt:]
                            tk = [int(j) for j in part if sr[j] >= 0]
                            cands = {res_map[tr[j].id] for j in tk}
                            in_ltr = res_map[tr[qi].id] in cands
                            if t_idx in tk:
                                b_pub += 1
                                if in_ltr:
                                    b_ltr += 1
                            if t_did in cands:
                                d_pub += 1
                                if in_ltr:
                                    d_ltr += 1
                    tail_s1[t_bid] = {
                        "subsequent_train_queries": len(tr) - lo_t,
                        "bug_in_published_top20_queries": b_pub,
                        "bug_in_ltr_training_groups": b_ltr,
                        "resolver_in_published_top20_queries": d_pub,
                        "resolver_in_ltr_training_groups": d_ltr,
                    }

                hist_stage1_out = {
                    "status": "verified_read_only",
                    "overlapping_train_queries": len(q_list),
                    "actual_ltr_groups_in_overlapping_window": ltr_groups_win,
                    "all_finite_interval_bugs": {
                        "published_top20_slots_hitting_affected_bugs": pub_slots_fin,
                        "published_top20_queries_hitting_affected_bugs": pub_q_fin,
                        "filtered_asof_top20_candidate_pool_changed_queries": filt_pool_fin,
                        "ltr_training_groups_top20_hit": ltr_t20_fin,
                        "ltr_training_groups_actual_dev_sole_top20_support": ltr_sole_fin,
                        "ltr_training_groups_candidate_dev_feature_changed": ltr_df_g_fin,
                        "ltr_training_candidate_rows_feature_changed": ltr_df_r_fin,
                    },
                    "legacy_reopened_without_res_clear_only": {
                        "published_top20_slots_hitting_affected_bugs": pub_slots_72,
                        "published_top20_queries_hitting_affected_bugs": pub_q_72,
                        "filtered_asof_top20_candidate_pool_changed_queries": filt_pool_72,
                        "ltr_training_groups_top20_hit": ltr_t20_72,
                        "ltr_training_groups_actual_dev_sole_top20_support": ltr_sole_72,
                        "ltr_training_groups_candidate_dev_feature_changed": ltr_df_g_72,
                        "ltr_training_candidate_rows_feature_changed": ltr_df_r_72,
                    },
                    "unclosed_final_status_tail_bugs": tail_s1,
                }
            else:
                hist_stage1_out = {"status": "unavailable_no_readonly_embedding_cache"}

        ds_name = sp["name"]
        datasets_out[ds_name] = {
            "n_train_bugs": len(tr),
            "n_test_bugs": len(te),
            "utc_to_csv_offset_seconds": utc_offset,
            "resolution_parse_flags": dict(res_flags),
            "bug_status_parse_flags": dict(st_flags),
            "same_ts_ties": {
                "resolution_identical_bugs": res_ident_bugs,
                "resolution_conflicting_bugs": res_conf_bugs,
                "status_identical_bugs": st_ident_bugs,
                "status_identical_bug_ids": sorted(st_ident_ids),
                "status_same_class_open_bugs": st_same_cls_bugs,
                "status_same_class_open_bug_ids": sorted(st_same_cls_ids),
                "status_conflicting_closed_vs_open_bugs": st_conf_bugs,
            },
            "discrepancy_partition": {
                "total_discrepant_bugs": len(all_discrepant_idxs),
                "exhaustive": partition_exhaustive,
                "mutually_exclusive_zero_pairwise_overlaps": partition_disjoint,
                "sum_matches_total": partition_sum_matches,
                "counts": {k: len(v) for k, v in cat_sets.items()},
            },
            "legacy_72_reopened_without_clear_bug_ids": sorted(r["bug_id"] for r in legacy_72_records),
            "legacy_72_summary": {
                "count": len(legacy_72_records),
                "opened_utc_range": (
                    [min(r["opened_utc"] for r in legacy_72_records), max(r["opened_utc"] for r in legacy_72_records)]
                    if legacy_72_records else []
                ),
                "open_duration_hours_median": round(float(np.median([r["open_duration_hours"] for r in legacy_72_records])), 2) if legacy_72_records else 0.0,
                "open_duration_hours_max": round(float(np.max([r["open_duration_hours"] for r in legacy_72_records])), 2) if legacy_72_records else 0.0,
                "final_status_counts": dict(sorted(Counter(r["final_status"] for r in legacy_72_records).items())),
            },
            "bug_8184_detail": bug_8184_detail,
            "historical_training_and_feature_impacts": subset_impacts,
            "historical_stage1_and_ltr_impacts": hist_stage1_out,
        }

        # Independent cross-check against verifier v2.3.0 JSON
        if verifier_ref is not None:
            v_c1 = verifier_ref["findings"]["C-1"]
            v_ds = v_c1["msr2013_exact_fixed_and_assignee_leakage"]["datasets"][ds_name]
            v_disc = v_ds["joint_status_resolution_discrepancy_inventory"]
            v_hist = v_ds["historical_training_and_feature_impact_joint_vs_res_only"]

            cross_check_assertions[f"{key}_total_discrepant_exact_match"] = (
                len(all_discrepant_idxs) == v_disc["total_bugs_ever_fixed_while_status_open"]
            )
            cross_check_assertions[f"{key}_partition_exhaustive_and_disjoint"] = (
                partition_exhaustive and partition_disjoint and partition_sum_matches
            )
            cross_check_assertions[f"{key}_legacy_72_bug_ids_exact_match"] = (
                datasets_out[ds_name]["legacy_72_reopened_without_clear_bug_ids"]
                == v_disc["legacy_reopened_without_res_clear_bug_ids"]
            )
            for sub_k in [
                "all_discrepant_bugs_combined",
                "all_finite_interval_discrepant_bugs_excl_unclosed_tail",
                "legacy_reopened_without_res_clear_only",
                "unclosed_final_status_bugs_only",
            ]:
                for metric_k in [
                    "bug_count",
                    "bugs_overlapping_ge1_train_query",
                    "affected_train_queries_count",
                    "affected_train_query_prior_bug_pairs",
                    "affected_dev_experience_query_dev_pairs",
                    "affected_dev_same_component_query_dev_pairs",
                    "affected_dev_recency_30d_query_dev_pairs",
                    "affected_dev_recency_90d_query_dev_pairs",
                    "test_200_prior_30d_changed_pairs",
                    "test_200_prior_90d_changed_pairs",
                    "test_200_all_prior_changed_pairs",
                ]:
                    cross_check_assertions[f"{key}_{sub_k}_{metric_k}_exact_match"] = (
                        subset_impacts[sub_k][metric_k] == v_hist[sub_k][metric_k]
                    )

            if key == "core" and hist_stage1_out.get("status") == "verified_read_only":
                v_s1 = v_c1["stage1_top20_recall_impact"]["datasets"][ds_name]["historical_train_stage1_joint_vs_res_only"]
                cross_check_assertions["core_hist_stage1_finite_exact_match"] = (
                    hist_stage1_out["all_finite_interval_bugs"]
                    == v_s1["finite_interval_discrepancy_window"]["all_finite_interval_bugs"]
                )
                cross_check_assertions["core_hist_stage1_legacy72_exact_match"] = (
                    hist_stage1_out["legacy_reopened_without_res_clear_only"]
                    == v_s1["finite_interval_discrepancy_window"]["legacy_reopened_without_res_clear_only"]
                )
                cross_check_assertions["core_hist_stage1_bug8184_exact_match"] = (
                    hist_stage1_out["unclosed_final_status_tail_bugs"]
                    == v_s1["unclosed_final_status_tail_bugs"]
                )

    all_passed = bool(cross_check_assertions) and all(cross_check_assertions.values())
    failed = [k for k, v in cross_check_assertions.items() if not v]

    result = {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py",
            "script_version": SCRIPT_VERSION,
            "script_sha256": sha256_file(Path(__file__)),
            "repo_head_sha": git_head_sha(REPO_ROOT),
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "msr_archive_label": REDACTED_MSR_LABEL,
            "independent_from_verifier_helpers": True,
        },
        "input_hashes": input_hashes,
        "cross_check_vs_verifier_v2_3_0": {
            "all_assertions_passed": all_passed,
            "passed_count": sum(1 for v in cross_check_assertions.values() if v),
            "total_count": len(cross_check_assertions),
            "failed_assertions": failed,
        },
        "datasets": datasets_out,
    }

    serialized = json.dumps(result, indent=2)
    leaks = check_privacy_clean(serialized)
    if leaks:
        raise RuntimeError(f"Privacy violation detected in Phase 1 output: {leaks}")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(serialized + "\n", encoding="utf-8")

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 Independent Discrepancy Reproduction")
    parser.add_argument(
        "--msr-dir",
        type=Path,
        required=True,
        help="Explicit local path to MSR 2013 raw Mozilla JSON directory (fail-closed if missing).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(__file__).resolve().parent / "phase1_independent_reproduction.json",
        help="Output JSON path (redacted, zero local paths).",
    )
    args = parser.parse_args(argv)
    res = run_phase1_reproduction(args.msr_dir, args.output_json)
    cc = res["cross_check_vs_verifier_v2_3_0"]
    print(f"[Phase 1] Cross-check vs verifier v2.3.0: {cc['passed_count']}/{cc['total_count']} PASSED (all_ok={cc['all_assertions_passed']})")
    if not cc["all_assertions_passed"]:
        print(f"[Phase 1 FAIL] Failed assertions: {cc['failed_assertions']}", file=sys.stderr)
        return 1
    core = res["datasets"]["Mozilla Core"]
    print(f"[Phase 1] Core partition: {core['discrepancy_partition']}")
    print(f"[Phase 1] Saved -> {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
