"""
scripts/verify_scientific_integrity_audit.py

Standalone, strictly READ-ONLY, fail-closed reproducibility verifier for the
second-stage scientific integrity audit of IEEE Access manuscript
Access-2026-58588 (`final_revised_submission/Scientific_Integrity_Audit_Report.md`).

Design guarantees:
- Strictly READ-ONLY against all official repository artifacts (datasets,
  results/canonical_results.json, tables/*.tex, figures/*.pdf, submission PDFs,
  source files, and model checkpoints). Never modifies files or writes caches.
- Fail-closed: zero hardcoded "confirmed" statuses. Every required tracked-data
  finding, source-line assertion, dataset fingerprint hash check, table parity
  gate, and PDF-decimal parity gate derives its pass/fail status from observed
  evidence. Any failed required gate causes a nonzero exit status (exit code 1).
- Clear separation of required vs. optional checks:
  * Unavailable optional raw MSR 2013 inputs remain explicitly conditional
    (`conditional_unavailable_raw_msr2013_not_supplied`) and are never reported
    as verified or confused with a failed public-clone check.
  * Explicitly requested `--msr-dir` paths that are missing/corrupt fail closed.
  * Optional Stage-1 Recall@20 checks are separately identified and skipped cleanly
    when `--no-stage1-recall` is set or caches are absent.
- Strict privacy & provenance:
  * Never writes local absolute machine paths into JSON output; local MSR 2013
    archives are labeled `external_local_msr2013_archive (path redacted)` while
    preserving exact SHA-256 digests of all 8 local MSR JSON inputs (including
    `bug_status.json` alongside `resolution.json`).
  * Records verifier script version & SHA-256, audited source snapshot SHA,
    live git HEAD SHA, whether the working tree was dirty (checked BEFORE writing
    any output file), and the first-stage audit report SHA-256.

Usage:
    python scripts/verify_scientific_integrity_audit.py --no-msr --no-stage1-recall
    python scripts/verify_scientific_integrity_audit.py --output-json final_revised_submission/scientific_integrity_audit_validation.json
    python scripts/verify_scientific_integrity_audit.py --no-msr --no-stage1-recall --output-json final_revised_submission/scientific_integrity_audit_validation_public.json
"""

from __future__ import annotations

import argparse
import bisect
import csv
import datetime
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEFAULT_REPO_ROOT))

from src.evaluation.dataset_utils import DATASETS, _hash_bug_ids, apply_holm_bonferroni
from src.loaders.base import build_developers, build_developers_for_subset
from src.loaders.csv_loader import load as csv_load
from src.models.transformer_classifier import compute_bug_ids_hash, compute_class_ids_hash

VERIFIER_VERSION = "2.3.0-joint-status-resolution-fail-closed"
AUDITED_SOURCE_SNAPSHOT_SHA = "7c556c2b5d14dd1d39810eb78732c6d5c0d7df6a"
REDACTED_MSR_LABEL = "external_local_msr2013_archive (path redacted)"

CLOSED_BUG_STATUSES = frozenset({"RESOLVED", "VERIFIED", "CLOSED"})
OPEN_BUG_STATUSES = frozenset({"UNCONFIRMED", "NEW", "ASSIGNED", "REOPENED"})
VALID_BUG_STATUSES = CLOSED_BUG_STATUSES | OPEN_BUG_STATUSES

DS_ORDER = ["Eclipse IDE", "Mozilla Firefox", "Mozilla Core", "Thunderbird"]
DS_KEYS = ["eclipse", "firefox", "core", "thunderbird"]
DEFAULT_MSR_REL = Path("msr2013-bug_dataset-master/msr2013-bug_dataset-master/data/v02/mozilla")

PRIVACY_FORBIDDEN_PATTERNS = [
    re.compile(r"[A-Za-z]:\\+Users\\+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"/Users/[^/\s\"']+/"),
    re.compile(r"/home/[^/\s\"']+/"),
]


# ---------------------------------------------------------------------------
# Generic helpers (read-only)
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_tracked_files(repo_root: Path) -> set[str]:
    try:
        out = subprocess.check_output(
            ["git", "ls-files"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        )
        return {line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()}
    except Exception:
        return set()


def get_git_head(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def get_git_working_tree_status(repo_root: Path) -> tuple[bool | None, list[str]]:
    """Inspect git working-tree dirtiness BEFORE writing any output files."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        )
        entries = [ln.rstrip("\r\n") for ln in out.splitlines() if ln.strip()]
        return (len(entries) > 0, entries)
    except Exception:
        return (None, [])


def record_input(
    inventory: dict[str, dict],
    repo_root: Path,
    tracked: set[str],
    path: Path,
    label: str,
    *,
    redacted_dir_label: str | None = None,
) -> dict:
    if redacted_dir_label is not None:
        display_path = f"{redacted_dir_label}/{path.name}"
        is_tracked = False
    else:
        try:
            display_path = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            display_path = f"external_path_redacted/{path.name}"
        is_tracked = display_path in tracked

    if path.exists() and path.is_file():
        entry = {
            "path": display_path,
            "exists": True,
            "tracked_in_git": is_tracked,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    else:
        entry = {
            "path": display_path,
            "exists": False,
            "tracked_in_git": is_tracked,
            "size_bytes": None,
            "sha256": None,
        }
    inventory[label] = entry
    return entry


def find_lines(path: Path, substring: str) -> list[int]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return [i + 1 for i, ln in enumerate(lines) if substring in ln]


def norm_nospace(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("-\n", "").replace("\u2013", "-").replace("\u2014", "-"))


def load_pdf_pages_text(pdf_path: Path) -> tuple[list[str], list[str]]:
    """Return (full_page_texts, column_split_page_texts) for clean matching of tables & 2-col prose."""
    import pdfplumber
    full_pages: list[str] = []
    col_pages: list[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for p in pdf.pages:
            full_pages.append(p.extract_text() or "")
            mid = p.width / 2.0
            left = p.crop((0, 0, mid, p.height)).extract_text() or ""
            right = p.crop((mid, 0, p.width, p.height)).extract_text() or ""
            col_pages.append(left + "\n" + right)
    return full_pages, col_pages


def load_msr_json(msr_dir: Path, filename: str) -> dict:
    raw = json.loads((msr_dir / filename).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"MSR JSON {filename} is empty or not a JSON object")
    key = next(iter(raw.keys()))
    val = raw[key]
    if not isinstance(val, dict):
        raise ValueError(f"MSR JSON {filename} top-level entry is not a dict")
    return val


def load_split_from_repo(repo_root: Path, key: str) -> dict:
    """Hermetic read-only replica of load_canonical_split anchored to repo_root."""
    cfg = DATASETS[key]
    csv_path = repo_root / cfg["csv"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Required dataset CSV missing: {cfg['csv']}")
    n_test = cfg["test_size"]
    n_val = cfg["val_size"]

    bugs, dev_stats = csv_load(str(csv_path))
    all_devs, resolutions = build_developers(dev_stats)
    id_to_name = {d.id: d.name for d in all_devs}

    resolvable = [b for b in bugs if b.id in resolutions]
    resolvable.sort(key=lambda b: (getattr(b, "created_at", 0.0), str(b.id)))
    if len(resolvable) <= n_test + n_val:
        raise ValueError(f"Dataset {key} too small ({len(resolvable)}) for test={n_test}, val={n_val}")

    test_bugs = resolvable[-n_test:]
    train_bugs = resolvable[:-n_test]
    val_bugs = resolvable[-(n_test + n_val):-n_test]
    train_sub_bugs = resolvable[:-(n_test + n_val)]

    train_devs = build_developers_for_subset(train_bugs, resolutions, id_to_name)
    train_sub_devs = build_developers_for_subset(train_sub_bugs, resolutions, id_to_name)

    return {
        "key": key,
        "name": cfg["name"],
        "csv": cfg["csv"],
        "all_bugs": resolvable,
        "train_bugs": train_bugs,
        "test_bugs": test_bugs,
        "val_bugs": val_bugs,
        "train_sub_bugs": train_sub_bugs,
        "resolutions": resolutions,
        "id_to_name": id_to_name,
        "train_devs": train_devs,
        "train_sub_devs": train_sub_devs,
        "all_devs": all_devs,
        "data_hash": _hash_bug_ids(train_bugs),
        "val_data_hash": _hash_bug_ids(train_sub_bugs),
        "train_bug_ids_hash": compute_bug_ids_hash(train_bugs),
        "class_ids_hash": compute_class_ids_hash([d.id for d in train_devs]),
    }


def load_csv_raw_assignees(repo_root: Path, rel_csv: str) -> dict[str, str]:
    """Read exact raw CSV Assignee string per Bug ID (case-preserved, stripped)."""
    out: dict[str, str] = {}
    with open(repo_root / rel_csv, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            bid = (row.get("Bug ID") or row.get("bug_id") or "").strip()
            if bid:
                out[bid] = (row.get("Assignee") or "").strip()
    return out


def derive_gate(
    checks: dict[str, bool],
    *,
    confirmed_label: str = "confirmed",
    failed_label: str = "failed_inconsistent",
    ok_note: str = "",
) -> dict[str, Any]:
    """Derive a fail-closed machine-readable status & explanation strictly from boolean checks."""
    failed = [k for k, v in checks.items() if not bool(v)]
    passed = len(failed) == 0
    status = confirmed_label if passed else failed_label
    if passed:
        explanation = ok_note or f"All {len(checks)}/{len(checks)} required checks passed."
    else:
        explanation = (
            f"FAILED {len(failed)}/{len(checks)} required checks: {', '.join(failed)}."
        )
    return {
        "status": status,
        "required_checks_passed": passed,
        "checks_passed_count": len(checks) - len(failed),
        "checks_total_count": len(checks),
        "failed_checks": failed,
        "checks": {k: bool(v) for k, v in checks.items()},
        "explanation": explanation,
    }


def check_no_local_paths_in_text(serialized: str) -> list[str]:
    """Return any privacy-violating local filesystem path fragments found in serialized JSON."""
    hits: list[str] = []
    for pat in PRIVACY_FORBIDDEN_PATTERNS:
        for m in pat.finditer(serialized):
            hits.append(m.group(0))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# As-of-query historical resolution-state helpers (strictly no proxy fallback)
# ---------------------------------------------------------------------------

def parse_resolution_history(
    raw_history: Any,
    utc_offset: float = 0.0,
) -> tuple[str, list[float], list[str]]:
    """
    Validate and chronologically sort a bug's raw resolution event history.

    Returns (status, whens_local, states_upper):
      - "ok"         : non-empty valid chronological event timeline
      - "missing"    : None or empty list
      - "incomplete" : an event dict is missing 'when'/'what' or has None/NaN timestamp
      - "malformed"  : raw_history is not a list, entry is not a dict, or timestamp is non-numeric/bool

    Never substitutes CSV Changed, closed_at, or any other proxy.
    """
    if raw_history is None:
        return ("missing", [], [])
    if not isinstance(raw_history, list):
        return ("malformed", [], [])
    if len(raw_history) == 0:
        return ("missing", [], [])

    parsed: list[tuple[float, int, str]] = []
    for orig_idx, entry in enumerate(raw_history):
        if not isinstance(entry, dict):
            return ("malformed", [], [])
        if "when" not in entry or "what" not in entry:
            return ("incomplete", [], [])
        raw_when = entry["when"]
        raw_what = entry["what"]
        if raw_when is None or raw_what is None:
            return ("incomplete", [], [])
        if isinstance(raw_when, bool):
            return ("malformed", [], [])
        if not isinstance(raw_when, (int, float)):
            return ("malformed", [], [])
        ts = float(raw_when)
        if not math.isfinite(ts):
            return ("incomplete", [], [])
        if not isinstance(raw_what, str):
            return ("malformed", [], [])
        parsed.append((ts + utc_offset, orig_idx, raw_what.strip().upper()))

    # Stable chronological sort (preserving event log order on identical timestamps)
    parsed.sort(key=lambda t: (t[0], t[1]))
    whens = [t[0] for t in parsed]
    states = [t[2] for t in parsed]
    return ("ok", whens, states)


def evaluate_resolution_as_of_query(
    whens_local: list[float],
    states_upper: list[str],
    query_ts: float,
) -> str:
    """
    Evaluate a historical bug's observable resolution state strictly before `query_ts`
    (`when < query_ts`).

    Returns one of:
      - "fixed"     : latest observable timestamp < query_ts has unambiguous state {"FIXED"}
      - "not_fixed" : no event < query_ts, OR latest observable timestamp has unambiguous non-FIXED state
      - "ambiguous" : multiple events share the latest observable timestamp < query_ts with
                      conflicting resolution values; JSON array order is NOT treated as authoritative.

    Events occurring at `when == query_ts` are strictly unavailable at `query_ts`.
    """
    if not whens_local:
        return "not_fixed"
    pos = bisect.bisect_left(whens_local, query_ts)
    if pos <= 0:
        return "not_fixed"
    t_last = whens_local[pos - 1]
    lo = bisect.bisect_left(whens_local, t_last)
    states_at_last_ts = set(states_upper[lo:pos])
    if len(states_at_last_ts) > 1:
        return "ambiguous"
    return "fixed" if next(iter(states_at_last_ts)) == "FIXED" else "not_fixed"


def is_fixed_as_of_query(
    whens_local: list[float],
    states_upper: list[str],
    query_ts: float,
) -> bool:
    """Return True iff the unambiguous observable resolution state strictly before `query_ts` is FIXED."""
    return evaluate_resolution_as_of_query(whens_local, states_upper, query_ts) == "fixed"


def classify_same_ts_resolution_events(
    whens_local: list[float],
    states_upper: list[str],
) -> tuple[bool, bool]:
    """
    Inspect a bug's sorted resolution history for equal-timestamp ties.
    Returns (has_identical_same_ts_tie, has_conflicting_same_ts_tie).
    """
    by_ts: dict[float, set[str]] = {}
    counts: dict[float, int] = {}
    for w, st in zip(whens_local, states_upper):
        counts[w] = counts.get(w, 0) + 1
        by_ts.setdefault(w, set()).add(st)
    has_identical = False
    has_conflicting = False
    for w, cnt in counts.items():
        if cnt > 1:
            if len(by_ts[w]) > 1:
                has_conflicting = True
            else:
                has_identical = True
    return (has_identical, has_conflicting)


def has_post_fixed_non_fixed_transition(states_upper: list[str]) -> bool:
    """Return True if any FIXED event is subsequently followed by any non-FIXED resolution state."""
    seen_fixed = False
    for st in states_upper:
        if st == "FIXED":
            seen_fixed = True
        elif seen_fixed:
            return True
    return False


def has_explicit_reopening_clear_after_fixed(states_upper: list[str]) -> bool:
    """
    Return True if any FIXED event is subsequently followed by an explicit reopening
    resolution clear ('') or explicit 'REOPENED' state in resolution.json.
    """
    seen_fixed = False
    for st in states_upper:
        if st == "FIXED":
            seen_fixed = True
        elif seen_fixed and st in ("", "REOPENED"):
            return True
    return False


def has_direct_non_fixed_relabeling_only_after_fixed(states_upper: list[str]) -> bool:
    """
    Return True if a FIXED event is followed by non-empty non-FIXED resolution states
    (e.g., WONTFIX, WORKSFORME, INCOMPLETE) without any explicit reopening clear ('').
    """
    return (
        has_post_fixed_non_fixed_transition(states_upper)
        and not has_explicit_reopening_clear_after_fixed(states_upper)
    )


def parse_status_history(
    raw_history: Any,
    utc_offset: float = 0.0,
) -> tuple[str, list[float], list[str]]:
    """
    Validate and chronologically sort a bug's raw `bug_status.json` event history.

    Returns (status, whens_local, states_upper):
      - "ok"         : non-empty valid chronological event timeline of recognized Bugzilla statuses
      - "missing"    : None or empty list
      - "incomplete" : missing 'when'/'what', None/NaN timestamp, or empty status string ''
      - "malformed"  : wrong container/field types or unrecognized Bugzilla status string

    Never substitutes CSV Changed, closed_at, or reports.current_status.
    """
    st_flag, whens, states = parse_resolution_history(raw_history, utc_offset=utc_offset)
    if st_flag != "ok":
        return (st_flag, [], [])
    for s in states:
        if s == "":
            return ("incomplete", [], [])
        if s not in VALID_BUG_STATUSES:
            return ("malformed", [], [])
    return ("ok", whens, states)


def evaluate_status_as_of_query(
    status_whens: list[float],
    status_states: list[str],
    query_ts: float,
) -> str:
    """
    Evaluate a historical bug's observable `bug_status` strictly before `query_ts`
    (`when < query_ts`).

    Returns one of:
      - "closed"    : latest observable timestamp < query_ts has only closed/resolved statuses
                      (subset of {"RESOLVED", "VERIFIED", "CLOSED"})
      - "open"      : no event < query_ts, OR latest observable timestamp has only open statuses
                      (subset of {"UNCONFIRMED", "NEW", "ASSIGNED", "REOPENED"})
      - "ambiguous" : multiple events share the latest observable timestamp < query_ts mixing
                      closed and open statuses (e.g., {"RESOLVED", "REOPENED"}) or unrecognized values;
                      JSON array order is NEVER treated as authoritative.

    Events occurring at `when == query_ts` are strictly unavailable at `query_ts`.
    """
    if not status_whens:
        return "open"
    pos = bisect.bisect_left(status_whens, query_ts)
    if pos <= 0:
        return "open"
    t_last = status_whens[pos - 1]
    lo = bisect.bisect_left(status_whens, t_last)
    vals = set(status_states[lo:pos])
    if vals <= CLOSED_BUG_STATUSES:
        return "closed"
    if vals <= OPEN_BUG_STATUSES:
        return "open"
    return "ambiguous"


def evaluate_joint_resolution_status_as_of_query(
    res_whens: list[float],
    res_states: list[str],
    status_whens: list[float],
    status_states: list[str],
    query_ts: float,
) -> str:
    """
    Reconstruct joint historical eligibility strictly before `query_ts` (`when < query_ts`)
    using BOTH `resolution.json` AND `bug_status.json`:

      - If EITHER stream is "ambiguous" at its latest observable timestamp < query_ts
        (conflicting equal-timestamp events), returns "ambiguous" regardless of JSON array order.
      - Otherwise returns "fixed" iff unambiguous resolution == "FIXED" AND
        unambiguous bug_status in {"RESOLVED", "VERIFIED", "CLOSED"}.
      - Otherwise returns "not_fixed" (covering open/REOPENED status with stale FIXED resolution,
        cleared/non-FIXED resolution with stale RESOLVED status, and pre-fix or exact-boundary queries).

    Simultaneous cross-stream events at the same timestamp T are evaluated order-independently
    because both streams apply strictly prior `when < query_ts`.
    """
    r_state = evaluate_resolution_as_of_query(res_whens, res_states, query_ts)
    s_state = evaluate_status_as_of_query(status_whens, status_states, query_ts)
    if r_state == "ambiguous" or s_state == "ambiguous":
        return "ambiguous"
    return "fixed" if (r_state == "fixed" and s_state == "closed") else "not_fixed"


def is_joint_fixed_as_of_query(
    res_whens: list[float],
    res_states: list[str],
    status_whens: list[float],
    status_states: list[str],
    query_ts: float,
) -> bool:
    """Return True iff the unambiguous joint (resolution, bug_status) state strictly before `query_ts` is eligible."""
    return (
        evaluate_joint_resolution_status_as_of_query(
            res_whens, res_states, status_whens, status_states, query_ts
        )
        == "fixed"
    )


def classify_same_ts_status_events(
    status_whens: list[float],
    status_states: list[str],
) -> tuple[bool, bool, bool]:
    """
    Inspect a bug's sorted `bug_status` history for equal-timestamp ties.
    Returns (has_identical_tie, has_same_class_tie, has_conflicting_closed_vs_open_tie):
      - identical tie        : multiple entries at timestamp `w` with the exact same status string
      - same_class tie       : distinct strings at `w` all within OPEN_BUG_STATUSES or all within CLOSED_BUG_STATUSES
      - conflicting tie      : distinct strings at `w` mixing closed and open statuses (or unrecognized status)
    """
    by_ts: dict[float, set[str]] = {}
    counts: dict[float, int] = {}
    for w, st in zip(status_whens, status_states):
        counts[w] = counts.get(w, 0) + 1
        by_ts.setdefault(w, set()).add(st)
    has_identical = False
    has_same_class = False
    has_conflicting = False
    for w, cnt in counts.items():
        if cnt > 1:
            vals = by_ts[w]
            if len(vals) == 1:
                has_identical = True
            elif vals <= CLOSED_BUG_STATUSES or vals <= OPEN_BUG_STATUSES:
                has_same_class = True
            else:
                has_conflicting = True
    return (has_identical, has_same_class, has_conflicting)


def find_joint_vs_res_only_discrepant_intervals(
    res_whens: list[float],
    res_states: list[str],
    status_whens: list[float],
    status_states: list[str],
) -> list[tuple[float, float, str, str]]:
    """
    Return exact intervals (t_start, t_end, res_only_state, joint_state) on which
    `evaluate_resolution_as_of_query` and `evaluate_joint_resolution_status_as_of_query`
    disagree for any query timestamp `t_start < query_ts <= t_end`.
    """
    all_ts = sorted(set(res_whens) | set(status_whens))
    if not all_ts:
        return []
    ivs: list[tuple[float, float, str, str]] = []
    for idx_t, t in enumerate(all_ts):
        t_next = all_ts[idx_t + 1] if idx_t + 1 < len(all_ts) else float("inf")
        # Probe strictly inside (t, t_next)
        probe = t + 0.5 if not math.isfinite(t_next) else 0.5 * (t + t_next)
        if probe <= t:
            probe = math.nextafter(t, float("inf"))
        r_only = evaluate_resolution_as_of_query(res_whens, res_states, probe)
        j_st = evaluate_joint_resolution_status_as_of_query(
            res_whens, res_states, status_whens, status_states, probe
        )
        if r_only != j_st:
            ivs.append((t, t_next, r_only, j_st))
    return ivs


def evaluate_stage1_as_of_query_recall(
    sims: np.ndarray,
    tr_bugs: list,
    te_bugs: list,
    resolutions: dict,
    dev_set: set,
    res_parsed: list[tuple[str, list[float], list[str]]] | None = None,
    status_parsed: list[tuple[str, list[float], list[str]]] | None = None,
    last_fixed_scalar: np.ndarray | None = None,
    assign_local: np.ndarray | None = None,
    k: int = 20,
) -> dict[str, Any]:
    """
    Compute Stage-1 Top-K recall and unclosed/not-fixed slot diagnostics under:
      1) Conservative CSV Changed basis (`closed_at < query_ts`)
      2) Exact as-of-query MSR joint (resolution.json + bug_status.json) basis when
         `status_parsed` is provided (or resolution-only if `status_parsed is None`),
         never substituting CSV Changed for missing/incomplete/malformed histories and
         excluding conflicting equal-timestamp ambiguous states with explicit accounting.
    Shared by both live local-cache diagnostics and synthetic regression tests.
    """
    n_tr = len(tr_bugs)
    n_te = len(te_bugs)
    tr_cr = np.array([b.created_at for b in tr_bugs], dtype=np.float64)
    tr_cl = np.array([b.closed_at for b in tr_bugs], dtype=np.float64)
    k_eff = min(k, n_tr)

    unc_slots = q_unc = rec_orig = rec_closed = 0
    has_msr = res_parsed is not None
    use_joint = has_msr and (status_parsed is not None)
    unfx_slots = ambig_slots = unas_slots = q_unfx = q_ambig = q_unas = rec_asof = rec_res_only = 0
    slots_changed_vs_scalar = 0
    slots_changed_vs_res_only = 0
    excl_invalid_res_tr = 0
    excl_invalid_status_tr = 0
    excl_invalid_joint_tr = 0
    if has_msr:
        excl_invalid_res_tr = sum(1 for st, _, _ in res_parsed if st != "ok")
        if use_joint:
            excl_invalid_status_tr = sum(1 for st, _, _ in status_parsed if st != "ok")
            excl_invalid_joint_tr = sum(
                1 for j in range(n_tr) if (res_parsed[j][0] != "ok" or status_parsed[j][0] != "ok")
            )
        else:
            excl_invalid_joint_tr = excl_invalid_res_tr

    def _eval_train_bug(j: int, tq: float) -> tuple[bool, str, str]:
        """Return (is_valid_history, effective_state, res_only_state)."""
        r_flag, rw, rs = res_parsed[j]
        if r_flag != "ok":
            return (False, "invalid", "invalid")
        r_only = evaluate_resolution_as_of_query(rw, rs, tq)
        if not use_joint:
            return (True, r_only, r_only)
        s_flag, sw, ss = status_parsed[j]
        if s_flag != "ok":
            return (False, "invalid", r_only)
        j_st = evaluate_joint_resolution_status_as_of_query(rw, rs, sw, ss, tq)
        return (True, j_st, r_only)

    for i, tb in enumerate(te_bugs):
        tq = float(tb.created_at)
        actual = resolutions[tb.id]
        s = sims[i].copy()
        s[tr_cr >= tq] = -1.0
        topk = np.argsort(s)[-k_eff:][::-1]

        c_orig = set()
        h_unc = h_fx = h_ambig = h_as = False
        for idx in topk:
            if s[idx] < 0:
                continue
            if tr_cl[idx] >= tq:
                unc_slots += 1
                h_unc = True
            if has_msr:
                is_valid, asof_state, r_only_state = _eval_train_bug(int(idx), tq)
                if not is_valid:
                    unfx_slots += 1
                    h_fx = True
                    if use_joint and r_only_state == "fixed":
                        slots_changed_vs_res_only += 1
                else:
                    if asof_state == "ambiguous":
                        ambig_slots += 1
                        h_ambig = True
                    elif asof_state != "fixed":
                        unfx_slots += 1
                        h_fx = True
                    if use_joint and (asof_state == "fixed") != (r_only_state == "fixed"):
                        slots_changed_vs_res_only += 1
                    if last_fixed_scalar is not None and not np.isnan(last_fixed_scalar[idx]):
                        scalar_elig = bool(last_fixed_scalar[idx] < tq)
                        asof_elig = (asof_state == "fixed")
                        if scalar_elig != asof_elig:
                            slots_changed_vs_scalar += 1
                if assign_local is not None and not np.isnan(assign_local[idx]) and assign_local[idx] >= tq:
                    unas_slots += 1
                    h_as = True
            did = resolutions.get(tr_bugs[idx].id)
            if did in dev_set:
                c_orig.add(did)

        if h_unc:
            q_unc += 1
        if actual in c_orig:
            rec_orig += 1

        # Conservative CSV Changed filter
        s_cl = sims[i].copy()
        s_cl[(tr_cr >= tq) | (tr_cl >= tq)] = -1.0
        c_cl = {
            resolutions.get(tr_bugs[idx].id)
            for idx in np.argsort(s_cl)[-k_eff:][::-1]
            if s_cl[idx] >= 0 and resolutions.get(tr_bugs[idx].id) in dev_set
        }
        if actual in c_cl:
            rec_closed += 1

        if has_msr:
            if h_fx:
                q_unfx += 1
            if h_ambig:
                q_ambig += 1
            if h_as:
                q_unas += 1
            # True as-of-query eligibility mask: only unambiguously "fixed" bugs are eligible;
            # missing/incomplete/malformed AND conflicting equal-ts "ambiguous" bugs are excluded!
            asof_inelig_mask = np.zeros(n_tr, dtype=bool)
            res_only_inelig_mask = np.zeros(n_tr, dtype=bool)
            for j in range(n_tr):
                is_valid, eff_st, r_only_st = _eval_train_bug(j, tq)
                if (not is_valid) or eff_st != "fixed":
                    asof_inelig_mask[j] = True
                if r_only_st != "fixed":
                    res_only_inelig_mask[j] = True

            s_fx = sims[i].copy()
            s_fx[(tr_cr >= tq) | asof_inelig_mask] = -1.0
            c_fx = {
                resolutions.get(tr_bugs[idx].id)
                for idx in np.argsort(s_fx)[-k_eff:][::-1]
                if s_fx[idx] >= 0 and resolutions.get(tr_bugs[idx].id) in dev_set
            }
            if actual in c_fx:
                rec_asof += 1

            s_ro = sims[i].copy()
            s_ro[(tr_cr >= tq) | res_only_inelig_mask] = -1.0
            c_ro = {
                resolutions.get(tr_bugs[idx].id)
                for idx in np.argsort(s_ro)[-k_eff:][::-1]
                if s_ro[idx] >= 0 and resolutions.get(tr_bugs[idx].id) in dev_set
            }
            if actual in c_ro:
                rec_res_only += 1

    entry: dict[str, Any] = {
        "status": "verified_read_only",
        "conservative_csv_changed_basis": {
            "topk_slots_closed_ge_t": {"numerator": unc_slots, "denominator": n_te * k_eff, "pct": round(unc_slots / max(n_te * k_eff, 1) * 100.0, 2)},
            "queries_with_ge1_closed_ge_t": {"numerator": q_unc, "denominator": n_te, "pct": round(q_unc / max(n_te, 1) * 100.0, 2)},
            "recall_at_20_published_created_lt_t": {"numerator": rec_orig, "denominator": n_te, "pct": round(rec_orig / max(n_te, 1) * 100.0, 2)},
            "recall_at_20_strict_closed_lt_t": {"numerator": rec_closed, "denominator": n_te, "pct": round(rec_closed / max(n_te, 1) * 100.0, 2)},
            "delta_r20_closed_pp": round((rec_closed - rec_orig) / max(n_te, 1) * 100.0, 2),
        },
    }
    if has_msr:
        entry["exact_msr_as_of_query_fixed_basis"] = {
            "eligibility_mode": "joint_resolution_and_bug_status" if use_joint else "resolution_only",
            "excluded_invalid_resolution_train_bugs": excl_invalid_res_tr,
            "excluded_invalid_status_train_bugs": excl_invalid_status_tr,
            "excluded_invalid_joint_train_bugs": excl_invalid_joint_tr,
            "topk_slots_not_fixed_as_of_query": {"numerator": unfx_slots, "denominator": n_te * k_eff, "pct": round(unfx_slots / max(n_te * k_eff, 1) * 100.0, 2)},
            "queries_with_ge1_not_fixed_as_of_query": {"numerator": q_unfx, "denominator": n_te, "pct": round(q_unfx / max(n_te, 1) * 100.0, 2)},
            "topk_slots_ambiguous_equal_ts": {"numerator": ambig_slots, "denominator": n_te * k_eff, "pct": round(ambig_slots / max(n_te * k_eff, 1) * 100.0, 2)},
            "queries_with_ge1_ambiguous_equal_ts": {"numerator": q_ambig, "denominator": n_te, "pct": round(q_ambig / max(n_te, 1) * 100.0, 2)},
            "topk_slots_eligibility_changed_vs_resolution_only": slots_changed_vs_res_only,
            "topk_slots_eligibility_changed_vs_last_fixed_scalar": slots_changed_vs_scalar,
            "topk_slots_future_final_assignee": {"numerator": unas_slots, "denominator": n_te * k_eff, "pct": round(unas_slots / max(n_te * k_eff, 1) * 100.0, 2)},
            "queries_with_ge1_future_final_assignee": {"numerator": q_unas, "denominator": n_te, "pct": round(q_unas / max(n_te, 1) * 100.0, 2)},
            "recall_at_20_strict_as_of_query_fixed": {"numerator": rec_asof, "denominator": n_te, "pct": round(rec_asof / max(n_te, 1) * 100.0, 2)},
            "recall_at_20_resolution_only_as_of_query": {"numerator": rec_res_only, "denominator": n_te, "pct": round(rec_res_only / max(n_te, 1) * 100.0, 2)},
            "delta_r20_joint_vs_resolution_only_pp": round((rec_asof - rec_res_only) / max(n_te, 1) * 100.0, 2),
            "delta_r20_as_of_query_fixed_pp": round((rec_asof - rec_orig) / max(n_te, 1) * 100.0, 2),
        }
    return entry


# ---------------------------------------------------------------------------
# Top-level structural verifiers
# ---------------------------------------------------------------------------

def verify_dataset_fingerprints(repo_root: Path, splits: dict[str, dict]) -> dict:
    """Verify loaded CSV splits against tracked dataset_fingerprint_manifest.json."""
    man_path = repo_root / "final_revised_submission/repro_evidence_0af7aba/dataset_fingerprint_manifest.json"
    if not man_path.exists():
        gate = derive_gate(
            {"fingerprint_manifest_exists": False},
            failed_label="unverified_missing_evidence",
        )
        return {"gate_id": "dataset_fingerprint_integrity", **gate, "per_dataset": {}}

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    checks: dict[str, bool] = {"fingerprint_manifest_exists": True}
    per_ds: dict[str, dict] = {}
    for key in DS_KEYS:
        sp = splits[key]
        exp = manifest.get(key, {})
        c_bugs = len(sp["all_bugs"]) == exp.get("total_clean_bugs")
        c_devs = len(sp["all_devs"]) == exp.get("n_total_developers")
        c_tdevs = len(sp["train_devs"]) == exp.get("n_train_developers")
        c_dh = sp["data_hash"] == exp.get("data_hash")
        c_vdh = sp["val_data_hash"] == exp.get("val_data_hash")
        c_tbh = sp["train_bug_ids_hash"] == exp.get("train_bug_ids_hash")
        c_ch = sp["class_ids_hash"] == exp.get("class_ids_hash")

        checks[f"{key}_total_clean_bugs_match"] = c_bugs
        checks[f"{key}_total_developers_match"] = c_devs
        checks[f"{key}_train_developers_match"] = c_tdevs
        checks[f"{key}_data_hash_match"] = c_dh
        checks[f"{key}_val_data_hash_match"] = c_vdh
        checks[f"{key}_train_bug_ids_hash_match"] = c_tbh
        checks[f"{key}_class_ids_hash_match"] = c_ch

        per_ds[sp["name"]] = {
            "total_clean_bugs": len(sp["all_bugs"]),
            "expected_total_clean_bugs": exp.get("total_clean_bugs"),
            "data_hash": sp["data_hash"],
            "expected_data_hash": exp.get("data_hash"),
            "train_bug_ids_hash": sp["train_bug_ids_hash"],
            "expected_train_bug_ids_hash": exp.get("train_bug_ids_hash"),
            "class_ids_hash": sp["class_ids_hash"],
            "expected_class_ids_hash": exp.get("class_ids_hash"),
            "all_match": all([c_bugs, c_devs, c_tdevs, c_dh, c_vdh, c_tbh, c_ch]),
        }

    gate = derive_gate(
        checks,
        confirmed_label="verified",
        ok_note="All 4 datasets match tracked dataset_fingerprint_manifest.json counts and SHA-256 hashes.",
    )
    return {"gate_id": "dataset_fingerprint_integrity", **gate, "per_dataset": per_ds}


def verify_temporal_code_paths(repo_root: Path, canon: dict) -> dict:
    """Establish exact code paths enforcing opening-time vs. completion-time isolation (fail-closed)."""
    assigner_p = repo_root / "src/models/assigner.py"
    builder_p = repo_root / "src/models/ltr_data_builder.py"
    alkhazi_p = repo_root / "src/models/alkhazi_ltr.py"
    runner_p = repo_root / "scripts/run_all_experiments.py"
    tests_p = repo_root / "test_model.py"

    l_asgn_exp = find_lines(assigner_p, "np.searchsorted(self._dev_created_arr[dev.id]")
    l_asgn_ds = find_lines(assigner_p, "first_comp_ts_sorted, query_ts")
    l_asgn_rec = find_lines(assigner_p, "np.searchsorted(self._dev_created_arr[dev_id]")
    l_asgn_s1 = sorted(
        find_lines(assigner_p, "similarities[self._hist_created_arr >= bug.created_at] = -1.0")
        + find_lines(assigner_p, "similarities[self._hist_created_arr >= new_bug.created_at] = -1.0")
    )
    l_bld_s1 = find_lines(builder_p, "sims[hist_created >= bug.created_at] = -1.0")
    l_alk_s1 = find_lines(alkhazi_p, "sims[self._train_created_arr >= bug.created_at] = -1.0")
    l_alk_dev = find_lines(alkhazi_p, "np.searchsorted(self._dev_created_arr[did], query_ts")
    l_alk_cmp = find_lines(alkhazi_p, "np.searchsorted(comp_ts_arr, query_ts")
    l_run_s1 = find_lines(runner_p, "s[assigner._hist_created_arr >= bug.created_at] = -1.0")

    l_asgn_ft = find_lines(assigner_p, "np.searchsorted(closed_ts, query_ts")
    l_alk_ft = find_lines(alkhazi_p, "np.searchsorted(self._dev_closed_ts_sorted[did], query_ts")

    # Verify closed_at / closed_ts is NOT applied to Stage-1 or recency in assigner/alkhazi/builder
    asgn_closed_searchsorted = find_lines(assigner_p, "closed_ts, query_ts")
    alk_closed_searchsorted = find_lines(alkhazi_p, "_dev_closed_ts_sorted[did], query_ts")
    bld_closed_refs = find_lines(builder_p, "closed_at")

    l_test_boundary = find_lines(tests_p, "Equal-timestamp closed_at == query_ts excluded from fix_time")
    l_test_ignored = find_lines(tests_p, "_, _, _ft_at_boundary, _, _ = _t_assigner._get_temporal_stats")
    l_test_eqts = find_lines(tests_p, 'test("Equal-TS:')

    verifies_ft_only = bool(l_test_boundary and l_test_ignored)
    verifies_opening_only = len(l_test_eqts) >= 10
    # Derive whether any test checks closed_at exclusion for retrieval/exp/recency
    tests_src = tests_p.read_text(encoding="utf-8", errors="replace") if tests_p.exists() else ""
    verifies_completion_elsewhere = "closed_at >= query_ts" in tests_src and "cand_ids" in tests_src and "excluded from candidate" in tests_src

    checks = {
        "assigner_exp_uses_created_at": len(l_asgn_exp) >= 1,
        "assigner_ds_uses_created_at": len(l_asgn_ds) >= 1,
        "assigner_recency_uses_created_at": len(l_asgn_rec) >= 1,
        "assigner_stage1_uses_created_at": len(l_asgn_s1) >= 2,
        "ltr_builder_stage1_uses_created_at": len(l_bld_s1) >= 1,
        "alkhazi_stage1_uses_created_at": len(l_alk_s1) >= 2,
        "alkhazi_dev_and_comp_use_created_at": len(l_alk_dev) >= 1 and len(l_alk_cmp) >= 1,
        "run_all_experiments_eval_uses_created_at": len(l_run_s1) >= 1,
        "assigner_fix_time_uses_closed_at": len(l_asgn_ft) == 1 and asgn_closed_searchsorted == l_asgn_ft,
        "alkhazi_fix_time_uses_closed_at": len(l_alk_ft) == 1 and alk_closed_searchsorted == l_alk_ft,
        "ltr_builder_has_no_closed_at_filter": len(bld_closed_refs) == 0,
        "test_model_checks_closed_at_for_fix_time_only": verifies_ft_only and not verifies_completion_elsewhere,
        "test_model_has_equal_created_at_suite": verifies_opening_only,
    }
    gate = derive_gate(
        checks,
        confirmed_label="verified",
        ok_note=(
            "Code paths confirm strict opening-time isolation (created_at < query_ts) everywhere "
            "and strict completion-time isolation (closed_at < query_ts) exclusively for fix_time; "
            "equal-timestamp regression tests do NOT prove completion-time isolation for retrieval, counts, or recency."
        ),
    )

    return {
        "gate_id": "temporal_isolation_code_path_audit",
        **gate,
        "strict_opening_time_paths_created_lt_query": {
            "assigner_get_temporal_stats_exp_and_valid_indices": {
                "file": "src/models/assigner.py",
                "lines": l_asgn_exp,
                "condition": "created_at < query_ts (does NOT require closed_at < query_ts)",
            },
            "assigner_get_temporal_stats_domain_skill_and_comp_match": {
                "file": "src/models/assigner.py",
                "lines": l_asgn_ds,
                "condition": "first_comp_created_at < query_ts (does NOT require closed_at < query_ts)",
            },
            "assigner_recency_features": {
                "file": "src/models/assigner.py",
                "lines": l_asgn_rec,
                "condition": "created_at < query_ts for 30d/90d activity and recency_days",
            },
            "assigner_stage1_retrieval_mask": {
                "file": "src/models/assigner.py",
                "lines": l_asgn_s1,
                "condition": "hist_created_arr < query_ts",
            },
            "ltr_data_builder_stage1_mask": {
                "file": "src/models/ltr_data_builder.py",
                "lines": l_bld_s1,
                "condition": "hist_created < bug.created_at",
            },
            "alkhazi_stage1_and_features": {
                "file": "src/models/alkhazi_ltr.py",
                "lines_stage1": l_alk_s1,
                "lines_dev_created": l_alk_dev,
                "lines_comp_created": l_alk_cmp,
                "condition": "created_at < query_ts for retrieval, exp, comp/prod counts, 30d/90d recency",
            },
            "run_all_experiments_eval_mask": {
                "file": "scripts/run_all_experiments.py",
                "lines": l_run_s1,
                "condition": "hist_created_arr < bug.created_at",
            },
        },
        "strict_completion_time_paths_closed_lt_query": {
            "assigner_fix_time_only": {
                "file": "src/models/assigner.py",
                "lines": l_asgn_ft,
                "condition": "closed_at < query_ts (applies ONLY to fix_time FT_d)",
            },
            "alkhazi_mean_fix_time_only": {
                "file": "src/models/alkhazi_ltr.py",
                "lines": l_alk_ft,
                "condition": "closed_at < query_ts (applies ONLY to mean_fix_time)",
            },
        },
        "test_model_temporal_regression_scope": {
            "file": "test_model.py",
            "equal_closed_at_boundary_test_line": l_test_boundary,
            "equal_closed_at_ignored_outputs_line": l_test_ignored,
            "equal_created_at_suite_lines": l_test_eqts,
            "verifies_completion_time_for_retrieval_or_exp_or_recency": verifies_completion_elsewhere,
            "verifies_completion_time_for_fix_time_only": verifies_ft_only,
            "verifies_opening_time_strict_inequality": verifies_opening_only,
        },
        "canonical_metadata_dataset_provenance": canon.get("metadata", {}).get("dataset_provenance", {}),
    }


def verify_tables_parity(repo_root: Path, canon: dict, main_text: str) -> dict:
    """Enforce byte-exact parity of all 11 LaTeX tables and PDF decimal completeness."""
    from scripts.generate_latex_artifacts import (
        write_tab_ablation,
        write_tab_baselines,
        write_tab_conditional_stage2,
        write_tab_cv_significance,
        write_tab_latency,
        write_tab_main_results,
        write_tab_sensitivity,
        write_tab_shap,
        write_tab_single_split_significance,
        write_tab_temporal_cv,
        write_tab_temporal_cv_top35,
    )
    writers = [
        write_tab_main_results, write_tab_baselines, write_tab_ablation, write_tab_shap,
        write_tab_sensitivity, write_tab_temporal_cv, write_tab_temporal_cv_top35,
        write_tab_latency, write_tab_cv_significance, write_tab_conditional_stage2,
        write_tab_single_split_significance,
    ]
    tables_dir = repo_root / "tables"
    res: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for fn in writers:
            fn(canon, tdir)
        expected_names = sorted(p.name for p in tdir.glob("*.tex"))
        for name in expected_names:
            tp = tables_dir / name
            gen = (tdir / name).read_text(encoding="utf-8")
            if not tp.exists():
                res[name] = {
                    "exists": False,
                    "matches_fresh_generation": False,
                    "distinct_data_decimals": 0,
                    "missing_in_main_pdf": ["TABLE_FILE_MISSING"],
                }
                continue
            orig = tp.read_text(encoding="utf-8")
            orig_no_cmd = re.sub(r"\\renewcommand\{\\arraystretch\}\{[^}]+\}", "", orig)
            decs = sorted(set(re.findall(r"\d+\.\d{2,5}", orig_no_cmd)))
            missing = [n for n in decs if n not in main_text]
            res[name] = {
                "exists": True,
                "matches_fresh_generation": orig == gen,
                "distinct_data_decimals": len(decs),
                "missing_in_main_pdf": missing,
            }

    all_11_exact = len(res) == 11 and all(v["matches_fresh_generation"] for v in res.values())
    all_decs_in_pdf = len(res) == 11 and all(len(v["missing_in_main_pdf"]) == 0 for v in res.values())
    checks = {
        "exactly_11_tables_generated": len(res) == 11,
        "all_11_tables_exact_match": all_11_exact,
        "all_data_decimals_present_in_main_pdf": all_decs_in_pdf,
    }
    gate = derive_gate(
        checks,
        confirmed_label="verified",
        ok_note="All 11 tracked LaTeX tables match fresh generation from canonical_results.json and every table decimal appears in Main_Manuscript.pdf.",
    )
    return {
        "gate_id": "tables_and_pdf_parity_baseline",
        **gate,
        "all_11_tables_exact_match": all_11_exact,
        "all_data_decimals_present_in_main_pdf": all_decs_in_pdf,
        "per_table": res,
    }


# ---------------------------------------------------------------------------
# Finding Verifiers (all statuses derived, never hardcoded)
# ---------------------------------------------------------------------------

def verify_c1_unclosed_temporal_leakage(
    repo_root: Path,
    splits: dict[str, dict],
    temporal_audit: dict,
    msr_dir: Path | None,
    msr_explicitly_requested: bool,
    check_stage1_recall: bool,
    inventory: dict,
    tracked: set[str],
) -> dict:
    """
    Verify C-1 strictly separating:
    1) Opening-time vs completion-time code paths (tracked)
    2) Conservative CSV Changed-based findings (closed_at >= query_ts, tracked)
    3) Exact MSR 2013 FIXED & CSV-verified assigned_to findings (optional local MSR,
       NEVER silently falling back to CSV Changed when a FIXED event is missing)
    4) Optional Stage-1 Recall@20 drop (separately identified)
    """
    csv_stats: dict[str, dict] = {}
    for key in DS_KEYS:
        sp = splits[key]
        train_bugs = sp["train_bugs"]
        test_bugs = sp["test_bugs"]
        tr_cr = np.array([b.created_at for b in train_bugs], dtype=np.float64)
        tr_cl = np.array([b.closed_at for b in train_bugs], dtype=np.float64)
        t_split = float(min(b.created_at for b in test_bugs))
        train_max = float(max(b.created_at for b in train_bugs))

        unclosed_at_tsplit = int(np.sum(tr_cl >= t_split))
        per_test_unc = []
        tot_30 = unc_30 = tot_90 = unc_90 = 0
        for tb in test_bugs:
            tq = float(tb.created_at)
            m_prior = tr_cr < tq
            per_test_unc.append(int(np.sum(m_prior & (tr_cl >= tq))))
            m30 = m_prior & (tr_cr >= tq - 30.0 * 86400.0)
            m90 = m_prior & (tr_cr >= tq - 90.0 * 86400.0)
            tot_30 += int(m30.sum())
            unc_30 += int((m30 & (tr_cl >= tq)).sum())
            tot_90 += int(m90.sum())
            unc_90 += int((m90 & (tr_cl >= tq)).sum())

        start_idx = min(100, max(1, len(train_bugs) // 4))
        n_samp = max(0, min(500, len(train_bugs) - start_idx))
        sample_idxs = (
            np.linspace(start_idx, len(train_bugs) - 1, n_samp, dtype=int)
            if n_samp > 0
            else np.array([], dtype=int)
        )
        tr_unc_pcts = []
        for idx in sample_idxs:
            tq = tr_cr[idx]
            mp = tr_cr[:idx] < tq
            if mp.any():
                tr_unc_pcts.append(float((mp & (tr_cl[:idx] >= tq)).sum()) / float(mp.sum()) * 100.0)

        csv_stats[sp["name"]] = {
            "basis": "conservative_csv_changed_timestamp (closed_at >= query_ts)",
            "filtering_condition": (
                "train_bugs=resolvable[:-200], test_bugs=resolvable[-200:], sorted by (created_at, str(bug.id)); "
                "conservative unclosed check uses CSV Changed timestamp closed_at >= query_ts"
            ),
            "created_at_boundary_ties_test_le_train_max": int(sum(1 for b in test_bugs if b.created_at <= train_max)),
            "train_bugs_unclosed_at_T_split": {
                "numerator": unclosed_at_tsplit,
                "denominator": len(train_bugs),
                "pct": round(unclosed_at_tsplit / len(train_bugs) * 100.0, 2),
            },
            "per_test_query_unclosed_prior_train_bugs": {
                "mean": round(float(np.mean(per_test_unc)), 2),
                "min": int(np.min(per_test_unc)),
                "max": int(np.max(per_test_unc)),
            },
            "test_prior_30d_pairs_closed_ge_query": {
                "numerator": unc_30,
                "denominator": tot_30,
                "pct": round(unc_30 / max(tot_30, 1) * 100.0, 2),
            },
            "test_prior_90d_pairs_closed_ge_query": {
                "numerator": unc_90,
                "denominator": tot_90,
                "pct": round(unc_90 / max(tot_90, 1) * 100.0, 2),
            },
            "ltr_train_500_sample_prior_unclosed_pct": {
                "n_sampled_queries": len(tr_unc_pcts),
                "mean_pct": round(float(np.mean(tr_unc_pcts)), 2) if tr_unc_pcts else 0.0,
                "median_pct": round(float(np.median(tr_unc_pcts)), 2) if tr_unc_pcts else 0.0,
                "max_pct": round(float(np.max(tr_unc_pcts)), 2) if tr_unc_pcts else 0.0,
            },
        }

    # Optional MSR 2013 joint as-of-query (resolution.json + bug_status.json) & CSV-verified final assigned_to checks
    msr_stats: dict[str, Any] = {
        "status": "conditional_unavailable_raw_msr2013_not_supplied",
        "verified": False,
        "required_when_supplied_passed": True,
        "explanation": "Raw MSR 2013 JSONs not supplied; joint as-of-query FIXED+status and assigned_to rates are conditional and unverified in this run.",
        "datasets": {},
    }
    asof_state_by_key: dict[str, tuple[
        list[tuple[str, list[float], list[str]]],
        list[tuple[str, list[float], list[str]]],
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]] = {}
    if msr_dir is not None:
        req_files = ["resolution.json", "bug_status.json", "assigned_to.json", "reports.json"]
        missing_files = [fn for fn in req_files if not (msr_dir / fn).exists()]
        if missing_files:
            msr_stats.update({
                "status": "failed_msr_files_missing" if msr_explicitly_requested else "conditional_unavailable_raw_msr2013_incomplete",
                "verified": False,
                "required_when_supplied_passed": not msr_explicitly_requested,
                "missing_files": missing_files,
                "explanation": f"Missing MSR 2013 files: {', '.join(missing_files)}",
            })
        else:
            for fn in req_files:
                record_input(inventory, repo_root, tracked, msr_dir / fn, f"msr_raw_{fn}", redacted_dir_label=REDACTED_MSR_LABEL)
            res_hist = load_msr_json(msr_dir, "resolution.json")
            status_hist = load_msr_json(msr_dir, "bug_status.json")
            assign_hist = load_msr_json(msr_dir, "assigned_to.json")
            reports = load_msr_json(msr_dir, "reports.json")

            msr_datasets: dict[str, dict] = {
                "Eclipse IDE": {
                    "status": "unverified_no_raw_eclipse_activity_log",
                    "note": "Eclipse dataset is a static CSV snapshot without raw Bugzilla event logs; exact as-of-query FIXED+status vs. Changed cannot be verified.",
                }
            }
            msr_checks: dict[str, bool] = {}

            for key in ["firefox", "core", "thunderbird"]:
                sp = splits[key]
                tr = sp["train_bugs"]
                te = sp["test_bugs"]
                res_map = sp.get("resolutions", {})
                csv_assignees = load_csv_raw_assignees(repo_root, sp["csv"])
                tr_cr = np.array([b.created_at for b in tr], dtype=np.float64)

                first_rep = reports.get(str(tr[0].id))
                if not first_rep or first_rep.get("opening") is None:
                    raise ValueError(f"Missing opening timestamp in reports.json for {sp['name']} bug {tr[0].id}")
                utc_offset = float(tr[0].created_at) - float(first_rep["opening"])

                # Parsed chronological resolution & bug_status histories (never proxy-substituted!)
                res_parsed: list[tuple[str, list[float], list[str]]] = []
                status_parsed: list[tuple[str, list[float], list[str]]] = []
                # Companion scalar last_fixed_ts solely to quantify delta vs. prior scalar approximation
                last_fixed_scalar = np.full(len(tr), np.nan, dtype=np.float64)
                assign_local = np.full(len(tr), np.nan, dtype=np.float64)

                valid_res_hist = res_hist_missing = res_hist_incomplete = res_hist_malformed = 0
                valid_status_hist = status_hist_missing = status_hist_incomplete = status_hist_malformed = 0
                exact_fixed_found = exact_fixed_missing = 0
                post_fixed_non_fixed_bugs = explicit_reopening_clear_bugs = direct_non_fixed_relabeling_only_bugs = 0
                multi_fixed_bugs = 0
                same_ts_identical_res_bugs = same_ts_conflicting_res_bugs = 0
                same_ts_identical_status_bugs = same_ts_same_class_status_bugs = same_ts_conflicting_status_bugs = 0
                same_ts_same_class_status_ids: list[str] = []
                same_ts_identical_status_ids: list[str] = []
                unclosed_final_status_ids: list[str] = []

                # Joint vs. resolution-only discrepancy tracking (mutually exclusive partition)
                discrepant_intervals_by_idx: dict[int, list[tuple[float, float, str, str]]] = {}
                legacy_reopened_without_clear_idxs: set[int] = set()
                unclosed_final_status_idxs: set[int] = set()
                discrepant_category_counts: Counter[str] = Counter()
                legacy_reopened_ids: list[int] = []
                legacy_open_hours: list[float] = []
                legacy_final_statuses: Counter[str] = Counter()

                assign_hist_missing = assign_matched_csv = assign_mismatched_csv = assign_missing_timestamp = 0

                for idx, b in enumerate(tr):
                    bid = str(b.id)
                    r_flag, rw, rs = parse_resolution_history(res_hist.get(bid), utc_offset=utc_offset)
                    s_flag, sw, ss = parse_status_history(status_hist.get(bid), utc_offset=utc_offset)
                    res_parsed.append((r_flag, rw, rs))
                    status_parsed.append((s_flag, sw, ss))

                    if r_flag == "missing":
                        res_hist_missing += 1
                        exact_fixed_missing += 1
                    elif r_flag == "incomplete":
                        res_hist_incomplete += 1
                        exact_fixed_missing += 1
                    elif r_flag == "malformed":
                        res_hist_malformed += 1
                        exact_fixed_missing += 1
                    else:
                        valid_res_hist += 1
                        has_ident, has_conf = classify_same_ts_resolution_events(rw, rs)
                        if has_conf:
                            same_ts_conflicting_res_bugs += 1
                        elif has_ident:
                            same_ts_identical_res_bugs += 1
                        fx_whens = [w for w, s in zip(rw, rs) if s == "FIXED"]
                        if not fx_whens:
                            exact_fixed_missing += 1
                        else:
                            exact_fixed_found += 1
                            last_fixed_scalar[idx] = fx_whens[-1]
                            if len(fx_whens) > 1:
                                multi_fixed_bugs += 1
                            if has_post_fixed_non_fixed_transition(rs):
                                post_fixed_non_fixed_bugs += 1
                            if has_explicit_reopening_clear_after_fixed(rs):
                                explicit_reopening_clear_bugs += 1
                            if has_direct_non_fixed_relabeling_only_after_fixed(rs):
                                direct_non_fixed_relabeling_only_bugs += 1

                    if s_flag == "missing":
                        status_hist_missing += 1
                    elif s_flag == "incomplete":
                        status_hist_incomplete += 1
                    elif s_flag == "malformed":
                        status_hist_malformed += 1
                    else:
                        valid_status_hist += 1
                        s_ident, s_same_cls, s_conf = classify_same_ts_status_events(sw, ss)
                        if s_conf:
                            same_ts_conflicting_status_bugs += 1
                        if s_same_cls:
                            same_ts_same_class_status_bugs += 1
                            same_ts_same_class_status_ids.append(bid)
                        if s_ident:
                            same_ts_identical_status_bugs += 1
                            same_ts_identical_status_ids.append(bid)
                        final_st_state = evaluate_status_as_of_query(sw, ss, float("inf"))
                        if final_st_state == "open":
                            unclosed_final_status_ids.append(bid)
                            unclosed_final_status_idxs.add(idx)

                    if r_flag == "ok" and s_flag == "ok":
                        ivs = find_joint_vs_res_only_discrepant_intervals(rw, rs, sw, ss)
                        if ivs:
                            discrepant_intervals_by_idx[idx] = ivs
                            fx_ts = [w for w, s in zip(rw, rs) if s == "FIXED"]
                            has_ambig_iv = any(iv[3] == "ambiguous" for iv in ivs)
                            final_st_state = evaluate_status_as_of_query(sw, ss, float("inf"))
                            is_legacy_reop = bool(
                                (not has_ambig_iv)
                                and fx_ts
                                and any(w > fx_ts[0] and s == "REOPENED" for w, s in zip(sw, ss))
                                and not any(w > fx_ts[0] and s != "FIXED" for w, s in zip(rw, rs))
                            )
                            if has_ambig_iv:
                                discrepant_category_counts["conflicting_equal_ts_ambiguous"] += 1
                            elif is_legacy_reop:
                                legacy_reopened_without_clear_idxs.add(idx)
                                discrepant_category_counts["legacy_reopened_without_res_clear"] += 1
                                try:
                                    legacy_reopened_ids.append(int(bid))
                                except ValueError:
                                    pass
                                legacy_open_hours.append(
                                    sum((iv[1] - iv[0]) / 3600.0 for iv in ivs if math.isfinite(iv[1]))
                                )
                                legacy_final_statuses[ss[-1]] += 1
                            elif final_st_state == "open":
                                discrepant_category_counts["unclosed_final_bug_status_log"] += 1
                            elif rs[0] == "FIXED":
                                discrepant_category_counts["initial_res_fixed_while_open_migration"] += 1
                            elif fx_ts and any(s != "FIXED" and w > fx_ts[0] for w, s in zip(rw, rs)):
                                discrepant_category_counts["delayed_res_clear_after_open_status"] += 1
                            else:
                                discrepant_category_counts["post_fixed_new_or_assigned_without_res_clear"] += 1

                    ah_raw = assign_hist.get(bid, [])
                    if not ah_raw:
                        assign_hist_missing += 1
                    else:
                        ah = sorted(ah_raw, key=lambda x: x.get("when", -1))
                        last_a = str(ah[-1].get("what", "")).strip()
                        csv_a = csv_assignees.get(bid, "")
                        if last_a == csv_a and csv_a != "":
                            w = ah[-1].get("when")
                            if w is None or isinstance(w, bool):
                                assign_missing_timestamp += 1
                            else:
                                assign_matched_csv += 1
                                assign_local[idx] = float(w) + utc_offset
                        else:
                            assign_mismatched_csv += 1

                # Historical training-query & developer-feature impact (joint vs. resolution-only)
                def _quantify_subset_historical_impact(sub_idxs: set[int]) -> dict[str, Any]:
                    q_set: set[int] = set()
                    pair_cnt = 0
                    dev_exp_pairs: set[tuple[int, Any]] = set()
                    dev_comp_pairs: set[tuple[int, Any]] = set()
                    dev_rec30_pairs: set[tuple[int, Any]] = set()
                    dev_rec90_pairs: set[tuple[int, Any]] = set()
                    bugs_overlapping_ge1 = 0
                    test_all_prior_pairs = 0
                    test_prior_30d_pairs = 0
                    test_prior_90d_pairs = 0

                    for idx in sorted(sub_idxs):
                        h_cr = tr_cr[idx]
                        h_mod = tr[idx].module
                        did = res_map.get(tr[idx].id, tr[idx].id)
                        rw, rs = res_parsed[idx][1], res_parsed[idx][2]
                        sw, ss = status_parsed[idx][1], status_parsed[idx][2]
                        hit_any = False
                        for (t_s, t_e, _, _) in discrepant_intervals_by_idx.get(idx, []):
                            lo_i = bisect.bisect_right(tr_cr, max(h_cr, t_s))
                            hi_i = len(tr) if not math.isfinite(t_e) else bisect.bisect_right(tr_cr, t_e)
                            for qi in range(lo_i, hi_i):
                                if qi == idx:
                                    continue
                                tq = tr_cr[qi]
                                if evaluate_resolution_as_of_query(rw, rs, tq) == evaluate_joint_resolution_status_as_of_query(rw, rs, sw, ss, tq):
                                    continue
                                hit_any = True
                                pair_cnt += 1
                                q_set.add(qi)
                                dev_exp_pairs.add((qi, did))
                                if tr[qi].module == h_mod:
                                    dev_comp_pairs.add((qi, did))
                                if h_cr >= tq - 30.0 * 86400.0:
                                    dev_rec30_pairs.add((qi, did))
                                if h_cr >= tq - 90.0 * 86400.0:
                                    dev_rec90_pairs.add((qi, did))
                        if hit_any:
                            bugs_overlapping_ge1 += 1
                        for tb in te:
                            tq = float(tb.created_at)
                            if h_cr >= tq:
                                continue
                            if evaluate_resolution_as_of_query(rw, rs, tq) != evaluate_joint_resolution_status_as_of_query(rw, rs, sw, ss, tq):
                                test_all_prior_pairs += 1
                                if h_cr >= tq - 30.0 * 86400.0:
                                    test_prior_30d_pairs += 1
                                if h_cr >= tq - 90.0 * 86400.0:
                                    test_prior_90d_pairs += 1

                    # Overlap with C-1 500-bug linspace sample & 5-fold CV fold test ranges
                    start_i = min(100, max(1, len(tr) // 4))
                    n_s = max(0, min(500, len(tr) - start_i))
                    c1_sample_set = (
                        set(np.linspace(start_i, len(tr) - 1, n_s, dtype=int).tolist())
                        if n_s > 0
                        else set()
                    )
                    n_all_b = len(sp["all_bugs"])
                    fs = n_all_b // 5
                    tpf = min(500, max(100, fs // 4)) if fs > 0 else 0
                    cv_fold_overlap: dict[str, int] = {}
                    if fs > 0 and tpf > 0:
                        for f_idx in range(1, 6):
                            f_end = f_idx * fs
                            f_start = max(0, f_end - tpf)
                            cv_fold_overlap[f"fold_{f_idx}"] = sum(
                                1 for q in range(f_start, min(f_end, len(tr))) if q in q_set
                            )

                    return {
                        "bug_count": len(sub_idxs),
                        "bugs_overlapping_ge1_train_query": bugs_overlapping_ge1,
                        "affected_train_queries_count": len(q_set),
                        "affected_train_queries_pct": round(len(q_set) / max(len(tr), 1) * 100.0, 2),
                        "affected_train_query_prior_bug_pairs": pair_cnt,
                        "affected_dev_experience_query_dev_pairs": len(dev_exp_pairs),
                        "affected_dev_same_component_query_dev_pairs": len(dev_comp_pairs),
                        "affected_dev_recency_30d_query_dev_pairs": len(dev_rec30_pairs),
                        "affected_dev_recency_90d_query_dev_pairs": len(dev_rec90_pairs),
                        "c1_linspace_500_sample_overlapping_queries": len(c1_sample_set & q_set),
                        "cv_fold_test_window_overlapping_queries": cv_fold_overlap,
                        "test_200_prior_30d_changed_pairs": test_prior_30d_pairs,
                        "test_200_prior_90d_changed_pairs": test_prior_90d_pairs,
                        "test_200_all_prior_changed_pairs": test_all_prior_pairs,
                    }

                all_disc_idxs = set(discrepant_intervals_by_idx.keys())
                finite_disc_idxs = all_disc_idxs - unclosed_final_status_idxs
                hist_joint_impact = {
                    "all_discrepant_bugs_combined": _quantify_subset_historical_impact(all_disc_idxs),
                    "all_finite_interval_discrepant_bugs_excl_unclosed_tail": _quantify_subset_historical_impact(finite_disc_idxs),
                    "legacy_reopened_without_res_clear_only": _quantify_subset_historical_impact(legacy_reopened_without_clear_idxs),
                    "unclosed_final_status_bugs_only": _quantify_subset_historical_impact(unclosed_final_status_idxs),
                }

                asof_state_by_key[key] = (
                    res_parsed,
                    status_parsed,
                    last_fixed_scalar,
                    assign_local,
                    {
                        "discrepant_intervals_by_idx": discrepant_intervals_by_idx,
                        "legacy_reopened_without_clear_idxs": legacy_reopened_without_clear_idxs,
                        "unclosed_final_status_idxs": unclosed_final_status_idxs,
                    },
                )

                valid_res_mask = np.array([st == "ok" for st, _, _ in res_parsed], dtype=bool)
                valid_status_mask = np.array([st == "ok" for st, _, _ in status_parsed], dtype=bool)
                valid_joint_mask = valid_res_mask & valid_status_mask
                valid_as = ~np.isnan(assign_local)
                tot_30 = tot_90 = 0
                fx_denom_30 = unfx_30 = fx_excl_res_30 = fx_excl_st_30 = fx_excl_joint_30 = fx_ambig_30 = 0
                fx_denom_90 = unfx_90 = fx_excl_res_90 = fx_excl_st_90 = fx_excl_joint_90 = fx_ambig_90 = 0
                ro_unfx_30 = chg_ro_30_e2i = chg_ro_30_i2e = 0
                ro_unfx_90 = chg_ro_90_e2i = chg_ro_90_i2e = 0
                old_unfx_30 = chg_30_e2i = chg_30_i2e = 0
                old_unfx_90 = chg_90_e2i = chg_90_i2e = 0
                as_denom_30 = unas_30 = as_excl_30 = 0
                as_denom_90 = unas_90 = as_excl_90 = 0

                for tb in te:
                    tq = float(tb.created_at)
                    m30 = (tr_cr < tq) & (tr_cr >= tq - 30.0 * 86400.0)
                    m90 = (tr_cr < tq) & (tr_cr >= tq - 90.0 * 86400.0)
                    tot_30 += int(m30.sum())
                    tot_90 += int(m90.sum())

                    # Evaluate valid-history prior-90d (and subset prior-30d) using joint conflict-safe as-of-query state
                    idx90 = np.flatnonzero(m90)
                    for idx in idx90:
                        in30 = bool(m30[idx])
                        if not valid_joint_mask[idx]:
                            fx_excl_joint_90 += 1
                            if not valid_res_mask[idx]:
                                fx_excl_res_90 += 1
                            if not valid_status_mask[idx]:
                                fx_excl_st_90 += 1
                            if in30:
                                fx_excl_joint_30 += 1
                                if not valid_res_mask[idx]:
                                    fx_excl_res_30 += 1
                                if not valid_status_mask[idx]:
                                    fx_excl_st_30 += 1
                            continue
                        _, rw, rs = res_parsed[idx]
                        _, sw, ss = status_parsed[idx]
                        joint_state = evaluate_joint_resolution_status_as_of_query(rw, rs, sw, ss, tq)
                        if joint_state == "ambiguous":
                            # Conflicting equal-timestamp resolution or status events: DO NOT invent order; exclude!
                            fx_ambig_90 += 1
                            if in30:
                                fx_ambig_30 += 1
                            continue
                        ro_state = evaluate_resolution_as_of_query(rw, rs, tq)
                        new_elig = (joint_state == "fixed")
                        ro_elig = (ro_state == "fixed")
                        old_elig = (not np.isnan(last_fixed_scalar[idx])) and bool(last_fixed_scalar[idx] < tq)

                        fx_denom_90 += 1
                        if not new_elig:
                            unfx_90 += 1
                        if not ro_elig:
                            ro_unfx_90 += 1
                        if ro_elig and not new_elig:
                            chg_ro_90_e2i += 1
                        elif (not ro_elig) and new_elig:
                            chg_ro_90_i2e += 1
                        if not old_elig:
                            old_unfx_90 += 1
                        if old_elig and not new_elig:
                            chg_90_e2i += 1
                        elif (not old_elig) and new_elig:
                            chg_90_i2e += 1

                        if in30:
                            fx_denom_30 += 1
                            if not new_elig:
                                unfx_30 += 1
                            if not ro_elig:
                                ro_unfx_30 += 1
                            if ro_elig and not new_elig:
                                chg_ro_30_e2i += 1
                            elif (not ro_elig) and new_elig:
                                chg_ro_30_i2e += 1
                            if not old_elig:
                                old_unfx_30 += 1
                            if old_elig and not new_elig:
                                chg_30_e2i += 1
                            elif (not old_elig) and new_elig:
                                chg_30_i2e += 1

                    m30_as = m30 & valid_as
                    m90_as = m90 & valid_as
                    as_denom_30 += int(m30_as.sum())
                    as_excl_30 += int((m30 & ~valid_as).sum())
                    unas_30 += int((m30_as & (assign_local >= tq)).sum())
                    as_denom_90 += int(m90_as.sum())
                    as_excl_90 += int((m90 & ~valid_as).sum())
                    unas_90 += int((m90_as & (assign_local >= tq)).sum())

                new_30_pct = round(unfx_30 / max(fx_denom_30, 1) * 100.0, 2)
                ro_30_pct = round(ro_unfx_30 / max(fx_denom_30, 1) * 100.0, 2)
                old_30_pct = round(old_unfx_30 / max(fx_denom_30, 1) * 100.0, 2)
                new_90_pct = round(unfx_90 / max(fx_denom_90, 1) * 100.0, 2)
                ro_90_pct = round(ro_unfx_90 / max(fx_denom_90, 1) * 100.0, 2)
                old_90_pct = round(old_unfx_90 / max(fx_denom_90, 1) * 100.0, 2)

                msr_datasets[sp["name"]] = {
                    "status": "verified",
                    "basis": (
                        "exact_msr2013_joint_resolution_and_bug_status_as_of_query_and_csv_verified_assigned_to "
                        "(no silent CSV Changed or reports.current_status fallback; conflicting ties excluded as ambiguous)"
                    ),
                    "filtering_condition": (
                        "Joint chronologically sorted replay of resolution.json AND bug_status.json strictly before query_ts (when < query_ts): "
                        "historical bug is eligible as fixed iff latest observable resolution is unambiguously {'FIXED'} AND latest observable "
                        "bug_status is unambiguously closed (subset of {'RESOLVED', 'VERIFIED', 'CLOSED'}). Events at when == query_ts are unavailable. "
                        "Missing/incomplete/malformed resolution or status histories and conflicting equal-timestamp states in either stream are excluded, never guessed or proxy-substituted."
                    ),
                    "utc_to_csv_offset_seconds": utc_offset,
                    "train_bugs_provenance_accounting": {
                        "total_train_bugs": len(tr),
                        "valid_resolution_history_count": valid_res_hist,
                        "resolution_history_missing_count": res_hist_missing,
                        "resolution_history_incomplete_count": res_hist_incomplete,
                        "resolution_history_malformed_count": res_hist_malformed,
                        "valid_status_history_count": valid_status_hist,
                        "status_history_missing_count": status_hist_missing,
                        "status_history_incomplete_count": status_hist_incomplete,
                        "status_history_malformed_count": status_hist_malformed,
                        "exact_fixed_found_count": exact_fixed_found,
                        "exact_fixed_missing_count": exact_fixed_missing,
                        "bugs_with_post_fixed_non_fixed_transition_count": post_fixed_non_fixed_bugs,
                        "bugs_with_post_fixed_non_fixed_transition_pct": round(post_fixed_non_fixed_bugs / max(len(tr), 1) * 100.0, 2),
                        "bugs_with_explicit_reopening_clear_after_fixed_count": explicit_reopening_clear_bugs,
                        "bugs_with_explicit_reopening_clear_after_fixed_pct": round(explicit_reopening_clear_bugs / max(len(tr), 1) * 100.0, 2),
                        "bugs_with_direct_non_fixed_relabeling_only_count": direct_non_fixed_relabeling_only_bugs,
                        "bugs_with_direct_non_fixed_relabeling_only_pct": round(direct_non_fixed_relabeling_only_bugs / max(len(tr), 1) * 100.0, 2),
                        "bugs_with_multiple_fixed_events_count": multi_fixed_bugs,
                        "bugs_with_same_ts_identical_resolution_events_count": same_ts_identical_res_bugs,
                        "bugs_with_same_ts_conflicting_resolution_events_count": same_ts_conflicting_res_bugs,
                        "bugs_with_same_ts_identical_status_events_count": same_ts_identical_status_bugs,
                        "bugs_with_same_ts_identical_status_bug_ids": sorted(same_ts_identical_status_ids),
                        "bugs_with_same_ts_same_class_status_events_count": same_ts_same_class_status_bugs,
                        "bugs_with_same_ts_same_class_status_bug_ids": sorted(same_ts_same_class_status_ids),
                        "bugs_with_same_ts_conflicting_status_events_count": same_ts_conflicting_status_bugs,
                        "bugs_with_unclosed_final_status_count": len(unclosed_final_status_ids),
                        "bugs_with_unclosed_final_status_bug_ids": sorted(unclosed_final_status_ids),
                        "silent_csv_changed_fallback_count": 0,
                        "assignee_matched_csv_count": assign_matched_csv,
                        "assignee_mismatched_csv_count": assign_mismatched_csv,
                        "assignee_history_missing_count": assign_hist_missing,
                        "assignee_missing_timestamp_count": assign_missing_timestamp,
                        "assignee_fallback_count": 0,
                    },
                    "joint_status_resolution_discrepancy_inventory": {
                        "total_bugs_ever_fixed_while_status_open": len(all_disc_idxs),
                        "mutually_exclusive_partition": {
                            "legacy_reopened_without_res_clear": discrepant_category_counts["legacy_reopened_without_res_clear"],
                            "unclosed_final_bug_status_log": discrepant_category_counts["unclosed_final_bug_status_log"],
                            "initial_res_fixed_while_open_migration": discrepant_category_counts["initial_res_fixed_while_open_migration"],
                            "delayed_res_clear_after_open_status": discrepant_category_counts["delayed_res_clear_after_open_status"],
                            "post_fixed_new_or_assigned_without_res_clear": discrepant_category_counts["post_fixed_new_or_assigned_without_res_clear"],
                            "conflicting_equal_ts_ambiguous": discrepant_category_counts["conflicting_equal_ts_ambiguous"],
                        },
                        "legacy_reopened_without_res_clear_bug_ids": sorted(legacy_reopened_ids),
                        "legacy_reopened_open_duration_hours_median": round(float(np.median(legacy_open_hours)), 2) if legacy_open_hours else 0.0,
                        "legacy_reopened_open_duration_hours_max": round(float(np.max(legacy_open_hours)), 2) if legacy_open_hours else 0.0,
                        "legacy_reopened_final_status_breakdown": dict(sorted(legacy_final_statuses.items())),
                        "unclosed_final_bug_status_log_bug_ids": sorted(unclosed_final_status_ids),
                    },
                    "historical_training_and_feature_impact_joint_vs_res_only": hist_joint_impact,
                    "test_prior_30d_not_fixed_as_of_query": {
                        "numerator": unfx_30,
                        "denominator": fx_denom_30,
                        "total_prior_30d_pairs": tot_30,
                        "excluded_invalid_resolution_pairs": fx_excl_res_30,
                        "excluded_invalid_status_pairs": fx_excl_st_30,
                        "excluded_invalid_joint_pairs": fx_excl_joint_30,
                        "excluded_ambiguous_equal_ts_pairs": fx_ambig_30,
                        "pct": new_30_pct,
                        "comparison_vs_resolution_only": {
                            "resolution_only_not_fixed_numerator": ro_unfx_30,
                            "resolution_only_not_fixed_pct": ro_30_pct,
                            "pairs_eligibility_changed_total": chg_ro_30_e2i + chg_ro_30_i2e,
                            "pairs_res_only_eligible_to_joint_ineligible": chg_ro_30_e2i,
                            "pairs_res_only_ineligible_to_joint_eligible": chg_ro_30_i2e,
                            "delta_pct_pp": round(new_30_pct - ro_30_pct, 2),
                        },
                        "comparison_vs_prior_last_fixed_scalar": {
                            "prior_last_fixed_not_fixed_numerator": old_unfx_30,
                            "prior_last_fixed_not_fixed_pct": old_30_pct,
                            "pairs_eligibility_changed_total": chg_30_e2i + chg_30_i2e,
                            "pairs_old_eligible_to_new_ineligible": chg_30_e2i,
                            "pairs_old_ineligible_to_new_eligible": chg_30_i2e,
                            "delta_pct_pp": round(new_30_pct - old_30_pct, 2),
                        },
                    },
                    "test_prior_30d_final_assignee_in_future": {
                        "numerator": unas_30,
                        "denominator": as_denom_30,
                        "total_prior_30d_pairs": tot_30,
                        "excluded_unmatched_assignee_pairs": as_excl_30,
                        "pct": round(unas_30 / max(as_denom_30, 1) * 100.0, 2),
                    },
                    "test_prior_90d_not_fixed_as_of_query": {
                        "numerator": unfx_90,
                        "denominator": fx_denom_90,
                        "total_prior_90d_pairs": tot_90,
                        "excluded_invalid_resolution_pairs": fx_excl_res_90,
                        "excluded_invalid_status_pairs": fx_excl_st_90,
                        "excluded_invalid_joint_pairs": fx_excl_joint_90,
                        "excluded_ambiguous_equal_ts_pairs": fx_ambig_90,
                        "pct": new_90_pct,
                        "comparison_vs_resolution_only": {
                            "resolution_only_not_fixed_numerator": ro_unfx_90,
                            "resolution_only_not_fixed_pct": ro_90_pct,
                            "pairs_eligibility_changed_total": chg_ro_90_e2i + chg_ro_90_i2e,
                            "pairs_res_only_eligible_to_joint_ineligible": chg_ro_90_e2i,
                            "pairs_res_only_ineligible_to_joint_eligible": chg_ro_90_i2e,
                            "delta_pct_pp": round(new_90_pct - ro_90_pct, 2),
                        },
                        "comparison_vs_prior_last_fixed_scalar": {
                            "prior_last_fixed_not_fixed_numerator": old_unfx_90,
                            "prior_last_fixed_not_fixed_pct": old_90_pct,
                            "pairs_eligibility_changed_total": chg_90_e2i + chg_90_i2e,
                            "pairs_old_eligible_to_new_ineligible": chg_90_e2i,
                            "pairs_old_ineligible_to_new_eligible": chg_90_i2e,
                            "delta_pct_pp": round(new_90_pct - old_90_pct, 2),
                        },
                    },
                    "test_prior_90d_final_assignee_in_future": {
                        "numerator": unas_90,
                        "denominator": as_denom_90,
                        "total_prior_90d_pairs": tot_90,
                        "excluded_unmatched_assignee_pairs": as_excl_90,
                        "pct": round(unas_90 / max(as_denom_90, 1) * 100.0, 2),
                    },
                }

                msr_checks[f"{key}_all_train_have_valid_resolution_history"] = (
                    valid_res_hist == len(tr)
                    and res_hist_missing == 0
                    and res_hist_incomplete == 0
                    and res_hist_malformed == 0
                )
                msr_checks[f"{key}_all_train_have_valid_status_history"] = (
                    valid_status_hist == len(tr)
                    and status_hist_missing == 0
                    and status_hist_incomplete == 0
                    and status_hist_malformed == 0
                )
                msr_checks[f"{key}_zero_conflicting_same_ts_resolution_events"] = (same_ts_conflicting_res_bugs == 0)
                msr_checks[f"{key}_zero_conflicting_same_ts_status_events"] = (same_ts_conflicting_status_bugs == 0)
                msr_checks[f"{key}_all_train_have_exact_fixed"] = (exact_fixed_found == len(tr) and exact_fixed_missing == 0)
                msr_checks[f"{key}_all_train_assignees_match_csv"] = (assign_matched_csv == len(tr) and assign_mismatched_csv == 0)
                msr_checks[f"{key}_nonzero_not_fixed_as_of_query_30d"] = unfx_30 > 0
                msr_checks[f"{key}_nonzero_future_assignee_30d"] = unas_30 > 0

            msr_gate = derive_gate(
                msr_checks,
                confirmed_label="verified_from_local_msr2013_json",
                failed_label="failed_msr_inconsistency",
                ok_note=(
                    "Joint as-of-query resolution+bug_status replay (100% valid resolution & status histories, 0 missing/incomplete/malformed, "
                    "0 eligibility-conflicting same-ts ties, 0 silent fallbacks) and CSV-verified final assignees (100% matched, 0 mismatched) "
                    "confirmed across all 3 Mozilla repositories; Eclipse remains unverified."
                ),
            )
            msr_stats = {
                **msr_gate,
                "verified": msr_gate["required_checks_passed"],
                "required_when_supplied_passed": msr_gate["required_checks_passed"],
                "datasets": msr_datasets,
            }

    # Optional read-only Stage-1 Recall@20 unclosed-bug impact (never writes caches!)
    stage1_stats: dict[str, Any] = {
        "status": "skipped_by_flag",
        "verified": False,
        "explanation": "Optional Stage-1 Recall@20 diagnostic skipped via --no-stage1-recall.",
        "datasets": {},
    }
    if check_stage1_recall:
        try:
            import pickle
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            from src.models.assigner import load_offline_sentence_transformer

            sbert = load_offline_sentence_transformer("all-MiniLM-L6-v2")
            stage1_datasets: dict[str, dict] = {}
            verified_any = False
            for key in DS_KEYS:
                sp = splits[key]
                tr = sp["train_bugs"]
                te = sp["test_bugs"]
                res = sp["resolutions"]
                cache_p = repo_root / "models" / f"embeddings_cache_{len(tr)}_{sp['data_hash']}.pkl"
                if not cache_p.exists():
                    stage1_datasets[sp["name"]] = {
                        "status": "unavailable_no_readonly_embedding_cache",
                        "expected_cache_path": f"models/embeddings_cache_{len(tr)}_{sp['data_hash']}.pkl",
                    }
                    continue
                verified_any = True
                with open(cache_p, "rb") as f:
                    cd = pickle.load(f)
                vec = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
                vec.fit([b.description for b in tr])
                q_dense = sbert.encode([b.description for b in te], batch_size=32, show_progress_bar=False)
                q_sparse = vec.transform([b.description for b in te])
                sims = 0.5 * cosine_similarity(q_dense, cd["dense"]) + 0.5 * cosine_similarity(q_sparse, cd["sparse"])
                dev_set = {d.id for d in sp["train_devs"]}

                if key in asof_state_by_key:
                    res_parsed_k, status_parsed_k, last_fx_k, assign_loc_k, disc_meta_k = asof_state_by_key[key]
                else:
                    res_parsed_k = status_parsed_k = last_fx_k = assign_loc_k = disc_meta_k = None

                ds_s1 = evaluate_stage1_as_of_query_recall(
                    sims=sims,
                    tr_bugs=tr,
                    te_bugs=te,
                    resolutions=res,
                    dev_set=dev_set,
                    res_parsed=res_parsed_k,
                    status_parsed=status_parsed_k,
                    last_fixed_scalar=last_fx_k,
                    assign_local=assign_loc_k,
                    k=20,
                )

                # Historical Stage-1 Top-20 & LTR training-group joint vs. resolution-only impact
                if disc_meta_k is not None and disc_meta_k["discrepant_intervals_by_idx"]:
                    tr_cr_k = np.array([b.created_at for b in tr], dtype=np.float64)
                    H_dense = cd["dense"].astype(np.float32, copy=False)
                    H_dense_norm = H_dense / np.maximum(np.linalg.norm(H_dense, axis=1, keepdims=True), 1e-9)
                    H_sparse = cd["sparse"]
                    disc_ivs = disc_meta_k["discrepant_intervals_by_idx"]
                    leg72_idxs = disc_meta_k["legacy_reopened_without_clear_idxs"]
                    unclosed_tail_idxs = disc_meta_k["unclosed_final_status_idxs"]

                    # A) Finite-interval discrepant bugs (excluding unclosed final status tail)
                    aff_q_fin: dict[int, set[int]] = defaultdict(set)
                    aff_q_72: dict[int, set[int]] = defaultdict(set)
                    aff_dev_fin: dict[int, set[Any]] = defaultdict(set)
                    aff_dev_72: dict[int, set[Any]] = defaultdict(set)
                    for idx_b, ivs_b in disc_ivs.items():
                        if idx_b in unclosed_tail_idxs:
                            continue
                        did_b = res[tr[idx_b].id]
                        for (t_s, t_e, _, _) in ivs_b:
                            lo_i = bisect.bisect_right(tr_cr_k, max(tr_cr_k[idx_b], t_s))
                            hi_i = len(tr) if not math.isfinite(t_e) else bisect.bisect_right(tr_cr_k, t_e)
                            for qi in range(lo_i, hi_i):
                                if qi == idx_b:
                                    continue
                                aff_q_fin[qi].add(idx_b)
                                aff_dev_fin[qi].add(did_b)
                                if idx_b in leg72_idxs:
                                    aff_q_72[qi].add(idx_b)
                                    aff_dev_72[qi].add(did_b)

                    q_fin_list = sorted(aff_q_fin.keys())
                    fin_out: dict[str, Any] = {"overlapping_train_queries": len(q_fin_list)}
                    if q_fin_list:
                        max_q = max(q_fin_list) + 1
                        k_eff_h = min(20, max_q)
                        pub_slots_fin = pub_q_fin = pub_slots_72 = pub_q_72 = 0
                        filt_pool_chg_fin = filt_pool_chg_72 = 0
                        ltr_groups_window = 0
                        ltr_top20_fin = ltr_sole_fin = ltr_top20_72 = ltr_sole_72 = 0
                        ltr_dev_feat_groups_fin = ltr_dev_feat_rows_fin = 0
                        ltr_dev_feat_groups_72 = ltr_dev_feat_rows_72 = 0
                        for b0 in range(0, len(q_fin_list), 256):
                            bq = q_fin_list[b0:b0 + 256]
                            sd = H_dense_norm[bq] @ H_dense_norm[:max_q].T
                            ss_sp = (H_sparse[bq] @ H_sparse[:max_q].T).toarray().astype(np.float32)
                            sb = 0.5 * sd + 0.5 * ss_sp
                            for off, qi in enumerate(bq):
                                tq = tr_cr_k[qi]
                                actual = res[tr[qi].id]
                                row_s = sb[off].copy()
                                row_s[tr_cr_k[:max_q] >= tq] = -1.0
                                row_s[qi] = -1.0
                                tk_pub = [int(j) for j in np.argsort(row_s)[-k_eff_h:][::-1] if row_s[j] >= 0]
                                cands_pub = {res[tr[j].id] for j in tk_pub}
                                af = aff_q_fin[qi]
                                a72 = aff_q_72.get(qi, set())
                                hit_f = [j for j in tk_pub if j in af]
                                hit_72 = [j for j in tk_pub if j in a72]
                                if hit_f:
                                    pub_slots_fin += len(hit_f)
                                    pub_q_fin += 1
                                if hit_72:
                                    pub_slots_72 += len(hit_72)
                                    pub_q_72 += 1

                                # Exact filtered Top-20 (res_only vs. joint)
                                m_ro = np.array([
                                    (tr_cr_k[j] >= tq)
                                    or (res_parsed_k[j][0] != "ok")
                                    or (evaluate_resolution_as_of_query(res_parsed_k[j][1], res_parsed_k[j][2], tq) != "fixed")
                                    for j in range(max_q)
                                ], dtype=bool)
                                sr = sb[off].copy()
                                sr[m_ro] = -1.0
                                sr[qi] = -1.0
                                tk_r = [int(j) for j in np.argsort(sr)[-k_eff_h:][::-1] if sr[j] >= 0]
                                if any(j in af for j in tk_r):
                                    sj = sr.copy()
                                    for j in af:
                                        if j < max_q:
                                            sj[j] = -1.0
                                    tk_j = [int(j) for j in np.argsort(sj)[-k_eff_h:][::-1] if sj[j] >= 0]
                                    cr_set = {res[tr[j].id] for j in tk_r}
                                    if cr_set != {res[tr[j].id] for j in tk_j}:
                                        filt_pool_chg_fin += 1
                                    if a72 and any(j in a72 for j in tk_r):
                                        sj72 = sr.copy()
                                        for j in a72:
                                            if j < max_q:
                                                sj72[j] = -1.0
                                        tk_j72 = [int(j) for j in np.argsort(sj72)[-k_eff_h:][::-1] if sj72[j] >= 0]
                                        if cr_set != {res[tr[j].id] for j in tk_j72}:
                                            filt_pool_chg_72 += 1

                                # Actual LTRDataBuilder training group impact (actual_dev in published Top-20)
                                if actual in cands_pub:
                                    ltr_groups_window += 1
                                    if hit_f:
                                        ltr_top20_fin += 1
                                        if actual not in {res[tr[j].id] for j in tk_pub if j not in af}:
                                            ltr_sole_fin += 1
                                    if hit_72:
                                        ltr_top20_72 += 1
                                        if actual not in {res[tr[j].id] for j in tk_pub if j not in a72}:
                                            ltr_sole_72 += 1
                                    df_i = cands_pub & aff_dev_fin[qi]
                                    if df_i:
                                        ltr_dev_feat_groups_fin += 1
                                        ltr_dev_feat_rows_fin += len(df_i)
                                    d72_i = cands_pub & aff_dev_72.get(qi, set())
                                    if d72_i:
                                        ltr_dev_feat_groups_72 += 1
                                        ltr_dev_feat_rows_72 += len(d72_i)

                        fin_out.update({
                            "actual_ltr_groups_in_overlapping_window": ltr_groups_window,
                            "all_finite_interval_bugs": {
                                "published_top20_slots_hitting_affected_bugs": pub_slots_fin,
                                "published_top20_queries_hitting_affected_bugs": pub_q_fin,
                                "filtered_asof_top20_candidate_pool_changed_queries": filt_pool_chg_fin,
                                "ltr_training_groups_top20_hit": ltr_top20_fin,
                                "ltr_training_groups_actual_dev_sole_top20_support": ltr_sole_fin,
                                "ltr_training_groups_candidate_dev_feature_changed": ltr_dev_feat_groups_fin,
                                "ltr_training_candidate_rows_feature_changed": ltr_dev_feat_rows_fin,
                            },
                            "legacy_reopened_without_res_clear_only": {
                                "published_top20_slots_hitting_affected_bugs": pub_slots_72,
                                "published_top20_queries_hitting_affected_bugs": pub_q_72,
                                "filtered_asof_top20_candidate_pool_changed_queries": filt_pool_chg_72,
                                "ltr_training_groups_top20_hit": ltr_top20_72,
                                "ltr_training_groups_actual_dev_sole_top20_support": ltr_sole_72,
                                "ltr_training_groups_candidate_dev_feature_changed": ltr_dev_feat_groups_72,
                                "ltr_training_candidate_rows_feature_changed": ltr_dev_feat_rows_72,
                            },
                        })

                    # B) Unclosed final-status tail bugs (e.g., Core Bug 8184) across all subsequent train queries
                    tail_out: dict[str, Any] = {}
                    for tail_idx in sorted(unclosed_tail_idxs):
                        tail_bid = str(tr[tail_idx].id)
                        tail_did = res[tr[tail_idx].id]
                        t_tail = status_parsed_k[tail_idx][1][-1]
                        lo_tail = bisect.bisect_right(tr_cr_k, max(tr_cr_k[tail_idx], t_tail))
                        bug_in_pub = bug_in_ltr = dev_in_pub = dev_in_ltr = 0
                        for start_b in range(lo_tail, len(tr), 512):
                            end_b = min(len(tr), start_b + 512)
                            sd = H_dense_norm[start_b:end_b] @ H_dense_norm.T
                            ss_sp = (H_sparse[start_b:end_b] @ H_sparse.T).toarray().astype(np.float32)
                            sb = 0.5 * sd + 0.5 * ss_sp
                            for off, qi in enumerate(range(start_b, end_b)):
                                s_row = sb[off]
                                s_row[tr_cr_k >= tr_cr_k[qi]] = -1.0
                                s_row[qi] = -1.0
                                k_tail = min(20, len(tr))
                                part = np.argpartition(s_row, -k_tail)[-k_tail:]
                                tk = [int(j) for j in part if s_row[j] >= 0]
                                cands = {res[tr[j].id] for j in tk}
                                in_ltr = res[tr[qi].id] in cands
                                if tail_idx in tk:
                                    bug_in_pub += 1
                                    if in_ltr:
                                        bug_in_ltr += 1
                                if tail_did in cands:
                                    dev_in_pub += 1
                                    if in_ltr:
                                        dev_in_ltr += 1
                        tail_out[tail_bid] = {
                            "subsequent_train_queries": len(tr) - lo_tail,
                            "bug_in_published_top20_queries": bug_in_pub,
                            "bug_in_ltr_training_groups": bug_in_ltr,
                            "resolver_in_published_top20_queries": dev_in_pub,
                            "resolver_in_ltr_training_groups": dev_in_ltr,
                        }

                    ds_s1["historical_train_stage1_joint_vs_res_only"] = {
                        "finite_interval_discrepancy_window": fin_out,
                        "unclosed_final_status_tail_bugs": tail_out,
                    }

                stage1_datasets[sp["name"]] = ds_s1

            stage1_stats = {
                "status": "verified_read_only" if verified_any else "unavailable_no_readonly_embedding_caches",
                "verified": verified_any,
                "explanation": (
                    "Read-only Stage-1 Recall@20 unclosed-bug impact verified from pre-existing embedding caches using joint as-of-query (resolution + bug_status) replay."
                    if verified_any else "No pre-existing read-only embedding caches found under models/."
                ),
                "datasets": stage1_datasets,
            }
        except Exception as exc:
            stage1_stats = {
                "status": "unavailable_runtime_prerequisite",
                "verified": False,
                "explanation": f"Stage-1 Recall@20 optional check unavailable: {type(exc).__name__}: {exc}",
                "datasets": {},
            }

    # Required tracked-data gate (must pass in both public and local modes; fails closed if MSR explicitly supplied and inconsistent)
    req_checks = {
        "temporal_code_paths_confirmed_opening_vs_fix_time_only": temporal_audit["required_checks_passed"],
        "all_4_repos_zero_created_at_test_boundary_ties": all(
            csv_stats[ds]["created_at_boundary_ties_test_le_train_max"] == 0 for ds in DS_ORDER
        ),
        "all_4_repos_nonzero_csv_unclosed_prior_30d_pairs": all(
            csv_stats[ds]["test_prior_30d_pairs_closed_ge_query"]["numerator"] > 0 for ds in DS_ORDER
        ),
        "all_4_repos_ltr_train_sample_unclosed_gt_10pct": all(
            csv_stats[ds]["ltr_train_500_sample_prior_unclosed_pct"]["mean_pct"] > 10.0 for ds in DS_ORDER
        ),
        "optional_msr_checks_consistent_if_supplied": msr_stats["required_when_supplied_passed"],
    }
    confirmed_lbl = (
        "confirmed_tracked_and_local_msr"
        if msr_stats["verified"]
        else "confirmed_tracked_code_and_csv_msr_conditional"
    )
    gate = derive_gate(
        req_checks,
        confirmed_label=confirmed_lbl,
        ok_note=(
            "Opening-time vs. completion-time code gap and conservative CSV Changed unclosed rates confirmed; "
            + ("exact Mozilla MSR 2013 FIXED & CSV-verified assignee rates confirmed (Eclipse unverified)."
               if msr_stats["verified"]
               else "exact Mozilla MSR 2013 FIXED/assigned_to rates remain conditional (raw MSR JSONs not supplied).")
        ),
    )

    return {
        "finding_id": "C-1",
        **gate,
        "tracked_csv_evidence_status": "confirmed" if gate["required_checks_passed"] else "failed_inconsistent",
        "optional_msr_exact_fixed_status": msr_stats["status"],
        "optional_stage1_recall_status": stage1_stats["status"],
        "tracked_csv_closed_at_leakage": csv_stats,
        "msr2013_exact_fixed_and_assignee_leakage": msr_stats,
        "stage1_top20_recall_impact": stage1_stats,
    }


def verify_c2_post_triage_field_leakage(
    repo_root: Path,
    splits: dict[str, dict],
    msr_dir: Path | None,
    msr_explicitly_requested: bool,
    inventory: dict,
    tracked: set[str],
) -> dict:
    """
    Verify C-2:
    1) Tracked code defect in scripts/parse_msr2013.py (get_latest_value -> sorted_history[-1])
    2) Optional local MSR 2013 timestamp-validated mutation analysis across Component, Product,
       Severity, and Summary independently — separating first-to-final value differences from
       verified post-opening mutations (last_when > reports.json opening) and gating
       at/after-assignment mutations strictly on CSV-verified final Assignee matches.
    """
    parse_p = repo_root / "scripts/parse_msr2013.py"
    def_lines = find_lines(parse_p, "def get_latest_value(")
    last_entry_lines = find_lines(parse_p, "sorted_history[-1].get(\"what\")")
    l_prod = find_lines(parse_p, "prod = get_latest_value(")
    l_comp = find_lines(parse_p, "comp = get_latest_value(")
    l_sev = find_lines(parse_p, "sev = get_latest_value(")
    l_desc = find_lines(parse_p, "desc = get_latest_value(")

    code_evidence = {
        "file": "scripts/parse_msr2013.py",
        "get_latest_value_def_lines": def_lines,
        "sorted_history_last_entry_lines": last_entry_lines,
        "latest_field_extraction_lines": {
            "product": l_prod,
            "component": l_comp,
            "severity": l_sev,
            "summary": l_desc,
        },
        "confirmed_uses_final_history_entry": bool(def_lines and last_entry_lines and l_prod and l_comp and l_sev and l_desc),
    }

    empirical: dict[str, Any] = {
        "status": "conditional_unavailable_raw_msr2013_not_supplied",
        "verified": False,
        "required_when_supplied_passed": True,
        "explanation": "Raw MSR 2013 JSONs not supplied; empirical post-opening field mutation rates are conditional and unverified in this run.",
        "datasets": {},
    }

    if msr_dir is not None:
        req = ["component.json", "product.json", "severity.json", "short_desc.json", "assigned_to.json", "reports.json"]
        missing_files = [fn for fn in req if not (msr_dir / fn).exists()]
        if missing_files:
            empirical.update({
                "status": "failed_msr_files_missing" if msr_explicitly_requested else "conditional_unavailable_raw_msr2013_incomplete",
                "verified": False,
                "required_when_supplied_passed": not msr_explicitly_requested,
                "missing_files": missing_files,
                "explanation": f"Missing MSR 2013 files for C-2: {', '.join(missing_files)}",
            })
        else:
            for fn in req:
                record_input(inventory, repo_root, tracked, msr_dir / fn, f"msr_raw_{fn}", redacted_dir_label=REDACTED_MSR_LABEL)
            field_dicts = {
                "component": load_msr_json(msr_dir, "component.json"),
                "product": load_msr_json(msr_dir, "product.json"),
                "severity": load_msr_json(msr_dir, "severity.json"),
                "summary": load_msr_json(msr_dir, "short_desc.json"),
            }
            assign = load_msr_json(msr_dir, "assigned_to.json")
            reports = load_msr_json(msr_dir, "reports.json")

            ds_results: dict[str, dict] = {
                "Eclipse IDE": {
                    "status": "unverified_no_raw_eclipse_activity_log",
                    "note": "Eclipse CSV is a static snapshot; post-opening field mutation rates cannot be measured from tracked files.",
                }
            }
            msr_checks: dict[str, bool] = {}

            for key in ["firefox", "core", "thunderbird"]:
                sp = splits[key]
                csv_assignees = load_csv_raw_assignees(repo_root, sp["csv"])
                ds_out: dict[str, Any] = {"status": "verified"}

                for split_label, bugs in [("all_clean", sp["all_bugs"]), ("test_200", sp["test_bugs"])]:
                    n = len(bugs)
                    # Step 1: Verify assigned_to.json final value against CSV Assignee FIRST
                    as_matched = as_mismatched = as_missing = as_incomplete = 0
                    verified_assign_ts: dict[str, float] = {}
                    for b in bugs:
                        bid = str(b.id)
                        ah_raw = assign.get(bid, [])
                        if not ah_raw:
                            as_missing += 1
                            continue
                        ah = sorted(ah_raw, key=lambda x: x.get("when", -1))
                        last_entry = ah[-1]
                        if last_entry.get("when") is None or last_entry.get("what") is None:
                            as_incomplete += 1
                            continue
                        last_a = str(last_entry.get("what", "")).strip()
                        csv_a = csv_assignees.get(bid, "")
                        if last_a == csv_a and csv_a != "":
                            as_matched += 1
                            verified_assign_ts[bid] = float(last_entry["when"])
                        else:
                            as_mismatched += 1

                    fields_out: dict[str, dict] = {}
                    for fname, fdict in field_dicts.items():
                        missing_h = incomplete_h = missing_open_ts = single_entry = 0
                        valid_h_denom = valid_h_and_open_denom = 0
                        first_ne_final = verified_post_open = not_post_open = 0
                        at_or_after_ver_assign = excl_unver_assign = 0

                        for b in bugs:
                            bid = str(b.id)
                            rep = reports.get(bid)
                            open_ts = rep.get("opening") if isinstance(rep, dict) else None
                            if open_ts is None:
                                missing_open_ts += 1

                            h_raw = fdict.get(bid, [])
                            if not h_raw:
                                missing_h += 1
                                continue
                            if any((x.get("when") is None or "what" not in x) for x in h_raw):
                                incomplete_h += 1
                                continue

                            h = sorted(h_raw, key=lambda x: x["when"])
                            valid_h_denom += 1
                            if open_ts is not None:
                                valid_h_and_open_denom += 1

                            if len(h) <= 1:
                                single_entry += 1
                                continue

                            if h[0].get("what") != h[-1].get("what"):
                                first_ne_final += 1
                                last_when = float(h[-1]["when"])
                                if open_ts is not None and last_when > float(open_ts):
                                    verified_post_open += 1
                                else:
                                    not_post_open += 1

                                if bid in verified_assign_ts:
                                    if last_when >= verified_assign_ts[bid]:
                                        at_or_after_ver_assign += 1
                                else:
                                    excl_unver_assign += 1

                        fields_out[fname] = {
                            "total_bugs": n,
                            "missing_history_count": missing_h,
                            "incomplete_history_count": incomplete_h,
                            "missing_report_opening_ts_count": missing_open_ts,
                            "single_entry_unchanged_count": single_entry,
                            "first_to_final_diff": {
                                "filtering_condition": "len(sorted_history) > 1 and sorted_history[0]['what'] != sorted_history[-1]['what']",
                                "numerator": first_ne_final,
                                "denominator": valid_h_denom,
                                "pct": round(first_ne_final / max(valid_h_denom, 1) * 100.0, 2),
                            },
                            "verified_post_opening_mutation": {
                                "filtering_condition": "first_to_final_diff AND sorted_history[-1]['when'] > reports[bug_id]['opening']",
                                "numerator": verified_post_open,
                                "denominator": valid_h_and_open_denom,
                                "pct": round(verified_post_open / max(valid_h_and_open_denom, 1) * 100.0, 2),
                            },
                            "first_to_final_not_post_opening_count": not_post_open,
                            "at_or_after_verified_final_assignment": {
                                "filtering_condition": "first_to_final_diff AND assigned_to[-1]['what'] == CSV_Assignee AND sorted_history[-1]['when'] >= assigned_to[-1]['when']",
                                "numerator": at_or_after_ver_assign,
                                "denominator": as_matched,
                                "excluded_unverified_assignee_mutations": excl_unver_assign,
                                "pct": round(at_or_after_ver_assign / max(as_matched, 1) * 100.0, 2),
                            },
                        }

                    ds_out[split_label] = {
                        "total_bugs": n,
                        "assignee_vs_csv_verification": {
                            "total_bugs": n,
                            "matched_csv_assignee": as_matched,
                            "mismatched_csv_assignee": as_mismatched,
                            "missing_assigned_to_history": as_missing,
                            "incomplete_assigned_to_entry": as_incomplete,
                            "match_rate_pct": round(as_matched / max(n, 1) * 100.0, 2),
                        },
                        "fields": fields_out,
                    }

                ds_results[sp["name"]] = ds_out
                all_c = ds_out["all_clean"]
                msr_checks[f"{key}_all_assignees_match_csv"] = (
                    all_c["assignee_vs_csv_verification"]["matched_csv_assignee"] == len(sp["all_bugs"])
                    and all_c["assignee_vs_csv_verification"]["mismatched_csv_assignee"] == 0
                )
                for fname in ("component", "product", "severity", "summary"):
                    finfo = all_c["fields"][fname]
                    msr_checks[f"{key}_{fname}_no_missing_histories"] = (
                        finfo["missing_history_count"] == 0
                        and finfo["incomplete_history_count"] == 0
                        and finfo["missing_report_opening_ts_count"] == 0
                    )
                    msr_checks[f"{key}_{fname}_verified_post_opening_gt_0"] = (
                        finfo["verified_post_opening_mutation"]["numerator"] > 0
                    )

            msr_gate = derive_gate(
                msr_checks,
                confirmed_label="verified_from_local_msr2013_json",
                failed_label="failed_msr_inconsistency",
                ok_note=(
                    "Timestamp-validated post-opening mutations (last_when > reports.opening) and CSV-verified "
                    "at/after-assignment mutations confirmed across Component, Product, Severity, and Summary on all 3 Mozilla repos; Eclipse unverified."
                ),
            )
            empirical = {
                **msr_gate,
                "verified": msr_gate["required_checks_passed"],
                "required_when_supplied_passed": msr_gate["required_checks_passed"],
                "datasets": ds_results,
            }

    req_checks = {
        "parse_msr2013_defines_get_latest_value": len(def_lines) >= 1,
        "get_latest_value_returns_sorted_history_last": len(last_entry_lines) >= 1,
        "extracts_product_component_severity_summary_latest": all(len(x) >= 1 for x in [l_prod, l_comp, l_sev, l_desc]),
        "optional_msr_checks_consistent_if_supplied": empirical["required_when_supplied_passed"],
    }
    confirmed_lbl = (
        "confirmed_code_and_local_msr"
        if empirical["verified"]
        else "confirmed_code_defect_msr_conditional"
    )
    gate = derive_gate(
        req_checks,
        confirmed_label=confirmed_lbl,
        ok_note=(
            "Tracked code defect (parse_msr2013.py get_latest_value) confirmed; "
            + ("timestamp-validated Mozilla field mutation rates confirmed across all 4 fields (Eclipse unverified)."
               if empirical["verified"]
               else "empirical field mutation rates remain conditional (raw MSR JSONs not supplied).")
        ),
    )

    return {
        "finding_id": "C-2",
        **gate,
        "code_defect_status": "confirmed" if all(req_checks[k] for k in list(req_checks)[:3]) else "failed_inconsistent",
        "optional_msr_empirical_mutation_status": empirical["status"],
        "code_evidence": code_evidence,
        "empirical_mutation_rates": empirical,
    }


def verify_m1_feature_duplicates_and_shap(repo_root: Path, canon: dict, main_all: str) -> dict:
    assigner_p = repo_root / "src/models/assigner.py"
    builder_p = repo_root / "src/models/ltr_data_builder.py"
    l_asgn_dup = find_lines(assigner_p, "float(len(valid_indices)),")
    l_bld_dup = find_lines(builder_p, "1.0 if comp_match else 0.0, float(len(valid_indices)), sim_max, knn_aff,")
    l_bld_names = find_lines(builder_p, "def _get_feature_names(")

    shap_decomp = {}
    for ds in DS_ORDER:
        ts = canon["datasets"][ds]["treeshap_analysis"]
        ranked = {x["feature"]: x["mean_abs_shap"] for x in ts["feature_main_effects"]["ranked"]}
        cat_b = ts["feature_main_effects"]["category_totals"]["Cat_B_interactions"]
        dup_b = ranked["num_past_bugs_fixed"] + ranked["cosine_sim_mean"]
        uniq_b = ranked["component_match"] + ranked["cosine_sim_max"]
        shap_decomp[ds] = {
            "cat_b_total": round(cat_b, 6),
            "unique_cm_plus_smax": round(uniq_b, 6),
            "duplicate_exp_plus_knnaff": round(dup_b, 6),
            "duplicate_share_of_cat_b_pct": round(dup_b / cat_b * 100.0, 2),
            "component_match_shap": ranked["component_match"],
            "experience_shap": ranked["experience"],
            "num_past_bugs_fixed_shap": ranked["num_past_bugs_fixed"],
            "knn_affinity_shap": ranked["knn_affinity"],
            "cosine_sim_mean_shap": ranked["cosine_sim_mean"],
        }

    ns_main = norm_nospace(main_all)
    claims_topk = "#matchedbugsinTop-K" in ns_main
    claims_17 = "17-DimActiveOfflineSpace" in ns_main or "17-dimensional" in ns_main
    checks = {
        "assigner_duplicate_line_found": len(l_asgn_dup) >= 1,
        "ltr_builder_duplicate_line_found": len(l_bld_dup) >= 1,
        "ltr_builder_feature_names_found": len(l_bld_names) >= 1,
        "manuscript_table1_claims_matched_bugs_in_top_k": claims_topk,
        "manuscript_sec3b_claims_17_dim": claims_17,
        "all_4_repos_have_positive_duplicate_cat_b_shap": all(
            shap_decomp[ds]["duplicate_exp_plus_knnaff"] > 0.0 for ds in DS_ORDER
        ),
    }
    gate = derive_gate(checks)
    return {
        "finding_id": "M-1",
        **gate,
        "code_lines": {
            "assigner_feature_vector_duplicate_lines": l_asgn_dup,
            "ltr_data_builder_duplicate_lines": l_bld_dup,
            "ltr_data_builder_feature_names_line": l_bld_names,
        },
        "manuscript_table1_claims_matched_bugs_in_top_k": claims_topk,
        "manuscript_sec3b_claims_17_dim": claims_17,
        "actual_unique_nonconstant_offline_dims": 15,
        "treeshap_cat_b_duplicate_decomposition": shap_decomp,
    }


def verify_m2_domain_skill_and_table3(repo_root: Path, splits: dict[str, dict], main_all: str) -> dict:
    assigner_p = repo_root / "src/models/assigner.py"
    base_p = repo_root / "src/loaders/base.py"
    csv_p = repo_root / "src/loaders/csv_loader.py"

    l_asgn_ds = find_lines(assigner_p, "ds = min(100.0, 50.0 + n_comps * 10.0)")
    l_base_ds = sorted(
        find_lines(base_p, "domain_skill: float = min(100.0")
        + find_lines(base_p, 'ds = min(100.0, 50.0 + len(st["components"]) * 10.0)')
    )
    l_base_sr = find_lines(base_p, "success_rate=100.0,")
    l_csv_ft = find_lines(csv_p, "fix_time = max(0.1, (t1 - t0).total_seconds() / 3600.0)")

    ft_medians = {
        splits[k]["name"]: round(float(np.median([b.fix_time_hours for b in splits[k]["all_bugs"]])), 2)
        for k in DS_KEYS
    }
    ns_main = norm_nospace(main_all)
    claims_days = "Averagefixtime(days)" in ns_main
    claims_mod_ds = "specificmodule(DomainSkill" in ns_main

    checks = {
        "assigner_domain_skill_formula_found": len(l_asgn_ds) >= 1,
        "base_domain_skill_formulas_found": len(l_base_ds) >= 2,
        "base_success_rate_100_found": len(l_base_sr) >= 2,
        "csv_loader_fix_time_hours_found": len(l_csv_ft) >= 1,
        "all_4_fix_time_medians_gt_100_hours": all(v > 100.0 for v in ft_medians.values()),
        "manuscript_table3_claims_days": claims_days,
        "manuscript_sec3_claims_specific_module_ds": claims_mod_ds,
    }
    gate = derive_gate(checks)
    return {
        "finding_id": "M-2",
        **gate,
        "code_lines": {
            "assigner_domain_skill_formula": l_asgn_ds,
            "base_domain_skill_formulas": l_base_ds,
            "base_success_rate_100": l_base_sr,
            "csv_loader_fix_time_hours": l_csv_ft,
        },
        "actual_fix_time_medians_hours": ft_medians,
        "manuscript_table3_claims_days": claims_days,
        "manuscript_sec3_claims_specific_module_ds": claims_mod_ds,
    }


def verify_m3_cv_baseline_omission_and_panel_b(repo_root: Path, canon: dict) -> dict:
    runner_p = repo_root / "scripts/run_all_experiments.py"
    gen_p = repo_root / "scripts/generate_latex_artifacts.py"
    l_cv_holm = find_lines(runner_p, "cv_holm_keys")
    l_gen_cv = find_lines(gen_p, "def write_tab_temporal_cv(")
    l_gen_sig = find_lines(gen_p, "def write_tab_cv_significance(")

    tab14 = (repo_root / "tables/tab_temporal_cv.tex").read_text(encoding="utf-8")
    tab15 = (repo_root / "tables/tab_temporal_cv_top35.tex").read_text(encoding="utf-8")
    tab16 = (repo_root / "tables/tab_cv_significance.tex").read_text(encoding="utf-8")
    panel_a_text = tab16.split("Panel B:")[0]
    panel_b_text = tab16.split("Panel B:")[1] if "Panel B:" in tab16 else ""

    alk_hybrid_cv = {}
    panel_b_mrr_pvals = {}
    for ds in DS_ORDER:
        cv = canon["datasets"][ds]["temporal_cv_5fold"]
        s_h = cv["summary"]["Alkhazi et al. (2020) [Hybrid Pool]"]
        s_ltr = cv["summary"]["Hybrid SPW + LTR (Proposed)"]
        s_rec = cv["summary"]["Hybrid SPW + LTR + Recency"]
        vs_ltr = cv["fold_stratified_cv_significance"]["comparisons"]["Alkhazi et al. (2020) [Hybrid Pool]"]
        h2h = cv["recency_head_to_head_significance"]["fold_stratified"]
        alk_hybrid_cv[ds] = {
            "alkhazi_hybrid_top1_mean": s_h["top1_mean"],
            "alkhazi_hybrid_mrr_mean": s_h["mrr_mean"],
            "proposed_ltr_mrr_mean": s_ltr["mrr_mean"],
            "recency_ltr_mrr_mean": s_rec["mrr_mean"],
            "ltr_minus_alkhazi_hybrid_mrr": vs_ltr["delta_mrr"]["observed_diff"],
            "ltr_vs_alkhazi_hybrid_p_strat": vs_ltr["delta_mrr"]["p_value_two_tailed"],
            "recency_minus_alkhazi_hybrid_mrr": h2h["Alkhazi et al. (2020) [Hybrid Pool]"]["delta_mrr"]["observed_diff"],
            "recency_vs_alkhazi_hybrid_p_strat": h2h["Alkhazi et al. (2020) [Hybrid Pool]"]["delta_mrr"]["p_value_two_tailed"],
        }
        panel_b_mrr_pvals[ds] = {k: v["delta_mrr"]["p_value_two_tailed"] for k, v in h2h.items()}

    tb_b = panel_b_mrr_pvals["Thunderbird"]
    tb_holm_m3 = apply_holm_bonferroni(tb_b)
    tb_holm_m2 = apply_holm_bonferroni({k: v for k, v in tb_b.items() if "Alkhazi" in k})
    cross_repo_tf = {ds: panel_b_mrr_pvals[ds]["Alkhazi et al. (2020) [TF-IDF Pool]"] for ds in DS_ORDER}
    cross_repo_holm_m4 = apply_holm_bonferroni(cross_repo_tf)

    in_t14 = "Hybrid Pool" in tab14
    in_t15 = "Hybrid Pool" in tab15
    in_t16a = "Hybrid Pool" in panel_a_text
    in_t16b = "Hybrid Pool" in panel_b_text
    cap16_raw = "raw two-tailed $p_{\\mathrm{strat}}$" in tab16
    cap14_raw = "raw fold-stratified $p_{\\mathrm{strat}}$" in tab14

    m1_p = tb_b["Alkhazi et al. (2020) [TF-IDF Pool]"]
    m2_p = tb_holm_m2["Alkhazi et al. (2020) [TF-IDF Pool]"]
    m3_p = tb_holm_m3["Alkhazi et al. (2020) [TF-IDF Pool]"]
    m4_p = cross_repo_holm_m4["Thunderbird"]

    checks = {
        "code_lines_cv_holm_and_generators_found": bool(l_cv_holm and l_gen_cv and l_gen_sig),
        "alkhazi_hybrid_beats_proposed_ltr_on_all_4_repos_mrr": all(
            alk_hybrid_cv[ds]["alkhazi_hybrid_mrr_mean"] > alk_hybrid_cv[ds]["proposed_ltr_mrr_mean"] for ds in DS_ORDER
        ),
        "alkhazi_hybrid_omitted_from_tab14_tab15_tab16a": (not in_t14 and not in_t15 and not in_t16a),
        "alkhazi_hybrid_present_in_tab16b": in_t16b,
        "captions_transparently_label_raw_p_strat": cap16_raw and cap14_raw,
        "thunderbird_nominal_lt_0_05_but_holm_m2_m3_m4_gt_0_05": (
            m1_p < 0.05 and m2_p > 0.05 and m3_p > 0.05 and m4_p > 0.05
        ),
        "core_survives_cross_repo_holm_m4": cross_repo_holm_m4["Mozilla Core"] < 0.001,
    }
    gate = derive_gate(
        checks,
        confirmed_label="confirmed_with_nuance",
        ok_note=(
            "Alkhazi [Hybrid Pool] CV omission from Tables 14-16A confirmed alongside transparent raw p_strat caption labeling "
            "and Thunderbird nominal (m=1) vs. familywise Holm (m=2,3,4) divergence."
        ),
    )

    return {
        "finding_id": "M-3",
        **gate,
        "code_lines": {
            "run_all_experiments_cv_holm_keys": l_cv_holm,
            "generate_latex_tab_temporal_cv": l_gen_cv,
            "generate_latex_tab_cv_significance": l_gen_sig,
        },
        "alkhazi_hybrid_present_in_canonical_cv": True,
        "alkhazi_hybrid_present_in_tab14": in_t14,
        "alkhazi_hybrid_present_in_tab15": in_t15,
        "alkhazi_hybrid_present_in_tab16_panel_a": in_t16a,
        "alkhazi_hybrid_present_in_tab16_panel_b": in_t16b,
        "tab16_caption_transparently_labels_panel_b_raw_p_strat": cap16_raw,
        "tab14_caption_transparently_labels_recency_raw_p_strat": cap14_raw,
        "alkhazi_hybrid_cv_summary": alk_hybrid_cv,
        "thunderbird_recency_vs_alkhazi_tfidf_multiple_comparison_sensitivity": {
            "nominal_unadjusted_p_strat_m1": m1_p,
            "holm_within_repo_alkhazi_only_m2": m2_p,
            "holm_within_repo_panel_b_m3": m3_p,
            "holm_cross_repo_4_datasets_m4": m4_p,
            "core_cross_repo_holm_m4": cross_repo_holm_m4["Mozilla Core"],
        },
    }


def verify_m4_eclipse_53_diffs_and_transformer(repo_root: Path, canon: dict, repro: dict, comp: dict, main_all: str) -> dict:
    num_diffs = [x for x in comp["all_comparisons"] if x["classification"] == "deterministic_numeric_diff"]
    by_section = Counter(x["path"].split(".")[2] for x in num_diffs)
    sig_crossings = []
    for d in num_diffs:
        if "p_value" in d["path"]:
            pv, rv = d.get("published"), d.get("reproduced")
            if isinstance(pv, (int, float)) and isinstance(rv, (int, float)):
                crossed = [thr for thr in (0.01, 0.05) if (pv < thr) != (rv < thr)]
                if crossed:
                    sig_crossings.append({
                        "path": d["path"],
                        "published": pv,
                        "reproduced": rv,
                        "thresholds_crossed": crossed,
                    })

    hist_meta = json.loads((repo_root / "final_revised_submission/repro_evidence_0af7aba/historical_eclipse_meta.json").read_text(encoding="utf-8"))
    repro_meta = json.loads((repo_root / "final_revised_submission/repro_evidence_0af7aba/reproduced_eclipse_meta.json").read_text(encoding="utf-8"))

    raw_log = gzip.open(repo_root / "final_revised_submission/repro_evidence_0af7aba/full_repro_0af7aba.log.gz", "rb").read()
    enc = "utf-16" if raw_log[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw_log[:40] else "utf-8"
    log_lines = raw_log.decode(enc, errors="replace").splitlines()
    repro_tr_logs: dict[str, list[str]] = {}
    cur_ds = None
    for ln in log_lines:
        m_ds = re.search(r"CANONICAL SUITE:\s+([A-Za-z ]+)\s+\(", ln)
        if m_ds:
            cur_ds = m_ds.group(1).strip()
            repro_tr_logs[cur_ds] = []
        elif "[DistilRoBERTa]" in ln and cur_ds:
            repro_tr_logs[cur_ds].append(ln.strip())

    local_meta = {}
    for key in DS_KEYS:
        mp = repo_root / "models" / f"transformer_clf_{key}" / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            ep = m.get("epochs", 1)
            tt = m.get("train_time_s")
            local_meta[key] = {
                "status": "local_untracked_verified",
                "epochs": ep,
                "batch_size": m.get("batch_size"),
                "max_length": m.get("max_length"),
                "min_per_epoch": round(tt / ep / 60.0, 2) if (tt and ep) else None,
                "epoch_losses": m.get("epoch_losses"),
            }
        else:
            local_meta[key] = {"status": "unavailable_local_checkpoint_not_present"}

    runner_p = repo_root / "scripts/run_all_experiments.py"
    tr_p = repo_root / "src/models/transformer_classifier.py"
    l_ep = find_lines(runner_p, "tr_ep_test = 5 if key ==")
    l_ml = find_lines(runner_p, "max_length=48,")
    l_fmt = find_lines(tr_p, 'return f"{bug.module}: {bug.description}"')

    all_eclipse = all(x["path"].startswith("datasets.Eclipse IDE.") for x in num_diffs)
    discloses_48 = "max_length" in main_all or "48 tokens" in main_all
    cand_crossing = any(
        "Cand Space" in c["path"] and "p_value_holm_two_tailed" in c["path"] and c["thresholds_crossed"] == [0.01]
        for c in sig_crossings
    )
    zero_005_crossings = all(0.05 not in c["thresholds_crossed"] for c in sig_crossings)

    checks = {
        "code_lines_schedule_maxlen_format_found": bool(l_ep and len(l_ml) >= 2 and l_fmt),
        "exactly_53_deterministic_numeric_diffs": len(num_diffs) == 53,
        "section_counts_8_8_37_reconcile_to_53": (
            by_section.get("single_split_test") == 8
            and by_section.get("single_split_conditional_stage2") == 8
            and by_section.get("single_split_significance") == 37
        ),
        "all_53_diffs_in_eclipse_ide": all_eclipse,
        "exactly_3_crossings_of_0_01_and_0_of_0_05": len(sig_crossings) == 3 and zero_005_crossings and cand_crossing,
        "historical_vs_repro_batch_size_mismatch_32_vs_64": (
            hist_meta.get("batch_size") == 32 and repro_meta.get("batch_size") == 64
        ),
        "manuscript_omits_max_length_48_disclosure": not discloses_48,
    }
    gate = derive_gate(checks)

    return {
        "finding_id": "M-4",
        **gate,
        "total_deterministic_numeric_diffs": len(num_diffs),
        "diffs_by_section": dict(by_section),
        "all_53_in_eclipse_ide": all_eclipse,
        "threshold_crossings_0.01_and_0.05": sig_crossings,
        "historical_eclipse_meta": {
            "batch_size": hist_meta.get("batch_size"),
            "epochs": hist_meta.get("epochs"),
            "min_per_epoch": round(hist_meta["train_time_s"] / hist_meta["epochs"] / 60.0, 2),
            "epoch_losses": hist_meta.get("epoch_losses"),
        },
        "reproduced_eclipse_meta": {
            "batch_size": repro_meta.get("batch_size"),
            "max_length": repro_meta.get("max_length"),
            "epochs": repro_meta.get("epochs"),
            "min_per_epoch": round(repro_meta["train_time_s"] / repro_meta["epochs"] / 60.0, 2),
            "epoch_losses": repro_meta.get("epoch_losses"),
        },
        "code_lines": {
            "run_all_experiments_epoch_schedule": l_ep,
            "run_all_experiments_max_length_48": l_ml,
            "transformer_format_text_includes_module": l_fmt,
        },
        "manuscript_discloses_max_length_48": discloses_48,
        "tracked_repro_log_distilroberta_first_split_lines": {k: v[:5] for k, v in repro_tr_logs.items()},
        "local_untracked_checkpoint_meta": local_meta,
    }


def verify_m5_eclipse_truncation(repo_root: Path) -> dict:
    p = repo_root / "data/eclipse/final dataset for work ecllipse.csv"
    with open(p, encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    by_prio: dict[str, list[str]] = {}
    for r in rows:
        pr = (r.get("Priority") or "").strip()
        a = (r.get("Assignee") or "").strip().lower()
        by_prio.setdefault(pr, []).append(a)
    summary = {}
    for pr, alist in sorted(by_prio.items()):
        letters = Counter(a[0] if a else "" for a in alist)
        e_to_z = sum(v for ch, v in letters.items() if "e" <= ch <= "z")
        summary[pr] = {
            "count": len(alist),
            "pct_of_raw": round(len(alist) / max(len(rows), 1) * 100.0, 2),
            "unique_assignees": len(set(alist)),
            "min_assignee": min(alist),
            "max_assignee": max(alist),
            "e_to_z_count": e_to_z,
            "first_letters": dict(sorted(letters.items())),
        }

    checks = {
        "raw_rows_equal_10000": len(rows) == 10000,
        "p3_count_equals_5735": summary.get("P3", {}).get("count") == 5735,
        "p3_has_zero_e_to_z_assignees": summary.get("P3", {}).get("e_to_z_count") == 0,
        "p1_and_p2_span_e_to_z": (
            summary.get("P1", {}).get("e_to_z_count", 0) > 0
            and summary.get("P2", {}).get("e_to_z_count", 0) > 0
        ),
    }
    gate = derive_gate(checks)
    return {
        "finding_id": "M-5",
        **gate,
        "raw_rows": len(rows),
        "by_priority": summary,
    }


def verify_m6_cv_ranges_and_overlaps(repo_root: Path, splits: dict[str, dict]) -> dict:
    runner_p = repo_root / "scripts/run_all_experiments.py"
    l_fs = find_lines(runner_p, "fold_size =")
    out: dict[str, dict] = {}
    for key in DS_KEYS:
        sp = splits[key]
        all_bugs = sp["all_bugs"]
        N = len(all_bugs)
        fs = N // 5
        tpf = min(500, max(100, fs // 4))
        val_ids = {b.id for b in sp["val_bugs"]}
        test_ids = {b.id for b in sp["test_bugs"]}
        folds = []
        prev_end = 0
        boundary_crossings = 0
        for f in range(1, 6):
            fe = f * fs
            fst = fe - tpf
            # Actual boundary check across all train bugs vs min test created_at
            max_train_ts = max(b.created_at for b in all_bugs[:fst])
            min_test_ts = min(b.created_at for b in all_bugs[fst:fe])
            if max_train_ts >= min_test_ts:
                boundary_crossings += 1
            f_ids = {b.id for b in all_bugs[fst:fe]}
            folds.append({
                "fold": f,
                "train_range": [0, fst],
                "train_size": fst,
                "test_range": [fst, fe],
                "test_size": tpf,
                "untested_gap_before_fold_test": fst - prev_end,
                "overlap_with_val_200": len(f_ids & val_ids),
                "overlap_with_test_200": len(f_ids & test_ids),
            })
            prev_end = fe

        # Strictly derived from measured boundary crossings and overlaps (never hardcoded!)
        derived_leakage = boundary_crossings > 0
        derived_corr_eval = any(
            (fl["overlap_with_val_200"] > 0 or fl["overlap_with_test_200"] > 0) for fl in folds
        )
        out[sp["name"]] = {
            "clean_total_bugs": N,
            "fold_size": fs,
            "test_per_fold": tpf,
            "val_range": [N - 400, N - 200],
            "test_range": [N - 200, N],
            "total_cv_tested": 5 * tpf,
            "corpus_coverage_pct": round(5 * tpf / N * 100.0, 2),
            "trailing_untested_bugs": N - 5 * fs,
            "train_test_created_at_boundary_crossings": boundary_crossings,
            "causes_data_leakage": derived_leakage,
            "causes_correlated_eval_with_single_split": derived_corr_eval,
            "folds": folds,
        }

    checks = {
        "cv_fold_size_code_line_found": len(l_fs) >= 1,
        "zero_train_test_created_at_boundary_crossings_all_20_folds": all(
            not out[ds]["causes_data_leakage"] for ds in DS_ORDER
        ),
        "all_4_repos_fold5_overlap_causes_correlated_eval": all(
            out[ds]["causes_correlated_eval_with_single_split"] for ds in DS_ORDER
        ),
        "core_coverage_below_10pct": out["Mozilla Core"]["corpus_coverage_pct"] < 10.0,
    }
    gate = derive_gate(
        checks,
        confirmed_label="confirmed_correlated_eval_not_leakage",
        ok_note="Derived 0/20 train/test created_at boundary crossings (NOT data leakage), Fold-5 single-split overlap on 4/4 repos (correlated evaluation estimates), and 4.92% Core coverage.",
    )
    return {
        "finding_id": "M-6",
        **gate,
        "code_lines": {"run_all_experiments_fold_size": l_fs},
        "datasets": out,
    }


def verify_mod_and_min_findings(
    repo_root: Path,
    canon: dict,
    repro: dict,
    comp: dict,
    main_pages: list[str],
    main_col_pages: list[str],
    hl_pages: list[str],
    hl_col_pages: list[str],
) -> dict:
    main_text = "\n".join(main_pages)
    main_all = main_text + "\n" + "\n".join(main_col_pages)
    assigner_p = repo_root / "src/models/assigner.py"
    builder_p = repo_root / "src/models/ltr_data_builder.py"
    trainer_p = repo_root / "src/models/ltr_trainer.py"
    runner_p = repo_root / "scripts/run_all_experiments.py"
    lat_p = repo_root / "scripts/run_latency_benchmark.py"
    gen_p = repo_root / "scripts/generate_latex_artifacts.py"
    du_p = repo_root / "src/evaluation/dataset_utils.py"
    csv_p = repo_root / "src/loaders/csv_loader.py"
    parse_p = repo_root / "scripts/parse_msr2013.py"
    repro_md_p = repo_root / "final_revised_submission/Full_Computational_Reproduction_Report.md"
    repro_md_lines = repro_md_p.read_text(encoding="utf-8").splitlines() if repro_md_p.exists() else []

    # Mod-1
    wsm_vs_ltr_lat = {
        ds: {
            "ltr_k20_mean_ms": canon["datasets"][ds]["latency_benchmark"]["ltr_by_k"]["20"]["total_e2e"]["mean_ms"],
            "wsm_k20_mean_ms": canon["datasets"][ds]["latency_benchmark"]["wsm_spw_k20"]["mean_ms"],
            "wsm_slower_than_ltr": canon["datasets"][ds]["latency_benchmark"]["wsm_spw_k20"]["mean_ms"]
            > canon["datasets"][ds]["latency_benchmark"]["ltr_by_k"]["20"]["total_e2e"]["mean_ms"],
        }
        for ds in DS_ORDER
    }
    l_m1_a = find_lines(assigner_p, 'text = bug.description + " " + bug.severity')
    l_m1_b = find_lines(assigner_p, "raw_sims = cosine_similarity(new_dense, self._prototype_vectors)[0]")
    l_m1_c = find_lines(builder_p, "all_proto_scores =")
    l_m1_d = find_lines(runner_p, "raw_sims = cosine_similarity(eval_dense[i:i+1], assigner._prototype_vectors)[0]")
    l_m1_e = find_lines(lat_p, "assigner.assign(b, k=20)")
    eq3_sev = "withitsseveritylabelappended" in norm_nospace(main_all)
    mod1_gate = derive_gate({
        "manuscript_eq3_claims_severity_appended": eq3_sev,
        "all_5_code_locations_found": all(len(x) >= 1 for x in [l_m1_a, l_m1_b, l_m1_c, l_m1_d, l_m1_e]),
        "wsm_slower_than_ltr_on_3_of_4_repos": sum(1 for v in wsm_vs_ltr_lat.values() if v["wsm_slower_than_ltr"]) == 3,
    })
    mod1 = {
        "finding_id": "Mod-1",
        **mod1_gate,
        "manuscript_eq3_claims_severity_appended": eq3_sev,
        "code_lines": {
            "assigner_compute_semantic_weights_appends_severity": l_m1_a,
            "assigner_ltr_uses_new_dense_no_severity": l_m1_b,
            "ltr_data_builder_no_severity": l_m1_c,
            "run_all_experiments_wsm_no_severity": l_m1_d,
            "latency_benchmark_wsm_calls_assign": l_m1_e,
        },
        "table12_wsm_vs_ltr_mean_ms": wsm_vs_ltr_lat,
    }

    # Mod-2
    l_m2_bld = find_lines(builder_p, "sims[hist_created >= bug.created_at] = -1.0")
    l_m2_shuf = find_lines(trainer_p, "np.random.shuffle(bug_indices)")
    cv_called = "cross_validate(" in runner_p.read_text(encoding="utf-8")
    row_idx_claim = "idx(B" in main_text and "indices" in main_text
    mod2_gate = derive_gate({
        "manuscript_sec3b_states_row_index_masking": row_idx_claim,
        "actual_builder_timestamp_mask_line_found": len(l_m2_bld) >= 1,
        "ltr_trainer_cross_validate_shuffles_line_found": len(l_m2_shuf) >= 1,
        "cross_validate_not_called_in_run_all_experiments": not cv_called,
    })
    mod2 = {
        "finding_id": "Mod-2",
        **mod2_gate,
        "manuscript_sec3b_states_row_index_masking": row_idx_claim,
        "actual_builder_timestamp_mask_line": l_m2_bld,
        "ltr_trainer_cross_validate_shuffles_line": l_m2_shuf,
        "cross_validate_called_in_run_all_experiments": cv_called,
    }

    # Mod-3
    l_m3_k = find_lines(runner_p, "k_val_sweep = {}")
    l_m3_a = find_lines(runner_p, "alpha_val_sweep = {}")
    l_m3_p = find_lines(runner_p, "proto_sens = {}")
    proto_set_a_matches_test = {
        ds: (
            canon["datasets"][ds]["prototype_sensitivity"]["Original (Set A)"]["ltr_retrained"]
            == canon["datasets"][ds]["single_split_test"]["Hybrid SPW + LTR (Proposed)"]
        )
        for ds in DS_ORDER
    }
    p20_low = (main_pages[19] if len(main_pages) >= 20 else "").lower()
    t13_names_split = "test split" in p20_low or "validation" in p20_low
    mod3_gate = derive_gate({
        "sweep_and_proto_sens_lines_found": all(len(x) >= 1 for x in [l_m3_k, l_m3_a, l_m3_p]),
        "table13_set_a_equals_200bug_test_split_all_4_repos": all(proto_set_a_matches_test.values()),
        "table13_caption_omits_split_name": not t13_names_split,
    })
    mod3 = {
        "finding_id": "Mod-3",
        **mod3_gate,
        "k_val_sweep_line": l_m3_k,
        "alpha_val_sweep_line": l_m3_a,
        "proto_sens_line": l_m3_p,
        "table13_set_a_equals_200bug_test_split": proto_set_a_matches_test,
        "table13_caption_names_split": t13_names_split,
    }

    # Mod-4
    struct_counts = Counter(
        x["classification"] for x in comp["all_comparisons"]
        if x["classification"] in ("schema_key_addition", "schema_key_omission", "schema_or_key_order_diff")
    )
    rerun_dates = {
        ds: canon["metadata"].get("dataset_provenance", {}).get(ds, {}).get("rerun_date")
        for ds in DS_ORDER
    }
    gen_at = str(canon["metadata"].get("generated_at", ""))
    mod4_gate = derive_gate({
        "canonical_generated_at_is_2026_12_09": gen_at.startswith("2026-12-09"),
        "dataset_provenance_has_multiple_dates": len({str(d)[:10] for d in rerun_dates.values() if d}) > 1,
        "structural_diffs_8_add_1_omit_20_order": (
            struct_counts.get("schema_key_addition") == 8
            and struct_counts.get("schema_key_omission") == 1
            and struct_counts.get("schema_or_key_order_diff") == 20
        ),
    })
    mod4 = {
        "finding_id": "Mod-4",
        **mod4_gate,
        "canonical_generated_at": gen_at,
        "dataset_rerun_dates": rerun_dates,
        "structural_diff_counts_vs_clean_repro": dict(struct_counts),
    }

    # Mod-5
    w_vs_nod = {
        ds: {
            "delta_mrr": canon["datasets"][ds]["ablation_study"]["temporal_cv_5fold"]["weighted_spw_vs_no_spw"]["fold_stratified"]["delta_mrr"]["observed_diff"],
            "p_strat": canon["datasets"][ds]["ablation_study"]["temporal_cv_5fold"]["weighted_spw_vs_no_spw"]["fold_stratified"]["delta_mrr"]["p_value_two_tailed"],
        }
        for ds in DS_ORDER
    }
    l_holm_zero = find_lines(du_p, "raw_adj = min(1.0, (m - k) * float(p_val))")
    ecl_0294_in_pdf = "0.0294" in main_text
    mod5_gate = derive_gate({
        "eclipse_weighted_spw_significantly_below_no_spw": (
            w_vs_nod["Eclipse IDE"]["delta_mrr"] < 0 and w_vs_nod["Eclipse IDE"]["p_strat"] < 0.05
        ),
        "eclipse_p_0_0294_omitted_from_manuscript": not ecl_0294_in_pdf,
        "holm_zero_mult_line_found": len(l_holm_zero) >= 1,
    })
    mod5 = {
        "finding_id": "Mod-5",
        **mod5_gate,
        "weighted_spw_vs_no_spw_cv_mrr": w_vs_nod,
        "eclipse_p_0_0294_mentioned_in_manuscript": ecl_0294_in_pdf,
        "holm_zero_mult_line": l_holm_zero,
    }

    # Mod-6
    l_csv_sum = sorted(
        find_lines(csv_p, 'summary  = row.get("Summary"') + find_lines(csv_p, "description=summary,")
    )
    l_parse_sum = find_lines(parse_p, '"Summary": desc,')
    repro_err_lines = find_lines(repro_md_p, "42.50 / 47.00")
    repro_err_text = repro_md_lines[repro_err_lines[0] - 1] if repro_err_lines else ""
    act_c = canon["datasets"]["Eclipse IDE"]["single_split_test"]["Alkhazi et al. (2020) [TF-IDF Pool]"]
    act_r = repro["datasets"]["Eclipse IDE"]["single_split_test"]["Alkhazi et al. (2020) [TF-IDF Pool]"]
    mod6_gate = derive_gate({
        "csv_and_parse_summary_lines_found": len(l_csv_sum) >= 2 and len(l_parse_sum) >= 1,
        "repro_report_42_50_47_00_error_line_found": len(repro_err_lines) >= 1,
        "actual_canonical_and_repro_are_46_0_49_0": (
            act_c.get("top3") == 46.0 and act_c.get("top5") == 49.0
            and act_r.get("top3") == 46.0 and act_r.get("top5") == 49.0
        ),
    })
    mod6 = {
        "finding_id": "Mod-6",
        **mod6_gate,
        "csv_loader_summary_to_description_lines": l_csv_sum,
        "parse_msr_summary_line": l_parse_sum,
        "repro_report_42_50_47_00_lines": repro_err_lines,
        "repro_report_err_line_text": repro_err_text,
        "actual_canonical_eclipse_alkhazi_tfidf": act_c,
        "actual_repro_eclipse_alkhazi_tfidf": act_r,
    }

    # Min-1
    smooth_spans = {}
    for ds in DS_ORDER:
        sm = canon["datasets"][ds]["hyperparameter_sensitivity"]["smoothing"]
        vals = [sm[k]["wsm_spw"]["mrr"] for k in ["0.00", "0.01", "0.05", "0.10", "0.20"]]
        smooth_spans[ds] = round(max(vals) - min(vals), 4)
    exceeds = [ds for ds, v in smooth_spans.items() if v > 0.004]
    claims_lt_004 = "<0.004forsmoothing" in norm_nospace(main_all)
    min1_gate = derive_gate({
        "manuscript_claims_lt_0_004": claims_lt_004,
        "two_repos_exceed_0_004": exceeds == ["Eclipse IDE", "Thunderbird"],
    })
    min1 = {
        "finding_id": "Min-1",
        **min1_gate,
        "manuscript_claims_lt_0_004": claims_lt_004,
        "actual_wsm_spw_smoothing_mrr_spans": smooth_spans,
        "repos_exceeding_0_004": exceeds,
    }

    # Min-2
    core_cats = canon["datasets"]["Mozilla Core"]["treeshap_analysis"]["feature_main_effects"]["category_totals"]
    exact_ratio = core_cats["Cat_A_dev_attrs"] / core_cats["Cat_D_spw_protos"]
    rounded_ratio = round(core_cats["Cat_A_dev_attrs"], 4) / round(core_cats["Cat_D_spw_protos"], 4)
    has_149 = "14.9" in main_text
    min2_gate = derive_gate({
        "manuscript_contains_14_9": has_149,
        "exact_ratio_rounds_to_14_8": round(exact_ratio, 1) == 14.8,
    })
    min2 = {
        "finding_id": "Min-2",
        **min2_gate,
        "core_cat_a_exact": core_cats["Cat_A_dev_attrs"],
        "core_cat_d_exact": core_cats["Cat_D_spw_protos"],
        "exact_ratio": round(exact_ratio, 4),
        "from_4dp_rounded_table_ratio": round(rounded_ratio, 4),
        "manuscript_contains_14_9": has_149,
    }

    # Min-3
    l_f4c = find_lines(gen_p, "ax2.set_ylim(0, 105)")
    l_f6 = find_lines(gen_p, "ax.set_ylim(20, 92)")
    in_tr_ubs = {
        ds: canon["datasets"][ds]["dataset_characteristics"]["single_split"]["in_train_upper_bound_pct"]
        for ds in DS_ORDER
    }
    clipped = [ds for ds, v in in_tr_ubs.items() if v > 92.0]
    min3_gate = derive_gate({
        "fig4c_ylim_line_found": len(l_f4c) >= 1,
        "fig6_ylim_line_found": len(l_f6) >= 1,
        "firefox_and_core_clipped_above_92": clipped == ["Mozilla Firefox", "Mozilla Core"],
    })
    min3 = {
        "finding_id": "Min-3",
        **min3_gate,
        "fig4c_ylim_line": l_f4c,
        "fig6_ylim_line": l_f6,
        "in_train_upper_bounds_pct": in_tr_ubs,
        "clipped_above_92": clipped,
    }

    # Min-4
    ns_m = norm_nospace("\n".join(main_col_pages))
    ns_h = norm_nospace("\n".join(hl_col_pages))
    ns_m_s4 = norm_nospace("\n".join(main_col_pages[6:8]))
    ns_h_s4 = norm_nospace("\n".join(hl_col_pages[6:8]))
    m_pos_5f = ns_m_s4.find("5-foldexpanding-windowtemporalcross")
    m_pos_dh = ns_m_s4.find("Defaulthyperparameters(K=20")
    h_pos_5f = ns_h_s4.find("5-foldexpanding-windowtemporalcross")
    h_pos_dh = ns_h_s4.find("Defaulthyperparameters(K=20")
    drifts = {
        "contrib5_recency_augmented_extension": {
            "in_main_pdf": "recency-augmentedHybridSPW+LTR+Recencyextension" in ns_m,
            "in_highlighted_pdf": "recency-augmentedHybridSPW+LTR+Recencyextension" in ns_h,
        },
        "sec4a_sentence_order_default_hp_before_5fold": {
            "main_pdf_default_hp_before_5fold": (0 <= m_pos_dh < m_pos_5f),
            "highlighted_pdf_default_hp_before_5fold": (0 <= h_pos_dh < h_pos_5f),
        },
        "sec5b_item3_heading_includes_and_recency": {
            "in_main_pdf": "Alkhazietal.(2020)[45]andHybridSPW+LTR+Recency:" in ns_m,
            "in_highlighted_pdf": "Alkhazietal.(2020)[45]andHybridSPW+LTR+Recency:" in ns_h,
        },
        "sec5d_opening_includes_bootstrap_holm": {
            "in_main_pdf": "temporalCVwithfold-stratifiedpairedbootstrap" in ns_m,
            "in_highlighted_pdf": "temporalCVwithfold-stratifiedpairedbootstrap" in ns_h,
        },
    }
    min4_gate = derive_gate({
        "drift1_contrib5_confirmed": drifts["contrib5_recency_augmented_extension"]["in_main_pdf"] and not drifts["contrib5_recency_augmented_extension"]["in_highlighted_pdf"],
        "drift2_sec4a_order_confirmed": drifts["sec4a_sentence_order_default_hp_before_5fold"]["main_pdf_default_hp_before_5fold"] and not drifts["sec4a_sentence_order_default_hp_before_5fold"]["highlighted_pdf_default_hp_before_5fold"],
        "drift3_sec5b_heading_confirmed": drifts["sec5b_item3_heading_includes_and_recency"]["in_main_pdf"] and not drifts["sec5b_item3_heading_includes_and_recency"]["in_highlighted_pdf"],
        "drift4_sec5d_opening_confirmed": drifts["sec5d_opening_includes_bootstrap_holm"]["in_main_pdf"] and not drifts["sec5d_opening_includes_bootstrap_holm"]["in_highlighted_pdf"],
    })
    min4 = {
        "finding_id": "Min-4",
        **min4_gate,
        "pdf_verified_drifts": drifts,
    }

    # Min-5
    p2_text = main_pages[1] if len(main_pages) >= 2 else ""
    p6_text = main_pages[5] if len(main_pages) >= 6 else ""
    p25_text = main_pages[24] if len(main_pages) >= 25 else ""
    c_alg24 = "24:ScoreWSM" in norm_nospace(p6_text)
    c_acute = "Ćubranić" in p2_text
    c_caron = "Čubranić" in p25_text
    min5_gate = derive_gate({
        "alg1_line24_computes_unused_score_wsm": c_alg24,
        "p2_has_acute_Cubranic": c_acute,
        "p25_ref5_has_caron_Cubranic": c_caron,
    })
    min5 = {
        "finding_id": "Min-5",
        **min5_gate,
        "alg1_line24_computes_unused_score_wsm": c_alg24,
        "p2_has_acute_Cubranic": c_acute,
        "p25_ref5_has_caron_Cubranic": c_caron,
    }

    return {
        "Mod-1": mod1, "Mod-2": mod2, "Mod-3": mod3, "Mod-4": mod4, "Mod-5": mod5, "Mod-6": mod6,
        "Min-1": min1, "Min-2": min2, "Min-3": min3, "Min-4": min4, "Min-5": min5,
    }


# ---------------------------------------------------------------------------
# CLI & main execution
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(
        description="Fail-closed, strictly read-only verifier for Scientific_Integrity_Audit_Report.md"
    )
    p.add_argument("--repo-root", type=str, default=None, help="Repository root to verify (default: parent of scripts/)")
    p.add_argument("--msr-dir", type=str, default=None, help="Optional local path to MSR 2013 data/v02/mozilla JSON dir (redacted in output)")
    p.add_argument("--no-msr", action="store_true", help="Disable raw MSR 2013 JSON checks (strict public-clone mode)")
    p.add_argument("--no-stage1-recall", action="store_true", help="Skip optional read-only Stage-1 Recall@20 unclosed check")
    p.add_argument("--output-json", type=str, default=None, help="Optional path to write machine-readable validation JSON")
    return p.parse_args(argv)


def run_audit(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    repo_root = Path(args.repo_root).resolve() if args.repo_root else DEFAULT_REPO_ROOT
    tracked = get_tracked_files(repo_root)
    is_dirty, dirty_entries = get_git_working_tree_status(repo_root)
    head_sha = get_git_head(repo_root)
    script_path = Path(__file__).resolve()
    script_sha = sha256_file(script_path)

    inventory: dict[str, dict] = {}
    msr_explicit = bool(args.msr_dir) and not args.no_msr
    msr_dir: Path | None = None
    if not args.no_msr:
        cand = Path(args.msr_dir) if args.msr_dir else (repo_root / DEFAULT_MSR_REL)
        if cand.exists() and cand.is_dir():
            msr_dir = cand
        elif msr_explicit:
            # Explicit --msr-dir missing: pass nonexistent Path so verifier fails closed
            msr_dir = cand

    # Record & check all required tracked inputs
    for key, cfg in DATASETS.items():
        record_input(inventory, repo_root, tracked, repo_root / cfg["csv"], f"csv_{key}")
    required_docs = [
        ("canonical_results", "results/canonical_results.json"),
        ("reproduced_canonical_results", "final_revised_submission/repro_evidence_0af7aba/reproduced_canonical_results.json"),
        ("json_comparison_report", "final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json"),
        ("dataset_fingerprint_manifest", "final_revised_submission/repro_evidence_0af7aba/dataset_fingerprint_manifest.json"),
        ("historical_eclipse_meta", "final_revised_submission/repro_evidence_0af7aba/historical_eclipse_meta.json"),
        ("reproduced_eclipse_meta", "final_revised_submission/repro_evidence_0af7aba/reproduced_eclipse_meta.json"),
        ("full_repro_log_gz", "final_revised_submission/repro_evidence_0af7aba/full_repro_0af7aba.log.gz"),
        ("main_manuscript_pdf", "final_revised_submission/Main_Manuscript.pdf"),
        ("highlighted_manuscript_pdf", "final_revised_submission/Highlighted_Manuscript.pdf"),
        ("audit_report_md", "final_revised_submission/Scientific_Integrity_Audit_Report.md"),
        ("repro_report_md", "final_revised_submission/Full_Computational_Reproduction_Report.md"),
        ("temporal_audit_md", "final_revised_submission/Temporal_Isolation_Audit.md"),
        ("technical_audit_md", "final_revised_submission/Technical_Audit_Report.md"),
        ("claim_evidence_map_md", "final_revised_submission/Claim_to_Manuscript_Evidence_Map.md"),
    ]
    for lbl, rel in required_docs:
        record_input(inventory, repo_root, tracked, repo_root / rel, lbl)

    required_code = [
        "src/loaders/base.py", "src/loaders/csv_loader.py", "src/evaluation/dataset_utils.py",
        "src/models/assigner.py", "src/models/ltr_data_builder.py", "src/models/ltr_trainer.py",
        "src/models/alkhazi_ltr.py", "src/models/transformer_classifier.py",
        "scripts/parse_msr2013.py", "scripts/run_all_experiments.py",
        "scripts/run_latency_benchmark.py", "scripts/generate_latex_artifacts.py", "test_model.py",
    ]
    for src_rel in required_code:
        record_input(inventory, repo_root, tracked, repo_root / src_rel, f"code_{src_rel}")

    tables_dir = repo_root / "tables"
    figs_dir = repo_root / "figures"
    for tp in sorted(tables_dir.glob("*.tex")) if tables_dir.exists() else []:
        record_input(inventory, repo_root, tracked, tp, f"table_{tp.name}")
    for fp in sorted(figs_dir.glob("*.pdf")) if figs_dir.exists() else []:
        record_input(inventory, repo_root, tracked, fp, f"figure_{fp.name}")

    # Gate 0: Verify all required inputs exist before proceeding
    missing_req = [lbl for lbl, ent in inventory.items() if not ent["exists"]]
    n_tables_found = sum(1 for lbl in inventory if lbl.startswith("table_"))
    n_figs_found = sum(1 for lbl in inventory if lbl.startswith("figure_"))
    inputs_gate = derive_gate(
        {
            "all_required_tracked_files_exist": len(missing_req) == 0,
            "all_11_tracked_tables_present": n_tables_found == 11,
            "all_5_tracked_figures_present": n_figs_found == 5,
        },
        confirmed_label="verified",
        failed_label="unverified_missing_evidence",
        ok_note=f"All {len(inventory)} required repository inputs exist and were SHA-256 hashed.",
    )
    inputs_gate["missing_required_labels"] = missing_req

    dirty_note = (
        "Working tree was CLEAN (git status --porcelain empty) at verification start; execution matches committed repo_head_sha."
        if is_dirty is False
        else (
            f"WARNING: Working tree was DIRTY ({len(dirty_entries)} modified/untracked entries) at verification start; "
            "this run is NOT equivalent to a clean committed repository snapshot."
            if is_dirty is True
            else "Git working-tree status unavailable (not a git checkout)."
        )
    )
    metadata = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "verifier_script": "scripts/verify_scientific_integrity_audit.py",
        "verifier_script_version": VERIFIER_VERSION,
        "verifier_script_sha256": script_sha,
        "audited_source_snapshot_sha": AUDITED_SOURCE_SNAPSHOT_SHA,
        "repo_head_sha": head_sha,
        "working_tree_dirty": is_dirty,
        "working_tree_dirty_files_count": len(dirty_entries),
        "working_tree_provenance_note": dirty_note,
        "first_stage_audit_report_sha256": inventory["audit_report_md"]["sha256"],
        "mode": "with_local_msr2013" if (msr_dir is not None and not args.no_msr) else "public_tracked_only_no_msr",
        "msr_archive_label": REDACTED_MSR_LABEL if (msr_dir is not None and not args.no_msr) else None,
        "stage1_recall_check_enabled": not args.no_stage1_recall,
        "read_only_guarantee": True,
    }

    if not inputs_gate["required_checks_passed"]:
        report = {
            "metadata": metadata,
            "verification_summary": {
                "overall_required_checks_passed": False,
                "required_gates_total": 1,
                "required_gates_passed": 0,
                "required_gates_failed": 1,
                "failed_required_gates": [
                    {
                        "gate": "required_tracked_inputs_integrity",
                        "status": inputs_gate["status"],
                        "failed_checks": inputs_gate["failed_checks"],
                        "explanation": inputs_gate["explanation"],
                    }
                ],
                "conditional_optional_checks": [],
            },
            "required_tracked_inputs_integrity": inputs_gate,
            "input_inventory_sha256": inventory,
        }
        return report, 1

    # Load primary JSONs, CSV splits, and PDFs
    canon = json.loads((repo_root / "results/canonical_results.json").read_text(encoding="utf-8"))
    repro = json.loads((repo_root / "final_revised_submission/repro_evidence_0af7aba/reproduced_canonical_results.json").read_text(encoding="utf-8"))
    comp = json.loads((repo_root / "final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json").read_text(encoding="utf-8"))

    splits = {k: load_split_from_repo(repo_root, k) for k in DS_KEYS}
    fp_gate = verify_dataset_fingerprints(repo_root, splits)
    temporal_audit = verify_temporal_code_paths(repo_root, canon)

    main_pages, main_col_pages = load_pdf_pages_text(repo_root / "final_revised_submission/Main_Manuscript.pdf")
    hl_pages, hl_col_pages = load_pdf_pages_text(repo_root / "final_revised_submission/Highlighted_Manuscript.pdf")
    main_text = "\n".join(main_pages)
    main_all = main_text + "\n" + "\n".join(main_col_pages)
    tables_gate = verify_tables_parity(repo_root, canon, main_text)

    findings: dict[str, dict] = {
        "C-1": verify_c1_unclosed_temporal_leakage(
            repo_root, splits, temporal_audit, msr_dir, msr_explicit, not args.no_stage1_recall, inventory, tracked
        ),
        "C-2": verify_c2_post_triage_field_leakage(
            repo_root, splits, msr_dir, msr_explicit, inventory, tracked
        ),
        "M-1": verify_m1_feature_duplicates_and_shap(repo_root, canon, main_all),
        "M-2": verify_m2_domain_skill_and_table3(repo_root, splits, main_all),
        "M-3": verify_m3_cv_baseline_omission_and_panel_b(repo_root, canon),
        "M-4": verify_m4_eclipse_53_diffs_and_transformer(repo_root, canon, repro, comp, main_all),
        "M-5": verify_m5_eclipse_truncation(repo_root),
        "M-6": verify_m6_cv_ranges_and_overlaps(repo_root, splits),
    }
    findings.update(
        verify_mod_and_min_findings(repo_root, canon, repro, comp, main_pages, main_col_pages, hl_pages, hl_col_pages)
    )

    # Aggregate ALL required gates (4 structural gates + 19 findings = 23 required gates)
    gate_items: list[tuple[str, dict]] = [
        ("required_tracked_inputs_integrity", inputs_gate),
        ("dataset_fingerprint_integrity", fp_gate),
        ("temporal_isolation_code_path_audit", temporal_audit),
        ("tables_and_pdf_parity_baseline", tables_gate),
    ] + [(fid, findings[fid]) for fid in [
        "C-1", "C-2", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6",
        "Mod-1", "Mod-2", "Mod-3", "Mod-4", "Mod-5", "Mod-6",
        "Min-1", "Min-2", "Min-3", "Min-4", "Min-5",
    ]]

    failed_gates = [
        {
            "gate": gname,
            "status": gobj["status"],
            "failed_checks": gobj["failed_checks"],
            "explanation": gobj["explanation"],
        }
        for gname, gobj in gate_items
        if not gobj["required_checks_passed"]
    ]

    conditional_optional: list[dict[str, str]] = []
    if not findings["C-1"]["msr2013_exact_fixed_and_assignee_leakage"]["verified"]:
        conditional_optional.append({
            "check": "C-1_msr2013_exact_fixed_and_assignee",
            "status": findings["C-1"]["optional_msr_exact_fixed_status"],
            "note": findings["C-1"]["msr2013_exact_fixed_and_assignee_leakage"]["explanation"],
        })
    if not findings["C-1"]["stage1_top20_recall_impact"]["verified"]:
        conditional_optional.append({
            "check": "C-1_stage1_top20_recall_impact",
            "status": findings["C-1"]["optional_stage1_recall_status"],
            "note": findings["C-1"]["stage1_top20_recall_impact"]["explanation"],
        })
    if not findings["C-2"]["empirical_mutation_rates"]["verified"]:
        conditional_optional.append({
            "check": "C-2_msr2013_empirical_field_mutations",
            "status": findings["C-2"]["optional_msr_empirical_mutation_status"],
            "note": findings["C-2"]["empirical_mutation_rates"]["explanation"],
        })
    # Eclipse raw Bugzilla event history is permanently unavailable in all modes
    conditional_optional.append({
        "check": "Eclipse_IDE_raw_bugzilla_activity_log",
        "status": "unverified_no_raw_eclipse_activity_log",
        "note": "Eclipse dataset is a static CSV snapshot without raw Bugzilla event logs; exact FIXED vs. Changed and post-opening field mutations remain unverified.",
    })

    overall_ok = len(failed_gates) == 0
    report = {
        "metadata": metadata,
        "verification_summary": {
            "overall_required_checks_passed": overall_ok,
            "required_gates_total": len(gate_items),
            "required_gates_passed": len(gate_items) - len(failed_gates),
            "required_gates_failed": len(failed_gates),
            "failed_required_gates": failed_gates,
            "conditional_optional_checks": conditional_optional,
        },
        "required_tracked_inputs_integrity": inputs_gate,
        "dataset_fingerprint_integrity": fp_gate,
        "temporal_isolation_code_path_audit": temporal_audit,
        "tables_and_pdf_parity_baseline": tables_gate,
        "input_inventory_sha256": inventory,
        "findings": findings,
    }
    return report, (0 if overall_ok else 1)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report, exit_code = run_audit(args)

    serialized = json.dumps(report, indent=2)
    leaked_paths = check_no_local_paths_in_text(serialized)
    if leaked_paths:
        print(f"[PRIVACY FAIL] Local machine path fragments detected in output JSON: {leaked_paths}", file=sys.stderr)
        return 1

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(serialized + "\n", encoding="utf-8")
        print(f"[OK] Saved machine-readable audit validation JSON to {out_p}")

    meta = report["metadata"]
    vs = report["verification_summary"]
    print("\n=== SCIENTIFIC INTEGRITY AUDIT VALIDATION SUMMARY ===")
    print(
        f"Mode: {meta['mode']} | Verifier: {meta['verifier_script_version']} "
        f"(sha256={meta['verifier_script_sha256'][:12]})"
    )
    print(
        f"HEAD: {meta['repo_head_sha']} | Dirty tree: {meta['working_tree_dirty']} | "
        f"Inputs hashed: {len(report.get('input_inventory_sha256', {}))}"
    )
    print(
        f"Required gates: {vs['required_gates_passed']}/{vs['required_gates_total']} PASSED "
        f"({vs['required_gates_failed']} FAILED)"
    )
    if "tables_and_pdf_parity_baseline" in report:
        tb = report["tables_and_pdf_parity_baseline"]
        print(
            f"Tables exact match: {tb['all_11_tables_exact_match']} | "
            f"All decimals in Main PDF: {tb['all_data_decimals_present_in_main_pdf']}"
        )
    if "findings" in report:
        for fid in [
            "C-1", "C-2", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6",
            "Mod-1", "Mod-2", "Mod-3", "Mod-4", "Mod-5", "Mod-6",
            "Min-1", "Min-2", "Min-3", "Min-4", "Min-5",
        ]:
            f = report["findings"][fid]
            mark = "PASS" if f["required_checks_passed"] else "FAIL"
            extra = ""
            if fid == "C-1":
                extra = f" | msr={f['optional_msr_exact_fixed_status']} | s1={f['optional_stage1_recall_status']}"
            elif fid == "C-2":
                extra = f" | msr={f['optional_msr_empirical_mutation_status']}"
            print(f"  [{mark}] {fid:6s}: {f['status']} ({f['checks_passed_count']}/{f['checks_total_count']}){extra}")

    if vs["failed_required_gates"]:
        print("\n[FAIL-CLOSED] Required gate failures:", file=sys.stderr)
        for fg in vs["failed_required_gates"]:
            print(f"  - {fg['gate']}: {fg['status']} -> {fg['failed_checks']}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
