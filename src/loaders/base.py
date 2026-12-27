"""
src/loaders/base.py

Shared utilities used by every data loader:
  - map_severity()     : Normalises raw severity strings → 'critical' / 'normal' / 'minor'.
  - build_developers() : Converts a dev_stats dict into Developer objects + a resolutions map.

All loaders return data in the same format so the Router can freely combine them.
"""

from __future__ import annotations

import logging
from src.models.developer import Developer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Severity mapping
# ---------------------------------------------------------------------------

_CRITICAL_LABELS: frozenset[str] = frozenset(
    {"blocker", "critical", "crash", "major", "bug"}
)
_MINOR_LABELS: frozenset[str] = frozenset(
    {"trivial", "minor", "enhancement", "feature-request", "feature request"}
)

_PLACEHOLDER_SENTINELS: frozenset[str] = frozenset(
    {"", "none", "null", "nan", "{}", "unknown", "unknown user", "unassigned"}
)


def is_placeholder_assignee(assignee: str, real_name: str = "") -> bool:
    """Return True if the assignee/real_name represents a non-human placeholder or triage inbox."""
    a = (assignee or "").strip().lower()
    rn = (real_name or "").strip().lower()
    primary = rn or a

    if primary in _PLACEHOLDER_SENTINELS or a in _PLACEHOLDER_SENTINELS:
        return True
    if a.endswith(".bugs") or rn.endswith(".bugs"):
        return True
    if "nobody" in a or "nobody" in rn:
        return True
    if (
        a.endswith("-inbox")
        or rn.endswith("-inbox")
        or " inbox" in rn
        or a == "inbox"
        or rn == "inbox"
        or "triaged" in a
        or "triaged" in rn
    ):
        return True
    if a.startswith(("general@", "default@", "triage@", "unassigned@", "bugzilla-daemon@")):
        return True
    if a in {"cq-bot", "auto-sync", "commit-queue"}:
        return True
    return False


def map_severity(raw: str) -> str:
    """
    Normalise a raw severity/label string to one of: 'critical', 'normal', 'minor'.

    Parameters
    ----------
    raw : Any severity string from Bugzilla, GitHub labels, CSV columns, etc.

    Returns
    -------
    'critical', 'minor', or 'normal' (default).
    """
    cleaned = (raw or "").lower().strip()
    if cleaned in _CRITICAL_LABELS:
        return "critical"
    if cleaned in _MINOR_LABELS:
        return "minor"
    return "normal"


# ---------------------------------------------------------------------------
# Developer builder
# ---------------------------------------------------------------------------

def build_developers(dev_stats: dict) -> tuple[list[Developer], dict]:
    """
    Convert a dev_stats dictionary into a list of Developer objects and a resolutions map.

    dev_stats format (produced by every loader):
    {
        "username_or_name": {
            "name":             str,
            "bugs_fixed":       int,
            "total_fix_time":   float,   # hours
            "components":       set[str],
            "resolved_bug_ids": list[int | str],
        },
        ...
    }

    Missing metrics use neutral baselines:
      - success_rate = 100  (penalise only when re-open data exists)
      - workload     = 0    (assume available; override when live data exists)

    Returns
    -------
    developers  : list[Developer]
    resolutions : dict mapping bug_id -> developer_id
    """
    developers: list[Developer] = []
    resolutions: dict = {}
    dev_id = 1

    for key in sorted(dev_stats.keys()):
        stats = dev_stats[key]
        n: int = stats["bugs_fixed"]
        if n == 0:
            continue

        avg_fix_time: float = stats["total_fix_time"] / n
        # Domain skill: 50 base + 10 per unique non-empty component worked on, capped at 100
        non_empty_comps = {c for c in stats["components"] if c}
        domain_skill: float = min(100.0, 50.0 + len(non_empty_comps) * 10.0)

        dev = Developer(
            id=dev_id,
            name=stats["name"],
            experience=n,
            fix_time=avg_fix_time,
            success_rate=100.0,  # neutral baseline
            workload=0.0,        # neutral baseline
            domain_skill=domain_skill,
        )
        developers.append(dev)

        for bug_id in stats.get("resolved_bug_ids", []):
            resolutions[bug_id] = dev_id

        dev_id += 1

    logger.debug("Built %d developers, %d resolution mappings.", len(developers), len(resolutions))
    return developers, resolutions


def build_developers_for_subset(
    subset_bugs: list,
    resolutions: dict,
    id_to_name: dict[int, str],
) -> list[Developer]:
    """
    Build Developer objects whose aggregate metrics (experience, fix_time, domain_skill)
    are computed strictly from `subset_bugs` (zero test leakage) while retaining canonical
    developer IDs from `resolutions`.
    """
    agg: dict[int, dict] = {}
    for bug in subset_bugs:
        did = resolutions.get(bug.id)
        if did is None:
            continue
        if did not in agg:
            agg[did] = {
                "bugs_fixed": 0,
                "total_fix_time": 0.0,
                "components": set(),
            }
        agg[did]["bugs_fixed"] += 1
        agg[did]["total_fix_time"] += getattr(bug, "fix_time_hours", 24.0)
        if bug.module:
            agg[did]["components"].add(bug.module)

    developers: list[Developer] = []
    for did in sorted(agg.keys()):
        st = agg[did]
        n = st["bugs_fixed"]
        avg_ft = st["total_fix_time"] / n if n > 0 else 24.0
        ds = min(100.0, 50.0 + len(st["components"]) * 10.0)
        developers.append(
            Developer(
                id=did,
                name=id_to_name.get(did, str(did)),
                experience=n,
                fix_time=avg_ft,
                success_rate=100.0,
                workload=0.0,
                domain_skill=ds,
            )
        )
    return developers
