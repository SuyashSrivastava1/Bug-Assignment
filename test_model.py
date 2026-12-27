"""
test_model.py — Evaluation suite for the Bug-to-Developer Assignment System.

Runs four types of tests:

  1. Unit Tests         — Verify Bug, Developer, and BugAssigner work in isolation.
  2. Loader Tests       — Verify the CSV loader parses the Eclipse dataset correctly.
  3. Accuracy Tests     — Train/test split on Eclipse data; measure Top-1/3/5 accuracy,
                          Mean Reciprocal Rank (MRR), and per-severity breakdown.
  4. Edge Case Tests    — Empty descriptions, unknown severity, empty developer pool, etc.

Accuracy Metrics Explained
--------------------------
  Top-1 Accuracy : The correct developer is the #1 recommendation.
  Top-3 Accuracy : The correct developer appears anywhere in the top-3 recommendations.
  Top-5 Accuracy : The correct developer appears anywhere in the top-5 recommendations.
  MRR            : Mean Reciprocal Rank — 1/rank of the first correct answer, averaged
                   across all test bugs. A perfect score is 1.0.

These are the standard metrics used in academic bug triaging research.

Usage
-----
    python test_model.py               # Run all tests
    python test_model.py --quick       # Run with a smaller test set (faster)
    python test_model.py --unit-only   # Skip accuracy tests (no CSV needed)
"""

import sys
import time
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Evaluate the Bug Assignment model.")
parser.add_argument("--quick",     action="store_true", help="Use 200 test bugs instead of all")
parser.add_argument("--unit-only", action="store_true", help="Run only unit + edge case tests")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Test runner helpers
# ---------------------------------------------------------------------------

PASS  = "[PASS]"
FAIL  = "[FAIL]"
SKIP  = "[SKIP]"
INFO  = "[INFO]"

_results = {"passed": 0, "failed": 0, "skipped": 0}


def section(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def test(name: str, condition: bool, detail: str = ""):
    if condition:
        _results["passed"] += 1
        print(f"  {PASS}  {name}")
    else:
        _results["failed"] += 1
        msg = f"  {FAIL}  {name}"
        if detail:
            msg += f"\n         Detail: {detail}"
        print(msg)


def skip(name: str, reason: str = ""):
    _results["skipped"] += 1
    msg = f"  {SKIP}  {name}"
    if reason:
        msg += f"  ({reason})"
    print(msg)


def info(msg: str):
    print(f"  {INFO}  {msg}")


# ===========================================================================
# SECTION 1 — Unit Tests
# ===========================================================================

section("1. Unit Tests — Models")

from src.models.bug import Bug
from src.models.developer import Developer
from src.models.assigner import BugAssigner

# Bug
b = Bug(id=1, description="App crashes on startup", severity="CRITICAL", module="core")
test("Bug: id stored correctly",          b.id == 1)
test("Bug: description stored correctly", b.description == "App crashes on startup")
test("Bug: severity lowercased",          b.severity == "critical")
test("Bug: module stored correctly",      b.module == "core")
test("Bug: vector is None before fit",    b.vector is None)

# Developer
d = Developer(id=7, name="Alice", experience=50, fix_time=3.5,
              success_rate=95, workload=40, domain_skill=80)
test("Developer: all fields stored",   d.name == "Alice" and d.experience == 50)
test("Developer: no mocked on_leave attr", not hasattr(d, "on_leave"))

# BugAssigner — untrained
assigner = BugAssigner()
try:
    assigner.assign(b)
    test("BugAssigner: raises RuntimeError before fit", False, "No exception was raised")
except RuntimeError:
    test("BugAssigner: raises RuntimeError before fit", True)

# BugAssigner — minimal training
bugs_train = [
    Bug(101, "crash in login module",        "critical", "auth"),
    Bug(102, "CSS misalignment on homepage", "minor",    "ui"),
    Bug(103, "memory leak in worker thread", "critical", "backend"),
]
devs = [
    Developer(1, "Alice", experience=10, fix_time=2.0,  success_rate=100, workload=0, domain_skill=70),
    Developer(2, "Bob",   experience=5,  fix_time=5.0,  success_rate=100, workload=0, domain_skill=60),
    Developer(3, "Carol", experience=3,  fix_time=8.0,  success_rate=100, workload=0, domain_skill=50),
]
resolutions = {101: 1, 102: 2, 103: 1}

assigner.fit(bugs_train, devs, resolutions)
test("BugAssigner: fit() completes without error", assigner._historical_dense is not None)

new_bug = Bug(200, "crash when logging in as admin user", "critical", "auth")
best, rankings, weights, signals = assigner.assign(new_bug, k=3)
test("BugAssigner: assign() returns a developer",    best is not None)
test("BugAssigner: rankings is a non-empty list",    len(rankings) > 0)
test("BugAssigner: weights are returned",            weights is not None and len(weights) == 6)
test("BugAssigner: weights sum to 1.0",              abs(float(weights.sum()) - 1.0) < 1e-6)
test("BugAssigner: signals dict is returned",        isinstance(signals, dict) and "severity_score" in signals)
test("BugAssigner: best dev is top of rankings",     rankings[0][0].name == best.name)
test("BugAssigner: scores are descending",
     all(rankings[i][1] >= rankings[i+1][1] for i in range(len(rankings)-1)))

# Dynamic weight engine — now powered by 6-Prototype Semantic Weighting
section("1b. Unit Tests — Dynamic Weight Engine (Semantic Prototypes)")

# We need a fitted assigner to call _compute_semantic_weights
# Use the already-fitted assigner from above (trained on bugs_train + devs)
bug_crash = Bug(1, "production outage crash critical server down", "critical", "backend")
bug_css   = Bug(2, "typo alignment css padding margin cosmetic",   "minor",    "ui")
bug_leak  = Bug(3, "memory leak threading concurrent deadlock",    "normal",   "backend")

w_crash, s_crash = assigner._compute_semantic_weights(bug_crash)
w_css,   s_css   = assigner._compute_semantic_weights(bug_css)
w_leak,  s_leak  = assigner._compute_semantic_weights(bug_leak)

test("DynWeights: crash bug sums to 1.0",  abs(float(w_crash.sum()) - 1.0) < 1e-6)
test("DynWeights: css bug sums to 1.0",    abs(float(w_css.sum())   - 1.0) < 1e-6)
test("DynWeights: leak bug sums to 1.0",   abs(float(w_leak.sum())  - 1.0) < 1e-6)
test("DynWeights: no negatives in weights", all(v >= 0 for w in [w_crash, w_css, w_leak] for v in w))

# Verify signal direction — crash bug (critical) should weight FixTime (index 1) heavily
test("DynWeights: crash bug weights FixTime highest",
     w_crash[1] == max(w_crash), f"Weights: {[round(v,3) for v in w_crash]}")

# CSS/cosmetic bug (minor) should weight Workload (index 3) heavily
test("DynWeights: css bug weights Workload highest",
     w_css[3] == max(w_css), f"Weights: {[round(v,3) for v in w_css]}")

# Complex bug should weight Experience (0) meaningfully
test("DynWeights: complex bug Experience > minor threshold",
     w_leak[0] > 0.10, f"Experience weight: {w_leak[0]:.3f}")

# Each bug should get different weights
test("DynWeights: crash != css (uniqueness)",  list(w_crash) != list(w_css))
test("DynWeights: crash != leak (uniqueness)", list(w_crash) != list(w_leak))
test("DynWeights: css != leak (uniqueness)",   list(w_css)   != list(w_leak))

# Signals dict has the required keys — now prototype similarity scores
required_keys = {
    "experience", "fix_time", "success_rate", "workload", "domain_skill", "knn_affinity",
    "severity_score", "weight_vector"
}
test("DynWeights: signals dict has all keys", required_keys.issubset(s_crash.keys()))

# Prototype similarity scores should all be in [-1, 1] range
test("DynWeights: experience proto score in [-1,1]",   -1.0 <= s_crash["experience"]   <= 1.0)
test("DynWeights: fix_time proto score in [-1,1]",     -1.0 <= s_crash["fix_time"]      <= 1.0)
test("DynWeights: success_rate proto score in [-1,1]", -1.0 <= s_crash["success_rate"] <= 1.0)
test("DynWeights: workload proto score in [-1,1]",     -1.0 <= s_css["workload"]        <= 1.0)

# Severity score bounds
test("DynWeights: severity_score in [0,1]",  0.0 <= s_crash["severity_score"] <= 1.0)

# Critical bug should have higher fix_time prototype similarity than a minor bug
test("DynWeights: crash has higher fix_time score than css",
     s_crash["fix_time"] > s_css["fix_time"],
     f"crash fix_time={s_crash['fix_time']:.4f}, css fix_time={s_css['fix_time']:.4f}")

# Minor bug should have higher workload prototype similarity than critical bug
test("DynWeights: css has higher workload score than crash",
     s_css["workload"] > s_crash["workload"],
     f"css workload={s_css['workload']:.4f}, crash workload={s_crash['workload']:.4f}")

# ===========================================================================
# SECTION 2 — Edge Case Tests
# ===========================================================================

section("2. Edge Case Tests")

# Empty description
edge_bug = Bug(999, "", "normal", "general")
best_e, rankings_e, weights_e, signals_e = assigner.assign(edge_bug, k=3)
test("Edge: empty description doesn't crash", True)  # If we get here, no exception was raised

# Unknown severity falls back to normal (severity_score=0.5)
edge_bug2 = Bug(998, "some bug", "UNKNOWN_SEVERITY", "ui")
_, _, w2, s2 = assigner.assign(edge_bug2, k=3)
test("Edge: unknown severity uses fallback weights", w2 is not None and abs(float(w2.sum()) - 1.0) < 1e-6)
test("Edge: unknown severity has severity_score 0.5", abs(s2["severity_score"] - 0.5) < 1e-6)

# Placeholder Scrubber Tests
from src.loaders.base import is_placeholder_assignee
test("Scrubber: catches literal None", is_placeholder_assignee("None", "None") is True)
test("Scrubber: catches *.bugs inbox", is_placeholder_assignee("general@js.bugs", "general@js.bugs") is True)
test("Scrubber: catches Eclipse *-inbox", is_placeholder_assignee("jdt-text-inbox", "JDT-Text-Inbox") is True)
test("Scrubber: catches Platform UI Triaged", is_placeholder_assignee("platform-ui-triaged", "Platform UI Triaged") is True)
test("Scrubber: preserves stefanh@inbox.com", is_placeholder_assignee("stefanh@inbox.com", "stefanh@inbox.com") is False)
test("Scrubber: preserves neil.parkwaycc.co.uk@bluebottle.com", is_placeholder_assignee("neil.parkwaycc.co.uk@bluebottle.com", "neil.parkwaycc.co.uk@bluebottle.com") is False)

# Zero-Leakage Temporal Isolation Test
t_bugs = [
    Bug(1001, "crash in parser", "critical", "core", created_at=100.0, closed_at=110.0, fix_time_hours=10.0),
    Bug(1002, "crash in lexer",  "critical", "core", created_at=200.0, closed_at=250.0, fix_time_hours=50.0),
    Bug(1003, "ui layout bug",   "minor",    "ui",   created_at=300.0, closed_at=400.0, fix_time_hours=100.0),
]
t_devs = [Developer(1, "Alice", experience=999, fix_time=999.0, success_rate=100.0, workload=0.0, domain_skill=99.0)]
t_res = {1001: 1, 1002: 1, 1003: 1}
t_assigner = BugAssigner()
t_assigner.fit(t_bugs, t_devs, t_res)
_, exp_q, ft_q, ds_q, cm_q = t_assigner._get_temporal_stats(t_devs[0], t_bugs[1], bug_idx=1)
test("Temporal: exp excludes current/future bugs", exp_q == 1.0, f"Expected 1.0, got {exp_q}")
test("Temporal: fix_time uses only prior closed bugs", abs(ft_q - 10.0) < 1e-6, f"Expected 10.0, got {ft_q}")
test("Temporal: comp_match true for prior component", cm_q is True)
_, _, _, _, cm_ui = t_assigner._get_temporal_stats(t_devs[0], t_bugs[2], bug_idx=2)
test("Temporal: comp_match false for unseen component", cm_ui is False)

# Single developer (no comparison possible, everyone gets 1.0)
single_dev = [Developer(1, "Solo", experience=10, fix_time=2.0, success_rate=100, workload=0, domain_skill=70)]
assigner_single = BugAssigner()
assigner_single.fit(bugs_train, single_dev, {101: 1, 102: 1, 103: 1})
best_s, rankings_s, _, _ = assigner_single.assign(new_bug, k=3)
test("Edge: single developer is returned as best", best_s is not None and best_s.name == "Solo")


# ===========================================================================
# SECTION 3 — Loader Tests
# ===========================================================================

section("3a. Loader Tests — Eclipse CSV")

CSV_PATH = Path("data") / "eclipse" / "final dataset for work ecllipse.csv"

if not CSV_PATH.exists():
    skip("CSV load: file exists",         f"Not found at {CSV_PATH}")
    skip("CSV load: returns > 0 bugs",    "Skipped — no CSV")
    skip("CSV load: returns > 0 devs",    "Skipped — no CSV")
    skip("CSV load: all bugs have ids",   "Skipped — no CSV")
    skip("CSV load: no empty summaries",  "Skipped — no CSV")
    csv_bugs, csv_dev_stats = None, None
else:
    from src.loaders.csv_loader import load as csv_load
    t0 = time.time()
    csv_bugs, csv_dev_stats = csv_load(CSV_PATH)
    elapsed = time.time() - t0

    test("CSV load: file parses without error",   True)
    test("CSV load: returns > 0 bugs",            len(csv_bugs) > 0,   f"Got {len(csv_bugs)}")
    test("CSV load: returns > 0 devs",            len(csv_dev_stats) > 0)
    test("CSV load: all bugs have non-empty id",  all(b.id for b in csv_bugs))
    test("CSV load: no empty descriptions",       all(b.description.strip() for b in csv_bugs))
    test("CSV load: all severities are valid",
         all(b.severity in ("critical", "normal", "minor") for b in csv_bugs))
    info(f"Loaded {len(csv_bugs):,} bugs and {len(csv_dev_stats):,} developers in {elapsed:.2f}s")


# ===========================================================================
# SECTION 3b — Loader Tests: Bugzilla corpus
# ===========================================================================

section("3b. Loader Tests — Bugzilla Corpus")

from src.loaders.bugzilla_loader import load as bugzilla_load, DEFAULT_BUGZILLA_PATH

# Always test: missing file must never crash the pipeline
bzl_missing_bugs, bzl_missing_devs = bugzilla_load(Path("nonexistent_path_xyz.txt"))
test("Bugzilla: missing file returns empty list (no crash)",
     isinstance(bzl_missing_bugs, list) and len(bzl_missing_bugs) == 0)
test("Bugzilla: missing file returns empty dev_stats",
     isinstance(bzl_missing_devs, dict) and len(bzl_missing_devs) == 0)

if not DEFAULT_BUGZILLA_PATH.exists():
    skip("Bugzilla load: file present",           f"Not found at {DEFAULT_BUGZILLA_PATH}")
    skip("Bugzilla load: returns > 0 bugs",       "Skipped — corpus not downloaded")
    skip("Bugzilla load: dev_stats always empty", "Skipped — corpus not downloaded")
    skip("Bugzilla load: all descriptions non-empty", "Skipped — corpus not downloaded")
    skip("Bugzilla load: all severities valid",   "Skipped — corpus not downloaded")
    skip("Bugzilla load: bug ids are unique",      "Skipped — corpus not downloaded")
    bzl_bugs = None
else:
    t0 = time.time()
    bzl_bugs, bzl_devs = bugzilla_load(DEFAULT_BUGZILLA_PATH)
    elapsed_bzl = time.time() - t0

    test("Bugzilla load: file parses without error", True)
    test("Bugzilla load: returns > 0 bugs",
         len(bzl_bugs) > 0, f"Got {len(bzl_bugs)}")
    test("Bugzilla load: dev_stats is always empty (context-only)",
         len(bzl_devs) == 0)
    test("Bugzilla load: all descriptions non-empty",
         all(b.description.strip() for b in bzl_bugs))
    test("Bugzilla load: all severities valid",
         all(b.severity in ("critical", "normal", "minor") for b in bzl_bugs))
    all_ids = [b.id for b in bzl_bugs]
    test("Bugzilla load: bug ids are unique",
         len(all_ids) == len(set(all_ids)))
    info(f"Loaded {len(bzl_bugs):,} Bugzilla bug descriptions in {elapsed_bzl:.2f}s")


# ===========================================================================
# SECTION 4 — Accuracy Evaluation (Train / Test Split)
# ===========================================================================

section("4. Accuracy Evaluation — Train / Test Split on Eclipse Dataset")

import tempfile as _tempfile
from src.models.ltr_data_builder import LTRDataBuilder as _Section4LTRBuilder
from src.models.ltr_trainer import LTRTrainer as _Section4LTRTrainer


def train_isolated_temp_ltr_assigner(
    train_bugs: list,
    train_devs: list,
    resolutions: dict,
    k: int = 20,
) -> tuple[BugAssigner, _tempfile.TemporaryDirectory, Path]:
    """
    Fit BugAssigner and train a fresh temporary LTR checkpoint strictly on
    train_bugs inside an isolated tempfile.TemporaryDirectory().

    Never loads or mutates ignored local checkpoints such as models/ltr_ranker.json.
    """
    assigner_eval = BugAssigner()
    assigner_eval.fit(train_bugs, train_devs, resolutions)

    tmp_ltr_dir = _tempfile.TemporaryDirectory(prefix="bug_assign_test_ltr_")
    tmp_ltr_path = Path(tmp_ltr_dir.name) / "ltr_ranker_temp.json"

    builder = _Section4LTRBuilder(assigner_eval)
    X_tr, y_tr, grp_tr, _fnames_tr = builder.build_training_data(train_bugs, resolutions, k=k)
    trainer = _Section4LTRTrainer()
    trainer.train(X_tr, y_tr, grp_tr)
    trainer.save_model(str(tmp_ltr_path))
    assigner_eval.load_ltr_model(str(tmp_ltr_path))
    return assigner_eval, tmp_ltr_dir, tmp_ltr_path


if args.unit_only:
    skip("Accuracy evaluation", "--unit-only flag set")
elif csv_bugs is None:
    skip("Accuracy evaluation", "CSV dataset not available")
else:
    from src.loaders.base import build_developers, build_developers_for_subset

    all_bugs = csv_bugs
    all_devs, all_resolutions = build_developers(csv_dev_stats)
    id_to_name = {d.id: d.name for d in all_devs}

    resolvable = [
        b for b in all_bugs
        if b.id in all_resolutions
    ]

    # Strict chronological sort (matches canonical dataset_utils.py)
    resolvable.sort(key=lambda b: (b.created_at, str(b.id)))

    n_test = 200 if args.quick else max(200, len(resolvable) // 5)
    n_test = min(n_test, len(resolvable))

    train_bugs  = resolvable[:-n_test]
    test_bugs   = resolvable[-n_test:]
    train_devs  = build_developers_for_subset(train_bugs, all_resolutions, id_to_name)

    info(f"Total resolvable bugs : {len(resolvable):,}")
    info(f"Training set          : {len(train_bugs):,} bugs")
    info(f"Test set              : {n_test:,} bugs")
    info(f"Training dev pool     : {len(train_devs):,} unique developers")

    # Always train an isolated temporary LTR model strictly on train_bugs (never load models/ltr_ranker.json)
    info("Training fresh temporary LTR model strictly on train_bugs (ignoring any local models/ltr_ranker.json)...")
    assigner_eval, _tmp_ltr_dir, _tmp_ltr_path = train_isolated_temp_ltr_assigner(
        train_bugs, train_devs, all_resolutions, k=20
    )
    info(f"Loaded temporary trained LTR model from {_tmp_ltr_path}")

    # -----------------------------------------------------------------------
    # Evaluate
    # -----------------------------------------------------------------------
    top1 = top3 = top5 = mrr_sum = 0
    no_assignment = 0
    severity_counts   = {"critical": 0, "normal": 0, "minor": 0}
    severity_top1     = {"critical": 0, "normal": 0, "minor": 0}

    print()
    print("  Running evaluation ...")
    t_start = time.time()

    for bug in test_bugs:
        actual_dev_id = all_resolutions.get(bug.id)
        if actual_dev_id is None:
            no_assignment += 1
            continue

        best, rankings, _, _ = assigner_eval.assign(bug, k=20)
        if best is None:
            no_assignment += 1
            continue

        ranked_ids = [dev.id for dev, _ in rankings]
        actual_pos = None
        for rank, dev_id in enumerate(ranked_ids, start=1):
            if dev_id == actual_dev_id:
                actual_pos = rank
                break

        sev = bug.severity
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

        if actual_pos is not None:
            mrr_sum += 1.0 / actual_pos
            if actual_pos == 1:
                top1 += 1
                severity_top1[sev] = severity_top1.get(sev, 0) + 1
            if actual_pos <= 3:
                top3 += 1
            if actual_pos <= 5:
                top5 += 1

    t_eval = time.time() - t_start
    evaluated = n_test - no_assignment

    info(f"Evaluation time : {t_eval:.2f}s  ({t_eval/max(evaluated,1)*1000:.1f} ms/bug)")
    info(f"Evaluated       : {evaluated:,}  (skipped {no_assignment} with no resolution)")

    top1_pct = (top1 / evaluated * 100) if evaluated else 0
    top3_pct = (top3 / evaluated * 100) if evaluated else 0
    top5_pct = (top5 / evaluated * 100) if evaluated else 0
    mrr      = (mrr_sum / evaluated)    if evaluated else 0
    no_assignment_pct = (no_assignment / n_test * 100) if n_test else 0
    ms_per_bug = (t_eval / max(evaluated, 1)) * 1000

    print()
    print(f"  {'Metric':<28}  {'Value':>10}  {'Pass Threshold':>16}")
    print(f"  {'-'*58}")
    print(f"  {'Top-1 Accuracy':<28}  {top1_pct:>9.2f}%  {'> 15%':>16}")
    print(f"  {'Top-3 Accuracy':<28}  {top3_pct:>9.2f}%  {'> 30%':>16}")
    print(f"  {'Top-5 Accuracy':<28}  {top5_pct:>9.2f}%  {'> 40%':>16}")
    print(f"  {'Mean Reciprocal Rank (MRR)':<28}  {mrr:>10.4f}  {'> 0.15':>16}")
    print(f"  {'No-assignment rate':<28}  {no_assignment_pct:>9.2f}%  {'< 5%':>16}")
    print(f"  {'Eval latency (ms/bug)':<28}  {ms_per_bug:>10.1f}  {'< 750':>16}")
    print()

    # Per-severity breakdown
    severity_top1_pct = {}
    print(f"  Per-Severity Top-1 Accuracy:")
    for sev in ("critical", "normal", "minor"):
        cnt = severity_counts.get(sev, 0)
        if cnt > 0:
            pct = severity_top1.get(sev, 0) / cnt * 100
            severity_top1_pct[sev] = pct
            print(f"    {sev:<12}: {pct:.2f}%  ({cnt} bugs)")

    # Record accuracy results as pass/fail
    print()
    test("Top-1 Accuracy > 15%",  top1_pct > 15.0,  f"Got {top1_pct:.2f}%")
    test("Top-3 Accuracy > 30%",  top3_pct > 30.0,  f"Got {top3_pct:.2f}%")
    test("Top-5 Accuracy > 40%",  top5_pct > 40.0,  f"Got {top5_pct:.2f}%")
    test("MRR > 0.15",            mrr > 0.15,        f"Got {mrr:.4f}")
    test("No-assignment rate < 5%", no_assignment_pct < 5.0, f"Got {no_assignment_pct:.2f}%")
    test("Evaluated coverage > 95%", evaluated / max(n_test, 1) > 0.95, f"Got {evaluated}/{n_test}")
    test("Top-k monotonicity (Top-1 <= Top-3 <= Top-5)", top1_pct <= top3_pct <= top5_pct,
         f"Got Top-1={top1_pct:.2f}, Top-3={top3_pct:.2f}, Top-5={top5_pct:.2f}")
    test("Top-3 lift over Top-1 > 10pp", (top3_pct - top1_pct) > 10.0,
         f"Got +{(top3_pct - top1_pct):.2f}pp")
    test("Top-5 lift over Top-3 > 2pp", (top5_pct - top3_pct) > 2.0,
         f"Got +{(top5_pct - top3_pct):.2f}pp")
    test("Evaluation latency < 750 ms/bug", ms_per_bug < 750.0, f"Got {ms_per_bug:.1f} ms/bug")

    severity_thresholds = {
        "critical": 10.0,
        "normal": 20.0,
        "minor": 20.0,
    }
    for sev, threshold in severity_thresholds.items():
        cnt = severity_counts.get(sev, 0)
        if cnt == 0:
            skip(f"{sev.title()} Top-1 > {threshold:.0f}%", "No samples in test split")
            continue
        pct = severity_top1_pct[sev]
        test(f"{sev.title()} Top-1 > {threshold:.0f}%", pct > threshold, f"Got {pct:.2f}%")


# ===========================================================================
# Strict Temporal Boundary Regression Test (closed_at == query_ts excluded)
# ===========================================================================
section("Temporal Boundary Regression Test (Strict t(h) < t(B_new))")
from src.models.bug import Bug as _TBug
from src.models.developer import Developer as _TDev
from src.models.assigner import BugAssigner as _TAssigner

_t_hist = [
    _TBug(id=1, description="null pointer crash in editor save", severity="critical", module="UI", created_at=1000.0, closed_at=1500.0, fix_time_hours=10.0),
    _TBug(id=2, description="null pointer crash in editor open", severity="critical", module="UI", created_at=1200.0, closed_at=2000.0, fix_time_hours=90.0),
]
_t_dev = _TDev(id=1, name="alice", experience=2, fix_time=50.0, success_rate=100.0, workload=0.0, domain_skill=60.0)
_t_assigner = _TAssigner(alpha=0.5)
_t_assigner.fit(_t_hist, [_t_dev], {1: 1, 2: 1})
_t_query = _TBug(id=3, description="null pointer crash in editor close", severity="critical", module="UI", created_at=2000.0)
_, _, _ft_at_boundary, _, _ = _t_assigner._get_temporal_stats(_t_dev, _t_query, bug_idx=None)
test(
    "Equal-timestamp closed_at == query_ts excluded from fix_time",
    abs(_ft_at_boundary - 10.0) < 1e-6,
    f"Expected 10.0h (strictly < 2000.0), got {_ft_at_boundary}h",
)

# Comprehensive Equal-Timestamp Isolation Regression Suite (Both Bug-ID Orderings)
import numpy as _np
from src.models.ltr_data_builder import LTRDataBuilder as _TLTRBuilder
from src.models.alkhazi_ltr import AlkhaziLTRBaseline as _TAlkhazi

def _run_equal_ts_order_check(swap_eq_order: bool) -> dict:
    # Earlier bug (t=1000, closed=1500, dev=1, mod='Core', prod='App')
    b_early = _TBug(
        id="100", description="segmentation fault in layout engine parser",
        severity="critical", module="Core", product="App",
        created_at=1000.0, closed_at=1500.0, fix_time_hours=12.0,
    )
    # Two equal-timestamp bugs at t=2000:
    #   b_eq_a (dev=2, mod='Net', prod='NetProd')
    #   b_eq_b (dev=1, mod='UI',  prod='App')
    b_eq_a = _TBug(
        id="200", description="segmentation fault in layout engine parser network socket",
        severity="critical", module="Net", product="NetProd",
        created_at=2000.0, closed_at=2000.0, fix_time_hours=80.0,
    )
    b_eq_b = _TBug(
        id="201", description="segmentation fault in layout engine parser network socket",
        severity="critical", module="UI", product="App",
        created_at=2000.0, closed_at=2500.0, fix_time_hours=90.0,
    )
    # Later bug (t=3000, dev=3, mod='Core', prod='App')
    b_late = _TBug(
        id="300", description="segmentation fault in layout engine parser network socket",
        severity="critical", module="Core", product="App",
        created_at=3000.0, closed_at=3500.0, fix_time_hours=20.0,
    )
    eq_pair = [b_eq_b, b_eq_a] if swap_eq_order else [b_eq_a, b_eq_b]
    hist = [b_early] + eq_pair + [b_late]
    res = {"100": 1, "200": 2, "201": 1, "300": 3}
    devs = [
        _TDev(id=1, name="dev1", experience=2, fix_time=50.0, success_rate=100.0, workload=0.0, domain_skill=70.0),
        _TDev(id=2, name="dev2", experience=1, fix_time=80.0, success_rate=100.0, workload=0.0, domain_skill=60.0),
        _TDev(id=3, name="dev3", experience=1, fix_time=20.0, success_rate=100.0, workload=0.0, domain_skill=60.0),
    ]

    a = _TAssigner(alpha=0.5)
    a.fit(hist, devs, res)

    # 1. LTRDataBuilder: for b_eq_b (actual=dev1), only b_early (dev1) is strictly < 2000.0.
    #    dev2 (from b_eq_a at t=2000) and dev3 (from b_late at t=3000) MUST NOT enter candidate pool.
    builder = _TLTRBuilder(a)
    X_ltr, y_ltr, grp_ltr, fnames_ltr = builder.build_training_data(hist, res, k=5, include_recency=True)
    # Only b_eq_b (actual=dev1, prior candidate={dev1}) can be retained among equal-time bugs;
    # b_early has 0 prior bugs, b_eq_a has actual=dev2 not in {dev1}, b_late has actual=dev3 not in {dev1, dev2}.
    idx_eq_a = next(i for i, b in enumerate(hist) if b.id == "200")
    idx_eq_b = next(i for i, b in enumerate(hist) if b.id == "201")

    # 2. Candidate retrieval via _get_candidate_features_with_embedding (actual path)
    cand_feats_b, _ = a._get_candidate_features_with_embedding(b_eq_b, k=5)
    cand_ids_b = [d.id for d, _ in (cand_feats_b or [])]
    cand_feats_a, _ = a._get_candidate_features_with_embedding(b_eq_a, k=5)
    cand_ids_a = [d.id for d, _ in (cand_feats_a or [])]

    # 3. Temporal stats & recency for dev1 and dev2 at t=2000 (both bug_idx and eval-time bug_idx=None)
    vi_d1_tr, exp_d1_tr, ft_d1_tr, ds_d1_tr, cm_d1_tr = a._get_temporal_stats(devs[0], b_eq_a, bug_idx=idx_eq_a)
    vi_d2_tr, exp_d2_tr, ft_d2_tr, ds_d2_tr, cm_d2_tr = a._get_temporal_stats(devs[1], b_eq_b, bug_idx=idx_eq_b)
    rec_d1_tr = a._get_recency_features(1, b_eq_a, bug_idx=idx_eq_a)
    rec_d2_tr = a._get_recency_features(2, b_eq_b, bug_idx=idx_eq_b)

    # Eval-time query at t=2000 (not in hist)
    q_eval = _TBug(id="999", description="segmentation fault in layout engine parser network socket",
                   severity="critical", module="Net", product="NetProd", created_at=2000.0)
    cand_eval, _ = a._get_candidate_features_with_embedding(q_eval, k=5)
    cand_ids_eval = [d.id for d, _ in (cand_eval or [])]
    _, _, _, _, cm_d2_eval = a._get_temporal_stats(devs[1], q_eval, bug_idx=None)

    # 4. AlkhaziLTRBaseline: exercise the REAL train() and rank_test_bugs() paths
    #    (NO manual similarity masking in the test — verify internal masking directly!)
    alk = _TAlkhazi(k=5)
    alk.fit(hist, res)

    captured_train_calls: list[dict] = []
    _orig_extract = alk._extract_features_for_bug

    def _spy_extract(bug, bug_idx, sims, top_k_indices, cand_ids):
        X_mat = _orig_extract(bug, bug_idx, sims, top_k_indices, cand_ids)
        captured_train_calls.append({
            "bug_id": bug.id,
            "created_at": bug.created_at,
            "cand_ids": list(cand_ids),
            "sims_at_eq_a": float(sims[idx_eq_a]),
            "sims_at_eq_b": float(sims[idx_eq_b]),
            "sims_at_late": float(sims[3]),
            "X": X_mat.tolist(),
        })
        return X_mat

    alk._extract_features_for_bug = _spy_extract
    alk.train()
    alk._extract_features_for_bug = _orig_extract

    # Verify real rank_test_bugs() on an eval-time query at t=2000 (no cand_pools -> uses internal TF-IDF pool + mask)
    captured_eval_calls: list[dict] = []

    def _spy_eval_extract(bug, bug_idx, sims, top_k_indices, cand_ids):
        X_mat = _orig_extract(bug, bug_idx, sims, top_k_indices, cand_ids)
        captured_eval_calls.append({
            "bug_id": bug.id,
            "cand_ids": list(cand_ids),
            "sims_at_eq_a": float(sims[idx_eq_a]),
            "sims_at_eq_b": float(sims[idx_eq_b]),
            "sims_at_late": float(sims[3]),
            "X": X_mat.tolist(),
        })
        return X_mat

    alk._extract_features_for_bug = _spy_eval_extract
    alk_eval_ranks = alk.rank_test_bugs([q_eval])
    alk._extract_features_for_bug = _orig_extract

    # Also verify training-vs-eval feature consistency for identical query timestamp t=2000
    alk_train_b = [c for c in captured_train_calls if c["bug_id"] == "201"]
    # Evaluate dev1, dev2, dev3 via real rank_test_bugs(cand_pools=[[1,2,3]]) to check features for excluded devs
    captured_eval_all: list[list[list[float]]] = []
    def _spy_eval_all(bug, bug_idx, sims, top_k_indices, cand_ids):
        X_mat = _orig_extract(bug, bug_idx, sims, top_k_indices, cand_ids)
        captured_eval_all.append(X_mat.tolist())
        return X_mat
    alk._extract_features_for_bug = _spy_eval_all
    alk.rank_test_bugs([q_eval], cand_pools=[[1, 2, 3]])
    alk._extract_features_for_bug = _orig_extract

    return {
        "ltr_groups": list(grp_ltr),
        "ltr_X": X_ltr.tolist(),
        "cand_ids_a": cand_ids_a,
        "cand_ids_b": cand_ids_b,
        "cand_ids_eval": cand_ids_eval,
        "d1_stats": (len(vi_d1_tr), exp_d1_tr, ft_d1_tr, ds_d1_tr, cm_d1_tr),
        "d2_stats": (len(vi_d2_tr), exp_d2_tr, ft_d2_tr, ds_d2_tr, cm_d2_tr),
        "rec_d1": rec_d1_tr,
        "rec_d2": rec_d2_tr,
        "cm_d2_eval": cm_d2_eval,
        "alk_train_b": alk_train_b,
        "alk_eval_calls": captured_eval_calls,
        "alk_eval_ranks": alk_eval_ranks,
        "alk_eval_all_X": captured_eval_all[0] if captured_eval_all else [],
    }

_ord1 = _run_equal_ts_order_check(swap_eq_order=False)
_ord2 = _run_equal_ts_order_check(swap_eq_order=True)

test("Equal-TS: b_eq_b candidate pool excludes equal-time dev2 & later dev3 (order 1)",
     _ord1["cand_ids_b"] == [1], f"Got {_ord1['cand_ids_b']}")
test("Equal-TS: b_eq_a candidate pool includes earlier dev1 only (order 1)",
     _ord1["cand_ids_a"] == [1], f"Got {_ord1['cand_ids_a']}")
test("Equal-TS: eval-time query at t=2000 excludes equal-time & later bugs",
     _ord1["cand_ids_eval"] == [1] and _ord1["cm_d2_eval"] is False,
     f"Got cands={_ord1['cand_ids_eval']}, cm_d2={_ord1['cm_d2_eval']}")
test("Equal-TS: dev2 has 0 exp, default ft, 50.0 domain_skill, False comp_match at t=2000",
     _ord1["d2_stats"][0] == 0 and _ord1["d2_stats"][1] == 0.0 and _ord1["d2_stats"][3] == 50.0 and _ord1["d2_stats"][4] is False,
     f"Got {_ord1['d2_stats']}")
test("Equal-TS: dev1 has strictly earlier b_early (exp=1, ft=12.0, ds=60.0) at t=2000",
     _ord1["d1_stats"][0] == 1 and _ord1["d1_stats"][1] == 1.0 and abs(_ord1["d1_stats"][2] - 12.0) < 1e-6 and _ord1["d1_stats"][3] == 60.0,
     f"Got {_ord1['d1_stats']}")
test("Equal-TS: recency excludes equal-time bug for dev2 (c30=0, c90=0, days=3650)",
     _ord1["rec_d2"] == (0.0, 0.0, 3650.0), f"Got {_ord1['rec_d2']}")
test("Equal-TS: recency includes strictly earlier bug for dev1 (c30=1, c90=1)",
     _ord1["rec_d1"][0] == 1.0 and _ord1["rec_d1"][1] == 1.0 and _ord1["rec_d1"][2] > 0.0,
     f"Got {_ord1['rec_d1']}")
test("Equal-TS: LTRDataBuilder only emits strictly-prior candidate row (group=[1])",
     _ord1["ltr_groups"] == [1], f"Got {_ord1['ltr_groups']}")
test("Equal-TS: real Alkhazi.train() masks equal/future sims and admits only prior dev1",
     len(_ord1["alk_train_b"]) == 1
     and _ord1["alk_train_b"][0]["cand_ids"] == [1]
     and _ord1["alk_train_b"][0]["sims_at_eq_a"] < 0.0
     and _ord1["alk_train_b"][0]["sims_at_eq_b"] < 0.0
     and _ord1["alk_train_b"][0]["sims_at_late"] < 0.0,
     f"Got {_ord1['alk_train_b']}")
test("Equal-TS: real Alkhazi.rank_test_bugs() masks equal/future sims and returns only prior dev1",
     len(_ord1["alk_eval_calls"]) == 1
     and _ord1["alk_eval_calls"][0]["cand_ids"] == [1]
     and _ord1["alk_eval_calls"][0]["sims_at_eq_a"] < 0.0
     and _ord1["alk_eval_calls"][0]["sims_at_eq_b"] < 0.0
     and _ord1["alk_eval_calls"][0]["sims_at_late"] < 0.0
     and _ord1["alk_eval_ranks"] == [[1]],
     f"Got calls={_ord1['alk_eval_calls']}, ranks={_ord1['alk_eval_ranks']}")
test("Equal-TS: real Alkhazi eval features exclude equal-time dev2 and later dev3",
     len(_ord1["alk_eval_all_X"]) == 3
     and _ord1["alk_eval_all_X"][1][10] == 0.0
     and _ord1["alk_eval_all_X"][1][6] == 0.0
     and _ord1["alk_eval_all_X"][1][9] == 0.0
     and _ord1["alk_eval_all_X"][1][11] == 0.0
     and _ord1["alk_eval_all_X"][2][10] == 0.0,
     f"Got dev2={_ord1['alk_eval_all_X'][1] if len(_ord1['alk_eval_all_X'])>1 else None}")
test("Equal-TS: Results completely invariant to bug-ID ordering of equal-time bugs",
     _ord1 == _ord2, f"Order1 != Order2")

# Strict Offline Model Loading & Pinned Revision Regression Tests
section("Strict Offline Model Loading & Pinned Revision Tests")
from unittest.mock import patch as _mock_patch
from src.models.assigner import (
    PINNED_SENTENCE_TRANSFORMER_REVISIONS as _PINNED_ST_REVS,
    load_offline_sentence_transformer as _load_offline_st,
)
from src.models.transformer_classifier import (
    TransformerBugClassifier as _TTransClf,
    PINNED_TRANSFORMER_REVISIONS as _PINNED_TR_REVS,
)

test("PinnedRev: BugAssigner defaults to documented MiniLM revision",
     assigner.model_revision == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
     and _PINNED_ST_REVS["sentence-transformers/all-MiniLM-L6-v2"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
     f"Got {assigner.model_revision}")

test("PinnedRev: TransformerBugClassifier defaults to documented DistilRoBERTa revision",
     _TTransClf().revision == "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
     and _PINNED_TR_REVS["distilroberta-base"] == "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
     f"Got {_TTransClf().revision}")

_seen_st_kwargs: dict = {}
def _fake_snapshot_download(repo_id, revision=None, local_files_only=False):
    _seen_st_kwargs["repo_id"] = repo_id
    _seen_st_kwargs["revision"] = revision
    _seen_st_kwargs["local_files_only"] = local_files_only
    raise OSError("simulated missing revision")

with _mock_patch("huggingface_hub.snapshot_download", side_effect=_fake_snapshot_download):
    try:
        _load_offline_st("all-MiniLM-L6-v2")
        _st_rev_ok = False
    except FileNotFoundError:
        _st_rev_ok = (
            _seen_st_kwargs.get("repo_id") == "sentence-transformers/all-MiniLM-L6-v2"
            and _seen_st_kwargs.get("revision") == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
            and _seen_st_kwargs.get("local_files_only") is True
        )
test("PinnedRev: load_offline_sentence_transformer passes pinned revision & local_files_only=True",
     _st_rev_ok, f"Got {_seen_st_kwargs}")

_seen_tr_tok: dict = {}
def _fake_tok_fail(model_name, revision=None, local_files_only=False, **kwargs):
    _seen_tr_tok["model_name"] = model_name
    _seen_tr_tok["revision"] = revision
    _seen_tr_tok["local_files_only"] = local_files_only
    raise OSError("simulated missing tokenizer revision")

with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", side_effect=_fake_tok_fail):
    try:
        _TTransClf().fit([_TBug(1, "crash", "critical", "core")], {1: 1}, epochs=1)
        _tr_tok_ok = False
    except FileNotFoundError:
        _tr_tok_ok = (
            _seen_tr_tok.get("model_name") == "distilroberta-base"
            and _seen_tr_tok.get("revision") == "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
            and _seen_tr_tok.get("local_files_only") is True
        )
test("PinnedRev: AutoTokenizer.from_pretrained receives pinned revision & local_files_only=True",
     _tr_tok_ok, f"Got {_seen_tr_tok}")

# Separate test that lets AutoTokenizer succeed and verifies AutoModelForSequenceClassification.from_pretrained
_seen_tr_model: dict = {}
class _DummyTok:
    name_or_path = "distilroberta-base"

    def __init__(self, vocab_size: int = 50265, pad_token_id: int = 1) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id

    def __call__(self, texts, padding=True, truncation=True, max_length=48, return_tensors="pt"):
        import torch as _torch
        bsz = len(texts) if isinstance(texts, list) else 1
        return {
            "input_ids": _torch.ones((bsz, 4), dtype=_torch.long),
            "attention_mask": _torch.ones((bsz, 4), dtype=_torch.long),
        }

def _fake_tok_ok(model_name, revision=None, local_files_only=False, **kwargs):
    return _DummyTok()

def _fake_model_fail(model_name, revision=None, num_labels=None, local_files_only=False, **kwargs):
    _seen_tr_model["model_name"] = model_name
    _seen_tr_model["revision"] = revision
    _seen_tr_model["num_labels"] = num_labels
    _seen_tr_model["local_files_only"] = local_files_only
    raise OSError("simulated missing model revision")

with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", side_effect=_fake_tok_ok), \
     _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", side_effect=_fake_model_fail):
    try:
        _TTransClf().fit(
            [_TBug(1, "crash", "critical", "core"), _TBug(2, "hang", "normal", "ui")],
            {1: 10, 2: 20},
            epochs=1,
        )
        _tr_mod_ok = False
    except FileNotFoundError:
        _tr_mod_ok = (
            _seen_tr_model.get("model_name") == "distilroberta-base"
            and _seen_tr_model.get("revision") == "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
            and _seen_tr_model.get("num_labels") == 2
            and _seen_tr_model.get("local_files_only") is True
        )
test("PinnedRev: AutoModelForSequenceClassification.from_pretrained receives pinned revision & local_files_only=True",
     _tr_mod_ok, f"Got {_seen_tr_model}")

try:
    _TAssigner(model_name="nonexistent-local-model-xyz-58588")
    test("OfflineLoad: BugAssigner raises FileNotFoundError on missing cache", False, "No exception raised")
except FileNotFoundError as _exc:
    test("OfflineLoad: BugAssigner raises FileNotFoundError on missing cache",
         "local_files_only=True" in str(_exc), f"Unexpected message: {_exc}")

try:
    _tclf_missing = _TTransClf(model_name="nonexistent-local-roberta-xyz-58588")
    _tclf_missing.load("nonexistent_checkpoint_dir_xyz_58588")
    test("OfflineLoad: TransformerBugClassifier.load() raises FileNotFoundError on missing dir", False, "No exception raised")
except FileNotFoundError as _exc:
    test("OfflineLoad: TransformerBugClassifier.load() raises FileNotFoundError on missing dir",
         "not found" in str(_exc).lower(), f"Unexpected message: {_exc}")

try:
    _tclf_fit_missing = _TTransClf(model_name="nonexistent-local-roberta-xyz-58588")
    _tclf_fit_missing.fit([_TBug(1, "crash", "critical", "core")], {1: 1}, epochs=1)
    test("OfflineLoad: TransformerBugClassifier.fit() raises FileNotFoundError on missing HF cache", False, "No exception raised")
except FileNotFoundError as _exc:
    test("OfflineLoad: TransformerBugClassifier.fit() raises FileNotFoundError on missing HF cache",
         "local_files_only=True" in str(_exc), f"Unexpected message: {_exc}")

# ===========================================================================
# Checkpoint Provenance & Cache Validation Regression Tests (Phases 1 & 3)
# ===========================================================================
section("Checkpoint Provenance & Cache Invalidation Tests")
import json as _json
import os as _os
from src.models.transformer_classifier import (
    CHECKPOINT_SCHEMA_VERSION as _TR_SCHEMA_VER,
    compute_bug_ids_hash as _compute_bug_ids_hash,
    compute_class_ids_hash as _compute_class_ids_hash,
)

# 1. Stale models/ltr_ranker.json rejection test (Phase 1)
_orig_cwd = _os.getcwd()
with _tempfile.TemporaryDirectory(prefix="stale_ltr_test_") as _stale_ws:
    _stale_models_dir = Path(_stale_ws) / "models"
    _stale_models_dir.mkdir(parents=True, exist_ok=True)
    _stale_ckpt = _stale_models_dir / "ltr_ranker.json"
    _stale_payload = '{"stale": "corrupted_not_xgboost_model"}'
    _stale_ckpt.write_text(_stale_payload, encoding="utf-8")

    _stale_descs = [
        "null pointer exception in editor toolbar widget",
        "layout rendering deadlock in browser css parser",
        "memory leak in network socket connection pool",
        "crash on startup when loading workspace preferences",
        "ui freeze during syntax highlighting of java source",
        "database index corruption after concurrent transaction",
        "editor autocomplete menu fails on generic classes",
        "css flexbox alignment glitch in dark theme panel",
        "socket timeout error during tls certificate handshake",
        "workspace preferences dialog ignores font size change",
        "java compiler incremental build drops annotation cache",
        "transaction rollback fails on locked sqlite table",
    ]
    _stale_bugs = [
        _TBug(id=f"sb{i}", description=_stale_descs[i], severity="critical" if i % 2 == 0 else "normal",
              module="UI" if i % 2 == 0 else "Core", created_at=float(1000 + i * 100), closed_at=float(1050 + i * 100), fix_time_hours=8.0)
        for i in range(len(_stale_descs))
    ]
    _stale_res = {b.id: (1 if i % 2 == 0 else 2) for i, b in enumerate(_stale_bugs)}
    _stale_devs = [
        _TDev(id=1, name="dev1", experience=6, fix_time=8.0, success_rate=100.0, workload=0.0, domain_skill=70.0),
        _TDev(id=2, name="dev2", experience=6, fix_time=8.0, success_rate=100.0, workload=0.0, domain_skill=70.0),
    ]
    _loaded_paths: list[str] = []
    _orig_load_ltr = BugAssigner.load_ltr_model
    def _spy_load_ltr(self_obj, path_arg):
        _loaded_paths.append(str(path_arg))
        return _orig_load_ltr(self_obj, path_arg)

    try:
        _os.chdir(_stale_ws)
        with _mock_patch.object(BugAssigner, "load_ltr_model", autospec=True, side_effect=_spy_load_ltr):
            _iso_assigner, _iso_tmp_dir, _iso_tmp_path = train_isolated_temp_ltr_assigner(
                _stale_bugs, _stale_devs, _stale_res, k=5
            )
            _iso_ok = (
                len(_loaded_paths) == 1
                and Path(_loaded_paths[0]).resolve() == _iso_tmp_path.resolve()
                and Path(_loaded_paths[0]).resolve() != _stale_ckpt.resolve()
                and _stale_ckpt.read_text(encoding="utf-8") == _stale_payload
                and _iso_assigner._ltr_model is not None
                and _iso_assigner._use_ltr is True
            )
            _iso_tmp_dir.cleanup()
    finally:
        _os.chdir(_orig_cwd)

test("StaleLTR: train_isolated_temp_ltr_assigner ignores stale models/ltr_ranker.json & trains fresh temp LTR",
     _iso_ok, f"Loaded paths={_loaded_paths}")

# 2. Canonical Transformer checkpoint reuse & full metadata validation tests (Tasks 1 & 2)
from types import SimpleNamespace as _SimpleNS
from scripts.run_all_experiments import fit_or_reuse_canonical_transformer as _canonical_tr_fit
from src.models.transformer_classifier import compute_training_data_hash as _compute_training_data_hash

_tr_bugs = [
    _TBug(id=101, description="crash in layout parser", severity="critical", module="Core", created_at=100.0),
    _TBug(id=102, description="hang in ui toolbar", severity="normal", module="UI", created_at=200.0),
]
_tr_res = {101: 10, 102: 20}
_tr_classes = [10, 20]
_tr_base_meta = {
    "schema_version": _TR_SCHEMA_VER,
    "model_name": "distilroberta-base",
    "revision": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
    "data_hash": "hash_abc123",
    "train_bug_ids_hash": _compute_bug_ids_hash(_tr_bugs),
    "n_train": 2,
    "num_classes": 2,
    "class_ids_hash": _compute_class_ids_hash(_tr_classes),
    "epochs": 3,
    "batch_size": 16,
    "lr": 5e-5,
    "seed": 42,
    "max_length": 48,
    "tokenizer_identity": {
        "class_name": "_DummyTok",
        "model_name": "distilroberta-base",
        "revision": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
        "name_or_path": "distilroberta-base",
        "vocab_size": 50265,
        "pad_token_id": 1,
    },
    "torch_version": "2.13.0",
    "transformers_version": "4.57.6",
    "model_config": {
        "model_type": "roberta",
        "num_labels": 2,
        "vocab_size": 50265,
        "hidden_size": 768,
    },
    "trained_at_utc": "2026-12-23T00:00:00+00:00",
    "epoch_losses": [0.5],
    "train_time_s": 1.0,
}

def _write_fake_tr_ckpt(ckpt_dir: Path, meta_obj, classes_obj=_tr_classes) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(ckpt_dir / "label_classes.json", "w", encoding="utf-8") as f:
        _json.dump(classes_obj, f)
    if meta_obj is None:
        return
    if isinstance(meta_obj, str):
        (ckpt_dir / "meta.json").write_text(meta_obj, encoding="utf-8")
    else:
        with open(ckpt_dir / "meta.json", "w", encoding="utf-8") as f:
            _json.dump(meta_obj, f)

class _StubLoadedModel:
    def __init__(self, model_type="roberta", num_labels=2, vocab_size=50265, hidden_size=768):
        self.config = _SimpleNS(
            model_type=model_type,
            num_labels=num_labels,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
        )
    def to(self, dev): return self
    def eval(self): return self
    def __call__(self, input_ids, attention_mask):
        import torch as _torch
        bsz = input_ids.shape[0]
        return _SimpleNS(logits=_torch.zeros((bsz, self.config.num_labels), dtype=_torch.float32))

with _tempfile.TemporaryDirectory(prefix="tr_cache_tests_") as _tr_tmp:
    _ckpt_dir = Path(_tr_tmp) / "ckpt_match"
    _write_fake_tr_ckpt(_ckpt_dir, _tr_base_meta)

    # 2a. Canonical runner reuses an exactly matching checkpoint without retraining
    _retrain_called = [False]
    def _fail_if_retrain(*a, **kw):
        _retrain_called[0] = True
        raise RuntimeError("should not retrain on valid cache hit")

    with _mock_patch.object(_TTransClf, "_load_pretrained_base", side_effect=_fail_if_retrain), \
         _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok()), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
        _clf_hit = _canonical_tr_fit(
            train_bugs=_tr_bugs, resolutions=_tr_res, save_dir=_ckpt_dir,
            data_hash="hash_abc123", epochs=3, batch_size=16, lr=5e-5, seed=42, max_length=48,
        )
    test("CanonicalTrCache: exact match reused via run_all_experiments without retraining",
         (not _retrain_called[0]) and _clf_hit.checkpoint_meta.get("data_hash") == "hash_abc123" and _clf_hit.class_ids == [10, 20],
         f"retrain={_retrain_called[0]}, class_ids={_clf_hit.class_ids}")

    # 2b-2h. Every single hyperparameter/provenance mismatch rejects cache via canonical runner
    _canonical_mismatch_cases = [
        ("different base revision", {"revision": "0000000000000000000000000000000000000000"}),
        ("different data_hash", {"data_hash": "hash_different_999"}),
        ("different epochs", {"epochs": 5}),
        ("different batch_size", {"batch_size": 32}),
        ("different lr", {"lr": 1e-4}),
        ("different seed", {"seed": 99}),
        ("different max_length", {"max_length": 64}),
    ]
    for _label, _over in _canonical_mismatch_cases:
        _retrain_hit = [False]
        def _mark_retrain(*a, **kw):
            _retrain_hit[0] = True
            raise RuntimeError("retrain_triggered")

        _call_kw = dict(
            train_bugs=_tr_bugs, resolutions=_tr_res, save_dir=_ckpt_dir,
            data_hash="hash_abc123", epochs=3, batch_size=16, lr=5e-5, seed=42, max_length=48,
        )
        _call_kw.update(_over)
        with _mock_patch.object(_TTransClf, "_load_pretrained_base", side_effect=_mark_retrain):
            try:
                _canonical_tr_fit(**_call_kw)
            except RuntimeError:
                pass
        test(f"CanonicalTrCache: {_label} rejects cached checkpoint and triggers retrain",
             _retrain_hit[0], f"retrain_hit={_retrain_hit[0]}")

    # 2i. Missing meta.json rejected in both load() and canonical fit()
    _missing_meta_dir = Path(_tr_tmp) / "ckpt_missing_meta"
    _write_fake_tr_ckpt(_missing_meta_dir, None)
    _missing_load_rejected = False
    try:
        _TTransClf(max_length=48).load(_missing_meta_dir)
    except ValueError:
        _missing_load_rejected = True
    test("CanonicalTrCache: missing meta.json raises ValueError on load()",
         _missing_load_rejected, "Expected ValueError on missing meta.json")

    _missing_fit_retrain = [False]
    def _mark_missing_retrain(*a, **kw):
        _missing_fit_retrain[0] = True
        raise RuntimeError("retrain_triggered")
    with _mock_patch.object(_TTransClf, "_load_pretrained_base", side_effect=_mark_missing_retrain):
        try:
            _canonical_tr_fit(
                train_bugs=_tr_bugs, resolutions=_tr_res, save_dir=_missing_meta_dir,
                data_hash="hash_abc123", epochs=3, batch_size=16, lr=5e-5, seed=42, max_length=48,
            )
        except RuntimeError:
            pass
    test("CanonicalTrCache: missing meta.json rejected in canonical fit() and triggers retrain",
         _missing_fit_retrain[0], "Expected missing meta.json to trigger retrain")

    # 2j. Corrupted meta.json rejected in both load() and canonical fit()
    _corrupt_dir = Path(_tr_tmp) / "ckpt_corrupt"
    _write_fake_tr_ckpt(_corrupt_dir, "{not valid json!!!")
    _corrupt_load_rejected = False
    try:
        _TTransClf(max_length=48).load(_corrupt_dir)
    except ValueError:
        _corrupt_load_rejected = True
    test("CanonicalTrCache: corrupted meta.json raises ValueError on load()",
         _corrupt_load_rejected, "Expected ValueError on corrupted meta.json")

    _corrupt_fit_retrain = [False]
    def _mark_corrupt_retrain(*a, **kw):
        _corrupt_fit_retrain[0] = True
        raise RuntimeError("retrain_triggered")
    with _mock_patch.object(_TTransClf, "_load_pretrained_base", side_effect=_mark_corrupt_retrain):
        try:
            _canonical_tr_fit(
                train_bugs=_tr_bugs, resolutions=_tr_res, save_dir=_corrupt_dir,
                data_hash="hash_abc123", epochs=3, batch_size=16, lr=5e-5, seed=42, max_length=48,
            )
        except RuntimeError:
            pass
    test("CanonicalTrCache: corrupted meta.json rejected in canonical fit() and triggers retrain",
         _corrupt_fit_retrain[0], "Expected corrupted cache to trigger retrain")

    # 2k. Missing required metadata fields (torch_version, transformers_version, model_config) rejected
    for _drop_key in ("torch_version", "transformers_version", "model_config"):
        _incomplete_meta = {k: v for k, v in _tr_base_meta.items() if k != _drop_key}
        _inc_dir = Path(_tr_tmp) / f"ckpt_missing_{_drop_key}"
        _write_fake_tr_ckpt(_inc_dir, _incomplete_meta)
        _inc_rejected = False
        try:
            _TTransClf(max_length=48).load(_inc_dir)
        except ValueError:
            _inc_rejected = True
        test(f"TrMeta: missing '{_drop_key}' in meta.json raises ValueError on load()",
             _inc_rejected, f"Expected ValueError when '{_drop_key}' is missing")

    # 2l. Isolated post-load tokenizer mismatch tests (each changes ONLY one field)
    # 2l-i. Same class (_DummyTok), incorrect vocab_size only
    _clf_tok_v = _TTransClf(max_length=48)
    _tok_vocab_err = ""
    with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok(vocab_size=30522, pad_token_id=1)), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
        try:
            _clf_tok_v.load(_ckpt_dir)
        except ValueError as _ve:
            _tok_vocab_err = str(_ve)
    test("TrMeta: isolated tokenizer vocab_size mismatch raises ValueError & leaves instance clean",
         "vocab_size" in _tok_vocab_err and _clf_tok_v.tokenizer is None and _clf_tok_v.model is None,
         f"err={_tok_vocab_err!r}, tok={_clf_tok_v.tokenizer}, model={_clf_tok_v.model}")

    # 2l-ii. Same class (_DummyTok) & vocab_size, incorrect pad_token_id only
    _clf_tok_p = _TTransClf(max_length=48)
    _tok_pad_err = ""
    with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok(vocab_size=50265, pad_token_id=0)), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
        try:
            _clf_tok_p.load(_ckpt_dir)
        except ValueError as _ve:
            _tok_pad_err = str(_ve)
    test("TrMeta: isolated tokenizer pad_token_id mismatch raises ValueError & leaves instance clean",
         "pad_token_id" in _tok_pad_err and _clf_tok_p.tokenizer is None and _clf_tok_p.model is None,
         f"err={_tok_pad_err!r}, tok={_clf_tok_p.tokenizer}, model={_clf_tok_p.model}")

    # 2l-iii. Incorrect tokenizer class name only (same vocab_size & pad_token_id)
    class _WrongClassTok(_DummyTok):
        pass
    _clf_tok_c = _TTransClf(max_length=48)
    _tok_cls_err = ""
    with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_WrongClassTok(vocab_size=50265, pad_token_id=1)), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
        try:
            _clf_tok_c.load(_ckpt_dir)
        except ValueError as _ve:
            _tok_cls_err = str(_ve)
    test("TrMeta: isolated tokenizer class_name mismatch raises ValueError & leaves instance clean",
         "tokenizer class" in _tok_cls_err and _clf_tok_c.tokenizer is None and _clf_tok_c.model is None,
         f"err={_tok_cls_err!r}, tok={_clf_tok_c.tokenizer}, model={_clf_tok_c.model}")

    # 2l-iv. Incorrect tokenizer_identity.model_name and tokenizer_identity.revision in meta.json
    for _tok_meta_field, _bad_val in (("model_name", "bert-base-uncased"), ("revision", "deadbeef00000000000000000000000000000000")):
        _bad_tok_meta = _json.loads(_json.dumps(_tr_base_meta))
        _bad_tok_meta["tokenizer_identity"][_tok_meta_field] = _bad_val
        _bad_tok_dir = Path(_tr_tmp) / f"ckpt_bad_tok_{_tok_meta_field}"
        _write_fake_tr_ckpt(_bad_tok_dir, _bad_tok_meta)
        _clf_tm = _TTransClf(max_length=48)
        _tm_err = ""
        try:
            _clf_tm.load(_bad_tok_dir)
        except ValueError as _ve:
            _tm_err = str(_ve)
        test(f"TrMeta: isolated tokenizer_identity.{_tok_meta_field} mismatch raises ValueError & leaves instance clean",
             f"tokenizer_identity.{_tok_meta_field}" in _tm_err and _clf_tm.tokenizer is None and _clf_tm.model is None,
             f"err={_tm_err!r}")

    # 2m. Isolated post-load model.config mismatch tests (each changes ONLY one field)
    _model_cfg_cases = [
        ("model_type", {"model_type": "bert"}),
        ("num_labels", {"num_labels": 99}),
        ("vocab_size", {"vocab_size": 30522}),
        ("hidden_size", {"hidden_size": 512}),
    ]
    for _cfg_field, _cfg_kw in _model_cfg_cases:
        _clf_mc = _TTransClf(max_length=48)
        _mc_err = ""
        with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok()), \
             _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel(**_cfg_kw)):
            try:
                _clf_mc.load(_ckpt_dir)
            except ValueError as _ve:
                _mc_err = str(_ve)
        test(f"TrMeta: isolated model.config.{_cfg_field} mismatch raises ValueError & leaves instance clean",
             f"model.config.{_cfg_field}" in _mc_err and _clf_mc.tokenizer is None and _clf_mc.model is None,
             f"err={_mc_err!r}, tok={_clf_mc.tokenizer}, model={_clf_mc.model}")

    # 2n. Standalone latency benchmark_transformer() fail-closed & dataset-identity tests (Tasks 1-3)
    from scripts.run_latency_benchmark import benchmark_transformer as _bench_tr

    # 2n-1. Completely absent checkpoint directory returns None
    _absent_dir = Path(_tr_tmp) / "ckpt_does_not_exist"
    test("LatencyTrCache: absent checkpoint directory returns None",
         _bench_tr(_absent_dir, _tr_bugs, n_warmup=1, max_length=48, train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123") is None,
         "Expected None for absent directory")

    # 2n-2. Existing empty checkpoint directory returns None (documented policy)
    _empty_dir = Path(_tr_tmp) / "ckpt_empty_dir"
    _empty_dir.mkdir(parents=True, exist_ok=True)
    test("LatencyTrCache: empty checkpoint directory returns None",
         _bench_tr(_empty_dir, _tr_bugs, n_warmup=1, max_length=48, train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123") is None,
         "Expected None for empty directory")

    # 2n-3. Partial checkpoint containing model weights but missing meta.json raises ValueError
    _partial_no_meta = Path(_tr_tmp) / "ckpt_partial_no_meta"
    _partial_no_meta.mkdir(parents=True, exist_ok=True)
    (_partial_no_meta / "model.safetensors").write_bytes(b"fake_weights")
    (_partial_no_meta / "label_classes.json").write_text("[10, 20]", encoding="utf-8")
    _no_meta_err = ""
    try:
        _bench_tr(_partial_no_meta, _tr_bugs, n_warmup=1, max_length=48, train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123")
    except ValueError as _ve:
        _no_meta_err = str(_ve)
    test("LatencyTrCache: partial checkpoint missing meta.json raises ValueError",
         "meta.json" in _no_meta_err, f"err={_no_meta_err!r}")

    # 2n-4. Checkpoint missing label_classes.json raises ValueError
    _no_classes_dir = Path(_tr_tmp) / "ckpt_no_classes"
    _no_classes_dir.mkdir(parents=True, exist_ok=True)
    (_no_classes_dir / "model.safetensors").write_bytes(b"fake_weights")
    with open(_no_classes_dir / "meta.json", "w", encoding="utf-8") as _f:
        _json.dump(_tr_base_meta, _f)
    _no_cls_err = ""
    try:
        _bench_tr(_no_classes_dir, _tr_bugs, n_warmup=1, max_length=48, train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123")
    except ValueError as _ve:
        _no_cls_err = str(_ve)
    test("LatencyTrCache: checkpoint missing label_classes.json raises ValueError",
         "label_classes.json" in _no_cls_err, f"err={_no_cls_err!r}")

    # 2n-5. Corrupted meta.json raises ValueError
    _lat_corrupt_err = ""
    try:
        _bench_tr(_corrupt_dir, _tr_bugs, n_warmup=1, max_length=48, train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123")
    except ValueError as _ve:
        _lat_corrupt_err = str(_ve)
    test("LatencyTrCache: corrupted meta.json raises ValueError",
         "corrupted" in _lat_corrupt_err.lower(), f"err={_lat_corrupt_err!r}")

    # 2n-6. Valid checkpoint and matching dataset identity load successfully
    with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok()), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
        _lat_ok = _bench_tr(
            _ckpt_dir, _tr_bugs, n_warmup=1, max_length=48,
            train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123",
        )
    test("LatencyTrCache: benchmark_transformer() loads checkpoint with matching dataset identity",
         isinstance(_lat_ok, dict) and "total_e2e" in _lat_ok and _lat_ok["total_e2e"]["mean_ms"] >= 0.0,
         f"Got {_lat_ok}")

    # 2n-7..10. Mismatched data_hash, train_bug_ids_hash, n_train, and class_ids_hash are each rejected
    _lat_mismatch_cases = [
        ("data_hash", {"data_hash": "stale_other_dataset_hash"}, _tr_classes),
        ("train_bug_ids_hash", {"train_bug_ids_hash": "0" * 64}, _tr_classes),
        ("n_train", {"n_train": 999}, _tr_classes),
        ("class_ids_hash", {"class_ids_hash": _compute_class_ids_hash([10, 99])}, [10, 99]),
    ]
    for _lat_field, _lat_over, _lat_cls in _lat_mismatch_cases:
        _m_meta = _json.loads(_json.dumps(_tr_base_meta))
        _m_meta.update(_lat_over)
        _m_dir = Path(_tr_tmp) / f"ckpt_lat_bad_{_lat_field}"
        _write_fake_tr_ckpt(_m_dir, _m_meta, classes_obj=_lat_cls)
        _m_err = ""
        with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok()), \
             _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
            try:
                _bench_tr(
                    _m_dir, _tr_bugs, n_warmup=1, max_length=48,
                    train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123",
                )
            except ValueError as _ve:
                _m_err = str(_ve)
        test(f"LatencyTrCache: mismatched {_lat_field} raises ValueError",
             _lat_field in _m_err, f"err={_m_err!r}")

    # 2n-11. Caller supplying no expected dataset identity is rejected
    _no_id_err = ""
    try:
        _bench_tr(_ckpt_dir, _tr_bugs, n_warmup=1, max_length=48)
    except ValueError as _ve:
        _no_id_err = str(_ve)
    test("LatencyTrCache: caller omitting expected dataset identity raises ValueError",
         "expected dataset identity" in _no_id_err, f"err={_no_id_err!r}")

    # 2n-12..18. Identity consistency & expected_meta value validation (no override; loaders not called on failure)
    from scripts.run_latency_benchmark import build_expected_transformer_meta as _build_exp_meta
    _valid_exp_meta = _build_exp_meta(
        train_bugs=_tr_bugs, resolutions=_tr_res, data_hash="hash_abc123",
        model_name="distilroberta-base", revision=None, max_length=48,
    )

    # 2n-12. Explicit matching expected_meta loads successfully (with caller revision=None normalized to pinned)
    with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok()), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
        _lat_exp_ok = _bench_tr(
            _ckpt_dir, _tr_bugs, n_warmup=1, max_length=48, expected_meta=_valid_exp_meta,
        )
    test("LatencyTrIdentity: matching expected_meta with normalized pinned revision loads successfully",
         isinstance(_lat_exp_ok, dict) and "total_e2e" in _lat_exp_ok,
         f"Got {_lat_exp_ok}")

    # 2n-13..15. Conflicting model_name, revision, and max_length (48 vs 64) raise ValueError without calling loaders
    _ckpt_64_dir = Path(_tr_tmp) / "ckpt_len64"
    _meta_64 = _json.loads(_json.dumps(_tr_base_meta))
    _meta_64["max_length"] = 64
    _write_fake_tr_ckpt(_ckpt_64_dir, _meta_64)

    _id_conflict_cases = [
        ("model_name", _ckpt_dir, {"model_name": "bert-base-uncased"}),
        ("revision", _ckpt_dir, {"revision": "0" * 40}),
        ("max_length", _ckpt_64_dir, {"max_length": 64}),
    ]
    for _id_field, _target_dir, _id_over in _id_conflict_cases:
        _bad_exp = dict(_valid_exp_meta)
        _bad_exp.update(_id_over)
        _loader_called = [False]
        def _forbid_load(*a, **kw):
            _loader_called[0] = True
            raise AssertionError("Model/tokenizer loader must not be called on identity conflict")

        _id_err = ""
        with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", side_effect=_forbid_load), \
             _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", side_effect=_forbid_load):
            try:
                _bench_tr(_target_dir, _tr_bugs, n_warmup=1, max_length=48, expected_meta=_bad_exp)
            except ValueError as _ve:
                _id_err = str(_ve)
        test(f"LatencyTrIdentity: conflicting expected_meta.{_id_field} raises ValueError without calling loaders",
             (_id_field in _id_err) and (not _loader_called[0]),
             f"err={_id_err!r}, loader_called={_loader_called[0]}")

    # 2n-16. Direct TransformerBugClassifier.load() also refuses expected_meta identity override without calling loaders
    _direct_loader_called = [False]
    def _forbid_direct_load(*a, **kw):
        _direct_loader_called[0] = True
        raise AssertionError("Loader must not be called on direct load() identity conflict")
    _direct_id_err = ""
    with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", side_effect=_forbid_direct_load), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", side_effect=_forbid_direct_load):
        try:
            _TTransClf(max_length=48).load(_ckpt_64_dir, expected_meta={"max_length": 64})
        except ValueError as _ve:
            _direct_id_err = str(_ve)
    test("LatencyTrIdentity: TransformerBugClassifier.load() refuses max_length override without calling loaders",
         ("max_length" in _direct_id_err) and (not _direct_loader_called[0]),
         f"err={_direct_id_err!r}, loader_called={_direct_loader_called[0]}")

    # 2n-17. Complete expected_meta validation coverage: missing each required key + every invalid value case
    from scripts.run_latency_benchmark import REQUIRED_LATENCY_EXPECTED_KEYS as _REQ_LAT_KEYS
    for _missing_k in _REQ_LAT_KEYS:
        _incomplete_exp = {k: v for k, v in _valid_exp_meta.items() if k != _missing_k}
        _mk_loader_called = [False]
        def _forbid_mk_load(*a, **kw):
            _mk_loader_called[0] = True
            raise AssertionError("Loader must not be called when required expected_meta key is missing")
        _mk_err = ""
        with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", side_effect=_forbid_mk_load), \
             _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", side_effect=_forbid_mk_load):
            try:
                _bench_tr(_ckpt_dir, _tr_bugs, n_warmup=1, max_length=48, expected_meta=_incomplete_exp)
            except ValueError as _ve:
                _mk_err = str(_ve)
        test(f"LatencyTrIdentity: missing expected_meta key '{_missing_k}' raises ValueError without calling loaders",
             (_missing_k in _mk_err) and (not _mk_loader_called[0]),
             f"err={_mk_err!r}, loader_called={_mk_loader_called[0]}")

    _invalid_val_cases = [
        ("empty model_name", {"model_name": "   "}),
        ("empty revision", {"revision": "   "}),
        ("non-positive max_length", {"max_length": 0}),
        ("boolean max_length", {"max_length": True}),
        ("empty data_hash", {"data_hash": "   "}),
        ("non-hex train_bug_ids_hash", {"train_bug_ids_hash": "not-a-sha256"}),
        ("zero n_train", {"n_train": 0}),
        ("boolean n_train", {"n_train": True}),
        ("zero num_classes", {"num_classes": 0}),
        ("boolean num_classes", {"num_classes": False}),
        ("invalid class_ids_hash", {"class_ids_hash": "1234"}),
    ]
    for _val_label, _val_over in _invalid_val_cases:
        _bad_val_exp = dict(_valid_exp_meta)
        _bad_val_exp.update(_val_over)
        _val_loader_called = [False]
        def _forbid_val_load(*a, **kw):
            _val_loader_called[0] = True
            raise AssertionError("Loader must not be called on invalid expected_meta values")
        _val_err = ""
        with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", side_effect=_forbid_val_load), \
             _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", side_effect=_forbid_val_load):
            try:
                _bench_tr(_ckpt_dir, _tr_bugs, n_warmup=1, max_length=48, expected_meta=_bad_val_exp)
            except ValueError as _ve:
                _val_err = str(_ve)
        test(f"LatencyTrIdentity: invalid expected_meta ({_val_label}) raises ValueError without calling loaders",
             bool(_val_err) and (not _val_loader_called[0]),
             f"err={_val_err!r}, loader_called={_val_loader_called[0]}")

    # 2n-18. Canonical latency pinned-revision enforcement tests
    _pinned_tr_rev = _PINNED_TR_REVS["distilroberta-base"]

    # Explicit correct pinned revision succeeds
    with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", return_value=_DummyTok()), \
         _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", return_value=_StubLoadedModel()):
        _lat_explicit_pin = _bench_tr(
            _ckpt_dir, _tr_bugs, n_warmup=1, max_length=48,
            revision=_pinned_tr_rev, expected_meta=_valid_exp_meta,
        )
    test("LatencyTrPin: explicit documented pinned revision loads successfully",
         isinstance(_lat_explicit_pin, dict) and "total_e2e" in _lat_explicit_pin,
         f"Got {_lat_explicit_pin}")

    # Unpinned revisions ('main', arbitrary 40-char SHA, internally-consistent unpinned rev+expected_meta, unsupported model)
    _unpinned_cases = [
        ("revision='main'", {"revision": "main"}, {}),
        ("arbitrary 40-char SHA", {"revision": "a" * 40}, {}),
        ("matching unpinned rev + expected_meta['revision']", {"revision": "main"}, {"revision": "main"}),
        ("unsupported model_name", {"model_name": "bert-base-uncased", "revision": "main"}, {"model_name": "bert-base-uncased", "revision": "main"}),
    ]
    for _pin_label, _bench_over, _exp_over in _unpinned_cases:
        _pin_exp = dict(_valid_exp_meta)
        _pin_exp.update(_exp_over)
        _pin_loader_called = [False]
        def _forbid_pin_load(*a, **kw):
            _pin_loader_called[0] = True
            raise AssertionError("Loader must not be called for unpinned revision or unsupported model")
        _pin_err = ""
        with _mock_patch("src.models.transformer_classifier.AutoTokenizer.from_pretrained", side_effect=_forbid_pin_load), \
             _mock_patch("src.models.transformer_classifier.AutoModelForSequenceClassification.from_pretrained", side_effect=_forbid_pin_load):
            try:
                _bench_tr(_ckpt_dir, _tr_bugs, n_warmup=1, max_length=48, expected_meta=_pin_exp, **_bench_over)
            except ValueError as _ve:
                _pin_err = str(_ve)
        test(f"LatencyTrPin: {_pin_label} raises ValueError without calling loaders",
             bool(_pin_err) and (not _pin_loader_called[0]),
             f"err={_pin_err!r}, loader_called={_pin_loader_called[0]}")

    # 2o. Deterministic fallback data_hash when data_hash=""
    _dh1 = _compute_training_data_hash(_tr_bugs, _tr_res)
    _dh2 = _compute_training_data_hash(_tr_bugs, _tr_res)
    _dh3 = _compute_training_data_hash(list(reversed(_tr_bugs)), _tr_res)
    test("TrMeta: deterministic fallback training data_hash is stable and order-sensitive",
         len(_dh1) == 16 and _dh1 == _dh2 and _dh1 != _dh3,
         f"dh1={_dh1}, dh2={_dh2}, dh3={_dh3}")

# ===========================================================================
# Evidence Verifier PDF Parity Negative Regression Tests (Isolated Temp Copies)
# ===========================================================================
section("Evidence Verifier PDF Parity Regression Tests")
from scripts.verify_repro_evidence import (
    C1_C2_EVIDENCE_DIR as _REPRO_C1_C2_EV_DIR,
    EVIDENCE_DIR as _REPRO_EV_DIR,
    verify_pdf_parity as _verify_pdf_parity,
)
_real_parity_file = (
    _REPRO_C1_C2_EV_DIR / "pdf_latex_parity.json"
    if (_REPRO_C1_C2_EV_DIR / "pdf_latex_parity.json").exists()
    else (_REPRO_EV_DIR / "pdf_latex_parity.json")
)
if _real_parity_file.exists():
    _orig_parity_obj = _json.loads(_real_parity_file.read_text(encoding="utf-8"))
    with _tempfile.TemporaryDirectory(prefix="pdf_parity_neg_tests_") as _par_tmp:
        _par_tmp_dir = Path(_par_tmp)
        _clean_copy = _par_tmp_dir / "clean_parity.json"
        _clean_copy.write_text(_json.dumps(_orig_parity_obj, indent=2), encoding="utf-8")
        try:
            _verify_pdf_parity(parity_path=_clean_copy)
            test("EvidencePDF: untouched isolated parity copy passes verify_pdf_parity()", True)
        except Exception as _exc:
            test("EvidencePDF: untouched isolated parity copy passes verify_pdf_parity()", False, str(_exc))

        def _mut_geom(d):
            d["figures_pdf"][0]["tracked_vector_geometry"]["rects"] += 1

        _pdf_neg_mutations = [
            ("corrupted raw tracked_sha256", "Tracked SHA mismatch", lambda d: d["figures_pdf"][0].__setitem__("tracked_sha256", "0" * 64)),
            ("flipped sha256_exact_match flag", "sha256_exact_match mismatch", lambda d: d["figures_pdf"][0].__setitem__("sha256_exact_match", True)),
            ("flipped binary_exact_match flag", "binary_exact_match mismatch", lambda d: d["figures_pdf"][0].__setitem__("binary_exact_match", True)),
            ("wrong tracked_bytes file size", "tracked_bytes mismatch", lambda d: d["figures_pdf"][0].__setitem__("tracked_bytes", 1)),
            ("flipped byte_size_match flag", "byte_size_match mismatch", lambda d: d["figures_pdf"][0].__setitem__("byte_size_match", False)),
            ("wrong vector geometry rects count", "Tracked vector geometry mismatch", _mut_geom),
            ("wrong extracted_text_sha256", "Tracked text SHA mismatch", lambda d: d["figures_pdf"][0].__setitem__("tracked_extracted_text_sha256", "f" * 64)),
            ("wrong tracked_page_count", "Tracked page count mismatch", lambda d: d["figures_pdf"][0].__setitem__("tracked_page_count", 99)),
            ("wrong differing_pdf_metadata_keys", "", lambda d: d["figures_pdf"][0].__setitem__("differing_pdf_metadata_keys", ["CreationDate", "Producer"])),
        ]
        for _idx, (_mlabel, _expected_substr, _mfn) in enumerate(_pdf_neg_mutations):
            _mut_obj = _json.loads(_json.dumps(_orig_parity_obj))
            _mfn(_mut_obj)
            _mut_file = _par_tmp_dir / f"mut_{_idx}.json"
            _mut_file.write_text(_json.dumps(_mut_obj, indent=2), encoding="utf-8")
            _failed_as_expected = False
            _err_msg = ""
            try:
                _verify_pdf_parity(parity_path=_mut_file)
            except AssertionError as _ae:
                _err_msg = str(_ae)
                _failed_as_expected = (_expected_substr in _err_msg)
            test(f"EvidencePDF: rejects {_mlabel} on isolated parity fixture",
                 _failed_as_expected, f"Expected AssertionError containing {_expected_substr!r}, got {_err_msg!r}")
else:
    skip("EvidencePDF: parity regression suite", f"Not found: {_real_parity_file}")

# ===========================================================================
# Summary
# ===========================================================================

section("Test Summary")
total = _results["passed"] + _results["failed"] + _results["skipped"]
print(f"  Passed  : {_results['passed']}")
print(f"  Failed  : {_results['failed']}")
print(f"  Skipped : {_results['skipped']}")
print(f"  Total   : {total}")
print()

if _results["failed"] > 0:
    print("  RESULT: SOME TESTS FAILED")
    sys.exit(1)
else:
    print("  RESULT: ALL TESTS PASSED")
    sys.exit(0)
