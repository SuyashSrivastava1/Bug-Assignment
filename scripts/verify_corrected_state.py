"""
scripts/verify_corrected_state.py

Read-only, fail-closed check that every finding of the scientific integrity audit
is resolved (or openly disclosed) in the CURRENT code, data, results and manuscript.

`scripts/verify_scientific_integrity_audit.py` is the historical counterpart: it
confirms that the defects existed in the audited pre-correction snapshot
(commit 909b395), so it only passes against that snapshot.

Usage:
    python scripts/verify_corrected_state.py
"""

from __future__ import annotations

import csv
import datetime
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_scientific_integrity_audit import (
    DS_ORDER,
    load_pdf_pages_text,
    norm_nospace,
    verify_tables_parity,
)
from src.evaluation.dataset_utils import DATASETS, load_canonical_split

PDF_DIR = REPO_ROOT / "final_revised_submission"
N_QUERIES = 20
ALK_HYBRID = "Alkhazi et al. (2020) [Hybrid Pool]"
RESULTS: list[tuple[str, str, bool]] = []


def check(finding: str, name: str, ok: bool) -> None:
    RESULTS.append((finding, name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {finding:6s} {name}")


def src(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def independent_eligible(split: dict, query_ts: float) -> np.ndarray:
    """Re-derive completion-time eligibility from the raw files, without TemporalEligibilityContext."""
    out = np.zeros(len(split["all_bugs"]), dtype=bool)
    for i, bug in enumerate(split["all_bugs"]):
        rec = split["_raw"].get(str(bug.id))
        if rec is None:
            continue
        if split["temporal_sidecar"]:
            out[i] = any(a < query_ts and (b is None or query_ts <= b) for a, b in rec[0])
        else:
            out[i] = max(rec) < query_ts
    return out


def load_raw(split: dict) -> dict:
    if split["temporal_sidecar"]:
        with gzip.open(REPO_ROOT / split["temporal_sidecar"], "rt", encoding="utf-8") as fh:
            return json.load(fh)["bugs"]
    # Eclipse: only the static CSV exists; its loader exposes Opened and Changed.
    return {str(b.id): (b.created_at, b.closed_at) for b in split["all_bugs"]}


def main() -> int:
    canon = json.loads(src("results/canonical_results.json"))
    data = canon["datasets"]
    pages, cols = load_pdf_pages_text(PDF_DIR / "Main_Manuscript.pdf")
    hl_pages, _ = load_pdf_pages_text(PDF_DIR / "Highlighted_Manuscript.pdf")
    main_text = "\n".join(pages)
    ns = norm_nospace("\n".join(cols) + "\n" + main_text)
    nsl = ns.lower()
    splits = {k: load_canonical_split(k) for k in DATASETS}

    # Baseline parity
    tables = verify_tables_parity(REPO_ROOT, canon, main_text)
    check("Tables", "all 11 LaTeX tables match fresh generation", tables["all_11_tables_exact_match"])
    check("Tables", "every table decimal appears in the main PDF", tables["all_data_decimals_present_in_main_pdf"])
    for sp in splits.values():
        ch = data[sp["name"]]["dataset_characteristics"]
        n = len(sp["all_bugs"])
        check("Data", f"{sp['name']}: {n:,} bugs in results and manuscript",
              str(n) in re.sub(r"[^0-9]+", " ", json.dumps(ch)).split() and f"{n:,}" in main_text)

    # C-1: completion-time leakage
    for sp in splits.values():
        sp["_raw"] = load_raw(sp)
        ctx = sp["temporal_context_all"]
        tests = sp["test_bugs"]
        picks = [tests[i] for i in np.linspace(0, len(tests) - 1, N_QUERIES).astype(int)]
        leaks, admitted = 0, 0
        for q in picks:
            got = ctx.eligible_mask(float(q.created_at))
            leaks += int((got & ~independent_eligible(sp, float(q.created_at))).sum())
            admitted += int(got.sum())
        check("C-1", f"{sp['name']}: 0 unfinished bugs admitted in {N_QUERIES} queries ({admitted:,} admitted)",
              leaks == 0 and admitted > 0)
    models = {m: src(f"src/models/{m}.py") for m in ("assigner", "alkhazi_ltr", "ltr_data_builder")}
    for m, code in models.items():
        check("C-1", f"{m} uses the shared temporal context", "temporal_ctx.resolve_at(" in code)
    old_masks = ("_hist_created_arr >= bug.created_at] = -1.0", "hist_created >= bug.created_at] = -1.0",
                 "_train_created_arr >= bug.created_at] = -1.0")
    runner = src("scripts/run_all_experiments.py")
    check("C-1", "opening-time-only retrieval masks are gone",
          not any(o in code for o in old_masks for code in [*models.values(), runner]))

    # C-2: post-triage fields
    parser = src("scripts/parse_msr2013.py")
    check("C-2", "parser no longer reads latest field values", "def get_latest_value(" not in parser)
    for sp in splits.values():
        moz = sp["temporal_sidecar"] is not None
        check("C-2", f"{sp['name']}: opening-time fields {'flagged as reconstructed' if moz else 'flagged as unavailable'}",
              sp["opening_time_fields_reconstructed"] == moz)
    check("C-2", "manuscript labels Eclipse as a proxy", "conservativecsv" in nsl and "eclipseproxy" in nsl)

    # Major findings
    check("M-1", "manuscript states 15 unique active features", "15uniqueactive" in nsl)
    check("M-1", "old '17-dim' and 'matched bugs in Top-K' claims are gone",
          "17-dim" not in nsl and "#matchedbugsintop-k" not in nsl)
    check("M-2", "fix time is given in hours", "averagefixtime(hours)" in nsl and "averagefixtime(days)" not in nsl)
    for t in ("tab_temporal_cv", "tab_temporal_cv_top35"):
        check("M-3", f"Alkhazi [Hybrid Pool] is reported in {t}", src(f"tables/{t}.tex").count("Hybrid Pool") >= 4)
    check("M-3", "Alkhazi [Hybrid Pool] is in both significance panels",
          all("Hybrid Pool" in p for p in src("tables/tab_cv_significance.tex").split("Panel B:")[:2])
          and "Panel B:" in src("tables/tab_cv_significance.tex"))
    hybrid_wins = all(
        data[d]["temporal_cv_5fold"]["summary"][ALK_HYBRID]["mrr_mean"]
        > data[d]["temporal_cv_5fold"]["summary"]["Hybrid SPW + LTR (Proposed)"]["mrr_mean"] for d in DS_ORDER)
    check("M-3", "manuscript discloses that Alkhazi outperforms the recency-free model on all four",
          hybrid_wins and "outperformsrecency-freehybridspw+ltronallfourrepositories" in nsl)
    check("M-4", "DistilRoBERTa 48-token limit matches code and manuscript",
          "max_length=48," in runner and "maximumlengthof48tokens" in nsl)
    with open(REPO_ROOT / DATASETS["eclipse"]["csv"], encoding="utf-8", errors="replace") as fh:
        prio = [(r.get("Priority") or "").strip() for r in csv.DictReader(fh)]
    p_counts = [f"{prio.count(p):,}{p.lower()}" for p in ("P1", "P2", "P3")]
    check("M-5", f"Eclipse export truncation is disclosed ({', '.join(p_counts)})",
          all(c in nsl for c in p_counts) and "alphabeticallytruncated" in nsl)
    for sp in splits.values():
        n = len(sp["all_bugs"])
        fs = n // 5
        tpf = min(500, max(100, fs // 4))
        fold5 = {b.id for b in sp["all_bugs"][5 * fs - tpf:5 * fs]}
        ov = len(fold5 & {b.id for b in sp["test_bugs"]})
        check("M-6", f"{sp['name']}: Fold 5 overlap {ov}/200 and {500 * tpf / n:.2f}% coverage disclosed",
              f"{ov}/200" in ns and f"{500 * tpf / n:.2f}%" in ns)

    # Moderate findings
    check("Mod-1", "WSM-SPW's extra encoding cost is explained", "encodesthebugasecondtime" in nsl)
    check("Mod-2", "masking is described as timestamp-based", "bytimestampratherthanrow-indexorder" in nsl)
    p13 = next((norm_nospace(p) for p in pages if re.search(r"TABLE\s*13:", p)), "")
    cap13 = p13[p13.find("TABLE13:"):][:500].lower()
    check("Mod-3", "Table 13 caption names the test split", "test" in cap13 and "split" in cap13)
    generated = datetime.datetime.fromisoformat(canon["metadata"]["generated_at"])
    check("Mod-4", "results come from one post-correction run",
          generated.date() >= datetime.date(2026, 12, 26) and "c1_c2_scientific_correction" in canon["metadata"])
    ecl = data["Eclipse IDE"]["ablation_study"]["temporal_cv_5fold"]["weighted_spw_vs_no_spw"]["fold_stratified"]["delta_mrr"]
    check("Mod-5", "manuscript discloses that SPW trails w/o SPW on Eclipse",
          ecl["observed_diff"] < 0 and ecl["p_value_two_tailed"] < 0.05 and "significantlytrailingw/ospw" in nsl)
    tf = data["Eclipse IDE"]["single_split_test"]["Alkhazi et al. (2020) [TF-IDF Pool]"]
    row = next((ln for ln in src("tables/tab_baselines.tex").splitlines() if "TF-IDF Pool" in ln and f"{tf['top3']:.2f}" in ln), "")
    check("Mod-6", "Eclipse Alkhazi Top-3/Top-5 in Table 7 match the results file", f"{tf['top5']:.2f}" in row)

    # Bootstrap p-values: (b + 1) / (n + 1), never zero, and reported consistently
    raw_p, holm_p = [], []

    def collect(node) -> None:
        if isinstance(node, dict):
            if "p_value_two_tailed" in node:
                raw_p.append(node["p_value_two_tailed"])
                if "p_value_holm_two_tailed" in node:
                    holm_p.append(node["p_value_holm_two_tailed"])
            for v in node.values():
                collect(v)
    collect(data)
    counts = [p * 10_001 for p in raw_p]
    check("Stats", f"all {len(raw_p)} raw bootstrap p-values equal (b+1)/10,001",
          min(counts) > 0.99 and all(abs(c - round(c)) < 0.02 for c in counts))
    check("Stats", f"smallest Holm value is at least 8/10,001 ({min(holm_p):.4f})", min(holm_p) >= 0.0008)
    tab14 = src("tables/tab_temporal_cv.tex")
    check("Stats", "no '<0.0001' bootstrap p-values in the tables or manuscript prose",
          "<0.0001" not in tab14 + src("tables/tab_ablation.tex") + src("tables/tab_cv_significance.tex")
          and not re.search(r"p(holm|strat|boot)<0\.0001", ns) and "computedas(b+1)/(n+1)" in ns)
    ref, bad_arrows, n_arrows = 0.0, 0, 0
    for line in tab14.splitlines():
        m = re.search(r"/ (?:\\textbf\{)?(\d\.\d{4})\$\\pm\$\d\.\d{4}\}? & (.*?) \\\\$", line)
        if m and m.group(2) == "---":
            ref = float(m.group(1))
        elif m and "arrow" in m.group(2):
            n_arrows += 1
            bad_arrows += ("downarrow" in m.group(2)) != (float(m.group(1)) > ref)
    check("Stats", f"all {n_arrows} Table 14 arrows agree with the MRR order", n_arrows > 30 and bad_arrows == 0)

    # Minor findings
    spans = []
    for d in DS_ORDER:
        v = [x["wsm_spw"]["mrr"] for x in data[d]["hyperparameter_sensitivity"]["smoothing"].values()]
        spans.append(round(max(v) - min(v), 4))
    lo, hi = f"{min(spans):.4f}", f"{max(spans):.4f}"
    check("Min-1", f"smoothing range {lo} to {hi} is stated", bool(re.search(rf"{lo}[-\u2013]{hi}forsmoothing", ns)))
    cat = data["Mozilla Core"]["treeshap_analysis"]["feature_main_effects"]["category_totals"]
    ratio = cat["Cat_A_dev_attrs"] / cat["Cat_D_spw_protos"]
    check("Min-2", f"old 14.9x ratio is gone (now {ratio:.1f}x)", "14.9\u00d7" not in ns and "14.9x" not in nsl)
    ub = max(data[d]["dataset_characteristics"]["single_split"]["in_train_upper_bound_pct"] for d in DS_ORDER)
    limits = [float(x) for x in re.findall(r"set_ylim\(\d+, (\d+)\)", src("scripts/generate_latex_artifacts.py"))]
    check("Min-3", f"no figure axis clips the {ub:.1f}% upper bound", bool(limits) and all(x > ub for x in limits if x > 84))

    # The extractor may print a large math glyph as "(cid:104)" in one PDF and "h" (code 104) in
    # the other, so map both to the same character, then compare all letters and digits per page.
    def glyphs(page: str) -> list[str]:
        page = re.sub(r"\(cid:(\d+)\)", lambda m: chr(int(m.group(1))), page)
        return sorted(re.findall(r"[A-Za-z0-9]", page))
    drift = [i for i, (a, b) in enumerate(zip(pages, hl_pages), 1) if glyphs(a) != glyphs(b)]
    check("Min-4", f"clean and highlighted PDFs have identical letters and digits per page (differing: {drift or 'none'})",
          len(pages) == len(hl_pages) and not drift)
    check("Min-5", "\u010cubrani\u0107 is spelled consistently", "\u0106ubrani" not in ns and "\u010cubrani\u0107" in ns)

    failed = [r for r in RESULTS if not r[2]]
    print(f"\nCORRECTED-STATE SUMMARY: {len(RESULTS) - len(failed)}/{len(RESULTS)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
