"""
Automated Consistency & Quality Audit for IEEE Access Manuscript Access-2026-58588.

Supports four independent artifact groups with explicit partial-artifact handling:
  Group A — Public repository artifacts (ALWAYS executed):
            results/canonical_results.json, tables/*.tex, figures/*.pdf,
            website/static/index.html, README.md.
  Group B — Final submission PDFs (--submission-dir, default: final_revised_submission):
            Main_Manuscript.pdf, Highlighted_Manuscript.pdf (checked independently).
  Group C — Local manuscript LaTeX source workspace (--source-dir, default: final_resubmission):
            main.tex, references.bib, main.bbl, main.log, Highlighted_Manuscript.log
            (each checked independently).
  Group D — Response-to-reviewers artifacts (--response-docx, --response-pdf; auto-discovered
            in --submission-dir then --source-dir unless --public-clone-only is set):
            Response_to_Reviewers.docx, Response_to_Reviewers.pdf (checked independently).

Strict Rules:
  - A missing artifact NEVER causes a false PASS and NEVER aborts unrelated checks.
  - Every skipped check explicitly names the missing file and what could not be verified.
  - Reports Total / Passed / Failed / Skipped counts and the exact execution environment.
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import json
import pathlib
import platform
import re
import subprocess
import sys
import zipfile

BASE = pathlib.Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
CANON = json.loads((BASE / "results" / "canonical_results.json").read_text(encoding="utf-8"))
DS = CANON["datasets"]
REPOS = ["Eclipse IDE", "Mozilla Firefox", "Mozilla Core", "Thunderbird"]

FORBIDDEN = [
    "0.3221",
    "VOLUME 11, 2023",
    "O(1)",
    "language-agnostic",
    "generalises across repositories without retraining",
    "bottlenecking the sprint",
    "rigorous mathematical and empirical proof",
    "Fallonek",
    "dynamicallyatdibute",
    "Ram()",
    "Hipikat",
]

EXTRA_FORBIDDEN = [
    "sharethe", "Weupdated", "Wepackaged", "begin{keywords}",
    "Distil RoBERTa", "Distil ROBERTa", "XG Boost", "SVM (Cand).",
    "eduaccounts", "*. bugs", "virtual. bugs", r"R_{\mathrm{work}", r"R_{\mathrm{wor",
    "HRleave", "LTR PCA-6", "anonymous_review_artifact.zip",
    "https://github.com/ Assignment", "PASTE_YOUR", "ANONYMOUS_REPO_URL",
    "32.4--129.6", "32.4-129.6", "23.8--44.2", "23.8-44.2",
    "14.5--78", "14.5-78", "3,373 unique human developers",
    "2022--2026", "2022-2026", "2022–2026", "-0.0000",
]

EXPECTED_KW = (
    "automated bug assignment, developer recommendation, learning-to-rank, "
    "semantic prototype weighting, software maintenance"
)

passed: list[str] = []
failures: list[str] = []
skipped: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        passed.append(msg)
        print(f"[PASS] {msg}")
    else:
        failures.append(msg)
        print(f"[FAIL] {msg}")


def skip_check(msg: str) -> None:
    skipped.append(msg)
    print(f"[SKIP] {msg}")


def extract_pdf(path: pathlib.Path, two_col: bool = False) -> tuple[str, list[str]]:
    import pdfplumber
    with pdfplumber.open(str(path)) as pdf:
        pages = []
        for idx, p in enumerate(pdf.pages):
            if two_col and idx > 0:
                w, h = p.width, p.height
                left = p.crop((0, 0, w / 2, h)).extract_text(x_tolerance=1.5) or ""
                right = p.crop((w / 2, 0, w, h)).extract_text(x_tolerance=1.5) or ""
                pages.append(left + "\n" + right)
            else:
                pages.append(p.extract_text(x_tolerance=1.5) or "")
    return "\n".join(pages), pages


def extract_docx(path: pathlib.Path) -> str:
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for tbl in d.tables:
        for row in tbl.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)


def extract_author_sections(txt: str) -> str:
    chunks: list[str] = []
    for m in re.finditer(r"Author response:.*?(?=(?:Reviewer\s*#\d|Reviewer#\d|$))", txt, flags=re.DOTALL):
        chunks.append(m.group(0))
    return "\n".join(chunks)


def norm_kw(txt: str) -> str:
    compact = re.sub(r"[^a-z0-9]", "", txt.lower())
    expected_compact = re.sub(r"[^a-z0-9]", "", EXPECTED_KW.lower())
    return EXPECTED_KW if expected_compact in compact else ""


# ---------------------------------------------------------------------------
# GROUP A: Public Repository Artifacts (always executed)
# ---------------------------------------------------------------------------

def audit_public_repository() -> str:
    """Verify canonical_results.json vs. tables/*.tex, figures/*.pdf, website, and README."""
    table_names = [
        "tab_main_results.tex", "tab_baselines.tex", "tab_temporal_cv.tex",
        "tab_temporal_cv_top35.tex", "tab_cv_significance.tex",
        "tab_conditional_stage2.tex", "tab_single_split_significance.tex",
        "tab_ablation.tex", "tab_sensitivity.tex", "tab_shap.tex", "tab_latency.tex",
    ]
    fig_names = [
        "dataset_characteristics.pdf", "dev_long_tail.pdf", "perf_grouped_bar.pdf",
        "proto_similarity_heatmap.pdf", "stage1_recall_curve.pdf",
    ]
    for tname in table_names:
        tp = BASE / "tables" / tname
        check(tp.exists() and tp.stat().st_size > 0, f"[Group A] tables/{tname} exists and is non-empty")
    for fname in fig_names:
        fp = BASE / "figures" / fname
        check(fp.exists() and fp.stat().st_size > 0, f"[Group A] figures/{fname} exists and is non-empty")

    all_tables_txt = "\n".join(
        (BASE / "tables" / t).read_text(encoding="utf-8")
        for t in table_names
        if (BASE / "tables" / t).exists()
    )
    check("-0.0000" not in all_tables_txt, "[Group A] tables/*.tex: 0 occurrences of '-0.0000'")

    tab_main = (BASE / "tables" / "tab_main_results.tex").read_text(encoding="utf-8")
    tab_base = (BASE / "tables" / "tab_baselines.tex").read_text(encoding="utf-8")
    tab_abl = (BASE / "tables" / "tab_ablation.tex").read_text(encoding="utf-8")
    tab_shap = (BASE / "tables" / "tab_shap.tex").read_text(encoding="utf-8")
    tab_sens = (BASE / "tables" / "tab_sensitivity.tex").read_text(encoding="utf-8")
    tab_lat = (BASE / "tables" / "tab_latency.tex").read_text(encoding="utf-8")
    tab_tcv = (BASE / "tables" / "tab_temporal_cv.tex").read_text(encoding="utf-8")
    tab_t35 = (BASE / "tables" / "tab_temporal_cv_top35.tex").read_text(encoding="utf-8")
    tab_cond = (BASE / "tables" / "tab_conditional_stage2.tex").read_text(encoding="utf-8")
    tab_s18 = (BASE / "tables" / "tab_single_split_significance.tex").read_text(encoding="utf-8")

    check(tab_base.count(r"\uparrow") >= 20 and tab_base.count(r"\downarrow") >= 1, "[Group A] tables/tab_baselines.tex has uparrow & downarrow")
    check(tab_tcv.count(r"\uparrow") >= 21 and tab_tcv.count(r"\downarrow") >= 2, "[Group A] tables/tab_temporal_cv.tex has uparrow & downarrow")
    check(r"p_{\mathrm{adj}}" not in tab_base, "[Group A] tables/tab_baselines.tex uses p_holm (no p_adj)")
    check("Alkhazi (2020) [TF-IDF Pool]" in tab_tcv, "[Group A] tables/tab_temporal_cv.tex labels Alkhazi (2020) [TF-IDF Pool]")
    check("Alkhazi (2020) [TF-IDF Pool]" in tab_t35, "[Group A] tables/tab_temporal_cv_top35.tex labels Alkhazi (2020) [TF-IDF Pool]")
    check("DistilRoBERTa (Cand. Space)" in tab_tcv, "[Group A] tables/tab_temporal_cv.tex uses DistilRoBERTa (Cand. Space)")
    check("DistilRoBERTa (Cand. Space)" in tab_t35, "[Group A] tables/tab_temporal_cv_top35.tex uses DistilRoBERTa (Cand. Space)")
    for rlbl in ["TF-IDF + Cosine (Val-Selected)", "BM25 Sparse Retrieval (Val-Selected)", "SBERT + Cosine (Val-Selected)"]:
        check(rlbl in tab_s18, f"[Group A] tables/tab_single_split_significance.tex contains {rlbl}")

    for repo in REPOS:
        ltr = DS[repo]["single_split_test"]["Hybrid SPW + LTR (Proposed)"]
        ltr_rec = DS[repo]["single_split_test"]["Hybrid SPW + LTR + Recency"]
        wsm = DS[repo]["single_split_test"]["WSM-SPW"]
        alk = DS[repo]["single_split_test"]["Alkhazi et al. (2020) [TF-IDF Pool]"]
        cv_ltr = DS[repo]["temporal_cv_5fold"]["summary"]["Hybrid SPW + LTR (Proposed)"]
        cv_rec = DS[repo]["temporal_cv_5fold"]["summary"]["Hybrid SPW + LTR + Recency"]
        cv_wspw = DS[repo]["ablation_study"]["temporal_cv_5fold"]["summary"]["LTR w/ Weighted SPW (W_1..W_6)"]
        cond_ltr = DS[repo]["single_split_conditional_stage2"]["Hybrid SPW + LTR (Proposed)"]
        val_k20 = DS[repo]["hyperparameter_sensitivity"]["k_validation_sweep"]["20"]["val_stage1_recall"]["recall_pct"]
        lat20 = DS[repo]["latency_benchmark"]["ltr_by_k"]["20"]["total_e2e"]["mean_ms"]
        shap_max = f"{DS[repo]['treeshap_analysis']['spw_to_candidate_interactions']['max_abs']:.5f}"

        check(len(DS[repo]["single_split_holm_family_keys"]) == 13, f"[Group A] {repo}: 13 Holm-Bonferroni baselines in canonical_results.json")
        for rkey in ["TF-IDF + Cosine", "BM25", "SBERT + Cosine"]:
            check(rkey in DS[repo]["single_split_significance"], f"[Group A] {repo}: {rkey} in single_split_significance")

        check(f"{ltr['top1']:.2f}" in tab_main and f"{ltr['mrr']:.4f}" in tab_main, f"[Group A] tab_main_results.tex matches {repo} LTR ({ltr['top1']:.2f} / {ltr['mrr']:.4f})")
        check(f"{wsm['top1']:.2f}" in tab_main and f"{alk['top1']:.2f}" in tab_base and f"{ltr_rec['mrr']:.4f}" in tab_base, f"[Group A] tab_baselines.tex matches {repo} WSM/Alkhazi/+Recency")
        check(f"{cv_wspw['mrr_mean']:.4f}" in tab_abl, f"[Group A] tab_ablation.tex matches {repo} Weighted SPW MRR ({cv_wspw['mrr_mean']:.4f})")
        check(shap_max in tab_shap, f"[Group A] tab_shap.tex matches {repo} max SPW interaction ({shap_max})")
        check(f"{val_k20:.2f}" in tab_sens, f"[Group A] tab_sensitivity.tex matches {repo} val K=20 Recall ({val_k20:.2f})")
        check(f"{lat20:.2f}" in tab_lat, f"[Group A] tab_latency.tex matches {repo} K=20 mean latency ({lat20:.2f})")
        check(f"{cv_ltr['top1_mean']:.2f}" in tab_tcv and f"{cv_rec['mrr_mean']:.4f}" in tab_tcv, f"[Group A] tab_temporal_cv.tex matches {repo} CV LTR & +Recency")
        check(f"{cv_ltr['top3_mean']:.2f}" in tab_t35 and f"{cv_ltr['top5_mean']:.2f}" in tab_t35, f"[Group A] tab_temporal_cv_top35.tex matches {repo} CV Top-3/Top-5")
        check(f"{cond_ltr['cond_top1']:.2f}" in tab_cond and f"{cond_ltr['cond_mrr']:.4f}" in tab_cond, f"[Group A] tab_conditional_stage2.tex matches {repo} Cond Top-1/MRR")

    # Website & README checks
    web_html = BASE / "website" / "static" / "index.html"
    if web_html.exists():
        wtxt = web_html.read_text(encoding="utf-8")
        check("on leave" not in wtxt.lower() and ">95%" not in wtxt, "[Group A] website/static/index.html: no obsolete leave/>95% workload filter claims")
        check("26.00%" not in wtxt and "0.4437" not in wtxt, "[Group A] website/static/index.html: no stale Eclipse 26.00%/0.4437 benchmark claims")
    else:
        skip_check("[Group A] website/static/index.html not found — skipped website legacy check")

    readme_p = BASE / "README.md"
    if readme_p.exists():
        rtxt = readme_p.read_text(encoding="utf-8")
        for repo in REPOS:
            ltr = DS[repo]["single_split_test"]["Hybrid SPW + LTR (Proposed)"]
            check(f"{ltr['top1']:.2f}%" in rtxt and f"{ltr['mrr']:.4f}" in rtxt, f"[Group A] README.md matches {repo} LTR ({ltr['top1']:.2f}% / {ltr['mrr']:.4f})")
    else:
        skip_check("[Group A] README.md not found — skipped README metric parity check")

    check(len(list(BASE.rglob("response_letter*"))) == 0, "[Group A] Zero stale response_letter* files in workspace")

    # Required Python model source presence & import integrity (no weight download)
    for rel_path, mod_name, cls_name in [
        ("src/models/assigner.py", "src.models.assigner", "BugAssigner"),
        ("src/models/ltr_data_builder.py", "src.models.ltr_data_builder", "LTRDataBuilder"),
        ("src/models/alkhazi_ltr.py", "src.models.alkhazi_ltr", "AlkhaziLTRBaseline"),
        ("src/models/transformer_classifier.py", "src.models.transformer_classifier", "TransformerBugClassifier"),
    ]:
        p = BASE / rel_path
        check(p.exists() and p.stat().st_size > 0, f"[Group A] {rel_path} exists and is non-empty")
        try:
            mod = importlib.import_module(mod_name)
            has_cls = hasattr(mod, cls_name)
            check(has_cls, f"[Group A] Import {mod_name}.{cls_name} succeeded")
        except Exception as exc:
            check(False, f"[Group A] Import {mod_name}.{cls_name} failed: {exc}")

    return all_tables_txt


# ---------------------------------------------------------------------------
# GROUP B: Final Submission PDFs (Main_Manuscript.pdf & Highlighted_Manuscript.pdf)
# ---------------------------------------------------------------------------

def _audit_manuscript_pdf(pdf_path: pathlib.Path, label: str, is_highlighted: bool) -> tuple[str, list[str]]:
    pdf_txt, pages = extract_pdf(pdf_path, two_col=True)
    for bad in FORBIDDEN:
        check(bad.lower() not in pdf_txt.lower(), f"[Group B] No forbidden '{bad}' in {label}")
    for bad in EXTRA_FORBIDDEN:
        check(bad not in pdf_txt, f"[Group B] No '{bad}' in {label}")
    check("??" not in pdf_txt, f"[Group B] {label}: 0 '??' unresolved refs")
    check("10.5555/" not in pdf_txt, f"[Group B] {label}: 0 invalid 10.5555/ pseudo-DOIs")
    check("https://github.com/SuyashSrivastava1/Bug-Assignment" in re.sub(r"\s+", "", pdf_txt), f"[Group B] Has live GitHub URL in {label}")
    check(norm_kw(pages[0]) == EXPECTED_KW, f"[Group B] {label} INDEX TERMS exact match")

    for repo in REPOS:
        ltr = DS[repo]["single_split_test"]["Hybrid SPW + LTR (Proposed)"]
        ltr_rec = DS[repo]["single_split_test"]["Hybrid SPW + LTR + Recency"]
        wsm = DS[repo]["single_split_test"]["WSM-SPW"]
        alk = DS[repo]["single_split_test"]["Alkhazi et al. (2020) [TF-IDF Pool]"]
        cv_ltr = DS[repo]["temporal_cv_5fold"]["summary"]["Hybrid SPW + LTR (Proposed)"]
        cv_rec = DS[repo]["temporal_cv_5fold"]["summary"]["Hybrid SPW + LTR + Recency"]
        cv_wspw = DS[repo]["ablation_study"]["temporal_cv_5fold"]["summary"]["LTR w/ Weighted SPW (W_1..W_6)"]
        cond_ltr = DS[repo]["single_split_conditional_stage2"]["Hybrid SPW + LTR (Proposed)"]
        val_k20 = DS[repo]["hyperparameter_sensitivity"]["k_validation_sweep"]["20"]["val_stage1_recall"]["recall_pct"]
        lat20 = DS[repo]["latency_benchmark"]["ltr_by_k"]["20"]["total_e2e"]["mean_ms"]
        shap_max = f"{DS[repo]['treeshap_analysis']['spw_to_candidate_interactions']['max_abs']:.5f}"

        for val_str in [
            f"{ltr['top1']:.2f}", f"{ltr['mrr']:.4f}", f"{ltr_rec['mrr']:.4f}",
            f"{wsm['top1']:.2f}", f"{alk['top1']:.2f}", f"{cv_ltr['top1_mean']:.2f}",
            f"{cv_ltr['top3_mean']:.2f}", f"{cv_ltr['top5_mean']:.2f}",
            f"{cv_rec['mrr_mean']:.4f}", f"{cv_wspw['mrr_mean']:.4f}",
            f"{cond_ltr['cond_top1']:.2f}", f"{cond_ltr['cond_mrr']:.4f}",
            f"{val_k20:.2f}", f"{lat20:.2f}", shap_max,
        ]:
            check(val_str in pdf_txt, f"[Group B] {label} contains {repo} metric {val_str}")

    if not is_highlighted:
        pdf_ref_txt = "\n".join(pages[16:])
        pdf_dois = re.findall(r"10\.\d{4,9}/[^\s,;]+", pdf_ref_txt)
        check(len(pdf_dois) >= 48, f"[Group B] {label} References contain >=48 DOI strings (found {len(pdf_dois)}; see DOI_Registry_Audit.csv for live resolution)")
        check("438" in pdf_ref_txt and "440" in pdf_ref_txt, f"[Group B] {label} Ref. [49] prints pp. 438-440")

    compact_m = re.sub(r"\s+", " ", pdf_txt).lower()
    compact_ns = re.sub(r"\s+", "", pdf_txt)
    check("↑" in pdf_txt and "↓" in pdf_txt, f"[Group B] {label} visibly renders ↑ and ↓ glyphs")
    check("semantically orthogonal" not in compact_m, f"[Group B] No 'semantically orthogonal' in {label}")
    check("do not by themselves show improved ranking" in compact_m, f"[Group B] Has TreeSHAP caveat in {label}")
    check("nostatisticallysignificantstandalonecvmrrgain" in re.sub(r"[^a-z0-9]", "", compact_m), f"[Group B] States the neutral SPW ablation finding in {label}")
    check("59.66%" in pdf_txt, f"[Group B] Has corrected conditional Top-1 '59.66%' in {label}")
    for sname in ["run_all_experiments.py", "generate_latex_artifacts.py", "verify_consistency.py", "parse_msr2013.py", "base.py", "assigner.py"]:
        check(sname in compact_ns, f"[Group B] {label} mentions script {sname}")
    p_last = pages[-1].upper()
    i_suy, i_mut = p_last.find("SUYASH"), p_last.find("MUTHUKUMARAN")
    check(i_suy != -1 and i_mut != -1 and i_suy < i_mut, f"[Group B] {label} Final page bio order: Suyash before Muthukumaran")

    if is_highlighted:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTTextContainer, LTTextLineHorizontal

        def _iter_lines(obj):
            if isinstance(obj, LTTextLineHorizontal):
                yield obj
            elif isinstance(obj, LTTextContainer) or hasattr(obj, "__iter__"):
                for child in obj:
                    yield from _iter_lines(child)

        n_hl_pages = len(pages)
        prose_pages = {
            pno for pno in range(2, n_hl_pages)
            if not re.search(
                r"TABLE(?:1|4|5|6|7|8|9|10|11|12|14|15|16|17|18)(?!\d)|FIGURE(?:1|4|5)(?!\d)",
                re.sub(r"\s+", "", pages[pno - 1].upper()),
            )
        }
        over_right, cross_col = [], []
        for pno, layout in enumerate(extract_pages(str(pdf_path)), 1):
            pw, ph = layout.width, layout.height
            for ln in _iter_lines(layout):
                x0, y0, x1, y1 = ln.bbox
                t = ln.get_text().strip()
                if not t:
                    continue
                if x1 > pw - 20:
                    over_right.append((pno, round(x1, 1), t[:40]))
                if pno in prose_pages and 55 < y0 and y1 < ph - 65 and x0 < 260 and x1 > 340:
                    if not t.startswith(("FIGURE ", "TABLE ")):
                        cross_col.append((pno, round(x0, 1), round(x1, 1), t[:40]))
        check(len(over_right) == 0, f"[Group B] {label}: 0 lines with x1 > pw-20 (found {len(over_right)})")
        check(len(cross_col) == 0, f"[Group B] {label}: 0 cross-column prose lines (found {len(cross_col)})")

    return pdf_txt, pages


def audit_submission_pdfs(submission_dir: pathlib.Path | None) -> str:
    """Independently audit Main_Manuscript.pdf and Highlighted_Manuscript.pdf."""
    main_pdf_txt = ""
    if submission_dir is None or not submission_dir.exists():
        skip_check(f"[Group B] Submission directory not found ({submission_dir}) — skipped Main_Manuscript.pdf and Highlighted_Manuscript.pdf checks")
        return main_pdf_txt

    main_pdf = submission_dir / "Main_Manuscript.pdf"
    if main_pdf.exists():
        main_pdf_txt, _ = _audit_manuscript_pdf(main_pdf, f"{submission_dir.name}/Main_Manuscript.pdf", is_highlighted=False)
    else:
        skip_check(f"[Group B] Missing {main_pdf} — skipped clean manuscript PDF checks")

    hl_pdf = submission_dir / "Highlighted_Manuscript.pdf"
    if hl_pdf.exists():
        _audit_manuscript_pdf(hl_pdf, f"{submission_dir.name}/Highlighted_Manuscript.pdf", is_highlighted=True)
    else:
        skip_check(f"[Group B] Missing {hl_pdf} — skipped highlighted manuscript PDF and bounding-box overflow checks")

    return main_pdf_txt


# ---------------------------------------------------------------------------
# GROUP C: Local Manuscript Source Workspace (main.tex, bib, bbl, logs)
# ---------------------------------------------------------------------------

def audit_local_sources(source_dir: pathlib.Path | None) -> str:
    """Independently audit local LaTeX source, bibliography, bbl, and build logs."""
    main_tex_txt = ""
    if source_dir is None or not source_dir.exists():
        skip_check(f"[Group C] Local LaTeX source directory not found ({source_dir}) — skipped main.tex, references.bib, main.bbl, and build log checks")
        return main_tex_txt

    main_tex_p = source_dir / "main.tex"
    if main_tex_p.exists():
        main_tex_txt = main_tex_p.read_text(encoding="utf-8")
        for bad in FORBIDDEN:
            check(bad.lower() not in main_tex_txt.lower(), f"[Group C] No forbidden '{bad}' in {source_dir.name}/main.tex")
    else:
        skip_check(f"[Group C] Missing {main_tex_p} — skipped main.tex checks")

    bib_p = source_dir / "references.bib"
    if bib_p.exists():
        bib_txt = bib_p.read_text(encoding="utf-8")
        check("10.5555/" not in bib_txt, f"[Group C] {source_dir.name}/references.bib has 0 invalid 10.5555/ pseudo-DOIs")
    else:
        skip_check(f"[Group C] Missing {bib_p} — skipped references.bib checks")

    bbl_p = source_dir / "main.bbl"
    if bbl_p.exists():
        bbl_txt = bbl_p.read_text(encoding="utf-8")
        check("10.5555/" not in bbl_txt, f"[Group C] {source_dir.name}/main.bbl has 0 invalid 10.5555/ pseudo-DOIs")
        check("438--440" in bbl_txt, f"[Group C] {source_dir.name}/main.bbl Ref. [49] prints pp. 438--440")
        bibitems = bbl_txt.split(r"\bibitem")[1:]
        check(len(bibitems) == 53, f"[Group C] {source_dir.name}/main.bbl has 53 bibitems (found {len(bibitems)})")
        for idx, it in enumerate(bibitems, 1):
            check("10." in it or "https://" in it, f"[Group C] {source_dir.name}/main.bbl [{idx}] contains DOI / 10. / https:// identifier")
    else:
        skip_check(f"[Group C] Missing {bbl_p} — skipped main.bbl bibitem/DOI-format checks")

    for log_name in ["main.log", "Highlighted_Manuscript.log"]:
        log_path = source_dir / log_name
        if not log_path.exists():
            skip_check(f"[Group C] Missing {log_path} — skipped {log_name} LaTeX error/overfull checks")
            continue
        log = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        errs = [ln for ln in log if ln.startswith("! ")]
        undef = [ln for ln in log if "undefined" in ln.lower() and ("reference" in ln.lower() or "citation" in ln.lower())]
        check(len(errs) == 0, f"[Group C] {log_name}: 0 LaTeX errors (found {len(errs)})")
        check(len(undef) == 0, f"[Group C] {log_name}: 0 undefined refs/cites (found {len(undef)})")
        if log_name == "main.log":
            title_line = main_tex_txt[:main_tex_txt.find("\\maketitle")].count("\n") + 4
            prose_overfull = [
                ln for ln in log
                if (m := re.search(r"Overfull \\hbox \((\d+\.\d+)pt too wide\) in paragraph at lines (\d+)--(\d+)", ln))
                and float(m.group(1)) > 5.0
                and int(m.group(2)) > title_line  # title-block box comes from ieeeaccess.cls
            ]
            check(len(prose_overfull) == 0, f"[Group C] main.log: 0 prose Overfull \\hbox > 5pt (found {len(prose_overfull)})")

    return main_tex_txt


# ---------------------------------------------------------------------------
# GROUP D: Response-to-Reviewers Artifacts (.docx and .pdf, independent)
# ---------------------------------------------------------------------------

def _audit_response_common(content: str, label: str, parity_corpus: str) -> None:
    author_txt = extract_author_sections(content)
    check(len(author_txt) > 10000, f"[Group D] Extracted author-only text from {label} ({len(author_txt)} chars)")
    for bad in FORBIDDEN:
        check(bad.lower() not in author_txt.lower(), f"[Group D] No forbidden '{bad}' in {label} (author text)")
    for bad in EXTRA_FORBIDDEN:
        check(bad not in content, f"[Group D] No '{bad}' in {label}")
    check("https://github.com/SuyashSrivastava1/Bug-Assignment" in re.sub(r"\s+", "", content), f"[Group D] Has live GitHub URL in {label}")

    for marker in [
        "Reviewer#1, Concern # 1:", "Reviewer#1, Concern # 11:",
        "Reviewer#1, Additional Question # 1:", "Reviewer#1, Additional Question # 5 & 5a:",
        "Reviewer#2, Concern # 1:", "Thanks edits are satisfactory.",
        "Reviewer#3, Concern # 1:", "Reviewer#3, Concern # 8:",
        "Reviewer#3, Additional Question # 1:", "Reviewer#3, Additional Question # 5:",
    ]:
        check(marker in content, f"[Group D] Email-order marker '{marker}' present in {label}")

    for repo in REPOS:
        ltr = DS[repo]["single_split_test"]["Hybrid SPW + LTR (Proposed)"]
        wsm = DS[repo]["single_split_test"]["WSM-SPW"]
        alk = DS[repo]["single_split_test"]["Alkhazi et al. (2020) [TF-IDF Pool]"]
        cv_ltr = DS[repo]["temporal_cv_5fold"]["summary"]["Hybrid SPW + LTR (Proposed)"]
        for val_str in [f"{ltr['top1']:.2f}", f"{ltr['mrr']:.4f}", f"{wsm['top1']:.2f}", f"{alk['top1']:.2f}", f"{cv_ltr['top1_mean']:.2f}"]:
            check(val_str in content, f"[Group D] {label} contains {repo} metric {val_str}")

    check("zero-leakage" not in author_txt.lower(), f"[Group D] No 'zero-leakage' in {label} author text")
    check("proving that spw" not in author_txt.lower(), f"[Group D] No 'proving that spw' in {label} author text")
    check("section vii" not in author_txt.lower() and "and vii" not in author_txt.lower(), f"[Group D] No 'Section VII' / 'and VII' in {label} author text")
    check("section v-a2" not in author_txt.lower(), f"[Group D] No 'Section V-A2' in {label} author text")
    check("48.5%" not in author_txt, f"[Group D] No undocumented historical '48.5%' in {label} author text")

    if parity_corpus:
        skip_dec = {"3.13", "2.13", "2.1", "10.0", "10.1", "91.6144", "3.13.7", "2.13.0", "10.0.26300"}
        decs = sorted(set(re.findall(r"\b\d+\.\d+\b", author_txt)) - skip_dec)
        missing_decs = [d for d in decs if d not in parity_corpus]
        check(len(missing_decs) == 0, f"[Group D] Decimal-parity gate for {label}: 0 unmapped decimals (missing: {missing_decs})")
    else:
        skip_check(f"[Group D] Decimal-parity gate for {label} skipped — neither main.tex nor Main_Manuscript.pdf was available")


def audit_response_artifacts(
    resp_docx: pathlib.Path | None,
    resp_pdf: pathlib.Path | None,
    parity_corpus: str,
) -> None:
    if resp_docx is not None and resp_docx.exists():
        import docx
        resp_docx_txt = extract_docx(resp_docx)
        _audit_response_common(resp_docx_txt, resp_docx.name, parity_corpus)
        check(EXPECTED_KW in resp_docx_txt.lower(), f"[Group D] {resp_docx.name} contains exact standardized keywords")
        with zipfile.ZipFile(resp_docx, "r") as zf:
            docx_xml = zf.read("word/document.xml").decode("utf-8")
        for tok in [r"\vspace", r"\begin{", r"\end{", r"\#", r"\$", "`", "''", r"$\pm$"]:
            check(tok not in docx_xml, f"[Group D] No raw LaTeX token '{tok}' in {resp_docx.name} XML")
        resp_doc_obj = docx.Document(str(resp_docx))
        unbalanced_paras = [
            (idx, p.text[:80])
            for idx, p in enumerate(resp_doc_obj.paragraphs)
            if (p.text.startswith("Author response:") or p.text.startswith("Author action:"))
            and p.text.count("(") != p.text.count(")")
        ]
        check(len(unbalanced_paras) == 0, f"[Group D] {resp_docx.name}: all Author paragraphs have balanced parens (found {len(unbalanced_paras)})")
    else:
        skip_check(f"[Group D] Missing Response_to_Reviewers.docx ({resp_docx}) — skipped DOCX structure, XML-leak, and decimal-parity checks")

    if resp_pdf is not None and resp_pdf.exists():
        resp_pdf_txt, _ = extract_pdf(resp_pdf)
        _audit_response_common(resp_pdf_txt, resp_pdf.name, parity_corpus)
    else:
        skip_check(f"[Group D] Missing Response_to_Reviewers.pdf ({resp_pdf}) — skipped response PDF checks")


def _resolve_optional(explicit: str, candidates: list[pathlib.Path]) -> pathlib.Path | None:
    if explicit:
        return pathlib.Path(explicit)
    for c in candidates:
        if c is not None and c.exists():
            return c
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Modular Automated Consistency Audit for Access-2026-58588")
    parser.add_argument("--submission-dir", type=str, default=str(BASE / "final_revised_submission"),
                        help="Directory containing final submission PDFs (Main_Manuscript.pdf, Highlighted_Manuscript.pdf)")
    parser.add_argument("--source-dir", type=str, default=str(BASE / "final_resubmission"),
                        help="Local LaTeX source workspace (main.tex, references.bib, main.bbl, logs)")
    parser.add_argument("--response-docx", type=str, default="", help="Explicit path to Response_to_Reviewers.docx")
    parser.add_argument("--response-pdf", type=str, default="", help="Explicit path to Response_to_Reviewers.pdf")
    parser.add_argument("--public-clone-only", action="store_true",
                        help="Simulate a public GitHub clone (ignore local untracked source-dir and private response files)")
    parser.add_argument("--report-path", type=str, default="", help="Optional Markdown report output path")
    args = parser.parse_args()

    sub_dir = pathlib.Path(args.submission_dir) if args.submission_dir else None
    src_dir = None if args.public_clone_only else (pathlib.Path(args.source_dir) if args.source_dir else None)

    if args.public_clone_only:
        resp_docx = pathlib.Path(args.response_docx) if args.response_docx else None
        resp_pdf = pathlib.Path(args.response_pdf) if args.response_pdf else None
        mode_desc = "Public repository clone simulation (Group A + tracked Group B only; local untracked LaTeX sources & private response files excluded)"
    else:
        resp_docx = _resolve_optional(
            args.response_docx,
            [p / "Response_to_Reviewers.docx" for p in (sub_dir, src_dir) if p is not None],
        )
        resp_pdf = _resolve_optional(
            args.response_pdf,
            [p / "Response_to_Reviewers.pdf" for p in (sub_dir, src_dir) if p is not None],
        )
        mode_desc = "Full local submission workspace"

    all_tables_txt = audit_public_repository()
    main_pdf_txt = audit_submission_pdfs(sub_dir)
    main_tex_txt = audit_local_sources(src_dir)

    parity_corpus = ""
    if main_tex_txt:
        parity_corpus = main_tex_txt + "\n" + all_tables_txt
    elif main_pdf_txt:
        parity_corpus = main_pdf_txt + "\n" + all_tables_txt

    audit_response_artifacts(resp_docx, resp_pdf, parity_corpus)

    total = len(passed) + len(failures) + len(skipped)
    summary = (
        f"\n{'=' * 72}\n"
        f"MODE: {mode_desc}\n"
        f"AUDIT SUMMARY: Total={total} | Passed={len(passed)} | Failed={len(failures)} | Skipped={len(skipped)}\n"
        f"{'=' * 72}"
    )
    print(summary)

    if args.report_path:
        rp = pathlib.Path(args.report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        run_ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(BASE), text=True).strip()
        except Exception:
            git_sha = "unavailable"
        cmd_str = "python " + " ".join(sys.argv)
        lines = [
            "# Automated Verification Report (Access-2026-58588)",
            "",
            f"- **Run timestamp (UTC):** `{run_ts}`",
            f"- **Git commit SHA:** `{git_sha}`",
            f"- **Environment:** `{platform.platform()}`, `Python {sys.version.split()[0]}`",
            f"- **Command:** `{cmd_str}`",
            f"- **Execution mode:** {mode_desc}",
            "- **Verification scope:** Artifact-parity checks (JSON vs. LaTeX tables/figures/PDFs/README) and Python model source-import checks (`BugAssigner`, `LTRDataBuilder`, `AlkhaziLTRBaseline`, `TransformerBugClassifier`).",
            "- **Full experiment execution:** **Not executed** by this script (run `scripts/run_all_experiments.py` separately for computational reproduction).",
            f"- **Submission dir (`--submission-dir`):** `{sub_dir}`",
            f"- **Local source dir (`--source-dir`):** `{src_dir}`",
            f"- **Response DOCX:** `{resp_docx}`",
            f"- **Response PDF:** `{resp_pdf}`",
            f"- **Total checks:** {total}",
            f"- **Passed:** {len(passed)}",
            f"- **Failed:** {len(failures)}",
            f"- **Skipped:** {len(skipped)}",
            "",
        ]
        if failures:
            lines.append("## Failures")
            lines.extend(f"- [FAIL] {f}" for f in failures)
            lines.append("")
        if skipped:
            lines.append("## Skipped Checks (Unavailable Inputs)")
            lines.extend(f"- [SKIP] {s}" for s in skipped)
            lines.append("")
        lines.append("## Passed Checks")
        lines.extend(f"- [PASS] {p}" for p in passed)
        rp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
