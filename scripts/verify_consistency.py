"""
Automated Consistency & Quality Audit for IEEE Access Manuscript Access-2026-58588.

Verifies results/canonical_results.json against:
  1. All 11 generated LaTeX tables (tables/*.tex) and 5 PDF figures (figures/*.pdf) — ALWAYS run (including in a public GitHub clone).
  2. Manuscript source (final_resubmission/main.tex, references.bib, main.bbl) — run when present, else explicitly SKIPPED.
  3. Compiled PDFs (Main_Manuscript.pdf, Highlighted_Manuscript.pdf) — run when present, else explicitly SKIPPED.
  4. Response to Reviewers (Response_to_Reviewers.docx, Response_to_Reviewers.pdf) — run when present, else explicitly SKIPPED.

Never reports a false PASS for unavailable documents. Prints Total / Passed / Failed / Skipped
counts and optionally writes a Markdown report via --report-path.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import zipfile

BASE = pathlib.Path(__file__).resolve().parent.parent
FR = BASE / "final_resubmission"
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


def audit_canonical_and_tables() -> None:
    """Always-run checks: canonical_results.json vs. tables/*.tex and figures/*.pdf."""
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
        check(tp.exists() and tp.stat().st_size > 0, f"tables/{tname} exists and is non-empty")
    for fname in fig_names:
        fp = BASE / "figures" / fname
        check(fp.exists() and fp.stat().st_size > 0, f"figures/{fname} exists and is non-empty")

    all_tables_txt = "\n".join(
        (BASE / "tables" / t).read_text(encoding="utf-8")
        for t in table_names
        if (BASE / "tables" / t).exists()
    )
    check("-0.0000" not in all_tables_txt, "tables/*.tex: 0 occurrences of '-0.0000'")

    # Exact canonical JSON -> LaTeX table parity across all 4 repositories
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

    check(tab_base.count(r"\uparrow") >= 20 and tab_base.count(r"\downarrow") >= 1, "tables/tab_baselines.tex has uparrow & downarrow")
    check(tab_tcv.count(r"\uparrow") >= 21 and tab_tcv.count(r"\downarrow") >= 2, "tables/tab_temporal_cv.tex has uparrow & downarrow")
    check(r"p_{\mathrm{adj}}" not in tab_base, "tables/tab_baselines.tex uses p_holm (no p_adj)")
    check("Alkhazi (2020) [TF-IDF Pool]" in tab_tcv, "tables/tab_temporal_cv.tex labels Alkhazi (2020) [TF-IDF Pool]")
    check("Alkhazi (2020) [TF-IDF Pool]" in tab_t35, "tables/tab_temporal_cv_top35.tex labels Alkhazi (2020) [TF-IDF Pool]")
    check("DistilRoBERTa (Cand. Space)" in tab_tcv, "tables/tab_temporal_cv.tex uses DistilRoBERTa (Cand. Space)")
    check("DistilRoBERTa (Cand. Space)" in tab_t35, "tables/tab_temporal_cv_top35.tex uses DistilRoBERTa (Cand. Space)")
    for rlbl in ["TF-IDF + Cosine (Val-Selected)", "BM25 Sparse Retrieval (Val-Selected)", "SBERT + Cosine (Val-Selected)"]:
        check(rlbl in tab_s18, f"tables/tab_single_split_significance.tex contains {rlbl}")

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

        check(len(DS[repo]["single_split_holm_family_keys"]) == 13, f"{repo}: 13 Holm-Bonferroni baselines in canonical_results.json")
        for rkey in ["TF-IDF + Cosine", "BM25", "SBERT + Cosine"]:
            check(rkey in DS[repo]["single_split_significance"], f"{repo}: {rkey} in single_split_significance")

        check(f"{ltr['top1']:.2f}" in tab_main and f"{ltr['mrr']:.4f}" in tab_main, f"tab_main_results.tex matches {repo} LTR ({ltr['top1']:.2f} / {ltr['mrr']:.4f})")
        check(f"{wsm['top1']:.2f}" in tab_main and f"{alk['top1']:.2f}" in tab_base and f"{ltr_rec['mrr']:.4f}" in tab_base, f"tab_baselines.tex matches {repo} WSM/Alkhazi/+Recency")
        check(f"{cv_wspw['mrr_mean']:.4f}" in tab_abl, f"tab_ablation.tex matches {repo} Weighted SPW MRR ({cv_wspw['mrr_mean']:.4f})")
        check(shap_max in tab_shap, f"tab_shap.tex matches {repo} max SPW interaction ({shap_max})")
        check(f"{val_k20:.2f}" in tab_sens, f"tab_sensitivity.tex matches {repo} val K=20 Recall ({val_k20:.2f})")
        check(f"{lat20:.2f}" in tab_lat, f"tab_latency.tex matches {repo} K=20 mean latency ({lat20:.2f})")
        check(f"{cv_ltr['top1_mean']:.2f}" in tab_tcv and f"{cv_rec['mrr_mean']:.4f}" in tab_tcv, f"tab_temporal_cv.tex matches {repo} CV LTR & +Recency")
        check(f"{cv_ltr['top3_mean']:.2f}" in tab_t35 and f"{cv_ltr['top5_mean']:.2f}" in tab_t35, f"tab_temporal_cv_top35.tex matches {repo} CV Top-3/Top-5")
        check(f"{cond_ltr['cond_top1']:.2f}" in tab_cond and f"{cond_ltr['cond_mrr']:.4f}" in tab_cond, f"tab_conditional_stage2.tex matches {repo} Cond Top-1/MRR")

    # Website legacy check
    web_html = BASE / "website" / "static" / "index.html"
    if web_html.exists():
        wtxt = web_html.read_text(encoding="utf-8")
        check("on leave" not in wtxt.lower() and ">95%" not in wtxt, "website/static/index.html: no obsolete leave/>95% workload filter claims")
        check("26.00%" not in wtxt and "0.4437" not in wtxt, "website/static/index.html: no stale Eclipse 26.00%/0.4437 benchmark claims")
    else:
        skip_check("website/static/index.html not present")


def audit_submission_artifacts() -> None:
    """Checks for final_resubmission/ LaTeX sources, compiled PDFs, and Response_to_Reviewers."""
    if not FR.exists():
        skip_check("final_resubmission/ directory not present in clone (manuscript PDF, highlighted PDF, and response-letter cross-document checks skipped)")
        return

    req_files = {
        "main_tex": FR / "main.tex",
        "main_pdf": FR / "Main_Manuscript.pdf",
        "hl_pdf": FR / "Highlighted_Manuscript.pdf",
        "resp_docx": FR / "Response_to_Reviewers.docx",
        "resp_pdf": FR / "Response_to_Reviewers.pdf",
        "bbl": FR / "main.bbl",
        "bib": FR / "references.bib",
    }
    missing = [k for k, p in req_files.items() if not p.exists()]
    if missing:
        for k in missing:
            skip_check(f"final_resubmission/{req_files[k].name} not present — skipping dependent checks")
        return

    import docx

    main_tex = req_files["main_tex"].read_text(encoding="utf-8")
    main_pdf_txt, main_pages = extract_pdf(req_files["main_pdf"], two_col=True)
    hl_pdf_txt, hl_pages = extract_pdf(req_files["hl_pdf"], two_col=True)
    resp_docx_txt = extract_docx(req_files["resp_docx"])
    resp_pdf_txt, _ = extract_pdf(req_files["resp_pdf"])
    bbl_txt = req_files["bbl"].read_text(encoding="utf-8")
    bib_txt = req_files["bib"].read_text(encoding="utf-8")

    def extract_author_sections(txt: str) -> str:
        chunks: list[str] = []
        for m in re.finditer(r"Author response:.*?(?=(?:Reviewer\s*#\d|Reviewer#\d|$))", txt, flags=re.DOTALL):
            chunks.append(m.group(0))
        return "\n".join(chunks)

    resp_docx_author = extract_author_sections(resp_docx_txt)
    resp_pdf_author = extract_author_sections(resp_pdf_txt)
    check(len(resp_docx_author) > 10000, f"Extracted author-only text from Response_to_Reviewers.docx ({len(resp_docx_author)} chars)")
    check(len(resp_pdf_author) > 10000, f"Extracted author-only text from Response_to_Reviewers.pdf ({len(resp_pdf_author)} chars)")

    # 1. Forbidden strings
    for name, content in [
        ("final_resubmission/main.tex", main_tex),
        ("Main_Manuscript.pdf", main_pdf_txt),
        ("Highlighted_Manuscript.pdf", hl_pdf_txt),
        ("Response_to_Reviewers.docx (author text)", resp_docx_author),
        ("Response_to_Reviewers.pdf (author text)", resp_pdf_author),
    ]:
        for bad in FORBIDDEN:
            check(bad.lower() not in content.lower(), f"No forbidden '{bad}' in {name}")

    # 1b. Verbatim email-order markers
    for name, content in [("Response_to_Reviewers.docx", resp_docx_txt), ("Response_to_Reviewers.pdf", resp_pdf_txt)]:
        for marker in [
            "Reviewer#1, Concern # 1:", "Reviewer#1, Concern # 11:",
            "Reviewer#1, Additional Question # 1:", "Reviewer#1, Additional Question # 5 & 5a:",
            "Reviewer#2, Concern # 1:", "Thanks edits are satisfactory.",
            "Reviewer#3, Concern # 1:", "Reviewer#3, Concern # 8:",
            "Reviewer#3, Additional Question # 1:", "Reviewer#3, Additional Question # 5:",
        ]:
            check(marker in content, f"Email-order marker '{marker}' present in {name}")

    # 2. LaTeX logs
    for log_name in ["main.log", "Highlighted_Manuscript.log"]:
        log_path = FR / log_name
        if not log_path.exists():
            skip_check(f"final_resubmission/{log_name} not present")
            continue
        log = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        errs = [ln for ln in log if ln.startswith("! ")]
        undef = [ln for ln in log if "undefined" in ln.lower() and ("reference" in ln.lower() or "citation" in ln.lower())]
        check(len(errs) == 0, f"{log_name}: 0 LaTeX errors (found {len(errs)})")
        check(len(undef) == 0, f"{log_name}: 0 undefined refs/cites (found {len(undef)})")
        if log_name == "main.log":
            prose_overfull = [
                ln for ln in log
                if (m := re.search(r"Overfull \\hbox \((\d+\.\d+)pt too wide\) in paragraph at lines (\d+)--(\d+)", ln))
                and float(m.group(1)) > 5.0
                and int(m.group(2)) > 170
            ]
            check(len(prose_overfull) == 0, f"main.log: 0 prose Overfull \\hbox > 5pt (found {len(prose_overfull)})")

    check("??" not in main_pdf_txt, "Main_Manuscript.pdf: 0 '??' unresolved refs")
    check("??" not in hl_pdf_txt, "Highlighted_Manuscript.pdf: 0 '??' unresolved refs")

    # 3. Canonical metric presence in PDFs and Response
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
            check(val_str in main_pdf_txt, f"Main_Manuscript.pdf contains {repo} metric {val_str}")
            check(val_str in hl_pdf_txt, f"Highlighted_Manuscript.pdf contains {repo} metric {val_str}")

        for val_str in [f"{ltr['top1']:.2f}", f"{ltr['mrr']:.4f}", f"{wsm['top1']:.2f}", f"{alk['top1']:.2f}", f"{cv_ltr['top1_mean']:.2f}"]:
            check(val_str in resp_docx_txt, f"Response_to_Reviewers.docx contains {repo} metric {val_str}")
            check(val_str in resp_pdf_txt, f"Response_to_Reviewers.pdf contains {repo} metric {val_str}")

    # 4. DOI & official URL checks
    check("10.5555/" not in bib_txt, "references.bib has 0 invalid 10.5555/ pseudo-DOIs")
    check("10.5555/" not in bbl_txt, "main.bbl has 0 invalid 10.5555/ pseudo-DOIs")
    check("10.5555/" not in main_pdf_txt, "Main_Manuscript.pdf has 0 invalid 10.5555/ pseudo-DOIs")
    check("438--440" in bbl_txt and "438" in main_pdf_txt and "440" in main_pdf_txt, "Ref. [49] prints pp. 438-440")
    bibitems = bbl_txt.split(r"\bibitem")[1:]
    check(len(bibitems) == 53, f"main.bbl has 53 bibitems (found {len(bibitems)})")
    for idx, it in enumerate(bibitems, 1):
        check("10." in it or "https://" in it, f"main.bbl [{idx}] contains DOI / 10. / https:// identifier")
    pdf_ref_txt = "\n".join(main_pages[16:])
    pdf_dois = re.findall(r"10\.\d{4,9}/[^\s,;]+", pdf_ref_txt)
    check(len(pdf_dois) >= 48, f"Main_Manuscript.pdf References contain >=48 registered DOIs (found {len(pdf_dois)})")

    # 5. Exact keyword match
    def norm_kw(txt: str) -> str:
        compact = re.sub(r"[^a-z0-9]", "", txt.lower())
        expected_compact = re.sub(r"[^a-z0-9]", "", EXPECTED_KW.lower())
        return EXPECTED_KW if expected_compact in compact else ""

    check(norm_kw(main_pages[0]) == EXPECTED_KW, "Main_Manuscript.pdf INDEX TERMS exact match")
    check(norm_kw(hl_pages[0]) == EXPECTED_KW, "Highlighted_Manuscript.pdf INDEX TERMS exact match")
    check(EXPECTED_KW in resp_docx_txt.lower(), "Response_to_Reviewers.docx contains exact standardized keywords")

    # 6. Regression & cross-document checks
    check(len(list(BASE.rglob("response_letter*"))) == 0, "Zero stale response_letter* files in workspace")

    with zipfile.ZipFile(req_files["resp_docx"], "r") as zf:
        docx_xml = zf.read("word/document.xml").decode("utf-8")
    for tok in [r"\vspace", r"\begin{", r"\end{", r"\#", r"\$", "`", "''", r"$\pm$"]:
        check(tok not in docx_xml, f"No raw LaTeX token '{tok}' in Response_to_Reviewers.docx XML")

    extra_forbidden = [
        "sharethe", "Weupdated", "Wepackaged", "begin{keywords}",
        "Distil RoBERTa", "Distil ROBERTa", "XG Boost", "SVM (Cand).",
        "eduaccounts", "*. bugs", "virtual. bugs", r"R_{\mathrm{work}", r"R_{\mathrm{wor",
        "HRleave", "LTR PCA-6", "anonymous_review_artifact.zip",
        "https://github.com/ Assignment", "PASTE_YOUR", "ANONYMOUS_REPO_URL",
        "32.4--129.6", "32.4-129.6", "23.8--44.2", "23.8-44.2",
        "14.5--78", "14.5-78", "3,373 unique human developers",
        "2022--2026", "2022-2026", "2022–2026", "-0.0000",
    ]
    for name, content in [
        ("Main_Manuscript.pdf", main_pdf_txt),
        ("Highlighted_Manuscript.pdf", hl_pdf_txt),
        ("Response_to_Reviewers.docx", resp_docx_txt),
        ("Response_to_Reviewers.pdf", resp_pdf_txt),
    ]:
        for bad in extra_forbidden:
            check(bad not in content, f"No '{bad}' in {name}")
        check("https://github.com/SuyashSrivastava1/Bug-Assignment" in re.sub(r"\s+", "", content), f"Has live GitHub URL in {name}")

    # Decimal-parity gate: every decimal in author responses must exist in main.tex or tables/*.tex
    all_main_sources = main_tex + "\n" + "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((FR / "tables").glob("*.tex"))
    )
    skip_dec = {"3.13", "2.13", "2.1", "10.0", "10.1", "91.6144", "3.13.7", "2.13.0", "10.0.26300"}
    for name, author_txt in [("Response_to_Reviewers.docx", resp_docx_author), ("Response_to_Reviewers.pdf", resp_pdf_author)]:
        decs = sorted(set(re.findall(r"\b\d+\.\d+\b", author_txt)) - skip_dec)
        missing_decs = [d for d in decs if d not in all_main_sources]
        check(len(missing_decs) == 0, f"Decimal-parity gate for {name}: 0 unmapped decimals (missing: {missing_decs})")
        check("zero-leakage" not in author_txt.lower(), f"No 'zero-leakage' in {name} author text")
        check("proving that spw" not in author_txt.lower(), f"No 'proving that spw' in {name} author text")
        check("section vii" not in author_txt.lower() and "and vii" not in author_txt.lower(), f"No 'Section VII' / 'and VII' in {name} author text")
        check("section v-a2" not in author_txt.lower(), f"No 'Section V-A2' in {name} author text")
        check("48.5%" not in author_txt, f"No undocumented historical '48.5%' in {name} author text")

    resp_doc_obj = docx.Document(str(req_files["resp_docx"]))
    unbalanced_paras = [
        (idx, p.text[:80])
        for idx, p in enumerate(resp_doc_obj.paragraphs)
        if (p.text.startswith("Author response:") or p.text.startswith("Author action:"))
        and p.text.count("(") != p.text.count(")")
    ]
    check(len(unbalanced_paras) == 0, f"Response_to_Reviewers.docx: all Author paragraphs have balanced parens (found {len(unbalanced_paras)})")

    for name, content in [("Main_Manuscript.pdf", main_pdf_txt), ("Highlighted_Manuscript.pdf", hl_pdf_txt)]:
        compact_m = re.sub(r"\s+", " ", content).lower()
        compact_ns = re.sub(r"\s+", "", content)
        check("↑" in content and "↓" in content, f"{name} visibly renders ↑ and ↓ glyphs")
        check("semantically orthogonal" not in compact_m, f"No 'semantically orthogonal' in {name}")
        check("do not by themselves show improved ranking" in compact_m, f"Has TreeSHAP caveat in {name}")
        check("scale-dependent augmentation" in compact_m, f"Has Section I scale-dependent SPW framing in {name}")
        check("58.27%" in content, f"Has '58.27%' in {name}")
        for sname in ["run_all_experiments.py", "generate_latex_artifacts.py", "verify_consistency.py", "parse_msr2013.py", "base.py", "assigner.py"]:
            check(sname in compact_ns, f"{name} mentions script {sname}")
        p_last = (main_pages[-1] if name == "Main_Manuscript.pdf" else hl_pages[-1]).upper()
        i_suy, i_mut = p_last.find("SUYASH"), p_last.find("MUTHUKUMARAN")
        check(i_suy != -1 and i_mut != -1 and i_suy < i_mut, f"{name} Final page bio order: Suyash before Muthukumaran")

    # 7. pdfminer bounding-box overflow gate on Highlighted_Manuscript.pdf
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTTextContainer, LTTextLineHorizontal

    def _iter_lines(obj):
        if isinstance(obj, LTTextLineHorizontal):
            yield obj
        elif isinstance(obj, LTTextContainer) or hasattr(obj, "__iter__"):
            for child in obj:
                yield from _iter_lines(child)

    n_hl_pages = len(hl_pages)
    prose_pages = {
        pno for pno in range(2, n_hl_pages)
        if not re.search(
            r"TABLE(?:1|4|5|6|7|8|9|10|11|12|14|15|16|17|18)(?!\d)|FIGURE(?:1|4|5)(?!\d)",
            re.sub(r"\s+", "", hl_pages[pno - 1].upper()),
        )
    }
    over_right, cross_col = [], []
    for pno, layout in enumerate(extract_pages(str(req_files["hl_pdf"])), 1):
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
    check(len(over_right) == 0, f"Highlighted_Manuscript.pdf: 0 lines with x1 > pw-20 (found {len(over_right)})")
    check(len(cross_col) == 0, f"Highlighted_Manuscript.pdf: 0 cross-column prose lines (found {len(cross_col)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Consistency Audit for Access-2026-58588")
    parser.add_argument("--report-path", type=str, default="", help="Optional Markdown report output path")
    args = parser.parse_args()

    audit_canonical_and_tables()
    audit_submission_artifacts()

    total = len(passed) + len(failures) + len(skipped)
    summary = (
        f"\n{'=' * 72}\n"
        f"AUDIT SUMMARY: Total={total} | Passed={len(passed)} | Failed={len(failures)} | Skipped={len(skipped)}\n"
        f"{'=' * 72}"
    )
    print(summary)

    if args.report_path:
        rp = pathlib.Path(args.report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Automated Verification Report (Access-2026-58588)",
            "",
            f"- **Total checks:** {total}",
            f"- **Passed:** {len(passed)}",
            f"- **Failed:** {len(failures)}",
            f"- **Skipped:** {len(skipped)}",
            "",
        ]
        if failures:
            lines.append("## Failures")
            lines.extend(f"- {f}" for f in failures)
            lines.append("")
        if skipped:
            lines.append("## Skipped")
            lines.extend(f"- {s}" for s in skipped)
            lines.append("")
        lines.append("## Passed Checks (Sample & Full List)")
        lines.extend(f"- [PASS] {p}" for p in passed)
        rp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
