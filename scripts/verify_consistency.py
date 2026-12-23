"""
Automated Consistency & Quality Audit for IEEE Access Manuscript Access-2026-58588.
Verifies canonical_results.json against main.tex, Main_Manuscript.pdf,
Highlighted_Manuscript.pdf, Response_to_Reviewers.docx, and Response_to_Reviewers.pdf.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import docx
import pdfplumber

BASE = pathlib.Path(__file__).resolve().parent.parent
FR = BASE / "final_resubmission"
CANON = json.loads((BASE / "results" / "canonical_results.json").read_text(encoding="utf-8"))
DS = CANON["datasets"]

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

EXPECTED_KW = "automated bug assignment, developer recommendation, learning-to-rank, semantic prototype weighting, software maintenance"

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)
        print(f"[FAIL] {msg}")
    else:
        print(f"[PASS] {msg}")


def extract_pdf(path: pathlib.Path, two_col: bool = False) -> tuple[str, list[str]]:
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
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for tbl in d.tables:
        for row in tbl.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)


def main() -> None:
    if not FR.exists():
        # Standalone GitHub clone mode: verify canonical JSON, tables, and figures
        for tname in [
            "tab_main_results.tex", "tab_baselines.tex", "tab_temporal_cv.tex",
            "tab_temporal_cv_top35.tex", "tab_cv_significance.tex",
            "tab_conditional_stage2.tex", "tab_single_split_significance.tex", "tab_ablation.tex",
            "tab_sensitivity.tex", "tab_shap.tex", "tab_latency.tex",
        ]:
            tp = BASE / "tables" / tname
            check(tp.exists() and tp.stat().st_size > 0, f"tables/{tname} exists and is non-empty")
        for fname in [
            "dataset_characteristics.pdf", "dev_long_tail.pdf", "perf_grouped_bar.pdf",
            "proto_similarity_heatmap.pdf", "stage1_recall_curve.pdf",
        ]:
            fp = BASE / "figures" / fname
            check(fp.exists() and fp.stat().st_size > 0, f"figures/{fname} exists and is non-empty")
        tb_tex = (BASE / "tables" / "tab_baselines.tex").read_text(encoding="utf-8")
        tcv_tex = (BASE / "tables" / "tab_temporal_cv.tex").read_text(encoding="utf-8")
        check(tb_tex.count(r"\uparrow") >= 20 and tb_tex.count(r"\downarrow") >= 1, "tab_baselines.tex has uparrow & downarrow")
        check(tcv_tex.count(r"\uparrow") >= 21 and tcv_tex.count(r"\downarrow") >= 2, "tab_temporal_cv.tex has uparrow & downarrow")
        print("\n" + "=" * 72)
        print(f"AUDIT SUMMARY (standalone): {len(failures)} failures")
        print("=" * 72)
        if failures:
            sys.exit(1)
        return

    main_tex = (FR / "main.tex").read_text(encoding="utf-8")
    main_pdf_txt, main_pages = extract_pdf(FR / "Main_Manuscript.pdf", two_col=True)
    hl_pdf_txt, hl_pages = extract_pdf(FR / "Highlighted_Manuscript.pdf", two_col=True)
    resp_docx_txt = extract_docx(FR / "Response_to_Reviewers.docx")
    resp_pdf_txt, _ = extract_pdf(FR / "Response_to_Reviewers.pdf")
    bbl_txt = (FR / "main.bbl").read_text(encoding="utf-8")

    def extract_author_sections(txt: str) -> str:
        """Extract only Author response / Author action text, excluding verbatim reviewer quotes."""
        chunks: list[str] = []
        # Capture from 'Author response:' up to the next 'Reviewer#' header or end-of-document
        for m in re.finditer(
            r"Author response:.*?(?=(?:Reviewer\s*#\d|Reviewer#\d|$))",
            txt,
            flags=re.DOTALL,
        ):
            chunks.append(m.group(0))
        return "\n".join(chunks)

    resp_docx_author = extract_author_sections(resp_docx_txt)
    resp_pdf_author = extract_author_sections(resp_pdf_txt)
    check(len(resp_docx_author) > 10000, f"Extracted author-only text from Response_to_Reviewers.docx ({len(resp_docx_author)} chars)")
    check(len(resp_pdf_author) > 10000, f"Extracted author-only text from Response_to_Reviewers.pdf ({len(resp_pdf_author)} chars)")

    # 1. Forbidden strings across all manuscripts and author-written response sections
    for name, content in [
        ("main.tex", main_tex),
        ("Main_Manuscript.pdf", main_pdf_txt),
        ("Highlighted_Manuscript.pdf", hl_pdf_txt),
        ("Response_to_Reviewers.docx (author text)", resp_docx_author),
        ("Response_to_Reviewers.pdf (author text)", resp_pdf_author),
    ]:
        for bad in FORBIDDEN:
            check(bad.lower() not in content.lower(), f"No forbidden '{bad}' in {name}")

    # 1b. Verbatim decision-email structure check on Response_to_Reviewers
    for name, content in [("Response_to_Reviewers.docx", resp_docx_txt), ("Response_to_Reviewers.pdf", resp_pdf_txt)]:
        for marker in [
            "Reviewer#1, Concern # 1:", "Reviewer#1, Concern # 11:",
            "Reviewer#1, Additional Question # 1:", "Reviewer#1, Additional Question # 5 & 5a:",
            "Reviewer#2, Concern # 1:", "Thanks edits are satisfactory.",
            "Reviewer#3, Concern # 1:", "Reviewer#3, Concern # 8:",
            "Reviewer#3, Additional Question # 1:", "Reviewer#3, Additional Question # 5:",
        ]:
            check(marker in content, f"Email-order marker '{marker}' present in {name}")

    # 2. LaTeX logs: 0 errors, 0 undefined refs/cites, 0 prose Overfull \hbox > 5pt, 0 '??' in PDFs
    for log_name in ["main.log", "Highlighted_Manuscript.log"]:
        log = (FR / log_name).read_text(encoding="utf-8", errors="replace").splitlines()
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
            check(len(prose_overfull) == 0, f"main.log: 0 prose Overfull \\hbox > 5pt (found {len(prose_overfull)}: {prose_overfull})")
    check("??" not in main_pdf_txt, "Main_Manuscript.pdf: 0 '??' unresolved refs")
    check("??" not in hl_pdf_txt, "Highlighted_Manuscript.pdf: 0 '??' unresolved refs")

    # 3. Canonical metric checks across Tables 5, 7, 9, 10, 11, 12, 13 & Response Letter
    for repo in ["Eclipse IDE", "Mozilla Firefox", "Mozilla Core", "Thunderbird"]:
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

    # 4. DOI & official URL check in references.bib, main.bbl, and Main_Manuscript.pdf References
    bib_txt = (FR / "references.bib").read_text(encoding="utf-8")
    check("10.5555/" not in bib_txt, "references.bib has 0 invalid 10.5555/ pseudo-DOIs")
    check("10.5555/" not in bbl_txt, "main.bbl has 0 invalid 10.5555/ pseudo-DOIs")
    check("10.5555/" not in main_pdf_txt, "Main_Manuscript.pdf has 0 invalid 10.5555/ pseudo-DOIs")
    check("438--440" in bbl_txt and "438" in main_pdf_txt and "440" in main_pdf_txt, "Ref. [49] prints pp. 438-440")
    bibitems = bbl_txt.split(r"\bibitem")[1:]
    check(len(bibitems) == 53, f"main.bbl has 53 bibitems (found {len(bibitems)})")
    for idx, it in enumerate(bibitems, 1):
        has_id = ("10." in it or "https://" in it)
        check(has_id, f"main.bbl [{idx}] contains DOI / 10. / https:// identifier")
    pdf_ref_txt = "\n".join(main_pages[16:])
    pdf_dois = re.findall(r"10\.\d{4,9}/[^\s,;]+", pdf_ref_txt)
    check(len(pdf_dois) >= 48, f"Main_Manuscript.pdf References contain >=48 Crossref DOIs (found {len(pdf_dois)})")

    # 5. Exact keyword match across Main_Manuscript.pdf, Highlighted_Manuscript.pdf, Response_to_Reviewers.docx
    def norm_kw(txt: str) -> str:
        # pdfplumber may extract without spaces in some IEEE Access fonts, so compare space-stripped alnum
        compact = re.sub(r"[^a-z0-9]", "", txt.lower())
        expected_compact = re.sub(r"[^a-z0-9]", "", EXPECTED_KW.lower())
        return EXPECTED_KW if expected_compact in compact else ""

    kw_main = norm_kw(main_pages[0])
    kw_hl = norm_kw(hl_pages[0])
    check(kw_main == EXPECTED_KW, f"Main_Manuscript.pdf INDEX TERMS exact match: '{kw_main}'")
    check(kw_hl == EXPECTED_KW, f"Highlighted_Manuscript.pdf INDEX TERMS exact match: '{kw_hl}'")
    check(EXPECTED_KW in resp_docx_txt.lower(), "Response_to_Reviewers.docx contains exact standardized keywords")

    # 6. Final polish checks: live URL, typos, clipping, biography order, no stale response_letter
    check(len(list(BASE.rglob("response_letter*"))) == 0, "Zero stale response_letter* files in workspace")

    extra_forbidden = [
        "sharethe", "Weupdated", "Wepackaged", "begin{keywords}",
        "Distil RoBERTa", "Distil ROBERTa", "XG Boost", "SVM (Cand).",
        "eduaccounts", "*. bugs", "virtual. bugs", r"R_{\mathrm{work}", r"R_{\mathrm{wor",
        "HRleave", "LTR PCA-6",
        "anonymous_review_artifact.zip", "https://github.com/ Assignment",
        "PASTE_YOUR", "ANONYMOUS_REPO_URL",
        "32.4--129.6", "32.4-129.6", "23.8--44.2", "23.8-44.2",
        "14.5--78", "14.5-78",
        "3,373 unique human developers", "2022--2026", "2022-2026", "2022–2026",
        "-0.0000",
    ]
    import zipfile
    with zipfile.ZipFile(FR / "Response_to_Reviewers.docx", "r") as zf:
        docx_xml = zf.read("word/document.xml").decode("utf-8")
    for tok in [r"\vspace", r"\begin{", r"\end{", r"\#", r"\$", "`", "''", r"$\pm$"]:
        check(tok not in docx_xml, f"No raw LaTeX token '{tok}' in Response_to_Reviewers.docx XML")
    for name, content in [("Response_to_Reviewers.docx", resp_docx_txt), ("Response_to_Reviewers.pdf", resp_pdf_txt)]:
        check("Table 14" in content, f"Has 'Table 14' in {name}")
        check("Table 16" in content, f"Has 'Table 16' in {name}")
        check("Table 17" in content, f"Has 'Table 17' in {name}")
        check("Table 18" in content, f"Has 'Table 18' in {name}")
        check("exact McNemar's test in Table 7" not in content, f"No 'exact McNemar's test in Table 7' in {name}")
        check("with 95% CIs in Tables 14 and 16" not in content, f"No 'with 95% CIs in Tables 14 and 16' in {name}")
        check("Section V-G and Table 13" not in content and "exceptions in Table 13" not in content, f"No stale 'Table 13' CV ref in {name}")
    for name, content in [("Main_Manuscript.pdf", main_pdf_txt), ("Highlighted_Manuscript.pdf", hl_pdf_txt)]:
        check("TABLE 16" in content.upper(), f"Has 'TABLE 16' in {name}")
        check("TABLE 17" in content.upper(), f"Has 'TABLE 17' in {name}")
        check("TABLE 18" in content.upper(), f"Has 'TABLE 18' in {name}")
        compact = re.sub(r"\s+", " ", content)
        check("seed=42" in compact, f"Has 'seed=42' in {name}")
        check("3,373" in compact, f"Has '3,373' in {name}")
        check("0.00%" in content and "activation" in content, f"Has '0.00% filter activation' in {name}")
        check("26300" in content, f"Has '10.0.26300-SP0' in {name}")
        check("an order of magnitude larger" not in content.lower(), f"No 'an order of magnitude larger' in {name}")
        check("equal or superior to pre-weighted" not in content.lower(), f"No 'equal or superior to pre-weighted' in {name}")
        check("monotonically raises stage-1 recall@k and ltr mrr" not in re.sub(r"\s+", " ", content).lower(), f"No 'monotonically raises ... LTR MRR' in {name}")
    check(r"p_{\mathrm{adj}}" not in main_tex, "No 'p_{\\mathrm{adj}}' in main.tex")
    check(r"p_{\mathrm{adj}}" not in (FR / "tables" / "tab_baselines.tex").read_text(encoding="utf-8"), "No 'p_{\\mathrm{adj}}' in tab_baselines.tex")
    check("Alkhazi (2020) [TF-IDF Pool]" in (FR / "tables" / "tab_temporal_cv.tex").read_text(encoding="utf-8"), "tab_temporal_cv.tex labels Alkhazi (2020) [TF-IDF Pool]")
    check("Alkhazi (2020) [TF-IDF Pool]" in (FR / "tables" / "tab_temporal_cv_top35.tex").read_text(encoding="utf-8"), "tab_temporal_cv_top35.tex labels Alkhazi (2020) [TF-IDF Pool]")

    # 6b. Automated decimal-parity gate: every decimal in author responses must exist verbatim in main.tex or tables/*.tex
    all_main_sources = main_tex + "\n" + "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((FR / "tables").glob("*.tex"))
    )
    skip_dec = {"3.13", "2.13", "2.1", "10.0", "10.1", "91.6144", "3.13.7", "2.13.0", "10.0.26300"}
    for name, author_txt in [("Response_to_Reviewers.docx", resp_docx_author), ("Response_to_Reviewers.pdf", resp_pdf_author)]:
        decs = sorted(set(re.findall(r"\b\d+\.\d+\b", author_txt)) - skip_dec)
        missing_decs = [d for d in decs if d not in all_main_sources]
        check(len(missing_decs) == 0, f"Decimal-parity gate for {name}: 0 unmapped decimals (missing: {missing_decs})")
    tb_tex = (FR / "tables" / "tab_baselines.tex").read_text(encoding="utf-8")
    tcv_tex = (FR / "tables" / "tab_temporal_cv.tex").read_text(encoding="utf-8")
    check(tb_tex.count(r"\uparrow") >= 20 and tb_tex.count(r"\downarrow") >= 1, "tab_baselines.tex has uparrow & downarrow")
    check(tcv_tex.count(r"\uparrow") >= 21 and tcv_tex.count(r"\downarrow") >= 2, "tab_temporal_cv.tex has uparrow & downarrow")
    for name, content in [("Main_Manuscript.pdf", main_pdf_txt), ("Highlighted_Manuscript.pdf", hl_pdf_txt)]:
        check("↑" in content and "↓" in content, f"{name} visibly renders ↑ and ↓ glyphs")
    for name, content in [
        ("Main_Manuscript.pdf", main_pdf_txt),
        ("Highlighted_Manuscript.pdf", hl_pdf_txt),
        ("Response_to_Reviewers.docx", resp_docx_txt),
        ("Response_to_Reviewers.pdf", resp_pdf_txt),
    ]:
        for bad in extra_forbidden:
            check(bad not in content, f"No '{bad}' in {name}")
        check("https://github.com/SuyashSrivastava1/Bug-Assignment" in re.sub(r"\s+", "", content), f"Has live GitHub URL in {name}")

    for name, content in [("Response_to_Reviewers.docx", resp_docx_txt), ("Response_to_Reviewers.pdf", resp_pdf_txt)]:
        check("Figure 6" in content, f"Has 'Figure 6' in {name}")
        check("Figures 4 and 5" in content, f"Has 'Figures 4 and 5' in {name}")
        check("Table 16, Panel A" in content, f"Has 'Table 16, Panel A' in {name}")
        check("0.0057" in content, f"Has '0.0057' in {name}")
        check("Table 17" in content, f"Has 'Table 17' in {name}")
        check("Table 18" in content, f"Has 'Table 18' in {name}")
        check("exact McNemar's test in Table 7" not in content, f"No 'exact McNemar's test in Table 7' in {name}")
        check("with 95% CIs in Tables 14 and 16" not in content, f"No 'with 95% CIs in Tables 14 and 16' in {name}")
        check("Table 10, N = 725" not in content, f"No 'Table 10, N = 725' in {name}")
        check("41.73%–51.02% in Tables 7 and 17" not in content, f"No '41.73%–51.02% in Tables 7 and 17' in {name}")
        check("41.73%--51.02% in Tables 7 and 17" not in content, f"No '41.73%--51.02% in Tables 7 and 17' in {name}")
        check("an order of magnitude larger" not in content.lower(), f"No 'an order of magnitude larger' in {name}")
        check("hnsw" not in content.lower(), f"No 'HNSW' in {name}")
        check("end-to-end accuracy in tables 6, 7, and 17" not in content.lower(), f"No 'End-to-End accuracy in Tables 6, 7, and 17' in {name}")
        check("every competitive baseline" not in content.lower(), f"No 'every competitive baseline' in {name}")
        check("0.3392" in content and "0.4318" in content, f"Has Null Test MRR 0.3392 and 0.4318 in {name}")
        check("against every competitive" not in content.lower(), f"No 'against every competitive' in {name}")
        check("overtaking alkhazi et al. on 5-fold" not in content.lower(), f"No unlabeled 'overtaking alkhazi et al. on 5-fold' in {name}")
        check("added empirical benchmarks across all four" not in content.lower(), f"No dropped-DistilRoBERTa 'added empirical benchmarks across all four' in {name}")
        check("all 52 remaining references print active dois" not in content.lower(), f"No false 'all 52 remaining references' in {name}")
        check("48 crossref-assigned dois" not in content.lower(), f"No '48 Crossref-assigned DOIs' in {name}")
        check("complete doi coverage" not in content.lower(), f"No false 'complete DOI coverage' in {name}")
        check("rigorous empirical isolation" not in content.lower(), f"No 'rigorous empirical isolation' in {name}")

    # Balanced parentheses check on every paragraph of Response_to_Reviewers.docx
    resp_doc_obj = docx.Document(str(FR / "Response_to_Reviewers.docx"))
    unbalanced_paras = [
        (idx, p.text[:80])
        for idx, p in enumerate(resp_doc_obj.paragraphs)
        if p.text.startswith("Author response:") or p.text.startswith("Author action:")
        if p.text.count("(") != p.text.count(")")
    ]
    check(len(unbalanced_paras) == 0, f"Response_to_Reviewers.docx: all Author paragraphs have balanced parens (found {len(unbalanced_paras)}: {unbalanced_paras})")

    for name, author_txt in [("Response_to_Reviewers.docx", resp_docx_author), ("Response_to_Reviewers.pdf", resp_pdf_author)]:
        check("zero-leakage" not in author_txt.lower(), f"No 'zero-leakage' in {name} author text")
        check("proving that spw" not in author_txt.lower(), f"No 'proving that spw' in {name} author text")
        check("section vii" not in author_txt.lower() and "and vii" not in author_txt.lower(), f"No 'Section VII' / 'and VII' in {name} author text")

    for name, content in [("Main_Manuscript.pdf", main_pdf_txt), ("Highlighted_Manuscript.pdf", hl_pdf_txt)]:
        compact_m = re.sub(r"\s+", " ", content).lower()
        check("semantically orthogonal" not in compact_m, f"No 'semantically orthogonal' in {name}")
        check("do not by themselves show improved ranking" in compact_m, f"Has TreeSHAP caveat in {name}")
        check("scale-dependent augmentation" in compact_m, f"Has Section I scale-dependent SPW framing in {name}")
        check("48.98%–58.27%" in content or "48.98%--58.27%" in content or "58.27%" in content, f"Has '58.27%' in {name}")
        compact_ns = re.sub(r"\s+", "", content)
        for sname in ["run_all_experiments.py", "generate_latex_artifacts.py", "verify_consistency.py", "parse_msr2013.py", "base.py", "assigner.py"]:
            check(sname in compact_ns, f"{name} mentions script {sname}")

    for tname in ["tab_temporal_cv.tex", "tab_temporal_cv_top35.tex"]:
        check("DistilRoBERTa (Cand. Space)" in (FR / "tables" / tname).read_text(encoding="utf-8"), f"{tname} uses DistilRoBERTa (Cand. Space)")

    for repo in ["Eclipse IDE", "Mozilla Firefox", "Mozilla Core", "Thunderbird"]:
        check(len(DS[repo]["single_split_holm_family_keys"]) == 13, f"{repo}: 13 Holm-Bonferroni baselines in canonical_results.json")
        for rkey in ["TF-IDF + Cosine", "BM25", "SBERT + Cosine"]:
            check(rkey in DS[repo]["single_split_significance"], f"{repo}: {rkey} in single_split_significance")
    t18_tex = (FR / "tables" / "tab_single_split_significance.tex").read_text(encoding="utf-8")
    for rlbl in ["TF-IDF + Cosine (Val-Selected)", "BM25 Sparse Retrieval (Val-Selected)", "SBERT + Cosine (Val-Selected)"]:
        check(rlbl in t18_tex, f"tab_single_split_significance.tex contains {rlbl}")

    for name, content in [("Main_Manuscript.pdf", main_pdf_txt), ("Highlighted_Manuscript.pdf", hl_pdf_txt)]:
        check("Tbird-" not in content, f"No 'Tbird-' in {name}")
        check("run_al\n" not in content, f"No 'run_al' clipping in {name}")
        p19 = (main_pages[-1] if name == "Main_Manuscript.pdf" else hl_pages[-1]).upper()
        i_suy = p19.find("SUYASH")
        i_mut = p19.find("MUTHUKUMARAN")
        check(i_suy != -1 and i_mut != -1 and i_suy < i_mut, f"{name} Final page bio order: Suyash ({i_suy}) before Muthukumaran ({i_mut})")


    # 7. pdfminer bounding-box overflow gate on Highlighted_Manuscript.pdf
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTTextContainer, LTTextLineHorizontal

    def _iter_lines(obj):
        if isinstance(obj, LTTextLineHorizontal):
            yield obj
        elif isinstance(obj, LTTextContainer) or hasattr(obj, "__iter__"):
            for child in obj:
                yield from _iter_lines(child)

    # Dynamically detect prose pages in Highlighted_Manuscript.pdf (exclude page 1, full-page table*/figure* float pages, and final bio page)
    n_hl_pages = len(hl_pages)
    prose_pages = {
        pno for pno in range(2, n_hl_pages)
        if not re.search(
            r"TABLE(?:1|4|5|6|7|8|9|10|11|12|14|15|16|17|18)(?!\d)|FIGURE(?:1|4|5)(?!\d)",
            re.sub(r"\s+", "", hl_pages[pno - 1].upper()),
        )
    }
    over_right = []
    cross_col = []
    for pno, layout in enumerate(extract_pages(str(FR / "Highlighted_Manuscript.pdf")), 1):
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

    print("\n" + "=" * 72)
    print(f"AUDIT SUMMARY: {len(failures)} failures")
    print("=" * 72)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
