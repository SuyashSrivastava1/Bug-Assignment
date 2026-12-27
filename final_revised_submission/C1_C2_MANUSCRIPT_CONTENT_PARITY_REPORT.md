# Clean vs. Highlighted Manuscript Content Parity Report

**Manuscript ID:** Access-2026-58588  
**Generated (UTC):** `2026-12-27 10:40:28 UTC`  

## 1. Parity Summary

| Check | Clean (`Main_Manuscript.pdf`) | Highlighted (`Highlighted_Manuscript.pdf`) | Result |
| :--- | ---: | ---: | :---: |
| Compiled Page Count | 29 | 30 | Layout-only +1 page (`mdframed` padding) |
| LaTeX Source Tokens (stripping only `highlightbox`) | 11,950 | 11,950 | **Exact Parity (`True`)** |
| Compiled PDF Non-Whitespace Chars (excl. headers/footers) | 120,066 | 120,092 | Layout-wrap/footnote-num diff only (`26` chars) |

## 2. Explanation of 29 vs. 30 Pages

At the LaTeX source level (`final_resubmission/main.tex` vs. `final_resubmission/Highlighted_Manuscript.tex`), stripping only the `highlightbox` `mdframed` environment yields **100% token-for-token identity (`11,950` vs. `11,950` tokens)** across all prose, equations, tables, captions, references, and figure paths. The 1-page difference in compiled PDFs (`29` vs. `30` pages) is caused solely by the vertical `innertopmargin`/`innerbottommargin` and `skipabove`/`skipbelow` padding of the 53 wrapping yellow `mdframed` highlight boxes.
