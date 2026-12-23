# Live DOI Handle API Registry Audit (Access-2026-58588)

- **Audit timestamp (UTC):** `2026-12-23T16:30:45Z`
- **Bibliography source:** `final_resubmission/references.bib`
- **API endpoint:** `https://doi.org/api/handles/{doi}`
- **Total cited references:** `53`
- **Unique DOI-bearing references queried:** `48` (duplicates skipped: `0`)
- **Live-verified OK (`VERIFIED_OK`, HTTP 200, `responseCode=1`):** `48/48` (`45` Crossref/Other + `3` DataCite/arXiv)
- **Not Found (`NOT_FOUND`, HTTP 404):** `0`
- **Network/Timeout failures (`NETWORK_ERROR`/`TIMEOUT`):** `0`
- **Other errors:** `0`
- **Non-DOI venues with official URLs/identifiers:** `5`

## Non-DOI References (Official Proceedings/Journal URLs or Identifiers)

| Ref | BibTeX Key | Official URL / Note |
| :--- | :--- | :--- |
| `[5]` | `cubranic2004triage` | No Crossref DOI assigned (SEKE 2004 proceedings); CiteSeerX: 10.1.1.91.6144 |
| `[19]` | `blei2003lda` | No Crossref DOI assigned (JMLR Vol. 3); official URL: \url{https://jmlr.org/papers/v3/blei03a.html} |
| `[20]` | `mikolov2013word2vec` | No Crossref DOI assigned (NeurIPS 2013); official URL: \url{https://proceedings.neurips.cc/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html} |
| `[41]` | `burges2007lambdarank` | No Crossref DOI assigned (NeurIPS 2006); official URL: \url{https://proceedings.neurips.cc/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html} |
| `[43]` | `ke2017lightgbm` | No Crossref DOI assigned (NeurIPS 2017); official URL: \url{https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html} |

Full per-DOI CSV record: `DOI_Registry_Audit.csv`.
