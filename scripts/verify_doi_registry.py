#!/usr/bin/env python3
"""
scripts/verify_doi_registry.py

Independently extracts all DOI identifiers from the manuscript bibliography
(`final_resubmission/references.bib` by default), normalizes DOI strings,
removes duplicates, and queries the official DOI Handle API
(https://doi.org/api/handles/{doi}) for each DOI.

Outputs:
  - CSV audit table (`final_revised_submission/DOI_Registry_Audit.csv`)
  - Markdown summary (`final_revised_submission/DOI_Registry_Audit.md`)

Never marks an unreachable network request or syntax-only check as a live PASS.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


BASE = Path(__file__).resolve().parent.parent
DEFAULT_BIB = BASE / "final_resubmission" / "references.bib"
DEFAULT_BBL = BASE / "final_resubmission" / "main.bbl"
DEFAULT_CSV = BASE / "final_revised_submission" / "DOI_Registry_Audit.csv"
DEFAULT_MD = BASE / "final_revised_submission" / "DOI_Registry_Audit.md"


def parse_bib_entries(bib_path: Path) -> list[dict]:
    """Parse BibTeX entries preserving key, title, doi, url, and note fields."""
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    entries: list[dict] = []
    # Split on top-level @type{key,
    pattern = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)
    matches = list(pattern.finditer(text))
    for i, m in enumerate(matches):
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end]

        def _extract_field(field: str) -> str:
            fm = re.search(
                rf"\b{field}\s*=\s*(?:\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}|\"([^\"]*)\")",
                body,
                re.IGNORECASE | re.DOTALL,
            )
            if not fm:
                return ""
            val = fm.group(1) if fm.group(1) is not None else fm.group(2)
            return re.sub(r"\s+", " ", val).strip()

        entries.append({
            "key": key,
            "type": entry_type,
            "doi_raw": _extract_field("doi"),
            "url": _extract_field("url"),
            "note": _extract_field("note"),
        })
    return entries


def parse_bbl_order(bbl_path: Path) -> dict[str, int]:
    """Map BibTeX key -> 1-based reference number in compiled main.bbl."""
    if not bbl_path.exists():
        return {}
    text = bbl_path.read_text(encoding="utf-8", errors="ignore")
    keys = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", text)
    return {k.strip(): idx + 1 for idx, k in enumerate(keys)}


def normalize_doi(raw: str) -> str:
    """Strip common DOI URL prefixes and surrounding whitespace without altering the DOI."""
    s = raw.strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^doi:\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def query_handle_api(doi: str, timeout: float = 10.0) -> tuple[int | None, str, str]:
    """
    Query https://doi.org/api/handles/{doi}.
    Returns (http_status, registry_response, verification_result).
    """
    encoded = urllib.parse.quote(doi, safe="/")
    url = f"https://doi.org/api/handles/{encoded}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "IEEE-Access-58588-DOI-Audit/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.getcode())
            payload = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(payload)
                rc = data.get("responseCode")
                if status == 200 and rc == 1:
                    return status, f"responseCode=1 (SUCCESS, handle={data.get('handle', doi)})", "VERIFIED_OK"
                return status, f"responseCode={rc}", "INVALID_RESPONSE"
            except json.JSONDecodeError:
                return status, "Non-JSON response body", "INVALID_RESPONSE"
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        if e.code == 404:
            return 404, f"HTTP 404 Not Found ({body[:80]})", "NOT_FOUND"
        return int(e.code), f"HTTP {e.code} ({body[:80]})", "HTTP_ERROR"
    except urllib.error.URLError as e:
        return None, f"Network/URL error: {e.reason}", "NETWORK_ERROR"
    except TimeoutError:
        return None, "Request timed out", "TIMEOUT"
    except Exception as e:
        return None, f"Unexpected error: {e}", "ERROR"


def main() -> int:
    ap = argparse.ArgumentParser(description="Live DOI Handle API registry audit for references.bib.")
    ap.add_argument("--bib", type=Path, default=DEFAULT_BIB, help="Path to references.bib")
    ap.add_argument("--bbl", type=Path, default=DEFAULT_BBL, help="Optional path to main.bbl for ref numbers")
    ap.add_argument("--csv-out", type=Path, default=DEFAULT_CSV, help="Output CSV path")
    ap.add_argument("--md-out", type=Path, default=DEFAULT_MD, help="Output Markdown summary path")
    ap.add_argument("--timeout", type=float, default=12.0, help="HTTP timeout per DOI (seconds)")
    args = ap.parse_args()

    if not args.bib.exists():
        print(f"[ERROR] Bibliography file not found: {args.bib}")
        return 1

    entries = parse_bib_entries(args.bib)
    bbl_order = parse_bbl_order(args.bbl)

    # Filter to entries cited in main.bbl if main.bbl exists, otherwise all bib entries
    if bbl_order:
        cited = [e for e in entries if e["key"] in bbl_order]
        cited.sort(key=lambda e: bbl_order[e["key"]])
    else:
        cited = entries

    doi_rows: list[dict] = []
    non_doi_rows: list[dict] = []
    seen_dois: set[str] = set()
    dup_count = 0

    for idx, entry in enumerate(cited, start=1):
        ref_num = bbl_order.get(entry["key"], idx)
        raw_doi = entry["doi_raw"]
        if not raw_doi:
            non_doi_rows.append({
                "ref_num": ref_num,
                "key": entry["key"],
                "url": entry["url"],
                "note": entry["note"],
            })
            continue

        norm = normalize_doi(raw_doi)
        if norm.lower() in seen_dois:
            dup_count += 1
            continue
        seen_dois.add(norm.lower())

        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        http_status, reg_resp, result = query_handle_api(norm, timeout=args.timeout)
        doi_rows.append({
            "ref_number": f"[{ref_num}]",
            "bib_key": entry["key"],
            "doi": norm,
            "registry_type": "DataCite/arXiv" if norm.lower().startswith("10.48550/") else "Crossref/Other",
            "registry_response": reg_resp,
            "http_status": "" if http_status is None else str(http_status),
            "verification_result": result,
            "verification_timestamp": ts,
        })
        print(f"  [{ref_num:2d}] {entry['key']:28s} {norm:36s} -> {result} (HTTP {http_status})", flush=True)

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ref_number", "bib_key", "doi", "registry_type",
        "registry_response", "http_status", "verification_result", "verification_timestamp",
    ]
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(doi_rows)

    n_total_refs = len(cited)
    n_doi = len(doi_rows)
    n_ok = sum(1 for r in doi_rows if r["verification_result"] == "VERIFIED_OK")
    n_not_found = sum(1 for r in doi_rows if r["verification_result"] == "NOT_FOUND")
    n_net = sum(1 for r in doi_rows if r["verification_result"] in ("NETWORK_ERROR", "TIMEOUT"))
    n_other_err = n_doi - n_ok - n_not_found - n_net
    n_crossref = sum(1 for r in doi_rows if r["registry_type"] == "Crossref/Other" and r["verification_result"] == "VERIFIED_OK")
    n_datacite = sum(1 for r in doi_rows if r["registry_type"] == "DataCite/arXiv" and r["verification_result"] == "VERIFIED_OK")

    run_ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    md_lines = [
        "# Live DOI Handle API Registry Audit (Access-2026-58588)",
        "",
        f"- **Audit timestamp (UTC):** `{run_ts}`",
        f"- **Bibliography source:** `{args.bib.relative_to(BASE).as_posix() if args.bib.is_relative_to(BASE) else args.bib}`",
        f"- **API endpoint:** `https://doi.org/api/handles/{{doi}}`",
        f"- **Total cited references:** `{n_total_refs}`",
        f"- **Unique DOI-bearing references queried:** `{n_doi}` (duplicates skipped: `{dup_count}`)",
        f"- **Live-verified OK (`VERIFIED_OK`, HTTP 200, `responseCode=1`):** `{n_ok}/{n_doi}` (`{n_crossref}` Crossref/Other + `{n_datacite}` DataCite/arXiv)",
        f"- **Not Found (`NOT_FOUND`, HTTP 404):** `{n_not_found}`",
        f"- **Network/Timeout failures (`NETWORK_ERROR`/`TIMEOUT`):** `{n_net}`",
        f"- **Other errors:** `{n_other_err}`",
        f"- **Non-DOI venues with official URLs/identifiers:** `{len(non_doi_rows)}`",
        "",
        "## Non-DOI References (Official Proceedings/Journal URLs or Identifiers)",
        "",
        "| Ref | BibTeX Key | Official URL / Note |",
        "| :--- | :--- | :--- |",
    ]
    for r in non_doi_rows:
        info = r["url"] or r["note"] or "(no URL/note)"
        md_lines.append(f"| `[{r['ref_num']}]` | `{r['key']}` | {info} |")

    if n_ok < n_doi:
        md_lines.extend([
            "",
            "## Failed or Unverified DOIs",
            "",
            "| Ref | BibTeX Key | DOI | HTTP | Result | Response |",
            "| :--- | :--- | :--- | :---: | :--- | :--- |",
        ])
        for r in doi_rows:
            if r["verification_result"] != "VERIFIED_OK":
                md_lines.append(
                    f"| `{r['ref_number']}` | `{r['bib_key']}` | `{r['doi']}` | `{r['http_status']}` | `{r['verification_result']}` | {r['registry_response']} |"
                )

    md_lines.extend([
        "",
        f"Full per-DOI CSV record: `{args.csv_out.name}`.",
    ])
    args.md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nDOI REGISTRY SUMMARY: Verified={n_ok}/{n_doi} | NotFound={n_not_found} | NetworkErr={n_net} | OtherErr={n_other_err} | NonDOI={len(non_doi_rows)}")
    print(f"Saved CSV: {args.csv_out}")
    print(f"Saved MD : {args.md_out}")
    return 0 if (n_ok == n_doi and n_doi > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
