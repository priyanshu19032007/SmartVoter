"""Standalone, idempotent seeder for pan-India Chief Ministers and State MLAs.

Fetches verified current public officeholder tables from Wikipedia with polite
request pacing and upserts cleanly into smartvoter.db without duplicates or
destroying existing records.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urljoin

import requests
from bs4 import BeautifulSoup, Tag

import main

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "smartvoter.db")

WIKI_BASE = "https://en.wikipedia.org"
CM_LIST_URL = "https://en.wikipedia.org/wiki/List_of_current_Indian_chief_ministers"
ASSEMBLIES_LIST_URL = "https://en.wikipedia.org/wiki/State_Legislative_Assemblies_of_India"

HEADERS = {
    "User-Agent": "SmartVoterPanIndiaSeeder/1.0 (https://github.com/smartvoter; civic-education-project)"
}
REQUEST_DELAY_SEC = 0.4
GOV_STATE = main.GOV_LEVEL_STATE

STATE_ALIASES = {
    "keralam": "Kerala",
    "nct of delhi": "Delhi",
    "orissa": "Odisha",
    "pondicherry": "Puducherry",
    "uttaranchal": "Uttarakhand",
}

INVALID_NAMES = {
    "", "vacant", "seat vacant", "tbd", "tba", "none", "n/a", "na", "null",
    "-", "—", "–", "suspended", "President's rule", "president's rule",
}


def _clean_text(raw: str) -> str:
    txt = str(raw or "")
    # Strip Wikipedia citation brackets [1], [a], [note 2], [ d ], etc.
    txt = re.sub(r"\[\s*[A-Za-z0-9\s.,:-]{1,20}\s*\]", " ", txt)
    txt = txt.replace("\xa0", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _normalize_state(raw: str) -> str:
    st = _clean_text(raw)
    st = re.sub(r"\s*\([^)]*\)\s*$", "", st).strip()
    if not st:
        return ""
    return STATE_ALIASES.get(st.lower(), st)


def _clean_person_name(raw: str) -> str:
    txt = _clean_text(raw)
    txt = re.sub(r"^(?:shri|smt\.?|kumari|dr\.?|prof\.?)\s+", "", txt, flags=re.I)
    txt = re.sub(r"\s+", " ", txt).strip(" ,;:-")
    return txt


def _is_valid_person(name: str) -> bool:
    if not name or name.lower() in INVALID_NAMES:
        return False
    low = name.lower()
    if any(bad in low for bad in ("vacant", "by-election", "president's rule", "total", "source", "note:")):
        return False
    if len(name) < 3 or name.isdigit():
        return False
    return bool(re.search(r"[A-Za-z]{2,}", name))


def _polite_get(session: requests.Session, url: str, last_req_ts: List[float]) -> Optional[str]:
    elapsed = time.monotonic() - last_req_ts[0]
    if last_req_ts[0] > 0 and elapsed < REQUEST_DELAY_SEC:
        time.sleep(REQUEST_DELAY_SEC - elapsed)
    try:
        resp = session.get(url, headers=HEADERS, timeout=20)
        last_req_ts[0] = time.monotonic()
        if resp.status_code == 200:
            return resp.text
        print(f"[SEED] HTTP {resp.status_code} for {url}", flush=True)
    except Exception as exc:
        last_req_ts[0] = time.monotonic()
        print(f"[SEED] Fetch error for {url}: {exc}", flush=True)
    return None


def _first_wiki_href(cell: Tag) -> str:
    for a in cell.find_all("a", href=True):
        href = str(a.get("href") or "")
        if href.startswith("/wiki/") and ":" not in href.split("/wiki/", 1)[-1]:
            return urljoin(WIKI_BASE, href)
    return ""


def _expand_wikitable_grid(table: Tag) -> List[List[Dict[str, str]]]:
    """Expand merged rowspan/colspan cells into a full normalized 2D table grid."""
    grid: List[List[Optional[Dict[str, str]]]] = []
    trs = table.find_all("tr")
    for r_idx, tr in enumerate(trs):
        while len(grid) <= r_idx:
            grid.append([])
        row_slots = grid[r_idx]
        col_idx = 0
        for cell in tr.find_all(["th", "td"], recursive=False):
            while col_idx < len(row_slots) and row_slots[col_idx] is not None:
                col_idx += 1
            try:
                colspan = max(1, int(cell.get("colspan") or 1))
            except ValueError:
                colspan = 1
            try:
                rowspan = max(1, int(cell.get("rowspan") or 1))
            except ValueError:
                rowspan = 1
            entry = {
                "text": _clean_text(cell.get_text(" ", strip=True)),
                "href": _first_wiki_href(cell),
                "is_th": "1" if cell.name == "th" else "0",
            }
            for dr in range(rowspan):
                rr = r_idx + dr
                while len(grid) <= rr:
                    grid.append([])
                while len(grid[rr]) < col_idx + colspan:
                    grid[rr].append(None)
                for dc in range(colspan):
                    if grid[rr][col_idx + dc] is None:
                        grid[rr][col_idx + dc] = entry
            col_idx += colspan

    max_cols = max((len(r) for r in grid), default=0)
    normalized: List[List[Dict[str, str]]] = []
    for r in grid:
        padded = [
            cell if cell is not None else {"text": "", "href": "", "is_th": "0"}
            for cell in r
        ]
        while len(padded) < max_cols:
            padded.append({"text": "", "href": "", "is_th": "0"})
        normalized.append(padded)
    return normalized


def _parse_chief_ministers(session: requests.Session, last_req_ts: List[float]) -> List[Dict[str, Any]]:
    html = _polite_get(session, CM_LIST_URL, last_req_ts)
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    results: List[Dict[str, Any]] = []
    for wt in soup.find_all("table", class_="wikitable"):
        grid = _expand_wikitable_grid(wt)
        if len(grid) < 15:
            continue
        hdrs = [c["text"].lower() for c in grid[0]]
        if not (
            any("state" in h for h in hdrs)
            and any("officeholder" in h or "chief minister" in h or h == "name" for h in hdrs)
            and any("party" in h for h in hdrs)
        ):
            continue
        if any("chief minister's party" in h for h in hdrs):
            # Deputy CM table — skip so CMs stay accurate.
            continue

        state_cols = [i for i, h in enumerate(hdrs) if "state" in h]
        name_cols = [i for i, h in enumerate(hdrs) if "officeholder" in h or h == "chief minister" or h == "name"]
        party_cols = [i for i, h in enumerate(hdrs) if "party" in h and "alliance" not in h]
        took_cols = [i for i, h in enumerate(hdrs) if "took office" in h]
        if not state_cols or not name_cols:
            continue

        for row in grid[1:]:
            st_raw = row[state_cols[0]]["text"]
            st_norm = _normalize_state(st_raw)
            name_cell = row[name_cols[0]]
            cm_name = _clean_person_name(name_cell["text"])
            if not st_norm or not _is_valid_person(cm_name):
                continue
            party_vals = [row[i]["text"] for i in party_cols if row[i]["text"]] if party_cols else []
            party = party_vals[0] if party_vals else "IND"
            took = row[took_cols[0]]["text"] if took_cols else ""
            src_url = name_cell["href"] or CM_LIST_URL
            results.append({
                "name": cm_name,
                "state": st_norm,
                "party": party,
                "constituency": f"{st_norm} (Chief Minister)",
                "house": "Vidhan Sabha",
                "post": "Chief Minister",
                "governance_level": GOV_STATE,
                "local_body": "",
                "election_year": "2024",
                "status": "Ruling",
                "career_brief": f"Current Chief Minister of {st_norm}" + (f" (Took office: {took})" if took else ""),
                "source_url": src_url,
            })
        if results:
            break
    return results


def _discover_state_assembly_urls(session: requests.Session, last_req_ts: List[float]) -> Dict[str, List[str]]:
    html = _polite_get(session, ASSEMBLIES_LIST_URL, last_req_ts)
    if not html:
        return {}
    soup = BeautifulSoup(html, "html.parser")
    candidates: Dict[str, List[str]] = {}

    def _add(st_name: str, href: str) -> None:
        st = _normalize_state(st_name)
        if not st or not href:
            return
        full = href if href.startswith("http") else urljoin(WIKI_BASE, href)
        lst = candidates.setdefault(st, [])
        if full not in lst:
            lst.append(full)

    # First prefer numbered current-term assembly links (e.g. 15th_Maharashtra_Assembly)
    for a in soup.select("a[href]"):
        href = str(a.get("href") or "")
        m = re.search(
            r"/wiki/(\d+(?:st|nd|rd|th)_([A-Za-z_]+?)_(?:Legislative_)?Assembly(?:\([^)]*\))?(?:_\([^)]+\))?)$",
            href,
        )
        if m and "election" not in href.lower() and "by-election" not in href.lower():
            _add(m.group(2).replace("_", " "), href)

    # Also capture every State/UT main <State>_Legislative_Assembly page from Table #1
    wikitables = soup.find_all("table", class_="wikitable")
    if wikitables:
        for tr in wikitables[0].find_all("tr")[1:]:
            cells = tr.find_all(["th", "td"])
            if len(cells) >= 1:
                st_raw = cells[0].get_text(" ", strip=True)
                for a in cells[0].find_all("a", href=True):
                    href = str(a.get("href") or "")
                    if "Assembly" in href and ":" not in href.split("/wiki/", 1)[-1]:
                        _add(st_raw, href)
                        break

    return candidates


def _extract_mlas_from_html(html: str, state: str, page_url: str) -> List[Dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    best_rows: List[Dict[str, Any]] = []

    for wt in soup.find_all("table", class_="wikitable"):
        grid = _expand_wikitable_grid(wt)
        if len(grid) < 16:
            continue
        hdr_rows = 1
        if len(grid) > 2:
            row1_low = " ".join(c["text"].lower() for c in grid[1] if c["text"])
            th_count = sum(1 for c in grid[1] if c["is_th"] == "1")
            if th_count >= max(2, len(grid[1]) // 2) or (
                any(k in row1_low for k in ("party", "no.", "member")) and not re.search(r"\b1\b", row1_low)
            ):
                hdr_rows = 2

        hdrs: List[str] = []
        for col_i in range(len(grid[0])):
            parts = [grid[r_i][col_i]["text"].lower() for r_i in range(hdr_rows) if grid[r_i][col_i]["text"]]
            hdrs.append(" ".join(dict.fromkeys(parts)))

        if any(bad in " ".join(hdrs) for bad in ("portfolio", "salary", "alliance seats", "majority")):
            continue

        const_cols = [
            i for i, h in enumerate(hdrs)
            if "constituency" in h and "no." not in h and "#" not in h and "number" not in h
        ]
        if not const_cols:
            const_cols = [i for i, h in enumerate(hdrs) if "constituency" in h]

        name_cols = [
            i for i, h in enumerate(hdrs)
            if "party" not in h and "alliance" not in h and "constituency" not in h and "district" not in h
            and (
                h.endswith("member")
                or h in ("member", "name", "mla", "representative", "member elected", "elected mla")
                or ("member" in h and "number" not in h and "no." not in h)
                or re.search(r"\bmla\b", h)
            )
        ]
        if not name_cols:
            name_cols = [
                i for i, h in enumerate(hdrs)
                if "name" in h and "constituency" not in h and "district" not in h and "party" not in h
            ]
        party_cols = [i for i, h in enumerate(hdrs) if "party" in h and "alliance" not in h]
        if not const_cols or not name_cols:
            continue

        extracted: List[Dict[str, Any]] = []
        seen_local: set = set()
        for row in grid[hdr_rows:]:
            # Skip repeated header rows inside long wikitables
            if row[name_cols[0]]["is_th"] == "1" and row[const_cols[0]]["is_th"] == "1":
                continue
            c_name = _clean_person_name(row[name_cols[0]]["text"])
            const_txt = _clean_text(row[const_cols[0]]["text"])
            if not _is_valid_person(c_name) or not const_txt:
                continue
            if const_txt.lower() in ("constituency", "total", "source"):
                continue
            party_vals = [row[i]["text"] for i in party_cols if row[i]["text"]] if party_cols else []
            party = party_vals[0] if party_vals else "IND"
            party = re.sub(r"\s*\([^)]*\)$", "", party).strip() or "IND"
            href = row[name_cols[0]]["href"] or row[const_cols[0]]["href"] or page_url
            k = (c_name.lower(), state.lower(), const_txt.lower())
            if k in seen_local:
                continue
            seen_local.add(k)
            extracted.append({
                "name": c_name,
                "state": state,
                "party": party,
                "constituency": const_txt,
                "house": "Vidhan Sabha",
                "post": "MLA",
                "governance_level": GOV_STATE,
                "local_body": "",
                "election_year": "2024",
                "status": "Incumbent",
                "career_brief": f"Current Member of Legislative Assembly (MLA), {const_txt}, {state}",
                "source_url": href,
            })

        if len(extracted) > len(best_rows):
            best_rows = extracted

    return best_rows


def _find_member_sublinks(html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: List[str] = []
    for a in soup.select("#mw-content-text a[href^='/wiki/']"):
        href = str(a.get("href") or "")
        low = href.lower()
        if any(k in low for k in ("list_of_members_of_the", "members_of_the_", "assembly_constituencies")) and ":" not in href.split("/wiki/", 1)[-1]:
            if "election" not in low and "former" not in low:
                full = urljoin(WIKI_BASE, href)
                if full not in links:
                    links.append(full)
    return links[:2]


def _upsert_records(conn: sqlite3.Connection, records: List[Dict[str, Any]]) -> Tuple[int, int]:
    inserted = 0
    updated = 0
    cur = conn.cursor()
    for rec in records:
        name = rec["name"].strip()
        state = rec["state"].strip()
        constituency = rec["constituency"].strip()
        row = cur.execute(
            """
            SELECT id, COALESCE(post, '') AS post, COALESCE(status, '') AS status
            FROM politicians
            WHERE LOWER(name) = LOWER(?) AND LOWER(state) = LOWER(?) AND LOWER(constituency) = LOWER(?)
            LIMIT 1
            """,
            (name, state, constituency),
        ).fetchone()
        if row is not None:
            # Keep Chief Minister title if already marked Chief Minister unless new record is Chief Minister
            existing_post = str(row["post"] or "").strip()
            new_post = rec["post"] if rec["post"] == "Chief Minister" or not existing_post else existing_post
            new_status = rec["status"] if rec["post"] == "Chief Minister" else (row["status"] or rec["status"])
            cur.execute(
                """
                UPDATE politicians
                SET party = ?, house = ?, post = ?, governance_level = ?,
                    status = ?, career_brief = COALESCE(NULLIF(career_brief, ''), ?),
                    source_url = COALESCE(NULLIF(source_url, ''), ?)
                WHERE id = ?
                """,
                (
                    rec["party"],
                    rec["house"],
                    new_post,
                    rec["governance_level"],
                    new_status,
                    rec["career_brief"],
                    rec["source_url"],
                    int(row["id"]),
                ),
            )
            updated += 1
        else:
            cur.execute(
                """
                INSERT INTO politicians (
                    name, party, house, constituency, state,
                    election_year, assets, liabilities, education, criminal_cases,
                    source_url, is_local, status, career_brief,
                    governance_level, local_body, post
                ) VALUES (?, ?, ?, ?, ?, ?, 'N/A', 'N/A', 'N/A', 0, ?, 0, ?, ?, ?, '', ?)
                """,
                (
                    name,
                    rec["party"],
                    rec["house"],
                    constituency,
                    state,
                    rec["election_year"],
                    rec["source_url"],
                    rec["status"],
                    rec["career_brief"],
                    rec["governance_level"],
                    rec["post"],
                ),
            )
            inserted += 1
    conn.commit()
    return inserted, updated


def run_seed() -> Dict[str, Any]:
    main.init_db()
    session = requests.Session()
    last_req_ts = [0.0]

    cm_rows = _parse_chief_ministers(session, last_req_ts)
    print(f"[SEED] Parsed {len(cm_rows)} current Chief Ministers from Wikipedia.", flush=True)

    state_urls = _discover_state_assembly_urls(session, last_req_ts)
    print(f"[SEED] Discovered {len(state_urls)} Indian States/UTs for assembly seeding.", flush=True)

    per_state_summary: Dict[str, Dict[str, int]] = {}
    all_mla_rows: List[Dict[str, Any]] = []

    for st in sorted(state_urls.keys()):
        urls = state_urls[st]
        best_for_state: List[Dict[str, Any]] = []
        tried: set = set()
        queue = list(urls)
        while queue:
            u = queue.pop(0)
            if u in tried:
                continue
            tried.add(u)
            html = _polite_get(session, u, last_req_ts)
            if not html:
                continue
            rows = _extract_mlas_from_html(html, st, u)
            if len(rows) > len(best_for_state):
                best_for_state = rows
            if len(best_for_state) >= 25:
                break
            for sub in _find_member_sublinks(html):
                if sub not in tried:
                    queue.append(sub)
        all_mla_rows.extend(best_for_state)
        st_stat = per_state_summary.setdefault(st, {"cms": 0, "mlas": 0})
        st_stat["mlas"] = len(best_for_state)
        print(f"  -> {st}: {len(best_for_state)} MLAs extracted", flush=True)

    # Enrich CMs with their actual assembly constituency when present in the MLA list
    # so there is one clean Chief Minister entry per person without a redundant duplicate row.
    mla_lookup_by_name_state: Dict[Tuple[str, str], Dict[str, Any]] = {
        (r["name"].lower(), r["state"].lower()): r
        for r in all_mla_rows
    }
    enriched_cms: List[Dict[str, Any]] = []
    cm_keys_with_real_const: set = set()
    for cm in cm_rows:
        st_stat = per_state_summary.setdefault(cm["state"], {"cms": 0, "mlas": 0})
        st_stat["cms"] += 1
        match_mla = mla_lookup_by_name_state.get((cm["name"].lower(), cm["state"].lower()))
        if match_mla is not None:
            cm["constituency"] = match_mla["constituency"]
            cm["source_url"] = match_mla["source_url"] or cm["source_url"]
            cm_keys_with_real_const.add((cm["name"].lower(), cm["state"].lower(), cm["constituency"].lower()))
        enriched_cms.append(cm)

    filtered_mlas = [
        r for r in all_mla_rows
        if (r["name"].lower(), r["state"].lower(), r["constituency"].lower()) not in cm_keys_with_real_const
    ]

    conn = sqlite3.connect(DB_PATH, timeout=20.0)
    conn.row_factory = sqlite3.Row
    try:
        # Clean up any older placeholder CM row if same person now has exact constituency
        cur = conn.cursor()
        for cm in enriched_cms:
            cur.execute(
                """
                DELETE FROM politicians
                WHERE LOWER(name) = LOWER(?) AND LOWER(state) = LOWER(?)
                  AND post = 'Chief Minister'
                  AND LOWER(constituency) != LOWER(?)
                  AND LOWER(constituency) LIKE '%(chief minister)%'
                """,
                (cm["name"], cm["state"], cm["constituency"]),
            )
        conn.commit()

        ins_cm, upd_cm = _upsert_records(conn, enriched_cms)
        ins_mla, upd_mla = _upsert_records(conn, filtered_mlas)
        total_rows = int(conn.execute("SELECT COUNT(*) FROM politicians").fetchone()[0] or 0)
        state_count = int(
            conn.execute(
                "SELECT COUNT(DISTINCT state) FROM politicians WHERE state IS NOT NULL AND trim(state) != ''"
            ).fetchone()[0] or 0
        )
    finally:
        conn.close()

    size_mb = os.path.getsize(DB_PATH) / (1024.0 * 1024.0)
    print("\n=== Pan-India Seeding Summary ===", flush=True)
    for st in sorted(per_state_summary.keys()):
        s_info = per_state_summary[st]
        print(f"  {st:24s}: CMs={s_info['cms']}  MLAs={s_info['mlas']}", flush=True)
    print(f"Chief Ministers : inserted={ins_cm}, updated={upd_cm}", flush=True)
    print(f"State MLAs      : inserted={ins_mla}, updated={upd_mla}", flush=True)
    print(f"smartvoter.db   : total_rows={total_rows}, distinct_states={state_count}, file_size={size_mb:.2f} MB", flush=True)
    return {
        "cm_inserted": ins_cm,
        "cm_updated": upd_cm,
        "mla_inserted": ins_mla,
        "mla_updated": upd_mla,
        "total_rows": total_rows,
        "distinct_states": state_count,
        "size_mb": round(size_mb, 2),
    }


if __name__ == "__main__":
    run_seed()
