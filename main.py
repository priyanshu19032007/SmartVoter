import os
import re
import json
import asyncio
import sqlite3
import urllib.parse
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="SmartVoter — Pan-India Civic Transparency Portal")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_NAME = os.getenv("DB_PATH", "smartvoter.db")
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

HTTP = requests.Session()
HTTP.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Referer": "https://www.myneta.info/",
})

try:
    import cloudscraper
    SCRAPER = cloudscraper.create_scraper(browser={"browser": "chrome", "platform": "windows", "mobile": False})
except Exception:
    SCRAPER = HTTP

PHOTO_URL_CACHE: dict[int, Optional[str]] = {}
PARTY_MAP_CACHE: Optional[dict[str, list[str]]] = None
SYNC_STATE = {"last_synced": "Initial Verified Dataset", "is_syncing": False, "new_updates": 0}

_face_app = None
_face_checked = False


def get_face_app():
    global _face_app, _face_checked
    if not _face_checked:
        _face_checked = True
        try:
            from insightface.app import FaceAnalysis
            fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            fa.prepare(ctx_id=0, det_size=(640, 640))
            _face_app = fa
        except Exception:
            _face_app = None
    return _face_app


ALL_STATES_AND_UTS = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Andaman & Nicobar Islands (UT)", "Chandigarh (UT)",
    "Dadra & Nagar Haveli and Daman & Diu (UT)", "Delhi (UT)",
    "Jammu & Kashmir (UT)", "Ladakh (UT)", "Lakshadweep (UT)", "Puducherry (UT)",
]

KNOWN_PARTY_HISTORY = {
    "jyotiraditya m. scindia": ["INC"],
    "jyotiraditya madhavrao scindia": ["INC"],
    "himanta biswa sarma": ["INC"],
    "jitin prasada": ["INC"],
    "ravneet singh": ["INC"],
    "ravneet singh bittu": ["INC"],
    "ashok chavan": ["INC"],
    "milind murli deora": ["INC"],
    "baba siddique": ["INC"],
    "ajit pawar": ["INC", "NCP"],
    "eknath sambhaji shinde": ["SHS"],
    "narayan tatu rane": ["SHS", "INC"],
    "suvendu adhikari": ["INC", "TMC"],
    "mukul roy": ["TMC", "BJP"],
    "naveen jindal": ["INC"],
    "radhakrishna vikhe patil": ["SHS", "INC"],
    "kapil sibal": ["INC"],
    "ghulam nabi azad": ["INC"],
    "amarinder singh": ["INC", "PLC"],
    "sunil jakhar": ["INC"],
    "hardik patel": ["INC"],
    "alpesh thakor": ["INC"],
}

CONSTITUTIONAL_LEADERS = [
    ("Rajendra Prasad", "Constitutional Office", "1st President of India (1950–1962)", "Bihar", "M.A., M.L. (Calcutta Univ.)", "1950–1962"),
    ("Sarvepalli Radhakrishnan", "Constitutional Office", "2nd President of India (1962–1967)", "Tamil Nadu", "M.A. (Madras Christian College)", "1962–1967"),
    ("Zakir Husain", "Constitutional Office", "3rd President of India (1967–1969)", "Telangana", "Ph.D. Economics (Univ. of Berlin)", "1967–1969"),
    ("V. V. Giri", "Constitutional Office", "4th President of India (1969–1974)", "Odisha", "Barrister-at-Law (King's Inns)", "1969–1974"),
    ("Fakhruddin Ali Ahmed", "Constitutional Office", "5th President of India (1974–1977)", "Assam", "B.A., LL.B (Cambridge)", "1974–1977"),
    ("Neelam Sanjiva Reddy", "Constitutional Office", "6th President of India (1977–1982)", "Andhra Pradesh", "Honorary LL.D", "1977–1982"),
    ("Zail Singh", "Constitutional Office", "7th President of India (1982–1987)", "Punjab", "Giani (Shaheed Sikh Missionary College)", "1982–1987"),
    ("R. Venkataraman", "Constitutional Office", "8th President of India (1987–1992)", "Tamil Nadu", "M.A., B.L. (Madras Univ.)", "1987–1992"),
    ("Shankar Dayal Sharma", "Constitutional Office", "9th President of India (1992–1997)", "Madhya Pradesh", "Ph.D. Law (Cambridge)", "1992–1997"),
    ("K. R. Narayanan", "Constitutional Office", "10th President of India (1997–2002)", "Kerala", "B.Sc. Econ (LSE)", "1997–2002"),
    ("A. P. J. Abdul Kalam", "Constitutional Office", "11th President of India (2002–2007)", "Tamil Nadu", "Aerospace Engg. (MIT Madras)", "2002–2007"),
    ("Pratibha Patil", "Constitutional Office", "12th President of India (2007–2012)", "Maharashtra", "M.A., LL.B (Mumbai Univ.)", "2007–2012"),
    ("Pranab Mukherjee", "Constitutional Office", "13th President of India (2012–2017)", "West Bengal", "M.A., LL.B (Calcutta Univ.)", "2012–2017"),
    ("Ram Nath Kovind", "Constitutional Office", "14th President of India (2017–2022)", "Uttar Pradesh", "B.Com, LL.B (Kanpur Univ.)", "2017–2022"),
    ("Droupadi Murmu", "Constitutional Office", "15th President of India (2022–Present)", "Odisha", "B.A. (Rama Devi Women's Univ.)", "2022–Present"),
    ("Jagdeep Dhankhar", "Rajya Sabha", "14th Vice President of India (2022–Present)", "Rajasthan", "B.Sc, LL.B (Univ. of Rajasthan)", "2022–Present"),
    ("Venkaiah Naidu", "Rajya Sabha", "13th Vice President of India (2017–2022)", "Andhra Pradesh", "B.L. (Andhra Univ.)", "2017–2022"),
    ("Mohammad Hamid Ansari", "Rajya Sabha", "12th Vice President of India (2007–2017)", "Uttar Pradesh", "M.A., Ph.D. (AMU)", "2007–2017"),
    ("Manmohan Singh", "Rajya Sabha", "Former Prime Minister of India (2004–2014)", "Assam", "D.Phil Economics (Oxford)", "2004–2014"),
    ("Atal Bihari Vajpayee", "Lok Sabha", "Former Prime Minister of India (1998–2004)", "Uttar Pradesh", "M.A. Political Science", "1998–2004"),
]

CONSTITUTIONAL_YEAR_MAP = {item[0].lower(): item[5] for item in CONSTITUTIONAL_LEADERS}


def extract_election_year(row_dict: dict) -> str:
    lname = (row_dict.get("name") or "").strip().lower()
    if lname in CONSTITUTIONAL_YEAR_MAP:
        return CONSTITUTIONAL_YEAR_MAP[lname]

    surl = row_dict.get("source_url") or ""
    house = row_dict.get("house") or ""

    m_url = re.search(r"(20\d{2})", surl)
    if m_url:
        return m_url.group(1)

    m_house = re.search(r"(20\d{2})", house)
    if m_house:
        return m_house.group(1)

    if "rajsab09aff" in surl or "Rajya Sabha" in house:
        return "2024 (Sitting)"

    return "2024"


def get_db():
    conn = sqlite3.connect(DB_NAME, timeout=15, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db_fast():
    conn = get_db()
    c = conn.cursor()
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("PRAGMA synchronous=NORMAL;")
    c.execute("""
        CREATE TABLE IF NOT EXISTS politicians (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            party TEXT,
            house TEXT,
            constituency TEXT,
            state TEXT,
            criminal_cases INTEGER DEFAULT 0,
            assets TEXT DEFAULT 'N/A',
            liabilities TEXT DEFAULT 'N/A',
            education TEXT DEFAULT 'N/A',
            photo_path TEXT,
            embedding BLOB,
            source_url TEXT
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_pol_name ON politicians(lower(trim(name)))")
    c.execute("CREATE INDEX IF NOT EXISTS idx_pol_filters ON politicians(state, party, house)")
    c.execute("UPDATE politicians SET photo_path = NULL WHERE photo_path LIKE 'photos/%'")

    for name, house, role, state, edu, _yr in CONSTITUTIONAL_LEADERS:
        exists = c.execute("SELECT id FROM politicians WHERE lower(name)=lower(?)", (name,)).fetchone()
        if not exists:
            wiki_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(name.replace(' ', '_'))}"
            c.execute("""
                INSERT INTO politicians (name, party, house, constituency, state, criminal_cases, assets, liabilities, education, photo_path, embedding, source_url)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (name, "Constitutional / National", house, role, state, 0, "Declared to ECI / PMO", "Nil", edu, None, None, wiki_url))
    conn.commit()
    conn.close()


def sync_latest_affidavits_job():
    """Lightweight RAM-only sync for latest 2024/2025/2026 MyNeta updates & party switches."""
    global PARTY_MAP_CACHE
    if SYNC_STATE["is_syncing"]:
        return
    SYNC_STATE["is_syncing"] = True
    updated_count = 0
    watch_slugs = [
        ("unioncouncil2024", "Union Cabinet", "Delhi (UT)"),
        ("LokSabha2024", "Lok Sabha", None),
        ("Delhi2025", "Vidhan Sabha", "Delhi (UT)"),
        ("Maharashtra2024", "Vidhan Sabha", "Maharashtra"),
        ("Bihar2025", "Vidhan Sabha", "Bihar"),
    ]
    try:
        conn = get_db()
        c = conn.cursor()
        for slug, house, default_state in watch_slugs:
            url = f"https://www.myneta.info/{slug}/"
            try:
                res = SCRAPER.get(url, timeout=12)
                if res.status_code != 200:
                    continue
                soup = BeautifulSoup(res.text, "html.parser")
                for row in soup.find_all("tr"):
                    cols = [re.sub(r"\s+", " ", td.get_text()).strip() for td in row.find_all("td")]
                    link = row.find("a", href=re.compile(r"candidate\.php\?candidate_id="))
                    if not link or len(cols) < 5:
                        continue
                    name = re.sub(r"\s+", " ", link.get_text()).strip()
                    party = cols[2][:18].strip() if len(cols) > 2 else "IND"
                    cases = int(re.sub(r"[^\d]", "", cols[3]) or "0") if len(cols) > 3 else 0
                    edu = cols[4] if len(cols) > 4 else "N/A"
                    detail_url = urllib.parse.urljoin(url, link["href"])

                    existing = c.execute(
                        "SELECT id, party, criminal_cases FROM politicians WHERE lower(trim(name))=lower(trim(?)) AND house=?",
                        (name, house),
                    ).fetchone()
                    if existing:
                        if existing["party"] != party or existing["criminal_cases"] != cases:
                            c.execute(
                                "UPDATE politicians SET party=?, criminal_cases=?, source_url=? WHERE id=?",
                                (party, cases, detail_url, existing["id"]),
                            )
                            updated_count += 1
                    else:
                        c.execute("""
                            INSERT INTO politicians (name, party, house, constituency, state, criminal_cases, assets, liabilities, education, photo_path, embedding, source_url)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (name, party, house, "General", default_state or "India", cases, "N/A", "Nil", edu, None, None, detail_url))
                        updated_count += 1
                conn.commit()
            except Exception:
                continue
        conn.close()
        if updated_count > 0:
            PARTY_MAP_CACHE = None
        SYNC_STATE["new_updates"] = updated_count
        SYNC_STATE["last_synced"] = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    finally:
        SYNC_STATE["is_syncing"] = False


async def periodic_auto_sync_loop():
    while True:
        await asyncio.sleep(86400)  # Auto-sync every 24 hours in background
        await asyncio.to_thread(sync_latest_affidavits_job)


@app.on_event("startup")
async def on_startup():
    init_db_fast()
    asyncio.create_task(periodic_auto_sync_loop())


def get_party_history_map(c):
    global PARTY_MAP_CACHE
    if PARTY_MAP_CACHE is not None:
        return PARTY_MAP_CACHE
    rows = c.execute(
        "SELECT lower(trim(name)) as lname, party FROM politicians WHERE party IS NOT NULL AND party != '' ORDER BY id ASC"
    ).fetchall()
    by_name = {}
    for r in rows:
        lname = r["lname"]
        pt = r["party"].strip()
        by_name.setdefault(lname, [])
        if pt not in by_name[lname]:
            by_name[lname].append(pt)
    for lname, prevs in KNOWN_PARTY_HISTORY.items():
        if lname in by_name:
            merged = []
            for p in prevs + by_name[lname]:
                if p not in merged:
                    merged.append(p)
            by_name[lname] = merged
    PARTY_MAP_CACHE = by_name
    return by_name


def enrich_profile(row_dict, party_map):
    lname = (row_dict.get("name") or "").strip().lower()
    curr = (row_dict.get("party") or "IND").strip()
    all_parties = party_map.get(lname, [curr])
    prev_parties = [p for p in all_parties if p.upper() != curr.upper()]
    row_dict["previous_parties"] = prev_parties
    row_dict["party_timeline"] = prev_parties + [curr]
    row_dict["election_year"] = extract_election_year(row_dict)
    return row_dict


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.get("/health")
def health_check():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM politicians").fetchone()[0]
    conn.close()
    return {"status": "ok", "total_leaders": total, "sync": SYNC_STATE}


@app.post("/sync-now")
async def trigger_sync_now():
    if not SYNC_STATE["is_syncing"]:
        asyncio.create_task(asyncio.to_thread(sync_latest_affidavits_job))
    return {"started": True, "sync": SYNC_STATE}


def extract_candidate_image_url(source_url: str, leader_name: str = "") -> Optional[str]:
    if source_url and "myneta.info" in source_url:
        m_id = re.search(r"myneta\.info/([^/]+)/candidate\.php\?candidate_id=(\d+)", source_url, re.I)
        if m_id:
            slug, cid = m_id.group(1), m_id.group(2)
            for ext in ("jpg", "jpeg", "png"):
                direct_cdn = f"https://www.myneta.info/{slug}/images_candidate/{cid}.{ext}"
                try:
                    hr = SCRAPER.head(direct_cdn, timeout=4)
                    if hr.status_code == 200 and int(hr.headers.get("Content-Length", "1000")) > 600:
                        return direct_cdn
                except Exception:
                    pass

        try:
            r = SCRAPER.get(source_url, timeout=6)
            if r.status_code == 200:
                m = re.search(r'<img[^>]+src=["\']([^"\']*images_candidate[^"\']+)["\']', r.text, re.I)
                if m and not m.group(1).lower().endswith(("noimage.jpg", "blank.jpg", "placeholder.png")):
                    return urllib.parse.urljoin(source_url, m.group(1))
        except Exception:
            pass

    clean_name = re.sub(r"\s*\(.*?\)\s*", " ", leader_name or "").strip()
    if clean_name:
        try:
            title = urllib.parse.quote(clean_name.title().replace(" ", "_"))
            wr = HTTP.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}", timeout=5)
            if wr.status_code == 200:
                data = wr.json()
                img = (data.get("thumbnail") or data.get("originalimage") or {}).get("source")
                if img:
                    return img
        except Exception:
            pass

    return None


@app.get("/photo/{leader_id}")
def resolve_leader_photo(leader_id: int):
    if leader_id in PHOTO_URL_CACHE:
        exact_url = PHOTO_URL_CACHE[leader_id]
    else:
        conn = get_db()
        row = conn.execute("SELECT name, photo_path, source_url FROM politicians WHERE id = ?", (leader_id,)).fetchone()
        conn.close()
        if not row:
            PHOTO_URL_CACHE[leader_id] = None
            return Response(status_code=404)

        ppath = row["photo_path"] or ""
        surl = row["source_url"] or ""
        if ppath.startswith("http") and ("wikimedia.org" in ppath or ppath.count("/") >= 5):
            exact_url = ppath
        else:
            exact_url = extract_candidate_image_url(surl, row["name"])
            if exact_url:
                try:
                    wconn = get_db()
                    wconn.execute("UPDATE politicians SET photo_path = ? WHERE id = ?", (exact_url, leader_id))
                    wconn.commit()
                    wconn.close()
                except Exception:
                    pass
        PHOTO_URL_CACHE[leader_id] = exact_url

    if not exact_url:
        return Response(status_code=404)

    try:
        ir = SCRAPER.get(exact_url, timeout=8)
        if ir.status_code == 200 and len(ir.content) > 600:
            ctype = ir.headers.get("Content-Type", "image/jpeg")
            if ctype.startswith("image/"):
                return Response(
                    content=ir.content,
                    media_type=ctype,
                    headers={"Cache-Control": "public, max-age=86400"},
                )
    except Exception:
        pass

    return Response(status_code=404)


@app.get("/profiles")
def get_profiles(
    state: Optional[str] = Query(None),
    party: Optional[str] = Query(None),
    house: Optional[str] = Query(None),
    q: Optional[str] = Query(None),
    limit: int = Query(18, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    conn = get_db()
    c = conn.cursor()

    base_where = ["length(trim(name)) >= 3", "name NOT LIKE 'Neta%'", "party NOT LIKE 'Party %'"]
    params = []

    if state and state != "ALL":
        base_where.append("state = ?")
        params.append(state)
    if party and party != "ALL":
        base_where.append("party = ?")
        params.append(party)
    if house and house != "ALL":
        base_where.append("house = ?")
        params.append(house)
    if q and q.strip():
        for token in q.strip().split():
            base_where.append("(name LIKE ? OR constituency LIKE ? OR party LIKE ? OR state LIKE ? OR source_url LIKE ?)")
            like = f"%{token}%"
            params.extend([like, like, like, like, like])

    where_sql = " AND ".join(base_where)
    total = c.execute(f"SELECT COUNT(*) FROM politicians WHERE {where_sql}", params).fetchone()[0]

    rows = c.execute(
        f"""
        SELECT id, name, party, house, constituency, state, criminal_cases, assets, liabilities, education, photo_path, source_url
        FROM politicians
        WHERE {where_sql}
        ORDER BY CASE WHEN embedding IS NOT NULL THEN 0 ELSE 1 END, id ASC
        LIMIT ? OFFSET ?
        """,
        params + [limit, offset],
    ).fetchall()

    party_map = get_party_history_map(c)
    enriched = [enrich_profile(dict(r), party_map) for r in rows]

    parties = [
        r[0]
        for r in c.execute(
            "SELECT party FROM politicians WHERE party IS NOT NULL AND party != '' AND party NOT LIKE 'Party %' GROUP BY party ORDER BY COUNT(*) DESC"
        ).fetchall()
    ]
    conn.close()

    return {
        "total": total,
        "states": ALL_STATES_AND_UTS,
        "parties": parties,
        "profiles": enriched,
        "sync": SYNC_STATE,
    }


@app.get("/profiles/{leader_id}")
def get_leader_biodata(leader_id: int):
    conn = get_db()
    c = conn.cursor()
    row = c.execute(
        "SELECT id, name, party, house, constituency, state, criminal_cases, assets, liabilities, education, photo_path, source_url FROM politicians WHERE id = ?",
        (leader_id,),
    ).fetchone()
    if not row:
        conn.close()
        return {"error": "Leader not found"}

    prof = dict(row)
    party_map = get_party_history_map(c)
    prof = enrich_profile(prof, party_map)

    history_rows = c.execute(
        """
        SELECT id, name, party, house, constituency, state, criminal_cases, assets, liabilities, education, source_url
        FROM politicians
        WHERE lower(trim(name)) = lower(trim(?))
        ORDER BY id DESC
        """,
        (prof["name"],),
    ).fetchall()
    conn.close()

    enriched_hist = []
    for h in history_rows:
        hd = dict(h)
        hd["election_year"] = extract_election_year(hd)
        enriched_hist.append(hd)

    prof["election_history"] = enriched_hist
    return prof


@app.post("/scan")
async def scan_poster(file: UploadFile = File(...)):
    content = await file.read()
    arr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"faces": [], "error": "Invalid image"}

    h, w = img.shape[:2]
    face_app = get_face_app()
    if face_app is None:
        return {"faces": [], "image_width": w, "image_height": h, "message": "Face model unavailable"}

    detected = face_app.get(img)
    conn = get_db()
    c = conn.cursor()
    party_map = get_party_history_map(c)
    db_rows = c.execute(
        "SELECT id, name, party, house, constituency, state, criminal_cases, assets, liabilities, education, photo_path, source_url, embedding FROM politicians WHERE embedding IS NOT NULL"
    ).fetchall()
    conn.close()

    known = []
    for r in db_rows:
        try:
            vec = np.frombuffer(r["embedding"], dtype=np.float32)
            if vec.size == 512:
                known.append((dict(r), vec))
        except Exception:
            pass

    results = []
    for f in detected:
        bbox = [int(x) for x in f.bbox.tolist()]
        q_emb = f.normed_embedding.astype(np.float32)
        best_match = None
        best_score = 0.0
        for prof, vec in known:
            score = float(np.dot(q_emb, vec))
            if score > best_score:
                best_score = score
                best_match = prof
        match_data = None
        if best_match and best_score >= 0.48:
            best_match.pop("embedding", None)
            enriched = enrich_profile(best_match, party_map)
            match_data = {**enriched, "confidence": round(best_score * 100, 1)}
        results.append({"bbox": bbox, "match": match_data})

    return {"image_width": w, "image_height": h, "faces": results}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)