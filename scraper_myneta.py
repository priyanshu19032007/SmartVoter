import re
import sqlite3
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import cv2
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DB_NAME = "smartvoter.db"

try:
    from insightface.app import FaceAnalysis
    face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    face_app.prepare(ctx_id=0, det_size=(320, 320))
    HAS_FACE = True
except Exception:
    HAS_FACE = False

STATE_NORMALIZE = {
    "ANDHRA PRADESH": "Andhra Pradesh",
    "ARUNACHAL PRADESH": "Arunachal Pradesh",
    "ASSAM": "Assam",
    "BIHAR": "Bihar",
    "CHHATTISGARH": "Chhattisgarh",
    "GOA": "Goa",
    "GUJARAT": "Gujarat",
    "HARYANA": "Haryana",
    "HIMACHAL PRADESH": "Himachal Pradesh",
    "JHARKHAND": "Jharkhand",
    "KARNATAKA": "Karnataka",
    "KERALA": "Kerala",
    "MADHYA PRADESH": "Madhya Pradesh",
    "MAHARASHTRA": "Maharashtra",
    "MANIPUR": "Manipur",
    "MEGHALAYA": "Meghalaya",
    "MIZORAM": "Mizoram",
    "NAGALAND": "Nagaland",
    "ODISHA": "Odisha",
    "ORISSA": "Odisha",
    "PUNJAB": "Punjab",
    "RAJASTHAN": "Rajasthan",
    "SIKKIM": "Sikkim",
    "TAMIL NADU": "Tamil Nadu",
    "TELANGANA": "Telangana",
    "TRIPURA": "Tripura",
    "UTTAR PRADESH": "Uttar Pradesh",
    "UTTARAKHAND": "Uttarakhand",
    "WEST BENGAL": "West Bengal",
    "ANDAMAN AND NICOBAR ISLANDS": "Andaman & Nicobar Islands (UT)",
    "ANDAMAN & NICOBAR ISLANDS": "Andaman & Nicobar Islands (UT)",
    "CHANDIGARH": "Chandigarh (UT)",
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": "Dadra & Nagar Haveli and Daman & Diu (UT)",
    "DADRA & NAGAR HAVELI": "Dadra & Nagar Haveli and Daman & Diu (UT)",
    "DAMAN & DIU": "Dadra & Nagar Haveli and Daman & Diu (UT)",
    "DELHI": "Delhi (UT)",
    "NCT OF DELHI": "Delhi (UT)",
    "JAMMU AND KASHMIR": "Jammu & Kashmir (UT)",
    "JAMMU & KASHMIR": "Jammu & Kashmir (UT)",
    "LADAKH": "Ladakh (UT)",
    "LAKSHADWEEP": "Lakshadweep (UT)",
    "PUDUCHERRY": "Puducherry (UT)",
    "PONDICHERRY": "Puducherry (UT)",
}

def normalize_state(raw):
    if not raw:
        return None
    cleaned = re.sub(r"[\(\[\:\-].*$", "", raw)
    key = re.sub(r"\s+", " ", cleaned).strip().upper()
    return STATE_NORMALIZE.get(key)

def make_session():
    s = requests.Session()
    retries = Retry(total=3, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retries, pool_connections=20, pool_maxsize=20))
    s.mount("http://", HTTPAdapter(max_retries=retries, pool_connections=20, pool_maxsize=20))
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    })
    return s

PARTY_MAP = {
    "BHARATIYA JANATA PARTY": "BJP",
    "INDIAN NATIONAL CONGRESS": "INC",
    "AAM AADMI PARTY": "AAP",
    "SAMAJWADI PARTY": "SP",
    "ALL INDIA TRINAMOOL CONGRESS": "TMC",
    "SHIV SENA": "SHS",
    "SHIVSENA": "SHS",
    "SHIV SENA (UDDHAV BALASAHEB THACKERAY)": "SHS (UBT)",
    "NATIONALIST CONGRESS PARTY": "NCP",
    "NATIONALIST CONGRESS PARTY – SHARADCHANDRA PAWAR": "NCP (SP)",
    "DRAVIDA MUNNETRA KAZHAGAM": "DMK",
    "ALL INDIA ANNA DRAVIDA MUNNETRA KAZHAGAM": "AIADMK",
    "TELUGU DESAM": "TDP",
    "YSR CONGRESS PARTY": "YSRCP",
    "JANATA DAL (UNITED)": "JDU",
    "RASHTRIYA JANATA DAL": "RJD",
    "BAHUJAN SAMAJ PARTY": "BSP",
    "COMMUNIST PARTY OF INDIA (MARXIST)": "CPI(M)",
    "BIJU JANATA DAL": "BJD",
    "BHARAT RASHTRA SAMITHI": "BRS",
    "INDEPENDENT": "IND",
}

def normalize_party(raw):
    if not raw:
        return "IND"
    clean = re.sub(r"\s+", " ", raw).strip()
    upper = clean.upper()
    if upper in PARTY_MAP:
        return PARTY_MAP[upper]
    m = re.search(r"\(([A-Z0-9\-]+)\)", upper)
    if m:
        return m.group(1)
    return clean if len(clean) <= 18 else clean[:18]

INVALID_NAMES = {"candidate", "winner", "nota", "unknown", "sno", "s.no", "party", "constituency", "total"}

def is_valid_name(name):
    if not name or len(name) < 3:
        return False
    low = name.lower().strip()
    if low in INVALID_NAMES or low.startswith("neta") or low.isdigit():
        return False
    return bool(re.search(r"[a-zA-Z]{2,}", name))

def embedding_from_bytes(img_bytes):
    if not HAS_FACE or not img_bytes:
        return None
    try:
        arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        faces = face_app.get(img)
        if not faces:
            return None
        return faces[0].normed_embedding.astype(np.float32).tobytes()
    except Exception:
        return None

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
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
    c.execute("CREATE TABLE IF NOT EXISTS scraped_urls (url TEXT PRIMARY KEY)")
    # Convert any old local photos/... paths to direct MyNeta CDN URLs
    rows = c.execute("SELECT id, photo_path FROM politicians WHERE photo_path LIKE 'photos/%'").fetchall()
    for rid, ppath in rows:
        fname = ppath.split("/")[-1]
        if fname.startswith("seed_"):
            c.execute("UPDATE politicians SET photo_path = NULL WHERE id = ?", (rid,))
        else:
            c.execute("UPDATE politicians SET photo_path = ? WHERE id = ?", (f"https://myneta.info/images_candidate/{fname}", rid))
    conn.commit()
    return conn

VIP_CONST_STATE = {
    "VARANASI": "Uttar Pradesh", "GANDHINAGAR": "Gujarat", "RAE BARELI": "Uttar Pradesh",
    "WAYANAD": "Kerala", "AMETHI": "Uttar Pradesh", "LUCKNOW": "Uttar Pradesh",
    "NAGPUR": "Maharashtra", "BARAMATI": "Maharashtra", "NEW DELHI": "Delhi (UT)",
    "NORTH EAST DELHI": "Delhi (UT)", "PATNA SAHIB": "Bihar", "HYDERABAD": "Telangana",
    "KANNAUJ": "Uttar Pradesh", "MAINPURI": "Uttar Pradesh", "DIAMOND HARBOUR": "West Bengal",
    "MUMBAI NORTH": "Maharashtra", "MUMBAI SOUTH": "Maharashtra", "THANE": "Maharashtra",
    "PUNE": "Maharashtra", "BENGALURU SOUTH": "Karnataka", "CHENNAI CENTRAL": "Tamil Nadu",
    "THIRUVANANTHAPURAM": "Kerala", "VIDISHA": "Madhya Pradesh", "GUNA": "Madhya Pradesh",
    "KOTA": "Rajasthan", "BEGUSARAI": "Bihar", "HAJIPUR": "Bihar",
    "GORAKHPUR": "Uttar Pradesh", "MATHURA": "Uttar Pradesh", "MEERUT": "Uttar Pradesh",
    "FAIZABAD": "Uttar Pradesh", "MANDI": "Himachal Pradesh", "GURDASPUR": "Punjab",
}

ELECTIONS = [
    ("unioncouncil2024", "Union Cabinet", "Delhi (UT)"),
    ("unioncouncil2019", "Union Cabinet", "Delhi (UT)"),
    ("LokSabha2024", "Lok Sabha", None),
    ("rajsab09aff", "Rajya Sabha", None),
    ("LokSabha2019", "Lok Sabha (2019)", None),
    ("Maharashtra2024", "Vidhan Sabha", "Maharashtra"),
    ("Delhi2025", "Vidhan Sabha", "Delhi (UT)"),
    ("UttarPradesh2022", "Vidhan Sabha", "Uttar Pradesh"),
    ("Haryana2024", "Vidhan Sabha", "Haryana"),
    ("Jharkhand2024", "Vidhan Sabha", "Jharkhand"),
    ("JammuAndKashmir2024", "Vidhan Sabha", "Jammu & Kashmir (UT)"),
    ("AndhraPradesh2024", "Vidhan Sabha", "Andhra Pradesh"),
    ("Odisha2024", "Vidhan Sabha", "Odisha"),
    ("Karnataka2023", "Vidhan Sabha", "Karnataka"),
    ("MadhyaPradesh2023", "Vidhan Sabha", "Madhya Pradesh"),
    ("Rajasthan2023", "Vidhan Sabha", "Rajasthan"),
    ("Telangana2023", "Vidhan Sabha", "Telangana"),
    ("Chhattisgarh2023", "Vidhan Sabha", "Chhattisgarh"),
    ("Gujarat2022", "Vidhan Sabha", "Gujarat"),
    ("Bihar2020", "Vidhan Sabha", "Bihar"),
    ("WestBengal2021", "Vidhan Sabha", "West Bengal"),
    ("TamilNadu2021", "Vidhan Sabha", "Tamil Nadu"),
    ("Kerala2021", "Vidhan Sabha", "Kerala"),
    ("Assam2021", "Vidhan Sabha", "Assam"),
    ("Punjab2022", "Vidhan Sabha", "Punjab"),
    ("HimachalPradesh2022", "Vidhan Sabha", "Himachal Pradesh"),
    ("Uttarakhand2022", "Vidhan Sabha", "Uttarakhand"),
    ("Goa2022", "Vidhan Sabha", "Goa"),
    ("Manipur2022", "Vidhan Sabha", "Manipur"),
    ("Tripura2023", "Vidhan Sabha", "Tripura"),
    ("Meghalaya2023", "Vidhan Sabha", "Meghalaya"),
    ("Nagaland2023", "Vidhan Sabha", "Nagaland"),
    ("Mizoram2023", "Vidhan Sabha", "Mizoram"),
    ("ArunachalPradesh2024", "Vidhan Sabha", "Arunachal Pradesh"),
    ("Sikkim2024", "Vidhan Sabha", "Sikkim"),
    ("Puducherry2021", "Vidhan Sabha", "Puducherry (UT)"),
]

def scrape_candidate_detail(session, url):
    """Fetch remote image URL and compute face embedding in RAM without saving anything to disk."""
    try:
        r = session.get(url, timeout=15)
        if r.status_code != 200:
            return None, None
        soup = BeautifulSoup(r.text, "html.parser")
        img_url = None
        for img in soup.find_all("img"):
            src = img.get("src", "")
            if "images_candidate" in src or "candidate" in src.lower():
                if not src.lower().endswith(("noimage.jpg", "blank.jpg", "placeholder.png")):
                    img_url = urllib.parse.urljoin(url, src)
                    break
        if not img_url:
            return None, None
        ir = session.get(img_url, timeout=12)
        emb = embedding_from_bytes(ir.content) if (ir.status_code == 200 and len(ir.content) > 1500) else None
        return img_url, emb
    except Exception:
        return None, None

def detect_state_from_page(csoup):
    for el in csoup.find_all(["a", "h2", "h3", "h4", "b", "strong"]):
        txt = el.get_text(" ", strip=True)
        if len(txt) < 55:
            norm = normalize_state(txt)
            if norm:
                return norm
    return None

def extract_assets_and_liabilities(cols):
    rs_cols = [col.split("~")[0].strip() for col in cols if "Rs" in col or "Nil" in col]
    assets = rs_cols[0] if len(rs_cols) > 0 else "Nil"
    liabilities = rs_cols[1] if len(rs_cols) > 1 else "Nil"
    return assets, liabilities

def parse_candidates_from_soup(csoup, page_url, house, const_name, fallback_state):
    resolved_state = fallback_state or detect_state_from_page(csoup) or "Delhi (UT)"
    records = []
    for row in csoup.find_all("tr"):
        cols = [re.sub(r"\s+", " ", td.get_text()).strip() for td in row.find_all("td")]
        if len(cols) < 5:
            continue
        cand_link = row.find("a", href=re.compile(r"candidate\.php\?candidate_id="))
        if not cand_link:
            continue
        name = re.sub(r"\s+", " ", cand_link.get_text()).strip()
        if not is_valid_name(name):
            continue

        row_state = resolved_state
        for col in cols:
            st_check = normalize_state(col)
            if st_check:
                row_state = st_check
                break

        party = normalize_party(cols[2] if len(cols) > 2 else "IND")
        cases_str = re.sub(r"[^\d]", "", cols[3]) if len(cols) > 3 else "0"
        criminal_cases = int(cases_str) if cases_str else 0
        education = cols[4] if len(cols) > 4 else "N/A"
        assets, liabilities = extract_assets_and_liabilities(cols[5:])
        detail_url = urllib.parse.urljoin(page_url, cand_link["href"])

        records.append({
            "name": name,
            "party": party,
            "house": house,
            "constituency": const_name,
            "state": row_state,
            "criminal_cases": criminal_cases,
            "assets": assets,
            "liabilities": liabilities,
            "education": education,
            "detail_url": detail_url,
        })
    return records

def extract_links(soup, base_url, slug, fixed_state):
    if slug.startswith("unioncouncil"):
        links = [(base_url, "Union Council", "Delhi (UT)")]
        seen = {base_url}
        for a in soup.find_all("a", href=True):
            if "state_id=" in a["href"]:
                full = urllib.parse.urljoin(base_url, a["href"])
                if full not in seen:
                    seen.add(full)
                    links.append((full, a.get_text(strip=True) or "Union Council", "Delhi (UT)"))
        return links

    results = []
    seen = set()
    current_state = fixed_state
    for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "th", "td", "b", "strong", "button", "option", "span", "p", "div", "a"]):
        if el.name != "a":
            if not fixed_state:
                txt = el.get_text(" ", strip=True)
                if len(txt) < 60:
                    norm = normalize_state(txt)
                    if norm:
                        current_state = norm
        else:
            href = el.get("href", "")
            if any(k in href for k in ("action=show_constituency", "constituency_id=", "state_id=")):
                full = urllib.parse.urljoin(base_url, href)
                if full not in seen:
                    seen.add(full)
                    label = re.sub(r"\s+", " ", el.get_text()).strip()
                    if slug == "rajsab09aff":
                        st = normalize_state(label) or current_state
                        results.append((full, "Rajya Sabha", st))
                    else:
                        st = VIP_CONST_STATE.get(label.upper()) or current_state
                        results.append((full, label or "General", st))
    results.sort(key=lambda item: (0 if item[1].upper() == "VARANASI" else (1 if item[1].upper() in VIP_CONST_STATE else 2)))
    return results

def fetch_one_page(task):
    c_url, const_name, state_name, house = task
    session = make_session()
    try:
        cr = session.get(c_url, timeout=15)
        if cr.status_code != 200:
            return c_url, []
        csoup = BeautifulSoup(cr.text, "html.parser")
        recs = parse_candidates_from_soup(csoup, c_url, house, const_name, state_name)
        for r in recs:
            img_url, emb = scrape_candidate_detail(session, r["detail_url"])
            r["photo_path"] = img_url
            r["embedding"] = emb
        return c_url, recs
    except Exception:
        return c_url, []

def run_scraper():
    conn = init_db()
    c = conn.cursor()
    session = make_session()
    inserted = 0

    for slug, house, fixed_state in ELECTIONS:
        base_url = f"https://www.myneta.info/{slug}/"
        print(f"\n[*] Fetching {slug} ({house})...")
        try:
            res = session.get(base_url, timeout=20)
            if res.status_code != 200:
                print(f"  [!] HTTP {res.status_code} for {base_url}")
                continue
        except Exception as e:
            print(f"  [!] Failed {base_url}: {e}")
            continue

        soup = BeautifulSoup(res.text, "html.parser")
        links = extract_links(soup, base_url, slug, fixed_state)
        pending = [
            (u, cname, st, house)
            for (u, cname, st) in links
            if not c.execute("SELECT 1 FROM scraped_urls WHERE url=?", (u,)).fetchone()
        ]
        print(f"  [+] {len(pending)} pending pages in {slug} (cloud-URL mode, 8 workers)")

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(fetch_one_page, task): task for task in pending}
            for fut in as_completed(futures):
                c_url, recs = fut.result()
                for r in recs:
                    dup = c.execute(
                        "SELECT id FROM politicians WHERE lower(name)=lower(?) AND lower(constituency)=lower(?) AND house=?",
                        (r["name"], r["constituency"], r["house"]),
                    ).fetchone()
                    if dup:
                        continue
                    c.execute("""
                        INSERT INTO politicians (name, party, house, constituency, state, criminal_cases, assets, liabilities, education, photo_path, embedding, source_url)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        r["name"], r["party"], r["house"], r["constituency"], r["state"],
                        r["criminal_cases"], r["assets"], r["liabilities"], r["education"],
                        r["photo_path"], r["embedding"], r["detail_url"]
                    ))
                    inserted += 1
                c.execute("INSERT OR IGNORE INTO scraped_urls (url) VALUES (?)", (c_url,))
                conn.commit()
                if inserted % 30 == 0 and inserted > 0:
                    total_now = c.execute("SELECT COUNT(*) FROM politicians").fetchone()[0]
                    print(f"    -> +{inserted} new | Total verified leaders in DB: {total_now}")

    total = c.execute("SELECT COUNT(*) FROM politicians").fetchone()[0]
    print(f"\n[DONE] Newly inserted: {inserted} | Total clean leaders in DB: {total}")
    conn.close()

if __name__ == "__main__":
    run_scraper()