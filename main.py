import json
import os
import sqlite3
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "index.html")
DB_PATH = os.environ.get("SMARTVOTER_DB", os.path.join(BASE_DIR, "smartvoter.db"))
LOCAL_PHOTOS_DIR = os.environ.get("LOCAL_PHOTOS_DIR", os.path.join(BASE_DIR, "local_photos"))
os.makedirs(LOCAL_PHOTOS_DIR, exist_ok=True)

app = FastAPI(title="SmartVoter")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_local_candidate_schema():
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                constituency TEXT NOT NULL,
                state TEXT NOT NULL,
                house TEXT DEFAULT 'Municipal Ward',
                party TEXT DEFAULT 'Independent (IND)',
                previous_parties TEXT DEFAULT '[]',
                party_timeline TEXT DEFAULT '[]',
                election_history TEXT DEFAULT '[]',
                election_year TEXT DEFAULT '2026',
                assets TEXT DEFAULT 'Not Declared',
                liabilities TEXT DEFAULT 'Nil',
                criminal_cases INTEGER DEFAULT 0,
                education TEXT DEFAULT 'Not Specified',
                source_url TEXT DEFAULT '',
                is_local INTEGER DEFAULT 0,
                local_area TEXT DEFAULT '',
                photo_blob BLOB,
                photo_mime TEXT DEFAULT 'image/jpeg'
            )
            """
        )
        cur.execute("PRAGMA table_info(profiles)")
        existing_cols = {row["name"] for row in cur.fetchall()}

        optional_columns = {
            "is_local": "INTEGER DEFAULT 0",
            "local_area": "TEXT DEFAULT ''",
            "photo_blob": "BLOB",
            "photo_mime": "TEXT DEFAULT 'image/jpeg'",
        }
        for col_name, col_def in optional_columns.items():
            if col_name not in existing_cols:
                cur.execute(f"ALTER TABLE profiles ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()


@app.on_event("startup")
def on_startup():
    try:
        ensure_local_candidate_schema()
    except Exception:
        pass


@app.get("/")
def serve_home():
    if os.path.exists(INDEX_PATH):
        return FileResponse(INDEX_PATH)
    raise HTTPException(status_code=404, detail="index.html not found")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/profiles/local")
async def create_local_candidate(
    name: str = Form(...),
    constituency: str = Form(...),
    state: str = Form(...),
    house: str = Form("Municipal Ward"),
    party: str = Form("Independent (IND)"),
    previous_parties: str = Form(""),
    election_year: str = Form("2026"),
    assets: str = Form("Not Declared"),
    liabilities: str = Form("Nil"),
    criminal_cases: int = Form(0),
    education: str = Form("Not Specified"),
    source_url: str = Form(""),
    local_area: str = Form(""),
    photo: Optional[UploadFile] = File(None),
):
    clean_name = (name or "").strip()
    clean_const = (constituency or "").strip()
    clean_state = (state or "").strip()
    if not clean_name or not clean_const or not clean_state:
        raise HTTPException(
            status_code=400,
            detail="Name, ward/constituency, and state are required.",
        )

    ensure_local_candidate_schema()

    prev_list = [p.strip() for p in (previous_parties or "").split(",") if p.strip()]
    curr_party = (party or "Independent (IND)").strip()
    yr = (election_year or "2026").strip()
    house_clean = (house or "Municipal Ward").strip()
    area_clean = (local_area or clean_const).strip()
    cases_int = max(0, int(criminal_cases or 0))

    photo_bytes: Optional[bytes] = None
    photo_mime = "image/jpeg"
    if photo and photo.filename:
        raw = await photo.read()
        if raw:
            if len(raw) > 5 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="Photo size must be under 5 MB.")
            photo_bytes = raw
            if photo.content_type in ("image/jpeg", "image/png", "image/webp"):
                photo_mime = photo.content_type

    timeline = [*prev_list, curr_party]
    history_entry = {
        "election_year": yr,
        "house": house_clean,
        "constituency": clean_const,
        "state": clean_state,
        "party": curr_party,
        "assets": (assets or "Not Declared").strip(),
        "criminal_cases": cases_int,
    }

    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(profiles)")
        cols = {r["name"] for r in cur.fetchall()}

        payload = {
            "name": clean_name,
            "constituency": clean_const,
            "state": clean_state,
            "house": house_clean,
            "party": curr_party,
            "previous_parties": json.dumps(prev_list),
            "party_timeline": json.dumps(timeline),
            "election_history": json.dumps([history_entry]),
            "election_year": yr,
            "assets": (assets or "Not Declared").strip(),
            "liabilities": (liabilities or "Nil").strip(),
            "criminal_cases": cases_int,
            "education": (education or "Not Specified").strip(),
            "source_url": (source_url or "").strip(),
            "is_local": 1,
            "local_area": area_clean,
            "photo_blob": photo_bytes,
            "photo_mime": photo_mime,
        }

        usable_cols = [c for c in payload.keys() if c in cols]
        placeholders = ", ".join(["?"] * len(usable_cols))
        col_sql = ", ".join(usable_cols)
        values = [payload[c] for c in usable_cols]

        cur.execute(f"INSERT INTO profiles ({col_sql}) VALUES ({placeholders})", values)
        new_id = cur.lastrowid
        conn.commit()

        if photo_bytes:
            ext = ".png" if "png" in photo_mime else (".webp" if "webp" in photo_mime else ".jpg")
            file_path = os.path.join(LOCAL_PHOTOS_DIR, f"local_{new_id}{ext}")
            with open(file_path, "wb") as f:
                f.write(photo_bytes)

        return JSONResponse(
            status_code=201,
            content={
                "status": "created",
                "profile": {
                    "id": new_id,
                    "name": clean_name,
                    "constituency": clean_const,
                    "state": clean_state,
                    "house": house_clean,
                    "party": curr_party,
                    "previous_parties": prev_list,
                    "party_timeline": timeline,
                    "election_history": [history_entry],
                    "election_year": yr,
                    "assets": payload["assets"],
                    "liabilities": payload["liabilities"],
                    "criminal_cases": cases_int,
                    "education": payload["education"],
                    "source_url": payload["source_url"],
                    "is_local": 1,
                    "local_area": area_clean,
                    "has_photo": bool(photo_bytes),
                },
            },
        )
    finally:
        conn.close()


@app.get("/photo/{leader_id}")
def get_leader_photo(leader_id: int):
    try:
        ensure_local_candidate_schema()
        conn = get_db_connection()
        try:
            cur = conn.cursor()
            cur.execute("SELECT photo_blob, photo_mime FROM profiles WHERE id = ?", (leader_id,))
            row = cur.fetchone()
            if row and row["photo_blob"]:
                return Response(content=row["photo_blob"], media_type=row["photo_mime"] or "image/jpeg")
        finally:
            conn.close()
    except Exception:
        pass

    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = os.path.join(LOCAL_PHOTOS_DIR, f"local_{leader_id}{ext}")
        if os.path.exists(p):
            return FileResponse(p)

    raise HTTPException(status_code=404, detail="Photo not found")