import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from datetime import datetime
import gc
import glob
import json
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "index.html")
DB_PATH = os.environ.get("SMARTVOTER_DB", os.path.join(BASE_DIR, "smartvoter.db"))
LOCAL_PHOTOS_DIR = os.environ.get("LOCAL_PHOTOS_DIR", os.path.join(BASE_DIR, "local_photos"))
os.makedirs(LOCAL_PHOTOS_DIR, exist_ok=True)

MATCH_THRESHOLD = 0.33

app = FastAPI(title="SmartVoter")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sync_state: Dict[str, Any] = {
    "is_syncing": False,
    "last_synced": None,
}

schema_ready = False
schema_lock = threading.Lock()

face_app = None
face_load_attempted = False
face_load_lock = threading.Lock()
face_index_lock = threading.Lock()
face_index: List[Dict[str, Any]] = []
face_index_loaded = False
face_matrix: Optional[np.ndarray] = None
face_ids: List[int] = []


def get_db_connection():
    conn = sqlite3.connect(DB_PATH, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_schema(force: bool = False):
    global schema_ready
    if schema_ready and not force:
        return
    with schema_lock:
        if schema_ready and not force:
            return
        conn = get_db_connection()
        try:
            cur = conn.cursor()
            cur.execute(
                """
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
                    source_url TEXT,
                    election_year TEXT DEFAULT '2024',
                    previous_parties TEXT DEFAULT '[]',
                    is_local INTEGER DEFAULT 0,
                    local_area TEXT DEFAULT '',
                    photo_blob BLOB,
                    photo_mime TEXT DEFAULT 'image/jpeg'
                )
                """
            )
            cur.execute("PRAGMA table_info(politicians)")
            cols = {r["name"] for r in cur.fetchall()}
            extra_cols = {
                "election_year": "TEXT DEFAULT '2024'",
                "previous_parties": "TEXT DEFAULT '[]'",
                "is_local": "INTEGER DEFAULT 0",
                "local_area": "TEXT DEFAULT ''",
                "photo_blob": "BLOB",
                "photo_mime": "TEXT DEFAULT 'image/jpeg'",
            }
            for col_name, col_def in extra_cols.items():
                if col_name not in cols:
                    cur.execute(f"ALTER TABLE politicians ADD COLUMN {col_name} {col_def}")

            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='profiles'")
            if cur.fetchone():
                p_rows = cur.execute("SELECT * FROM profiles").fetchall()
                for pr in p_rows:
                    p_dict = dict(pr)
                    exists = cur.execute(
                        "SELECT id FROM politicians WHERE lower(name)=lower(?) AND lower(constituency)=lower(?)",
                        (p_dict.get("name", ""), p_dict.get("constituency", "")),
                    ).fetchone()
                    if not exists and p_dict.get("name"):
                        cur.execute(
                            """
                            INSERT INTO politicians (
                                name, party, house, constituency, state,
                                criminal_cases, assets, liabilities, education,
                                photo_path, source_url, election_year, previous_parties,
                                is_local, local_area, photo_blob, photo_mime
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                p_dict.get("name"),
                                p_dict.get("party", "IND"),
                                p_dict.get("house", "Municipal Ward"),
                                p_dict.get("constituency", ""),
                                p_dict.get("state", ""),
                                int(p_dict.get("criminal_cases") or 0),
                                p_dict.get("assets", "Not Declared"),
                                p_dict.get("liabilities", "Nil"),
                                p_dict.get("education", "Not Specified"),
                                f"/photo/{p_dict['id']}" if p_dict.get("photo_blob") else None,
                                p_dict.get("source_url", ""),
                                str(p_dict.get("election_year") or "2026"),
                                p_dict.get("previous_parties", "[]"),
                                int(p_dict.get("is_local") or 1),
                                p_dict.get("local_area", p_dict.get("constituency", "")),
                                p_dict.get("photo_blob"),
                                p_dict.get("photo_mime", "image/jpeg"),
                            ),
                        )
            conn.commit()
            schema_ready = True
        finally:
            conn.close()


def get_face_app():
    global face_app, face_load_attempted
    if face_app is not None:
        return face_app
    with face_load_lock:
        if face_app is not None:
            return face_app
        if face_load_attempted:
            return None
        face_load_attempted = True
        try:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis

            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1
            sess_options.inter_op_num_threads = 1
            sess_options.enable_cpu_mem_arena = False
            sess_options.enable_mem_pattern = False

            model_name = os.environ.get("INSIGHTFACE_MODEL", "buffalo_sc")
            try:
                app_obj = FaceAnalysis(
                    name=model_name,
                    allowed_modules=["detection", "recognition"],
                    providers=["CPUExecutionProvider"],
                    sess_options=sess_options,
                )
            except TypeError:
                app_obj = FaceAnalysis(
                    name=model_name,
                    allowed_modules=["detection", "recognition"],
                    providers=["CPUExecutionProvider"],
                )
            try:
                app_obj.prepare(ctx_id=-1, det_thresh=0.52, det_size=(320, 320))
            except TypeError:
                app_obj.prepare(ctx_id=-1, det_size=(320, 320))
            face_app = app_obj
        except Exception as exc:
            print("Face model load error:", exc, flush=True)
            face_app = None
    return face_app


def _resize_for_scan(img: np.ndarray, max_dim: int = 720) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return img, 1.0
    scale = max_dim / float(largest)
    resized = cv2.resize(
        img,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _is_valid_face(f: Any, scan_img: np.ndarray, has_match: bool) -> bool:
    det_score = float(getattr(f, "det_score", 0.0) or 0.0)
    min_det = 0.52 if has_match else 0.74
    if det_score < min_det:
        return False

    x1, y1, x2, y2 = [float(v) for v in f.bbox]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 18 or bh < 18:
        return False

    aspect = bh / max(bw, 1.0)
    if aspect < 0.76 or aspect > 1.68:
        return False

    kps = getattr(f, "kps", None)
    if kps is None or len(kps) < 5:
        return False

    le, re, nose, lm, rm = kps[0], kps[1], kps[2], kps[3], kps[4]
    eye_dx = float(re[0] - le[0])
    mouth_dx = float(rm[0] - lm[0])
    eye_y = float((le[1] + re[1]) * 0.5)
    nose_y = float(nose[1])
    mouth_y = float((lm[1] + rm[1]) * 0.5)

    if eye_dx <= bw * 0.16 or mouth_dx <= bw * 0.12:
        return False
    if not (eye_y < nose_y < mouth_y):
        return False
    if (mouth_y - eye_y) < bh * 0.16 or (mouth_y - eye_y) > bh * 0.65:
        return False

    eye_center_x = float((le[0] + re[0]) * 0.5)
    if abs(float(nose[0]) - eye_center_x) > eye_dx * 0.65:
        return False

    mouth_center_x = float((lm[0] + rm[0]) * 0.5)
    if abs(mouth_center_x - eye_center_x) > eye_dx * 0.70:
        return False

    sh, sw = scan_img.shape[:2]
    cx1 = max(0, min(sw, int(round(x1))))
    cy1 = max(0, min(sh, int(round(y1))))
    cx2 = max(0, min(sw, int(round(x2))))
    cy2 = max(0, min(sh, int(round(y2))))
    crop = scan_img[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return False

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edge_ratio = float(np.mean(edges > 0))

    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (cr >= 134) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    skin_ratio = float(np.mean(skin_mask))

    if edge_ratio > 0.27 and skin_ratio < 0.25:
        return False

    if not has_match and skin_ratio < 0.18:
        return False

    return True


def _decode_embedding(raw_emb: Any) -> Optional[np.ndarray]:
    if raw_emb is None:
        return None
    try:
        if isinstance(raw_emb, memoryview):
            raw_emb = raw_emb.tobytes()
        if isinstance(raw_emb, str):
            vec = np.asarray(json.loads(raw_emb), dtype=np.float32)
        elif isinstance(raw_emb, (bytes, bytearray)):
            if len(raw_emb) == 0:
                return None
            if raw_emb[:1] == b"[":
                vec = np.asarray(json.loads(raw_emb.decode("utf-8")), dtype=np.float32)
            elif len(raw_emb) == 4096:
                vec = np.frombuffer(raw_emb, dtype=np.float64).astype(np.float32)
            else:
                vec = np.frombuffer(raw_emb, dtype=np.float32)
        else:
            return None
        if vec.ndim != 1 or vec.size != 512:
            return None
        norm = float(np.linalg.norm(vec))
        if norm <= 0:
            return None
        return (vec / norm).astype(np.float32)
    except Exception:
        return None


def _extract_embedding_bytes(photo_bytes: Optional[bytes]) -> Optional[bytes]:
    if not photo_bytes:
        return None
    app_obj = get_face_app()
    if app_obj is None:
        return None
    try:
        arr = np.frombuffer(photo_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        scan_img, _ = _resize_for_scan(img, max_dim=480)
        faces = app_obj.get(scan_img)
        if not faces:
            return None
        best_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = getattr(best_face, "normed_embedding", None)
        if emb is None:
            emb = getattr(best_face, "embedding", None)
        if emb is None:
            return None
        vec = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = (vec / norm).astype(np.float32)
        return vec.tobytes()
    except Exception:
        return None


def ensure_face_index(force: bool = False):
    global face_index, face_index_loaded, face_matrix, face_ids
    if face_index_loaded and not force:
        return
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT id, embedding FROM politicians WHERE embedding IS NOT NULL"
        ).fetchall()
        items: List[Dict[str, Any]] = []
        vecs: List[np.ndarray] = []
        ids: List[int] = []
        for r in rows:
            norm_vec = _decode_embedding(r["embedding"])
            if norm_vec is None:
                continue
            items.append({"id": r["id"], "vec": norm_vec})
            vecs.append(norm_vec)
            ids.append(int(r["id"]))
        with face_index_lock:
            face_index = items
            face_ids = ids
            face_matrix = np.vstack(vecs).astype(np.float32) if vecs else None
            face_index_loaded = True
    except Exception:
        pass
    finally:
        conn.close()


def _warmup_face_engine():
    try:
        ensure_schema()
        get_face_app()
        ensure_face_index()
    except Exception:
        pass


def parse_json_list(raw: Any) -> List[Any]:
    if isinstance(raw, list):
        return raw
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except Exception:
        return []


def row_to_profile(row: sqlite3.Row, confidence: Optional[float] = None) -> Dict[str, Any]:
    d = dict(row)
    prev_parties = parse_json_list(d.get("previous_parties"))
    curr_party = d.get("party") or "IND"
    yr = str(d.get("election_year") or "2024")
    house = d.get("house") or "Lok Sabha"
    constituency = d.get("constituency") or "General"
    state = d.get("state") or "India"
    assets = d.get("assets") or "N/A"
    cases = int(d.get("criminal_cases") or 0)

    photo_path = d.get("photo_path") or ""
    if d.get("photo_blob"):
        photo_path = f"/photo/{d['id']}"

    item: Dict[str, Any] = {
        "id": d["id"],
        "name": d.get("name") or "",
        "party": curr_party,
        "previous_parties": prev_parties,
        "party_timeline": [*prev_parties, curr_party] if prev_parties else [curr_party],
        "election_history": [
            {
                "election_year": yr,
                "house": house,
                "constituency": constituency,
                "state": state,
                "party": curr_party,
                "assets": assets,
                "criminal_cases": cases,
            }
        ],
        "house": house,
        "constituency": constituency,
        "state": state,
        "election_year": yr,
        "criminal_cases": cases,
        "assets": assets,
        "liabilities": d.get("liabilities") or "N/A",
        "education": d.get("education") or "N/A",
        "photo_path": photo_path,
        "source_url": d.get("source_url") or "",
        "is_local": int(d.get("is_local") or 0),
        "local_area": d.get("local_area") or "",
    }
    if confidence is not None:
        item["confidence"] = confidence
    return item


@app.on_event("startup")
def on_startup():
    try:
        ensure_schema()
    except Exception:
        pass
    threading.Thread(target=_warmup_face_engine, daemon=True).start()


@app.get("/")
def serve_home():
    if os.path.exists(INDEX_PATH):
        return FileResponse(INDEX_PATH)
    raise HTTPException(status_code=404, detail="index.html not found")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/profiles")
def list_profiles(
    state: str = Query("ALL"),
    party: str = Query("ALL"),
    house: str = Query("ALL"),
    q: str = Query(""),
    limit: int = Query(18, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    ensure_schema()
    conn = get_db_connection()
    try:
        where_clauses: List[str] = []
        params: List[Any] = []

        if state and state != "ALL":
            where_clauses.append("state = ?")
            params.append(state)

        if party and party != "ALL":
            where_clauses.append("party = ?")
            params.append(party)

        if house and house != "ALL":
            if house == "Lok Sabha":
                where_clauses.append("house LIKE ?")
                params.append("Lok Sabha%")
            else:
                where_clauses.append("house = ?")
                params.append(house)

        if q and q.strip():
            term = f"%{q.strip()}%"
            where_clauses.append(
                "(lower(name) LIKE lower(?) OR lower(party) LIKE lower(?) OR lower(constituency) LIKE lower(?) OR lower(state) LIKE lower(?) OR lower(COALESCE(local_area, '')) LIKE lower(?) OR COALESCE(election_year, '') LIKE ?)"
            )
            params.extend([term, term, term, term, term, term])

        where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        total = int(conn.execute(f"SELECT COUNT(*) FROM politicians{where_sql}", params).fetchone()[0] or 0)

        rows = conn.execute(
            f"""
            SELECT * FROM politicians
            {where_sql}
            ORDER BY COALESCE(is_local, 0) DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

        states = [
            r["state"]
            for r in conn.execute(
                "SELECT DISTINCT state FROM politicians WHERE state IS NOT NULL AND trim(state) != '' ORDER BY state ASC"
            ).fetchall()
        ]
        parties = [
            r["party"]
            for r in conn.execute(
                """
                SELECT party, COUNT(*) AS cnt
                FROM politicians
                WHERE party IS NOT NULL AND trim(party) != ''
                GROUP BY party
                ORDER BY cnt DESC, party ASC
                """
            ).fetchall()
        ]

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "states": states,
            "parties": parties,
            "profiles": [row_to_profile(r) for r in rows],
            "sync": sync_state,
        }
    finally:
        conn.close()


@app.get("/profiles/{leader_id}")
def get_profile_detail(leader_id: int):
    ensure_schema()
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT * FROM politicians WHERE id = ?", (leader_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Profile not found")
        return row_to_profile(row)
    finally:
        conn.close()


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
        raise HTTPException(status_code=400, detail="Name, ward/constituency, and state are required.")

    ensure_schema()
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

    emb_bytes = _extract_embedding_bytes(photo_bytes)

    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO politicians (
                name, party, house, constituency, state,
                criminal_cases, assets, liabilities, education,
                photo_path, embedding, source_url, election_year,
                previous_parties, is_local, local_area, photo_blob, photo_mime
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (
                clean_name,
                curr_party,
                house_clean,
                clean_const,
                clean_state,
                cases_int,
                (assets or "Not Declared").strip(),
                (liabilities or "Nil").strip(),
                (education or "Not Specified").strip(),
                None,
                emb_bytes,
                (source_url or "").strip(),
                yr,
                json.dumps(prev_list),
                area_clean,
                photo_bytes,
                photo_mime,
            ),
        )
        new_id = cur.lastrowid
        if photo_bytes:
            cur.execute("UPDATE politicians SET photo_path = ? WHERE id = ?", (f"/photo/{new_id}", new_id))
            ext = ".png" if "png" in photo_mime else (".webp" if "webp" in photo_mime else ".jpg")
            with open(os.path.join(LOCAL_PHOTOS_DIR, f"local_{new_id}{ext}"), "wb") as f:
                f.write(photo_bytes)
        conn.commit()
        row = cur.execute("SELECT * FROM politicians WHERE id = ?", (new_id,)).fetchone()
    finally:
        conn.close()

    if emb_bytes:
        ensure_face_index(force=True)

    return JSONResponse(status_code=201, content={"status": "created", "profile": row_to_profile(row)})


@app.delete("/profiles/{leader_id}")
def delete_profile(leader_id: int):
    global face_index, face_matrix, face_ids
    ensure_schema()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT id FROM politicians WHERE id = ?", (leader_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Profile not found")
        cur.execute("DELETE FROM politicians WHERE id = ?", (leader_id,))
        conn.commit()
    finally:
        conn.close()

    for local_file in glob.glob(os.path.join(LOCAL_PHOTOS_DIR, f"local_{leader_id}.*")):
        try:
            os.remove(local_file)
        except Exception:
            pass

    with face_index_lock:
        kept = [item for item in face_index if item.get("id") != leader_id]
        face_index = kept
        face_ids = [int(item["id"]) for item in kept]
        face_matrix = np.vstack([item["vec"] for item in kept]).astype(np.float32) if kept else None

    return {"status": "deleted", "id": leader_id}


@app.get("/photo/{leader_id}")
def get_leader_photo(leader_id: int):
    ensure_schema()
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT photo_blob, photo_mime, photo_path FROM politicians WHERE id = ?",
            (leader_id,),
        ).fetchone()
        if row:
            if row["photo_blob"]:
                return Response(content=row["photo_blob"], media_type=row["photo_mime"] or "image/jpeg")
            p_path = row["photo_path"] or ""
            if p_path.startswith("http://") or p_path.startswith("https://"):
                return RedirectResponse(url=p_path)
    finally:
        conn.close()

    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        local_file = os.path.join(LOCAL_PHOTOS_DIR, f"local_{leader_id}{ext}")
        if os.path.exists(local_file):
            return FileResponse(local_file)

    raise HTTPException(status_code=404, detail="Photo not found")


@app.post("/scan")
async def scan_poster(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        if not raw:
            return JSONResponse(status_code=400, content={"detail": "Empty image uploaded"})

        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse(status_code=400, content={"detail": "Invalid image format"})

        ih, iw = img.shape[:2]
        app_obj = get_face_app()
        if app_obj is None:
            return JSONResponse(status_code=200, content={"image_width": iw, "image_height": ih, "faces": []})

        ensure_face_index()
        scan_img, scale = _resize_for_scan(img, max_dim=720)
        detected = app_obj.get(scan_img)

        with face_index_lock:
            mat = face_matrix
            ids_snapshot = list(face_ids)

        results: List[Dict[str, Any]] = []
        if detected:
            matched_rows: Dict[int, sqlite3.Row] = {}
            conn = get_db_connection()
            try:
                for f in detected:
                    match_obj = None
                    emb = getattr(f, "normed_embedding", None)
                    if emb is None:
                        emb = getattr(f, "embedding", None)

                    if mat is not None and len(ids_snapshot) > 0 and emb is not None and mat.shape[1] == emb.shape[0]:
                        q_vec = np.asarray(emb, dtype=np.float32)
                        q_norm = float(np.linalg.norm(q_vec))
                        if q_norm > 0:
                            q_vec = q_vec / q_norm

                        scores = mat @ q_vec
                        best_idx = int(np.argmax(scores))
                        best_score = float(scores[best_idx])

                        if best_score >= MATCH_THRESHOLD:
                            best_id = ids_snapshot[best_idx]
                            if best_id not in matched_rows:
                                row = conn.execute("SELECT * FROM politicians WHERE id = ?", (best_id,)).fetchone()
                                if row:
                                    matched_rows[best_id] = row
                            if best_id in matched_rows:
                                conf_pct = round(max(0.0, min(100.0, best_score * 100.0)), 1)
                                match_obj = row_to_profile(matched_rows[best_id], confidence=conf_pct)

                    if not _is_valid_face(f, scan_img, has_match=(match_obj is not None)):
                        continue

                    x1, y1, x2, y2 = [int(round(v / scale)) for v in f.bbox]
                    x1 = max(0, min(iw, x1))
                    y1 = max(0, min(ih, y1))
                    x2 = max(0, min(iw, x2))
                    y2 = max(0, min(ih, y2))

                    results.append({"bbox": [x1, y1, x2, y2], "match": match_obj})
            finally:
                conn.close()

        results.sort(key=lambda r: (0 if r["match"] else 1, r["bbox"][0]))

        del img, scan_img, arr, raw
        gc.collect()
        return JSONResponse(status_code=200, content={"image_width": iw, "image_height": ih, "faces": results})
    except Exception as exc:
        gc.collect()
        return JSONResponse(status_code=500, content={"detail": f"Scan processing error: {str(exc)}"})


def _background_scraper_job():
    sync_state["is_syncing"] = True
    try:
        import scraper_myneta

        scraper_myneta.DB_NAME = DB_PATH
        scraper_myneta.run_scraper()
        sync_state["last_synced"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    except Exception:
        pass
    finally:
        sync_state["is_syncing"] = False


@app.post("/sync-now")
def trigger_sync():
    if not sync_state["is_syncing"]:
        threading.Thread(target=_background_scraper_job, daemon=True).start()
    return {"status": "started", "sync": sync_state}