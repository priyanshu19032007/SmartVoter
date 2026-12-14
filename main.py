import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import base64
from datetime import datetime
import gc
import glob
import json
import re
import shutil
import sqlite3
import threading
import traceback
import time
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "index.html")
IS_VERCEL = bool(os.environ.get("VERCEL"))
# Render sets RENDER=true. Treat it like Vercel for /tmp paths and no warm-up.
IS_RENDER = bool(os.environ.get("RENDER"))
_IS_TMP_RUNTIME = IS_VERCEL or IS_RENDER
_BUNDLED_DB = os.path.join(BASE_DIR, "smartvoter.db")
_RUNTIME_DB = os.path.join("/tmp", "smartvoter.db")

# InsightFace pack: buffalo_sc on Render/Vercel (small, fits 512 MB),
# INSIGHTFACE_MODEL env var still wins, else buffalo_sc everywhere.
INSIGHTFACE_MODEL = (
    os.environ.get("INSIGHTFACE_MODEL", "").strip()
    or "buffalo_sc"
)
# Writable weights dir on Render/Vercel. Local runs keep the default home cache.
INSIGHTFACE_HOME = os.environ.get("INSIGHTFACE_HOME", "").strip() or (
    os.path.join("/tmp", "insightface") if _IS_TMP_RUNTIME else ""
)
if INSIGHTFACE_HOME:
    os.environ.setdefault("INSIGHTFACE_HOME", INSIGHTFACE_HOME)
    try:
        os.makedirs(INSIGHTFACE_HOME, exist_ok=True)
    except Exception:
        pass


def _resolve_db_path() -> str:
    env_db = os.environ.get("SMARTVOTER_DB")
    if env_db:
        return env_db
    if _IS_TMP_RUNTIME:
        # Render free fs is ephemeral but writable; Vercel bundle is read-only.
        # Copy the bundled DB once to /tmp so SQLite writes land there.
        if not os.path.exists(_RUNTIME_DB) and os.path.exists(_BUNDLED_DB):
            try:
                shutil.copy2(_BUNDLED_DB, _RUNTIME_DB)
            except Exception as exc:
                print("DB copy to /tmp failed:", exc, flush=True)
                return _BUNDLED_DB
        if os.path.exists(_RUNTIME_DB):
            return _RUNTIME_DB
    return _BUNDLED_DB


DB_PATH = _resolve_db_path()
LOCAL_PHOTOS_DIR = os.environ.get("LOCAL_PHOTOS_DIR") or (
    os.path.join("/tmp", "local_photos") if _IS_TMP_RUNTIME else os.path.join(BASE_DIR, "local_photos")
)
try:
    os.makedirs(LOCAL_PHOTOS_DIR, exist_ok=True)
except Exception:
    LOCAL_PHOTOS_DIR = os.path.join("/tmp", "local_photos")
    try:
        os.makedirs(LOCAL_PHOTOS_DIR, exist_ok=True)
    except Exception:
        pass

GEMINI_VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite").strip()
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b").strip()
INSIGHTFACE_DET_SIZE = int(os.environ.get("INSIGHTFACE_DET_SIZE", "640"))
FACE_ALIGN_SIZE = int(os.environ.get("FACE_ALIGN_SIZE", "112"))
LOCAL_MATCH_THRESHOLD = 0.45
SCAN_DET_MAX_DIM = int(os.environ.get("SCAN_DET_MAX_DIM", "1536"))
FACE_MATCH_THRESHOLD = float(os.environ.get("FACE_MATCH_THRESHOLD", "0.45"))
FACE_MATCH_MARGIN = float(os.environ.get("FACE_MATCH_MARGIN", "0.04"))
FACE_MATCH_TOP_K = int(os.environ.get("FACE_MATCH_TOP_K", "3"))
FACE_NEAR_THRESHOLD_BAND = float(os.environ.get("FACE_NEAR_THRESHOLD_BAND", "0.07"))
FACE_MIN_CROP_SIDE = int(os.environ.get("FACE_MIN_CROP_SIDE", "96"))
FACE_DUPLICATE_SIMILARITY = float(os.environ.get("FACE_DUPLICATE_SIMILARITY", "0.92"))
POSTER_LABEL_MODEL = os.environ.get("POSTER_LABEL_MODEL", "gemini-3.5-flash-lite").strip()
POSTER_LABEL_TIMEOUT = float(os.environ.get("POSTER_LABEL_TIMEOUT", "40"))
POSTER_LABEL_HTTP_TIMEOUT_MS = int(os.environ.get("POSTER_LABEL_HTTP_TIMEOUT_MS", "25000"))
POSTER_LABEL_MAX_SIDE = int(os.environ.get("POSTER_LABEL_MAX_SIDE", "1400"))
WEB_LOOKUP_ENABLED = os.environ.get("WEB_LOOKUP_ENABLED", "1").strip().lower() not in ("0", "false", "no")
WEB_LOOKUP_TIMEOUT = float(os.environ.get("WEB_LOOKUP_TIMEOUT", "5"))
WEB_LOOKUP_BUDGET = float(os.environ.get("WEB_LOOKUP_BUDGET", "6"))
WEB_LOOKUP_TTL = float(os.environ.get("WEB_LOOKUP_TTL", "3600"))
GEMINI_HTTP_TIMEOUT_MS = int(os.environ.get("GEMINI_HTTP_TIMEOUT_MS", "90000"))
VISION_TIMEOUT = float(os.environ.get("VISION_TIMEOUT", "45"))
GROQ_HTTP_TIMEOUT = float(os.environ.get("GROQ_HTTP_TIMEOUT", "45"))
# Guards for the 512 MB Render instance.
SCAN_MAX_UPLOAD_MB = int(os.environ.get("SCAN_MAX_UPLOAD_MB", "12"))
SCAN_MAX_DECODE_SIDE = int(os.environ.get("SCAN_MAX_DECODE_SIDE", "6000"))
SCAN_REQUEST_BUDGET = float(os.environ.get("SCAN_REQUEST_BUDGET", "80"))
SCAN_QUEUE_TIMEOUT = float(os.environ.get("SCAN_QUEUE_TIMEOUT", "60"))
SCAN_TILE_DETECT = os.environ.get("SCAN_TILE_DETECT", "1").strip().lower() not in ("0", "false", "no")
SCAN_TILE_MIN_SIDE = int(os.environ.get("SCAN_TILE_MIN_SIDE", "2200"))

app = FastAPI(title="SmartVoter")


@app.exception_handler(Exception)
async def _unhandled_error(_request: Request, exc: Exception):
    """Last line of defence: return JSON, never drop the connection."""
    print("Unhandled error:\n" + traceback.format_exc(), flush=True)
    gc.collect()
    return JSONResponse(
        status_code=500,
        content={"status": "error", "detail": "Server error. Please try again."},
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_APP_STARTED_AT = time.time()

# Optional self keep-alive. Off by default (interval 0). Set
# KEEP_ALIVE_INTERVAL_SECONDS=300 and KEEP_ALIVE_URL=https://<your-app>/health
# to ping your own /health on an interval. External monitors
# (UptimeRobot / cron-job.org) are preferred; see README.md.
KEEP_ALIVE_INTERVAL_SECONDS = float(os.environ.get("KEEP_ALIVE_INTERVAL_SECONDS", "0") or 0)
KEEP_ALIVE_URL = os.environ.get("KEEP_ALIVE_URL", "").strip()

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
# Run one heavy ONNX pass at a time. Two 12 MP scans at once can OOM 512 MB.
face_infer_lock = threading.Lock()


class ScanBusyError(RuntimeError):
    pass


face_index: List[Dict[str, Any]] = []
face_index_loaded = False
face_matrix: Optional[np.ndarray] = None
face_ids: List[int] = []

gemini_client = None
gemini_client_key = ""
gemini_client_lock = threading.Lock()


known_labels: Dict[str, List[str]] = {"party": [], "constituency": [], "state": []}
known_labels_loaded = False
known_label_lock = threading.Lock()
web_lookup_cache: Dict[str, Any] = {}
web_lookup_lock = threading.Lock()


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _active_gemini_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _active_groq_key() -> str:
    return os.environ.get("GROQ_API_KEY", "").strip()


def get_gemini_client():
    global gemini_client, gemini_client_key
    key = _active_gemini_key()
    if not key:
        return None
    if gemini_client is not None and gemini_client_key == key:
        return gemini_client
    with gemini_client_lock:
        if gemini_client is not None and gemini_client_key == key:
            return gemini_client
        try:
            from google import genai
            gemini_client = genai.Client(api_key=key)
            gemini_client_key = key
        except Exception as exc:
            print("Gemini client error:", exc, flush=True)
            gemini_client = None
            gemini_client_key = ""
    return gemini_client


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

            model_name = INSIGHTFACE_MODEL
            root_kwargs = {"root": INSIGHTFACE_HOME} if INSIGHTFACE_HOME else {}
            try:
                app_obj = FaceAnalysis(
                    name=model_name,
                    allowed_modules=["detection", "recognition"],
                    providers=["CPUExecutionProvider"],
                    sess_options=sess_options,
                    **root_kwargs,
                )
            except TypeError:
                app_obj = FaceAnalysis(
                    name=model_name,
                    allowed_modules=["detection", "recognition"],
                    providers=["CPUExecutionProvider"],
                    **root_kwargs,
                )
            try:
                app_obj.prepare(
                    ctx_id=-1,
                    det_thresh=0.28,
                    det_size=(INSIGHTFACE_DET_SIZE, INSIGHTFACE_DET_SIZE),
                )
            except TypeError:
                app_obj.prepare(
                    ctx_id=-1,
                    det_size=(INSIGHTFACE_DET_SIZE, INSIGHTFACE_DET_SIZE),
                )
            face_app = app_obj
        except Exception as exc:
            print("Face model load error:", exc, flush=True)
            face_app = None
    return face_app


def _resize_for_scan(img: np.ndarray, max_dim: int = 1024) -> Tuple[np.ndarray, float]:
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


def _decode_image_bytes(raw: bytes, max_side: int = 0) -> Optional[np.ndarray]:
    """Decode bytes to BGR with a limit on the largest side.

    A big phone photo is decoded at half scale first. That uses a quarter of
    the RAM, and the short side still keeps face crops sharp. Odd formats
    fall back to a full decode.
    """
    if not raw:
        return None
    arr = np.frombuffer(raw, np.uint8)
    flags = [cv2.IMREAD_COLOR]
    if len(raw) > 5 * 1024 * 1024:
        flags = [cv2.IMREAD_REDUCED_COLOR_2, cv2.IMREAD_COLOR]
    img = None
    for flag in flags:
        img = cv2.imdecode(arr, flag)
        if img is not None:
            break
    if img is None:
        return None
    if max_side and max(img.shape[:2]) > max_side:
        img, _ = _resize_for_scan(img, max_dim=max_side)
    return img


def _encode_jpeg(img: np.ndarray, max_side: int, quality: int = 90) -> Optional[bytes]:
    """Encode a JPEG copy that is no larger than max_side on its long edge."""
    if img is None or img.size == 0:
        return None
    small, _ = _resize_for_scan(img, max_dim=max_side)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if small is not img:
        del small
    return buf.tobytes() if ok else None


def _scan_error(status: int, detail: str, retry_after: int = 0) -> JSONResponse:
    headers = {"Retry-After": str(retry_after)} if retry_after else None
    return JSONResponse(
        status_code=status,
        content={"status": "error", "detail": detail},
        headers=headers,
    )


def _iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / max(1.0, area_a + area_b - inter)


def _boxes_duplicate(box_a: List[int], box_b: List[int]) -> bool:
    if _iou(box_a, box_b) < 0.35:
        return False
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    aw = max(1, ax2 - ax1)
    ah = max(1, ay2 - ay1)
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    if min(aw, bw) * 2.0 < max(aw, bw) or min(ah, bh) * 2.0 < max(ah, bh):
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
    if not face_infer_lock.acquire(timeout=30):
        return None
    try:
        img = _decode_image_bytes(photo_bytes, max_side=1600)
        if img is None:
            return None
        scan_img, _ = _resize_for_scan(img, max_dim=540)
        flipped = cv2.flip(scan_img, 1)
        best_face = None
        best_area = -1.0
        for cand in (scan_img, flipped):
            faces = app_obj.get(cand) or []
            for f in faces:
                area = float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                if area > best_area:
                    best_area = area
                    best_face = f
        del scan_img, flipped, img
        if best_face is None:
            return None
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
    finally:
        face_infer_lock.release()
        gc.collect()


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


def _lookup_db_by_name(conn: sqlite3.Connection, person_name: str, state_hint: str = "") -> Optional[sqlite3.Row]:
    clean = " ".join(re.sub(r"[^a-zA-Z\s]", " ", (person_name or "")).split())
    if not clean:
        return None

    row = conn.execute(
        "SELECT * FROM politicians WHERE lower(name) = lower(?) ORDER BY id DESC LIMIT 1",
        (clean,),
    ).fetchone()
    if row:
        return row

    stop_words = {"shri", "smt", "adv", "prof", "hon", "chief", "minister", "prime"}
    tokens = [t.lower() for t in clean.split() if len(t) >= 3 and t.lower() not in stop_words]
    if not tokens:
        return None

    conds = " AND ".join(["lower(name) LIKE ?" for _ in tokens])
    params = [f"%{t}%" for t in tokens]

    if state_hint and state_hint.strip():
        row = conn.execute(
            f"SELECT * FROM politicians WHERE {conds} AND lower(state) LIKE lower(?) ORDER BY id DESC LIMIT 1",
            [*params, f"%{state_hint.strip()}%"],
        ).fetchone()
        if row:
            return row

    row = conn.execute(
        f"SELECT * FROM politicians WHERE {conds} ORDER BY id DESC LIMIT 1",
        params,
    ).fetchone()
    if row:
        return row

    if len(tokens) >= 2:
        first_last = [f"%{tokens[0]}%", f"%{tokens[-1]}%"]
        row = conn.execute(
            "SELECT * FROM politicians WHERE lower(name) LIKE ? AND lower(name) LIKE ? ORDER BY id DESC LIMIT 1",
            first_last,
        ).fetchone()
        if row:
            return row

    return None


def _clean_person_name(raw: Any) -> str:
    name = " ".join(str(raw or "").split())
    return re.sub(r"^[\W_]+|[\W_]+$", "", name)


def _name_looks_like_ui_junk(name: str) -> bool:
    low = name.lower()
    if not low:
        return True
    if "@" in name or "http" in low:
        return True
    junk_terms = [
        "facebook", "instagram", "twitter", "youtube", "whatsapp", "telegram",
        "follow", "subscribe", "like", "share", "comment", "download", "click",
        "login", "signup", "sign up", "home", "menu", "search", "poster",
    ]
    for term in junk_terms:
        if re.search(rf"\b{re.escape(term)}\b", low):
            return True
    letters = re.findall(r"[A-Za-z\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]", name)
    if len(letters) < 3:
        return True
    if not re.search(r"[A-Za-z]{3,}", name) and not re.search(r"[\u0900-\u097F]{2,}", name):
        return True
    return False


def _vision_confidence(item: Dict[str, Any]) -> float:
    try:
        val = float(item.get("confidence"))
    except (TypeError, ValueError):
        return 0.0
    if val > 1.0:
        val = val / 100.0
    return max(0.0, min(1.0, val))


def _name_corroborated(name: str, evidence: str) -> bool:
    ev = (evidence or "").lower()
    if not ev:
        return False
    parts = [p.lower() for p in re.findall(r"[A-Za-z]{3,}", name)]
    return any(p in ev for p in parts)


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _make_portrait_card(
    img_bgr: np.ndarray,
    bbox: List[int],
    iw: int,
    ih: int,
    idx: int,
    card_w: int = 240,
    card_h: int = 240,
) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    pad_x = int(round(bw * 0.85))
    pad_top = int(round(bh * 0.55))
    pad_bottom = int(round(bh * 1.15))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_top)
    cx2 = min(iw, x2 + pad_x)
    cy2 = min(ih, y2 + pad_bottom)

    crop = img_bgr[cy1:cy2, cx1:cx2]
    header_h = 34
    card = np.full((card_h + header_h, card_w, 3), 24, dtype=np.uint8)

    if crop is not None and crop.size > 0:
        ch, cw = crop.shape[:2]
        scale = min(card_w / float(cw), card_h / float(ch))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(crop, (nw, nh), interpolation=interp)
        ox = (card_w - nw) // 2
        oy = header_h + (card_h - nh) // 2
        card[oy : oy + nh, ox : ox + nw] = resized

    cv2.rectangle(card, (0, 0), (card_w - 1, header_h - 1), (0, 175, 0), -1)
    cv2.putText(
        card,
        f"FACE {idx}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(card, (0, 0), (card_w - 1, card_h + header_h - 1), (0, 220, 0), 2)
    return card


def _build_composite_image(img_bgr: np.ndarray, local_faces: List[Dict[str, Any]]) -> Optional[bytes]:
    ih, iw = img_bgr.shape[:2]
    poster, scale = _resize_for_scan(img_bgr, max_dim=900)
    if poster is img_bgr:
        poster = poster.copy()
    ph, pw = poster.shape[:2]

    for idx, lf in enumerate(local_faces, start=1):
        x1, y1, x2, y2 = lf["bbox"]
        sx1 = max(0, min(pw - 1, int(round(x1 * scale))))
        sy1 = max(0, min(ph - 1, int(round(y1 * scale))))
        sx2 = max(0, min(pw - 1, int(round(x2 * scale))))
        sy2 = max(0, min(ph - 1, int(round(y2 * scale))))
        cv2.rectangle(poster, (sx1, sy1), (sx2, sy2), (0, 255, 0), 2)
        tag = str(idx)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ty1 = max(0, sy1 - th - 8)
        tx2 = min(pw - 1, sx1 + tw + 10)
        cv2.rectangle(poster, (sx1, ty1), (tx2, sy1), (0, 220, 0), -1)
        cv2.putText(
            poster,
            tag,
            (sx1 + 4, max(th + 2, sy1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    cards = [_make_portrait_card(img_bgr, lf["bbox"], iw, ih, i + 1) for i, lf in enumerate(local_faces)]
    if not cards:
        ok, buf = cv2.imencode(".jpg", poster, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return buf.tobytes() if ok else None

    gap = 12
    card_h, card_w = cards[0].shape[:2]
    cols = 1 if len(cards) <= 3 else 2
    rows = (len(cards) + cols - 1) // cols

    grid_w = cols * card_w + (cols + 1) * gap
    grid_h = rows * card_h + (rows + 1) * gap
    grid = np.full((grid_h, grid_w, 3), 18, dtype=np.uint8)

    for i, card in enumerate(cards):
        r = i // cols
        c = i % cols
        y = gap + r * (card_h + gap)
        x = gap + c * (card_w + gap)
        grid[y : y + card_h, x : x + card_w] = card

    total_h = max(ph, grid_h)
    total_w = pw + gap + grid_w
    canvas = np.full((total_h, total_w, 3), 18, dtype=np.uint8)
    canvas[:ph, :pw] = poster
    canvas[:grid_h, pw + gap : pw + gap + grid_w] = grid

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None
    return buf.tobytes()


def _build_vision_prompts(box_count: int) -> Tuple[str, str]:
    system_prompt = (
        "You are a careful, factual expert on Indian politics across all 28 states and 8 union territories, "
        "covering national, state, ruling, and opposition leaders. "
        "The image has TWO parts: on the LEFT is the original political poster with green numbered face boxes (1 to N); "
        "on the RIGHT are enlarged close-up portrait cards labeled FACE 1 to FACE N. "
        "Use BOTH the close-up face on the right and the surrounding poster context on the left "
        "(name banner text, party symbols, clothing, turban, posture, state language) to identify each Indian politician. "
        "NEVER guess. Only name a person you can positively identify. "
        "IGNORE phone screenshot status bars, Instagram/YouTube usernames, audio/singer credits, captions, and watermarks. "
        "Return ONLY valid JSON."
    )
    user_prompt = (
        f"Identify the {box_count} numbered faces (box_id 1 through {box_count}).\n"
        "Return strict JSON in this exact shape:\n"
        "{\n"
        "  \"faces\": [\n"
        "    {\"box_id\": 1, \"is_ui_avatar\": false, \"person_name\": \"Exact Full Name\", "
        "\"confidence\": 0.0, \"evidence_text\": \"literal poster text that supports this name\", "
        "\"party\": \"Party Short Code\", \"state\": \"Indian State\", \"role_or_constituency\": \"Role or Constituency\"}\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Evaluate every box_id from 1 to N and return exactly one entry per box_id.\n"
        "- confidence is a number from 0.0 to 1.0 for how certain you are of that person's identity.\n"
        "- evidence_text is the literal poster text near the face (name banner/caption) that supports the name, or an empty string.\n"
        "- Set is_ui_avatar to true ONLY for a tiny social media profile icon, logo, or non-human object.\n"
        "- If you are not fully certain of a real person's identity, set person_name to an empty string and confidence to 0.0.\n"
        "- Do not output a name based on guesswork, a similar-looking face, or surrounding app UI text."
    )
    return system_prompt, user_prompt



def _build_boxed_poster(img_bgr: np.ndarray, local_faces: List[Dict[str, Any]]) -> Optional[bytes]:
    """Build a poster-image copy with green numbered boxes drawn around each face.
    The model can read ids 1..N from this image and map them to faces."""
    ih, iw = img_bgr.shape[:2]
    # Resize for model, keep aspect, max 1400 side (same as label config).
    # Do not clone the full-size poster: that extra copy helped cause the OOM.
    largest = max(ih, iw)
    if largest > POSTER_LABEL_MAX_SIDE:
        scale = POSTER_LABEL_MAX_SIDE / float(largest)
        new_w = max(1, int(round(iw * scale)))
        new_h = max(1, int(round(ih * scale)))
        small = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = img_bgr.copy()
    ph, pw = small.shape[:2]
    for idx, lf in enumerate(local_faces, start=1):
        x1, y1, x2, y2 = lf["bbox"]
        # scale bbox to small image
        sx1 = max(0, min(pw - 1, int(round(x1 * scale))))
        sy1 = max(0, min(ph - 1, int(round(y1 * scale))))
        sx2 = max(0, min(pw - 1, int(round(x2 * scale))))
        sy2 = max(0, min(ph - 1, int(round(y2 * scale))))
        cv2.rectangle(small, (sx1, sy1), (sx2, sy2), (0, 255, 0), 3)
        tag = str(idx)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty1 = max(0, sy1 - th - 6)
        tx1 = max(0, sx1 + 2)
        tx2 = min(pw - 1, sx1 + tw + 8)
        ty2 = min(ph - 1, sy1)
        cv2.rectangle(small, (tx1, ty1), (tx2, ty2), (0, 220, 0), -1)
        cv2.putText(small, tag, (sx1 + 4, max(th + 2, sy1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return buf.tobytes() if ok else None


def _call_groq_api(payload: Dict[str, Any], api_key: str) -> Tuple[Optional[str], Optional[str], int]:
    req = urllib.request.Request(
        f"{GROQ_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "SmartVoter/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=GROQ_HTTP_TIMEOUT) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"].get("content") or ""
        return content, None, 200
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")
        return None, f"Groq HTTP {exc.code}: {err_body[:260]}", exc.code
    except Exception as exc:
        return None, f"Groq error: {str(exc)}", 0


def _identify_composite_with_gemini(composite_bytes: bytes, box_count: int) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    client = get_gemini_client()
    if client is None:
        return None, "GEMINI_API_KEY not set or Gemini client init failed"
    if not composite_bytes:
        return None, "no composite image for Gemini"
    try:
        from google.genai import types

        sys_p, usr_p = _build_vision_prompts(box_count)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        )

        def call_gemini() -> str:
            resp = client.models.generate_content(
                model=GEMINI_VISION_MODEL,
                contents=[
                    types.Part.from_bytes(data=composite_bytes, mime_type="image/jpeg"),
                    f"{sys_p}\n\n{usr_p}",
                ],
                config=config,
            )
            return resp.text or ""

        # Never let a slow vision call hold the request until Render kills it.
        text = _call_with_timeout(call_gemini, VISION_TIMEOUT, default=None)
        if text is None:
            print(f"Gemini timeout after {VISION_TIMEOUT:.0f}s", flush=True)
            return None, f"Gemini timeout after {VISION_TIMEOUT:.0f}s"
        if isinstance(text, tuple):
            return None, f"Gemini error: {text[1] if len(text) > 1 else 'unknown'}"
        parsed = _extract_json_block(text)
        if parsed and isinstance(parsed.get("faces"), list):
            print("Gemini parsed:", parsed["faces"], flush=True)
            return parsed["faces"], None
        print("Gemini raw unexpected:", text[:400], flush=True)
        return None, "Unexpected JSON from Gemini"
    except Exception as exc:
        print("Gemini composite error:", exc, flush=True)
        return None, f"Gemini error: {str(exc)}"


def _identify_composite_with_groq(composite_bytes: bytes, box_count: int) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    api_key = _active_groq_key()
    if not api_key or not composite_bytes:
        return None, "GROQ_API_KEY not set"

    b64_img = base64.b64encode(composite_bytes).decode("ascii")
    sys_p, usr_p = _build_vision_prompts(box_count)

    base_payload: Dict[str, Any] = {
        "model": GROQ_VISION_MODEL,
        "temperature": 0.0,
        "max_completion_tokens": 2048,
        "reasoning_effort": "default",
        "reasoning_format": "hidden",
        "messages": [
            {"role": "system", "content": sys_p},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": usr_p},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                ],
            },
        ],
    }

    content, err, status_code = _call_groq_api(base_payload, api_key)
    if content is None and status_code == 400:
        fallback_payload = dict(base_payload)
        fallback_payload["reasoning_effort"] = "none"
        fallback_payload["response_format"] = {"type": "json_object"}
        content, err, status_code = _call_groq_api(fallback_payload, api_key)

    if content is None:
        print(err, flush=True)
        return None, err

    parsed = _extract_json_block(content)
    if not parsed or not isinstance(parsed.get("faces"), list):
        print("Groq raw unexpected:", content[:400], flush=True)
        return None, "Unexpected JSON from Groq"

    print("Groq parsed:", parsed["faces"], flush=True)
    return parsed["faces"], None


def _call_with_timeout(fn, timeout, default=None):
    box: Dict[str, Any] = {}

    def run():
        try:
            box["value"] = fn()
        except Exception as exc:
            box["value"] = ("error", str(exc))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive() or "value" not in box:
        return default
    return box["value"]


_label_client = None
_label_client_key = ""


def get_label_client():
    global _label_client, _label_client_key
    key = _active_gemini_key()
    if not key:
        return None
    if _label_client is not None and _label_client_key == key:
        return _label_client
    if _label_client is None:
        try:
            from google import genai

            _label_client = genai.Client(api_key=key)
            _label_client_key = key
        except Exception:
            _label_client = None
            _label_client_key = ""
    return _label_client


def _poster_label_prompt(box_count: int) -> Tuple[str, str]:
    system_prompt = (
        "You read names written on Indian political posters. "
        "The image shows a poster with numbered green boxes (1 to N) drawn around some faces. "
        "For each number, read the leader/person name written near that box, in any language or script "
        "(Devanagari, Marathi, Hindi, English, other Indian scripts). "
        "Also read any name written near a face that has no number. "
        "Never guess. Return strict JSON only: {\"labels\": [{\"id\": 1, \"text\": \"Name as written\"}]}"
    )
    user_prompt = (
        f"Read the {box_count} numbered boxes (1 to {box_count}) and any unnumbered name text. "
        "Return strict JSON: {\"labels\": [{\"id\": 1, \"text\": \"Name\"}]}. "
        "Use the id only for numbered boxes; for unnumbered text use id 0."
    )
    return system_prompt, user_prompt


def _normalize_label_box(box: Any, iw: int, ih: int) -> Optional[Tuple[int, int, int, int]]:
    try:
        vals = [float(v) for v in box]
        if len(vals) != 4:
            return None
        x1, y1, x2, y2 = vals
        if x2 <= x1 or y2 <= y1:
            return None
        x1 = max(0.0, min(float(iw), x1))
        y1 = max(0.0, min(float(ih), y1))
        x2 = max(0.0, min(float(iw), x2))
        y2 = max(0.0, min(float(ih), y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            return None
        return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
    except Exception:
        return None


def _read_poster_labels(img: np.ndarray, box_count: int = 0) -> Dict[int, Dict[str, Any]]:
    client = get_label_client()
    if client is None:
        return {}
    if isinstance(img, (bytes, bytearray)):
        img = _decode_image_bytes(bytes(img), max_side=POSTER_LABEL_MAX_SIDE * 2)
        if img is None:
            return {}
    if img is None:
        return {}
    try:
        from google.genai import types

        sys_p, usr_p = _poster_label_prompt(max(1, box_count))
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        )
        h, w = img.shape[:2]
        scale = min(1.0, POSTER_LABEL_MAX_SIDE / float(max(h, w)))
        if scale < 1.0:
            label_img = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            label_img = img
        ok, buf = cv2.imencode(".jpg", label_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok or not buf:
            return {}
        image_bytes = buf.tobytes()
        del buf

        def call_label_model() -> str:
            resp = client.models.generate_content(
                model=POSTER_LABEL_MODEL,
                contents=[types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")],
                config=config,
            )
            return resp.text or ""

        text = _call_with_timeout(
            call_label_model,
            max(5.0, POSTER_LABEL_HTTP_TIMEOUT_MS / 1000.0),
            default=None,
        )
        if not text or isinstance(text, tuple):
            return {}
        parsed = _extract_json_block(text)
        if not parsed or not isinstance(parsed.get("labels"), list):
            return {}
        labels: Dict[int, Dict[str, Any]] = {}
        for item in parsed["labels"]:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            try:
                box_id = int(item.get("id"))
            except Exception:
                continue
            labels[box_id] = {"text": " ".join(text.split()), "id": box_id}
        return labels
    except Exception:
        return {}


def _collect_labels(future: Any, deadline: float) -> Dict[int, Dict[str, Any]]:
    if future is None:
        return {}
    try:
        labels = future.result(timeout=max(0.0, deadline - time.monotonic()))
    except Exception:
        return {}
    if isinstance(labels, dict):
        return dict(labels)
    return {}


def _strict_name_row(conn: sqlite3.Connection, name: str) -> Optional[sqlite3.Row]:
    cleaned = _clean_person_name(name)
    if not cleaned:
        return None
    row = conn.execute(
        "SELECT * FROM politicians WHERE name = ? ORDER BY id DESC LIMIT 1",
        (cleaned,),
    ).fetchone()
    return row


def _strict_name_row_from_text(conn: sqlite3.Connection, label: Dict[str, Any]) -> Optional[sqlite3.Row]:
    for raw in (label.get("latin"), label.get("text")):
        if not raw:
            continue
        row = _strict_name_row(conn, str(raw))
        if row is not None:
            return row
    return None
_POLITICIAN_TERMS = (
    "chief minister",
    "sarpanch",
    "mayor",
    "councillor",
    "mlc",
)


def _mentions_politician(text: str) -> bool:
    low = (text or "").lower()
    for term in _POLITICIAN_TERMS:
        if re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", low):
            return True
    return False


def _wiki_json(url: str) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "SmartVoter/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=WEB_LOOKUP_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _wiki_summary(title: str) -> Optional[Dict[str, Any]]:
    slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
    return _wiki_json(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}")


def _wiki_search_title(name: str) -> str:
    query = urllib.parse.quote(f'"{name}" Indian politician')
    data = _wiki_json(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
        f"&srlimit=1&srsearch={query}"
    )
    if not data:
        return ""
    hits = (data.get("query") or {}).get("search") or []
    if not hits or not isinstance(hits[0], dict):
        return ""
    return str(hits[0].get("title") or "")


def _load_known_labels(conn: sqlite3.Connection) -> Dict[str, List[str]]:
    global known_labels_loaded
    with known_label_lock:
        if known_labels_loaded:
            return known_labels
        for field in ("party", "constituency", "state"):
            values = [
                str(row[0]).strip()
                for row in conn.execute(
                    f"SELECT DISTINCT {field} FROM politicians "
                    f"WHERE {field} IS NOT NULL AND trim({field}) != ''"
                )
            ]
            min_len = 2 if field == "party" else 4
            kept = {
                value
                for value in values
                if len(value) >= min_len and value.upper() not in ("N/A", "NA", "NONE")
            }
            known_labels[field] = sorted(kept, key=len, reverse=True)
        known_labels_loaded = True
        return known_labels


def _match_known_label(text: str, values: List[str], strict_case: bool = False) -> str:
    body = text or ""
    if not body.strip():
        return ""
    low = body.lower()
    for value in values:
        if strict_case:
            if value in body:
                return value
        elif value.lower() in low:
            return value
    return ""


def _fetch_public_person_info(name: str, labels: Dict[str, List[str]]) -> Optional[Dict[str, Any]]:
    summary = _wiki_summary(name)
    if not summary or summary.get("type") == "disambiguation":
        title = _wiki_search_title(name)
        summary = _wiki_summary(title) if title else None
    if not summary or summary.get("type") == "disambiguation":
        return None
    extract = str(summary.get("extract") or "").strip()
    description = str(summary.get("description") or "").strip()
    page_title = str(summary.get("title") or name).strip()
    haystack = f"{page_title} {description} {extract}"
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]{3,}", name)]
    if not tokens or not all(tok in haystack.lower() for tok in tokens):
        return None
    if not _mentions_politician(haystack):
        return None
    source_url = ((summary.get("content_urls") or {}).get("desktop") or {}).get("page") or ""
    if not source_url:
        source_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(page_title.replace(" ", "_"))
    return {
        "name": page_title,
        "summary": extract[:600],
        "party": _match_known_label(haystack, labels.get("party") or [], strict_case=True),
        "constituency": _match_known_label(haystack, labels.get("constituency") or []),
        "state": _match_known_label(haystack, labels.get("state") or []),
        "source_url": source_url,
        "source": "wikipedia",
    }


def _web_lookup_person(name: str, labels: Dict[str, List[str]]) -> Optional[Dict[str, Any]]:
    key = _name_key(name)
    if not key:
        return None
    now = time.time()
    with web_lookup_lock:
        cached = web_lookup_cache.get(key)
        if cached and now - float(cached.get("ts", 0.0)) < WEB_LOOKUP_TTL:
            return cached.get("value")
    value = _fetch_public_person_info(name, labels)
    with web_lookup_lock:
        web_lookup_cache[key] = {"ts": now, "value": value}
    return value


def _attach_web_info(results: List[Dict[str, Any]], names_by_index: Dict[int, str]) -> None:
    if not names_by_index:
        return
    if not WEB_LOOKUP_ENABLED:
        for idx, name in names_by_index.items():
            if 0 <= idx < len(results):
                results[idx]["web_info"] = {"name": name, "source": "poster"}
        return
    conn = get_db_connection()
    try:
        labels = dict(_load_known_labels(conn))
    finally:
        conn.close()

    def worker() -> Dict[int, Optional[Dict[str, Any]]]:
        found: Dict[int, Optional[Dict[str, Any]]] = {}
        for idx, name in names_by_index.items():
            found[idx] = _web_lookup_person(name, labels)
        return found

    infos = _call_with_timeout(worker, WEB_LOOKUP_BUDGET, {}) or {}
    for idx, name in names_by_index.items():
        if idx < 0 or idx >= len(results):
            continue
        info = infos.get(idx) if isinstance(infos, dict) else None
        if not info:
            info = {"name": name, "source": "poster"}
        else:
            info = dict(info)
            info.setdefault("name", name)
        results[idx]["web_info"] = info
        print(
            f"[SCAN] Poster name attached: face {idx + 1} -> {info.get('name')!r} "
            f"party={info.get('party')!r} state={info.get('state')!r} source={info.get('source')!r}",
            flush=True,
        )


def _normalize_vec(vec: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 0:
        return None
    return (arr / norm).astype(np.float32)


def _recognition_model():
    app_obj = get_face_app()
    if app_obj is None:
        return None
    models = getattr(app_obj, "models", None) or {}
    return models.get("recognition")


def _padded_crop_bounds(bbox, iw: int, ih: int) -> Optional[Tuple[float, float, float, float]]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    pad_x = max(1.0, (x2 - x1) * 0.2)
    pad_y = max(1.0, (y2 - y1) * 0.25)
    cx1 = max(0.0, x1 - pad_x)
    cy1 = max(0.0, y1 - pad_y)
    cx2 = min(float(iw), x2 + pad_x)
    cy2 = min(float(ih), y2 + pad_y)
    if cx2 - cx1 < 1 or cy2 - cy1 < 1:
        return None
    return (cx1, cy1, cx2, cy2)


def _upscale_face_crop(crop: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], float]:
    if crop is None or crop.size == 0:
        return crop, 1.0
    h, w = crop.shape[:2]
    smallest = min(h, w)
    if smallest <= 0 or smallest >= FACE_MIN_CROP_SIDE:
        return crop, 1.0
    scale = min(4.0, FACE_MIN_CROP_SIDE / float(smallest))
    resized = cv2.resize(
        crop,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_CUBIC,
    )
    return resized, scale


def _detection_face_embedding(
    img: np.ndarray,
    bbox: List[float],
    kps: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Align and embed one face crop taken from the ORIGINAL image.

    The detector only sees a resized copy. This crop keeps full detail, so
    small faces on a large poster stay sharp for recognition.
    """
    try:
        ih, iw = img.shape[:2]
        bounds = _padded_crop_bounds(bbox, iw, ih)
        if bounds is None:
            return None
        cx1, cy1, cx2, cy2 = [int(round(v)) for v in bounds]
        crop = img[cy1:cy2, cx1:cx2]
        if crop is None or crop.size == 0:
            return None
        crop, up = _upscale_face_crop(crop)
        if kps is not None:
            pts = np.asarray(kps, dtype=np.float32).reshape(-1, 2).copy()
            if pts.shape[0] < 5:
                return None
            pts[:, 0] -= cx1
            pts[:, 1] -= cy1
            if up != 1.0:
                pts *= up
            from insightface.utils import face_align

            aligned = face_align.norm_crop(crop, landmark=pts, image_size=FACE_ALIGN_SIZE)
        else:
            aligned = cv2.resize(
                crop, (FACE_ALIGN_SIZE, FACE_ALIGN_SIZE), interpolation=cv2.INTER_CUBIC
            )
        if aligned is None or aligned.size == 0:
            return None
        rec_model = _recognition_model()
        if rec_model is None:
            return None
        feat = rec_model.get_feat(aligned)
        del aligned, crop
        return _normalize_vec(np.asarray(feat).reshape(-1))
    except Exception:
        return None


class _FaceDet:
    """One detection. Box and keypoints are in ORIGINAL image pixels."""

    __slots__ = ("bbox", "kps", "det_score")

    def __init__(self, bbox: List[int], kps: Optional[np.ndarray], det_score: float):
        self.bbox = bbox
        self.kps = kps
        self.det_score = det_score


def _detect_faces_only(app_obj: Any, scan_img: np.ndarray) -> List[_FaceDet]:
    """Run the detector only. Recognition runs later on full-res crops."""
    out: List[_FaceDet] = []
    det_model = getattr(app_obj, "det_model", None)
    if det_model is not None and hasattr(det_model, "detect"):
        try:
            bboxes, kpss = det_model.detect(scan_img, max_num=0)
        except TypeError:
            try:
                bboxes, kpss = det_model.detect(scan_img)
            except Exception:
                bboxes, kpss = None, None
        except Exception:
            bboxes, kpss = None, None
        if bboxes is not None:
            for i in range(len(bboxes)):
                row = bboxes[i]
                score = float(row[4]) if len(row) > 4 else 1.0
                kps = np.asarray(kpss[i], dtype=np.float32) if kpss is not None else None
                out.append(_FaceDet([float(v) for v in row[:4]], kps, score))
            return out
    # Older InsightFace builds: use the full pass, keep only the boxes.
    try:
        for f in app_obj.get(scan_img) or []:
            out.append(
                _FaceDet(
                    [float(v) for v in f.bbox],
                    getattr(f, "kps", None),
                    float(getattr(f, "det_score", 0.0) or 0.0),
                )
            )
    except Exception:
        return []
    return out


def _map_det_to_original(
    f: _FaceDet,
    scale: float,
    sw: int,
    iw: int,
    ih: int,
    is_flipped: bool,
) -> _FaceDet:
    """Map a detection on the resized (maybe mirrored) copy to full-res pixels."""
    x1, y1, x2, y2 = f.bbox
    kps = f.kps
    if is_flipped:
        x1, x2 = sw - x2, sw - x1
        if kps is not None:
            kps = np.asarray(kps, dtype=np.float32).reshape(-1, 2).copy()
            kps[:, 0] = float(sw) - kps[:, 0]
            # Mirroring swaps the left/right eye and mouth-corner order. Put
            # the pairs back, or face_align builds a wrong (mirrored) crop.
            if kps.shape[0] >= 5:
                kps[[0, 1]] = kps[[1, 0]]
                kps[[3, 4]] = kps[[4, 3]]
    inv = 1.0 / float(scale) if scale else 1.0
    bbox = [
        max(0, min(iw, int(round(x1 * inv)))),
        max(0, min(ih, int(round(y1 * inv)))),
        max(0, min(iw, int(round(x2 * inv)))),
        max(0, min(ih, int(round(y2 * inv)))),
    ]
    kps_orig = None
    if kps is not None:
        kps_orig = np.asarray(kps, dtype=np.float32).reshape(-1, 2) * inv
    return _FaceDet(bbox, kps_orig, f.det_score)


def _detect_face_tiles(app_obj: Any, scan_img: np.ndarray) -> List[_FaceDet]:
    """Overlapping 60% tiles, used only when the whole pass finds few faces.

    Tiles are cut from the resized copy, so memory stays small. The detector
    sees each tile larger, which helps small faces on busy posters.
    """
    sh, sw = scan_img.shape[:2]
    tw = int(sw * 0.6)
    th = int(sh * 0.6)
    if tw < 64 or th < 64:
        return []
    xs = [0] if sw <= tw else [0, sw - tw]
    ys = [0] if sh <= th else [0, sh - th]
    out: List[_FaceDet] = []
    for oy in ys:
        for ox in xs:
            tile = scan_img[oy:oy + th, ox:ox + tw]
            if tile.size == 0:
                continue
            for f in _detect_faces_only(app_obj, tile):
                box = [f.bbox[0] + ox, f.bbox[1] + oy, f.bbox[2] + ox, f.bbox[3] + oy]
                kps = None
                if f.kps is not None:
                    kps = (
                        np.asarray(f.kps, dtype=np.float32).reshape(-1, 2)
                        + np.array([ox, oy], dtype=np.float32)
                    )
                out.append(_FaceDet(box, kps, f.det_score))
            del tile
    return out


def _detect_with_insightface(img: np.ndarray, iw: int, ih: int) -> List[Dict[str, Any]]:
    app_obj = get_face_app()
    if app_obj is None:
        return []
    ensure_face_index()
    scan_img, scale = _resize_for_scan(img, max_dim=SCAN_DET_MAX_DIM)
    _sh, sw = scan_img.shape[:2]

    # Detection-only passes. Recognition runs later on full-detail crops.
    dets: List[_FaceDet] = []
    for f in _detect_faces_only(app_obj, scan_img):
        dets.append(_map_det_to_original(f, scale, sw, iw, ih, False))
    flipped_img = cv2.flip(scan_img, 1)
    for f in _detect_faces_only(app_obj, flipped_img):
        dets.append(_map_det_to_original(f, scale, sw, iw, ih, True))
    del flipped_img

    # Small faces on a big poster: add overlapping tiles only when needed.
    if SCAN_TILE_DETECT and len(dets) < 3 and max(iw, ih) >= SCAN_TILE_MIN_SIDE:
        for f in _detect_face_tiles(app_obj, scan_img):
            dets.append(_map_det_to_original(f, scale, sw, iw, ih, False))
    del scan_img
    gc.collect()

    # Drop duplicate detections before paying for recognition.
    unique_dets: List[_FaceDet] = []
    for f in sorted(dets, key=lambda d: d.det_score, reverse=True):
        if any(_boxes_duplicate(f.bbox, u.bbox) for u in unique_dets):
            continue
        unique_dets.append(f)
    dets = unique_dets
    del unique_dets
    det_groups: List[List[_FaceDet]] = [dets]

    with face_index_lock:
        mat = face_matrix
        ids_snapshot = list(face_ids)

    raw_faces: List[Dict[str, Any]] = []
    matched_rows: Dict[int, sqlite3.Row] = {}
    name_cache: Dict[int, str] = {}
    conn = get_db_connection()
    try:
        for det_list in det_groups:
            for f in det_list:
                det_score = float(getattr(f, "det_score", 0.0) or 0.0)
                if det_score < 0.25:
                    continue
                x1, y1, x2, y2 = [int(v) for v in f.bbox]
                if (x2 - x1) < 14 or (y2 - y1) < 14:
                    continue

                match_obj = None
                best_score_val = -1.0
                similarity_computed = False
                best_id_for_log: Optional[int] = None
                best_name_for_log = ""
                db_reason = ""
                # Recognition always uses a crop from the ORIGINAL image.
                emb = _detection_face_embedding(img, f.bbox, f.kps)

                if mat is None or not ids_snapshot:
                    db_reason = "no DB embedding index loaded"
                elif emb is None:
                    db_reason = "no face embedding computed"
                elif mat.shape[1] != emb.shape[0]:
                    db_reason = f"embedding dim mismatch (db={mat.shape[1]}, face={emb.shape[0]})"
                else:
                    q_vec = np.asarray(emb, dtype=np.float32)
                    q_norm = float(np.linalg.norm(q_vec))
                    if q_norm > 0:
                        q_vec = q_vec / q_norm
                    scores = mat @ q_vec
                    best_idx = int(np.argmax(scores))
                    best_score_val = float(scores[best_idx])
                    best_id_for_log = ids_snapshot[best_idx]
                    similarity_computed = True

                    if best_score_val >= LOCAL_MATCH_THRESHOLD:
                        best_id = best_id_for_log
                        if best_id not in matched_rows:
                            row = conn.execute("SELECT * FROM politicians WHERE id = ?", (best_id,)).fetchone()
                            if row:
                                matched_rows[best_id] = row
                        if best_id in matched_rows:
                            conf_pct = round(max(0.0, min(100.0, best_score_val * 100.0)), 1)
                            match_obj = row_to_profile(matched_rows[best_id], confidence=conf_pct)
                            db_reason = f"similarity {best_score_val:.3f} >= threshold {LOCAL_MATCH_THRESHOLD:.2f} -> ACCEPTED"
                        else:
                            db_reason = f"similarity {best_score_val:.3f} >= threshold {LOCAL_MATCH_THRESHOLD:.2f} but id {best_id} missing in DB -> REJECTED"
                    else:
                        db_reason = f"similarity {best_score_val:.3f} < threshold {LOCAL_MATCH_THRESHOLD:.2f} -> REJECTED"

                

                if best_id_for_log is not None:
                    if best_id_for_log in matched_rows:
                        best_name_for_log = matched_rows[best_id_for_log]["name"] or ""
                    else:
                        if best_id_for_log not in name_cache:
                            nrow = conn.execute(
                                "SELECT name FROM politicians WHERE id = ?", (best_id_for_log,)
                            ).fetchone()
                            name_cache[best_id_for_log] = (nrow["name"] or "") if nrow else ""
                        best_name_for_log = name_cache[best_id_for_log]

                raw_faces.append({
                    "bbox": [x1, y1, x2, y2],
                    "match": match_obj,
                    "_score": det_score,
                    "_db_debug": {
                        "det_score": round(det_score, 4),
                        "candidate_id": best_id_for_log,
                        "candidate_name": best_name_for_log,
                        "similarity": (round(best_score_val, 4) if similarity_computed else None),
                        "threshold": LOCAL_MATCH_THRESHOLD,
                        "accepted": match_obj is not None,
                        "reason": db_reason or "no candidate evaluated",
                    },
                })
    finally:
        conn.close()

    deduped: List[Dict[str, Any]] = []
    for cand in sorted(raw_faces, key=lambda c: c["_score"], reverse=True):
        if any(_boxes_duplicate(cand["bbox"], ex["bbox"]) for ex in deduped):
            continue
        deduped.append({
            "bbox": cand["bbox"],
            "match": cand["match"],
            "_db_debug": cand.get("_db_debug"),
        })
    deduped.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    return deduped[:8]


def _keep_alive_loop() -> None:
    while True:
        time.sleep(max(30.0, KEEP_ALIVE_INTERVAL_SECONDS))
        try:
            req = urllib.request.Request(
                KEEP_ALIVE_URL, headers={"User-Agent": "SmartVoter-keepalive/1.0"}, method="GET"
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                resp.read(256)
        except Exception:
            pass


@app.on_event("startup")
def on_startup():
    try:
        ensure_schema()
    except Exception:
        pass
    if KEEP_ALIVE_INTERVAL_SECONDS > 0 and KEEP_ALIVE_URL:
        threading.Thread(target=_keep_alive_loop, daemon=True).start()
    if _IS_TMP_RUNTIME:
        # Serverless / Render free (512 MB): no warm-up thread, so /health
        # stays instant. The small buffalo_sc pack loads lazily on first /scan.
        return
    threading.Thread(target=_warmup_face_engine, daemon=True).start()


@app.get("/")
def serve_home():
    if os.path.exists(INDEX_PATH):
        return FileResponse(INDEX_PATH, headers={"Cache-Control": "no-store, must-revalidate"})
    raise HTTPException(status_code=404, detail="index.html not found")


@app.get("/health")
def health_check():
    # Probe friendly: no DB call, no face-model load, no external API call.
    active = "insightface-only"
    if _active_gemini_key():
        active = f"gemini:{GEMINI_VISION_MODEL}"
    elif _active_groq_key():
        active = f"groq:{GROQ_VISION_MODEL}"
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - _APP_STARTED_AT),
        "active_engine": active,
        "gemini_enabled": bool(_active_gemini_key()),
        "groq_enabled": bool(_active_groq_key()),
        "scan_busy": face_infer_lock.locked(),
    }


@app.get("/ping", include_in_schema=False)
def ping_check():
    return {"status": "ok", "uptime_seconds": int(time.time() - _APP_STARTED_AT)}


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




def _poster_pair_fallback(
    results: List[Dict[str, Any]],
    local_faces: List[Dict[str, Any]],
    iw: int,
    ih: int,
    label_future: Any,
    deadline: float,
) -> Dict[int, str]:
    loose_names: Dict[int, str] = {}
    unresolved = [i for i, r in enumerate(results) if r.get("match") is None]
    if not unresolved or label_future is None:
        return loose_names

    labels = _collect_labels(label_future, deadline)
    if not labels:
        return loose_names

    conn = get_db_connection()
    try:
        for box_id, label in sorted(labels.items()):
            if box_id == 0:
                name = label.get("text") or ""
                if not name:
                    continue
                if re.search(r"[A-Za-z]{3,}", name) or any(ord(ch) > 127 for ch in name):
                    for idx in unresolved:
                        if idx not in loose_names:
                            loose_names[idx] = name
                            print(
                                f"[SCAN] Poster label pairing: unnumbered label {name!r} "
                                f"attached to face {idx + 1}",
                                flush=True,
                            )
                            break
                continue
            if not (1 <= box_id <= len(local_faces)):
                continue
            idx = box_id - 1
            if idx < 0 or idx >= len(results) or results[idx].get("match") is not None:
                continue
            row = _strict_name_row_from_text(conn, label)
            if row is not None:
                results[idx]["match"] = row_to_profile(row)
                print(
                    f"[SCAN] Poster label pairing: face {box_id} -> {row['name']!r} "
                    f"(id={row['id']}, label {label.get('text')!r})",
                    flush=True,
                )
                continue
            name = label.get("text") or ""
            if not name:
                continue
            if re.search(r"[A-Za-z]{3,}", name) or any(ord(ch) > 127 for ch in name):
                loose_names[idx] = name
                print(
                    f"[SCAN] Poster label pairing: face {box_id} label {name!r} "
                    f"not in database -> poster name",
                    flush=True,
                )
    finally:
        conn.close()
    return loose_names


@app.post("/scan")
def scan_poster(file: UploadFile = File(...)):
    """Scan one poster.

    This is a normal (sync) endpoint, so FastAPI runs it in the threadpool.
    /health stays free while the model works, and a slow scan cannot block it.
    """
    started = time.monotonic()
    img: Optional[np.ndarray] = None
    raw = b""
    label_pool: Optional[ThreadPoolExecutor] = None
    try:
        max_bytes = max(1, SCAN_MAX_UPLOAD_MB) * 1024 * 1024
        try:
            file.file.seek(0)
        except Exception:
            pass
        raw = file.file.read(max_bytes + 1) or b""
        if not raw:
            return _scan_error(400, "Empty image uploaded")
        if len(raw) > max_bytes:
            print(f"[SCAN] Upload rejected: over {SCAN_MAX_UPLOAD_MB} MB", flush=True)
            return _scan_error(
                413,
                f"Photo is too large (limit {SCAN_MAX_UPLOAD_MB} MB). "
                "Send a smaller photo or a lower-quality copy.",
            )

        img = _decode_image_bytes(raw, max_side=SCAN_MAX_DECODE_SIDE)
        raw = b""
        if img is None:
            return _scan_error(400, "Invalid image format")

        ih, iw = img.shape[:2]
        print(f"[SCAN] Decoded {iw}x{ih}", flush=True)

        # One ONNX pass at a time. Wait briefly instead of risking an OOM kill.
        if not face_infer_lock.acquire(timeout=SCAN_QUEUE_TIMEOUT):
            return _scan_error(
                503,
                "The server is busy with another poster. Try again in a few seconds.",
                retry_after=15,
            )
        try:
            local_faces = _detect_with_insightface(img, iw, ih)
        finally:
            face_infer_lock.release()
        gc.collect()

        label_future = None
        label_deadline = time.monotonic() + POSTER_LABEL_TIMEOUT
        if local_faces and len(local_faces) >= 2 and _active_gemini_key():
            try:
                boxed_bytes = _build_boxed_poster(img, local_faces)
            except Exception as exc:
                print("Poster label image error:", exc, flush=True)
                boxed_bytes = None
            if boxed_bytes is None:
                boxed_bytes = _encode_jpeg(img, POSTER_LABEL_MAX_SIDE)
            if boxed_bytes:
                label_pool = ThreadPoolExecutor(max_workers=1)
                label_future = label_pool.submit(
                    _read_poster_labels, boxed_bytes, len(local_faces)
                )
                boxed_bytes = None

        vision_map: Dict[int, Dict[str, Any]] = {}
        engine_used = "insightface-only"
        vision_errors: List[str] = []

        if local_faces:
            composite_bytes = None
            try:
                composite_bytes = _build_composite_image(img, local_faces)
            except Exception as exc:
                print("Composite build error:", exc, flush=True)
            vision_items: Optional[List[Dict[str, Any]]] = None

            if composite_bytes is None:
                vision_errors.append("composite image build failed")
                print("Stage 2 error: composite image build failed", flush=True)
            else:
                if _active_gemini_key():
                    vision_items, gemini_err = _identify_composite_with_gemini(composite_bytes, len(local_faces))
                    if vision_items is not None:
                        engine_used = f"gemini:{GEMINI_VISION_MODEL}"
                    elif gemini_err:
                        vision_errors.append(gemini_err)

                if (
                    vision_items is None
                    and _active_groq_key()
                    and (time.monotonic() - started) < (SCAN_REQUEST_BUDGET - 15.0)
                ):
                    groq_items, groq_err = _identify_composite_with_groq(composite_bytes, len(local_faces))
                    if groq_items is not None:
                        vision_items = groq_items
                        engine_used = f"groq:{GROQ_VISION_MODEL}"
                    elif groq_err:
                        vision_errors.append(groq_err)

                if vision_items is None and not _active_gemini_key() and not _active_groq_key():
                    vision_errors.append(
                        "no vision API key configured (set GEMINI_API_KEY or GROQ_API_KEY); using local embeddings only"
                    )

            if vision_items:
                for item in vision_items:
                    if not isinstance(item, dict):
                        continue
                    try:
                        bid = int(item.get("box_id"))
                    except Exception:
                        continue
                    if 1 <= bid <= len(local_faces):
                        vision_map[bid] = item

        vision_err = "; ".join(vision_errors) if vision_errors else None
        if vision_err:
            print(f"Stage 2 vision error: {vision_err}", flush=True)

        results: List[Dict[str, Any]] = []
        conn = get_db_connection()
        try:
            for idx, lf in enumerate(local_faces):
                box_id = idx + 1
                dbg = lf.get("_db_debug") or {}
                print(
                    f"[SCAN] Face {box_id} bbox={lf.get('bbox')} det_score={dbg.get('det_score', 'n/a')}",
                    flush=True,
                )
                if dbg:
                    print(
                        f"[SCAN] Face {box_id} Stage 1 DB match: candidate_id={dbg.get('candidate_id')} "
                        f"candidate={dbg.get('candidate_name')!r} similarity={dbg.get('similarity')} "
                        f"threshold={dbg.get('threshold')} "
                        f"-> {'ACCEPTED' if dbg.get('accepted') else 'REJECTED'} ({dbg.get('reason')})",
                        flush=True,
                    )
                else:
                    print(f"[SCAN] Face {box_id} Stage 1 DB match: no diagnostics available", flush=True)

                if lf.get("match") is not None and lf["match"].get("is_local") == 1:
                    m = lf["match"]
                    print(
                        f"[SCAN] Face {box_id} Stage 2: skipped because local candidate "
                        f"id={m.get('id')} name={m.get('name')!r} matched in Stage 1",
                        flush=True,
                    )
                    print(f"[SCAN] Face {box_id} FINAL: match={m.get('name')!r} (id={m.get('id')}, local)", flush=True)
                    results.append({"bbox": lf["bbox"], "match": m})
                    continue

                v_info = vision_map.get(box_id)
                if v_info is not None:
                    if v_info.get("is_ui_avatar") is True:
                        print(f"[SCAN] Face {box_id} Stage 2: is_ui_avatar=true -> treated as UI/non-human", flush=True)
                        if lf.get("match") is not None:
                            m = lf["match"]
                            print(f"[SCAN] Face {box_id} Stage 2: falling back to Stage 1 match {m.get('name')!r}", flush=True)
                            print(f"[SCAN] Face {box_id} FINAL: match={m.get('name')!r} (id={m.get('id')})", flush=True)
                            results.append({"bbox": lf["bbox"], "match": m})
                        else:
                            print(f"[SCAN] Face {box_id} Stage 2: no Stage 1 fallback -> None", flush=True)
                            print(f"[SCAN] Face {box_id} FINAL: match=None", flush=True)
                        continue

                    person_name = _clean_person_name(v_info.get("person_name"))
                    v_conf = _vision_confidence(v_info)
                    v_evidence = str(v_info.get("evidence_text") or "")
                    print(
                        f"[SCAN] Face {box_id} Stage 2 vision: name={person_name!r} confidence={v_conf:.2f} "
                        f"evidence={v_evidence!r}",
                        flush=True,
                    )
                    match_obj: Optional[Dict[str, Any]] = None
                    if person_name and not _name_looks_like_ui_junk(person_name):
                        db_row = _lookup_db_by_name(conn, person_name, str(v_info.get("state") or ""))
                        if db_row is not None:
                            match_obj = row_to_profile(db_row)
                            print(
                                f"[SCAN] Face {box_id} Stage 2: name lookup HIT id={match_obj.get('id')} "
                                f"name={match_obj.get('name')!r} -> database match",
                                flush=True,
                            )
                        else:
                            print(
                                f"[SCAN] Face {box_id} Stage 2: name lookup MISS for {person_name!r} "
                                f"(confidence {v_conf:.2f}) -> no database match",
                                flush=True,
                            )
                    elif person_name:
                        print(
                            f"[SCAN] Face {box_id} Stage 2: rejected non-name/UI text {person_name!r} -> None",
                            flush=True,
                        )
                    else:
                        print(f"[SCAN] Face {box_id} Stage 2: empty vision name -> None", flush=True)

                    if match_obj is None:
                        match_obj = lf.get("match")
                        if match_obj is not None:
                            print(
                                f"[SCAN] Face {box_id} Stage 2: falling back to Stage 1 match "
                                f"{match_obj.get('name')!r}",
                                flush=True,
                            )
                    if match_obj is not None:
                        src = "local" if match_obj.get("is_local") == 1 else "vision/db"
                        print(
                            f"[SCAN] Face {box_id} FINAL: match={match_obj.get('name')!r} "
                            f"(id={match_obj.get('id')}, source={src})",
                            flush=True,
                        )
                    else:
                        print(f"[SCAN] Face {box_id} FINAL: match=None", flush=True)
                    results.append({"bbox": lf["bbox"], "match": match_obj})
                else:
                    print(f"[SCAN] Face {box_id} Stage 2: no vision item returned for this box", flush=True)
                    m = lf.get("match")
                    if m is not None:
                        print(
                            f"[SCAN] Face {box_id} FINAL: match={m.get('name')!r} (id={m.get('id')}, Stage 1 only)",
                            flush=True,
                        )
                    else:
                        print(f"[SCAN] Face {box_id} FINAL: match=None", flush=True)
                    results.append({"bbox": lf["bbox"], "match": m})
        finally:
            conn.close()

        if time.monotonic() - started > SCAN_REQUEST_BUDGET:
            # Optional stage. Drop it instead of letting Render time the request out.
            print("[SCAN] Budget reached: skipping poster-text fallback", flush=True)
            if label_pool is not None:
                label_pool.shutdown(wait=False, cancel_futures=True)
                label_pool = None
            label_future = None
            label_deadline = 0.0

        loose_names = _poster_pair_fallback(
            results, local_faces, iw, ih, label_future, label_deadline
        )
        for idx in range(len(results)):
            if results[idx].get("match") is not None or idx in loose_names:
                continue
            v_info = vision_map.get(idx + 1) or {}
            v_name = _clean_person_name(v_info.get("person_name"))
            if v_name and not _name_looks_like_ui_junk(v_name):
                loose_names[idx] = v_name
        if loose_names:
            _attach_web_info(results, loose_names)

        # --- name‑level deduplication (keep one entry per distinct leader) ---
        seen_names: Dict[str, int] = {}
        seen_boxes: List[List[int]] = []
        deduped: List[Dict[str, Any]] = []
        for r in results:
            # prefer DB match name, then web_info name, then loose/poster name
            if r.get("match") and r["match"].get("name"):
                name = r["match"]["name"]
            elif r.get("web_info") and r["web_info"].get("name"):
                name = r["web_info"]["name"]
            elif r.get("match") and r["match"].get("poster_name"):
                name = r["match"]["poster_name"]
            else:
                name = ""
            key = _name_key(name)
            box = r.get("bbox") or []
            # collapse same‑person by name first
            if key and key in seen_names:
                # already have this person; skip duplicate entry
                continue
            # collapse by box similarity when name is unknown (e.g. repeated collage faces)
            if not key and any(_boxes_duplicate(box, prev) for prev in seen_boxes):
                continue
            if key:
                seen_names[key] = len(deduped)
            if box:
                seen_boxes.append(box)
            deduped.append(r)
        results = deduped

        results.sort(key=lambda r: (0 if r["match"] else 1, r["bbox"][0]))
        names_log = [r["match"]["name"] if r["match"] else "Unknown" for r in results]
        print(f"Scan OK [{engine_used}]: {names_log}", flush=True)

        print(f"[SCAN] Done in {time.monotonic() - started:.1f}s", flush=True)
        return JSONResponse(
            status_code=200,
            content={
                "engine": engine_used,
                "vision_error": vision_err,
                "image_width": iw,
                "image_height": ih,
                "faces": results,
            },
        )
    except ScanBusyError as exc:
        return _scan_error(503, str(exc), retry_after=15)
    except MemoryError:
        print("[SCAN] MemoryError: photo too large for this instance", flush=True)
        gc.collect()
        return _scan_error(
            507,
            "The server ran out of memory for this photo. Try a smaller photo.",
        )
    except HTTPException as exc:
        return _scan_error(exc.status_code, str(exc.detail))
    except Exception as exc:
        print("Scan processing error:\n" + traceback.format_exc(), flush=True)
        return _scan_error(500, f"Scan processing error: {str(exc)[:300]}")
    finally:
        img = None
        raw = b""
        if label_pool is not None:
            label_pool.shutdown(wait=False, cancel_futures=True)
        gc.collect()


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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
