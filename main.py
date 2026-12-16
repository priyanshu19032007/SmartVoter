import os





try:





    from dotenv import load_dotenv





    load_dotenv()





except Exception:





    pass





os.environ["OMP_NUM_THREADS"] = "1"





os.environ["OPENBLAS_NUM_THREADS"] = "1"





os.environ["MKL_NUM_THREADS"] = "1"





os.environ["NUMEXPR_NUM_THREADS"] = "1"





import base64





from datetime import datetime





import gc





import glob





import asyncio
from contextlib import asynccontextmanager
import difflib
import hashlib
import importlib
import json
import re
import shutil
import sqlite3
import threading
import traceback
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed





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





AFFIDAVIT_UPLOADS_DIR = os.environ.get("AFFIDAVIT_UPLOADS_DIR") or (





    os.path.join("/tmp", "uploads", "affidavits")





    if _IS_TMP_RUNTIME





    else os.path.join(BASE_DIR, "uploads", "affidavits")





)





try:





    os.makedirs(AFFIDAVIT_UPLOADS_DIR, exist_ok=True)





except Exception:





    AFFIDAVIT_UPLOADS_DIR = os.path.join("/tmp", "uploads", "affidavits")





    try:





        os.makedirs(AFFIDAVIT_UPLOADS_DIR, exist_ok=True)





    except Exception:





        pass





GEMINI_VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite").strip()





GROQ_BASE_URL = "https://api.groq.com/openai/v1"





GROQ_VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b").strip()





INSIGHTFACE_DET_SIZE = int(os.environ.get("INSIGHTFACE_DET_SIZE", "640"))





FACE_ALIGN_SIZE = int(os.environ.get("FACE_ALIGN_SIZE", "112"))





LOCAL_MATCH_THRESHOLD = 0.38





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
SCAN_WORKING_MAX_DIM = int(os.environ.get("SCAN_WORKING_MAX_DIM", "1600"))
SCAN_REQUEST_BUDGET = float(os.environ.get("SCAN_REQUEST_BUDGET", "22"))
SCAN_QUEUE_TIMEOUT = float(os.environ.get("SCAN_QUEUE_TIMEOUT", "60"))
SCAN_TILE_DETECT = os.environ.get("SCAN_TILE_DETECT", "1").strip().lower() not in ("0", "false", "no")
SCAN_TILE_MIN_SIDE = int(os.environ.get("SCAN_TILE_MIN_SIDE", "2200"))
SCAN_MIN_FACE_PX = int(os.environ.get("SCAN_MIN_FACE_PX", "20"))
SCAN_MAX_EMBED_FACES = int(os.environ.get("SCAN_MAX_EMBED_FACES", "8"))
SCAN_MAX_DETECT_FACES = int(os.environ.get("SCAN_MAX_DETECT_FACES", "16"))
FACE_EMBED_MIN_SIM = float(os.environ.get("FACE_EMBED_MIN_SIM", "0.35"))
FACE_EMBED_MARGIN = float(os.environ.get("FACE_EMBED_MARGIN", "0.03"))
REPEAT_PORTRAIT_SIM = float(os.environ.get("REPEAT_PORTRAIT_SIM", "0.62"))
NAME_FUZZY_MIN_SIM = float(os.environ.get("NAME_FUZZY_MIN_SIM", "0.84"))
NAME_TOKEN_OVERLAP_MIN = float(os.environ.get("NAME_TOKEN_OVERLAP_MIN", "0.66"))
SUPPORTED_UI_LANGS: Dict[str, str] = {
    "en": "English",
    "as": "Assamese",
    "bn": "Bengali",
    "brx": "Bodo",
    "doi": "Dogri",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ks": "Kashmiri",
    "kok": "Konkani",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri (Meitei)",
    "mr": "Marathi",
    "ne": "Nepali",
    "or": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "sat": "Santali",
    "sd": "Sindhi",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}
_ui_translation_cache: Dict[str, Dict[str, str]] = {}
_ui_translation_lock = threading.Lock()
_dyn_translation_cache: Dict[Tuple[str, str], str] = {}
_dyn_translation_lock = threading.Lock()
_BOUNDED_CACHE_MAX = 256
_UI_CACHE_MAX = _BOUNDED_CACHE_MAX
_DYN_CACHE_MAX = _BOUNDED_CACHE_MAX


def _cache_put_bounded(
    cache: Dict[Any, Any],
    key: Any,
    value: Any,
    max_entries: int = _BOUNDED_CACHE_MAX,
) -> None:
    """Insert into an in-memory cache while bounding size for low RAM environments."""
    limit = max(16, int(max_entries or _BOUNDED_CACHE_MAX))
    if key in cache:
        cache.pop(key, None)
    elif len(cache) >= limit:
        evict_n = max(1, len(cache) - limit + 1)
        for old_k in list(cache.keys())[:evict_n]:
            cache.pop(old_k, None)
    cache[key] = value





@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(_warmup_face_engine)
    if KEEP_ALIVE_INTERVAL_SECONDS > 0 and KEEP_ALIVE_URL:
        threading.Thread(target=_keep_alive_loop, daemon=True).start()
    yield


app = FastAPI(title="SmartVoter", lifespan=lifespan)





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
face_names: List[str] = []
face_names_arr: Optional[np.ndarray] = None
gemini_client = None
gemini_client_key = ""
gemini_client_lock = threading.Lock()
_fast_gemini_clients: Dict[Tuple[str, int], Any] = {}





known_labels: Dict[str, List[str]] = {"party": [], "constituency": [], "state": []}





known_labels_loaded = False





known_label_lock = threading.Lock()





web_lookup_cache: Dict[str, Any] = {}





web_lookup_lock = threading.Lock()





live_candidates_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}





LIVE_CANDIDATES_TTL = 86400.0





live_candidates_cache_lock = threading.Lock()





live_ai_overview_cache: Dict[str, Dict[str, Any]] = {}





LIVE_AI_OVERVIEW_TTL = 43200.0





live_ai_overview_cache_lock = threading.Lock()





live_leader_biodata_cache: Dict[str, Dict[str, Any]] = {}





LIVE_LEADER_BIODATA_TTL = 86400.0





live_leader_biodata_cache_lock = threading.Lock()





def _utc_now_iso() -> str:





    return datetime.utcnow().isoformat(timespec="seconds") + "Z"





def _normalize_area_key(area: str) -> str:





    text = re.sub(r"\s+", " ", (area or "").strip().lower())





    return re.sub(r"\s*,\s*", ",", text)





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


def _get_fast_gemini_client(timeout_sec: float = 10.0):
    """Gemini client configured with strict HTTP timeout and single attempt (no retry backoff loops)."""
    key = _active_gemini_key()
    if not key:
        return None
    timeout_ms = max(2000, int(round(timeout_sec * 1000)))
    cache_key = (key, timeout_ms)
    cached = _fast_gemini_clients.get(cache_key)
    if cached is not None:
        return cached
    with gemini_client_lock:
        cached = _fast_gemini_clients.get(cache_key)
        if cached is not None:
            return cached
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            _fast_gemini_clients[cache_key] = client
            return client
        except Exception as exc:
            print("Fast Gemini client error:", exc, flush=True)
            return get_gemini_client()





GOV_LEVEL_ALL = "ALL"
GOV_LEVEL_NATIONAL = "National (PM / MP)"
GOV_LEVEL_STATE = "State (CM / MLA)"
GOV_LEVEL_URBAN = "Urban Local (Nagar Palika / Parishad / Panchayat / Mahanagarpalika)"
GOV_LEVEL_RURAL = "Rural & District (Gram Panchayat / Zilla Parishad)"

VALID_GOVERNANCE_LEVELS = (
    GOV_LEVEL_NATIONAL,
    GOV_LEVEL_STATE,
    GOV_LEVEL_URBAN,
    GOV_LEVEL_RURAL,
)


def _infer_governance_level(
    house: str = "",
    post: str = "",
    explicit_level: str = "",
    local_body: str = "",
) -> str:
    """Classify an Indian civic/political record into one of the 4 standardized governance levels."""
    exp = " ".join((explicit_level or "").split()).strip()
    if exp:
        low_exp = exp.lower()
        for v in VALID_GOVERNANCE_LEVELS:
            if low_exp == v.lower():
                return v
        if low_exp in ("national", "national (pm / mp)", "pm", "mp"):
            return GOV_LEVEL_NATIONAL
        if low_exp in ("state", "state (cm / mla)", "cm", "mla"):
            return GOV_LEVEL_STATE
        if low_exp.startswith("urban"):
            return GOV_LEVEL_URBAN
        if low_exp.startswith("rural"):
            return GOV_LEVEL_RURAL

    blob = " ".join([house or "", post or "", local_body or ""]).lower()
    if any(k in blob for k in (
        "gram panchayat", "sarpanch", "upasarpanch", "panchayat samiti",
        "zilla parishad", "zila parishad", "zp member", "pradhan", "mukhiya", "block pramukh",
    )):
        return GOV_LEVEL_RURAL
    if any(k in blob for k in (
        "nagar palika", "nagarpalika", "nagar parishad", "nagar panchayat",
        "mahanagarpalika", "maha nagar palika", "municipal", "ward",
        "mayor", "mahapaur", "nagaradhyaksha", "nagarsevak", "nagarsevika",
        "corporator", "councillor", "parshad",
    )):
        return GOV_LEVEL_URBAN
    if any(k in blob for k in (
        "chief minister", "vidhan sabha", "vidhan parishad", "state cabinet",
        "legislative assembly", "legislative council", "vidhayak", "amdar", "mlc",
    )) or re.search(r"\b(?:cm|mla)\b", blob):
        return GOV_LEVEL_STATE
    return GOV_LEVEL_NATIONAL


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





                    photo_mime TEXT DEFAULT 'image/jpeg',





                    status TEXT DEFAULT '',





                    affidavit_pdf_url TEXT DEFAULT ''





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





                "status": "TEXT DEFAULT ''",
                "affidavit_pdf_url": "TEXT DEFAULT ''",
                "governance_level": "TEXT DEFAULT ''",
                "local_body": "TEXT DEFAULT ''",
                "post": "TEXT DEFAULT ''",
            }
            for col_name, col_def in extra_cols.items():
                if col_name not in cols:
                    cur.execute(f"ALTER TABLE politicians ADD COLUMN {col_name} {col_def}")

            # Non-destructive backfill for governance_level and local_body on existing rows.
            cur.execute(
                """
                UPDATE politicians
                SET local_body = local_area
                WHERE COALESCE(local_body, '') = '' AND COALESCE(local_area, '') != ''
                """
            )
            missing_rows = cur.execute(
                "SELECT id, COALESCE(house, '') AS house, COALESCE(post, '') AS post, COALESCE(local_body, '') AS local_body, COALESCE(local_area, '') AS local_area FROM politicians WHERE COALESCE(governance_level, '') = ''"
            ).fetchall()
            if missing_rows:
                updates = [
                    (_infer_governance_level(r["house"], r["post"], "", r["local_body"] or r["local_area"]), int(r["id"]))
                    for r in missing_rows
                ]
                cur.executemany("UPDATE politicians SET governance_level = ? WHERE id = ?", updates)

            conn.commit()
            schema_ready = True
        finally:
            conn.close()


def init_db():
    """Ensure schema and non-destructive governance_level backfill are initialized."""
    ensure_schema(force=True)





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
    global face_index, face_index_loaded, face_matrix, face_ids, face_names, face_names_arr
    if face_index_loaded and not force:
        return
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT id, name, embedding FROM politicians WHERE embedding IS NOT NULL"
        ).fetchall()
        items: List[Dict[str, Any]] = []
        vecs: List[np.ndarray] = []
        ids: List[int] = []
        names: List[str] = []
        for r in rows:
            norm_vec = _decode_embedding(r["embedding"])
            if norm_vec is None:
                continue
            nkey = _name_key(r["name"] or "")
            items.append({"id": r["id"], "name_key": nkey, "vec": norm_vec})
            vecs.append(norm_vec)
            ids.append(int(r["id"]))
            names.append(nkey)
        with face_index_lock:
            face_index = items
            face_ids = ids
            face_names = names
            face_names_arr = np.asarray(names, dtype=object) if names else None
            face_matrix = np.vstack(vecs).astype(np.float32) if vecs else None
            face_index_loaded = True
    except Exception:
        pass
    finally:
        conn.close()





def _warmup_face_engine():
    t0 = time.monotonic()
    try:
        ensure_schema()
        get_face_app()
        ensure_face_index()
        _get_fast_gemini_client(timeout_sec=10.0)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        vec_count = 0 if face_matrix is None else int(face_matrix.shape[0])
        print(f"[STARTUP] Preloaded models & face index ({vec_count} vectors) in {elapsed_ms}ms", flush=True)
    except Exception as exc:
        print(f"[STARTUP] Warmup warning: {exc}", flush=True)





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





_LEADER_STATUSES: Dict[str, str] = {





    "ruling": "Ruling",





    "opposition": "Opposition",





    "former": "Former",





    "deceased": "Deceased",





    "candidate": "Candidate",





    "incumbent": "Incumbent",





    "active": "Active",





}





def _normalize_leader_status(value: Any, default: str = "Candidate") -> str:





    raw = str(value or "").strip().lower()





    return _LEADER_STATUSES.get(raw, default)





def _infer_leader_status(profile: Dict[str, Any]) -> str:





    """Conservative status inference. Never guess Deceased or ruling power."""





    explicit = str(profile.get("status") or "").strip().lower()





    if explicit in _LEADER_STATUSES:





        return _LEADER_STATUSES[explicit]





    def is_true(key: str) -> bool:





        val = profile.get(key)





        if isinstance(val, bool):





            return val





        return str(val or "").strip().lower() in ("1", "true", "yes")





    if (





        is_true("deceased")





        or is_true("is_deceased")





        or profile.get("living") is False





        or profile.get("alive") is False





    ):





        return "Deceased"





    house = str(profile.get("house") or "").strip()





    party = str(profile.get("party") or "").strip()





    constituency = str(profile.get("constituency") or "").strip()





    name_l = " ".join(str(profile.get("name") or "").split())





    text_bits = [





        house,





        party,





        constituency,





        str(profile.get("career_brief") or ""),





        str(profile.get("education_details") or ""),





        str(profile.get("previous_parties") or ""),





    ]





    text = " ".join(text_bits).lower()





    if re.search(r"\b(deceased|expired)\b", text):





        return "Deceased"





    if re.match(r"^late\s+", name_l, flags=re.I):





        return "Deceased"





    if is_true("is_ruling") or is_true("ruling") or re.search(r"\bruling\b", text):





        return "Ruling"





    if is_true("is_incumbent") or is_true("incumbent"):





        return "Incumbent"





    if is_true("is_opposition") or is_true("opposition") or re.search(r"\bopposition\b", text):





        return "Opposition"





    if (





        is_true("former")





        or is_true("is_former")





        or profile.get("active") is False





        or profile.get("inactive") is True





        or re.search(r"\b(former|past)\b", text)





    ):





        return "Former"





    house_l = house.lower()





    party_l = party.lower()





    const_l = constituency.lower()





    if house_l in ("constitutional office", "rajya sabha") or "constitutional" in party_l:





        if "former" in party_l or "former" in const_l:





            return "Former"





        if (





            "president of india" in party_l





            or "vice president" in party_l





            or "chairman, rajya sabha" in const_l





        ):





            return "Incumbent"





        if re.search(r"\b\d+(st|nd|rd|th)\s+(president|vice president)\b", const_l):





            return "Former"





    return "Candidate"





# --- Pan-India regional designation engine ---





_AUTHENTIC_REGIONAL_TITLES = [





    "Nagar Sevika", "Nagar Sevak", "Nagaradhyaksha", "Mahapaur",





    "Aamdar", "Khasdar", "Sarpanch", "Up-Sarpanch", "Sabhasad",





    "Parshad", "Mukhiya", "Vidhayak", "Sansad", "Gram Pradhan",





    "Nagar Palika Adhyaksh", "Dharasabhya", "Bidhayak", "Sangsad",





    "Shasaka", "Sansada", "Gram Panchayat Pradhan", "Gram Panchayat Adhyaksha",





    "Panchayat President", "Grama Panchayat President", "Gaon Panchayat President",





    "Village Council President", "Mukhiya", "Mayor", "Corporator", "Councillor",





    "Ward Councillor", "MLA", "MP",





]





REGIONAL_DESIGNATIONS: Dict[str, Dict[str, str]] = {





    "maharashtra_go": {





        "municipal_ward": "Nagar Sevak",





        "nagar_parishad": "Nagaradhyaksha",





        "municipal_mayor": "Nagaradhyaksha",





        "vidhan_sabha": "Aamdar (MLA)",





        "lok_sabha": "Khasdar (MP)",





        "rajya_sabha": "Khasdar (MP)",





        "gram_panchayat": "Sarpanch",





    },





    "uttar_pradesh": {





        "municipal_ward": "Parshad / Sabhasad",





        "nagar_parishad": "Nagar Palika Adhyaksh",





        "vidhan_sabha": "Vidhayak (MLA)",





        "lok_sabha": "Sansad (MP)",





        "rajya_sabha": "Sansad (MP)",





        "gram_panchayat": "Gram Pradhan",





    },





    "bihar_jharkhand": {





        "municipal_ward": "Ward Parshad",





        "vidhan_sabha": "Vidhayak (MLA)",





        "lok_sabha": "Sansad (MP)",





        "rajya_sabha": "Sansad (MP)",





        "gram_panchayat": "Mukhiya",





    },





    "mp_group": {





        "municipal_ward": "Parshad",





        "vidhan_sabha": "Vidhayak (MLA)",





        "lok_sabha": "Sansad (MP)",





        "rajya_sabha": "Sansad (MP)",





        "gram_panchayat": "Sarpanch",





    },





    "delhi_chandigarh": {





        "municipal_ward": "Ward Councillor",





        "vidhan_sabha": "Vidhayak (MLA)",





        "lok_sabha": "Sansad (MP)",





        "rajya_sabha": "Sansad (MP)",





        "gram_panchayat": "Sarpanch",





    },





    "uttarakhand_himachal": {





        "municipal_ward": "Parshad",





        "vidhan_sabha": "Vidhayak (MLA)",





        "lok_sabha": "Sansad (MP)",





        "rajya_sabha": "Sansad (MP)",





        "gram_panchayat": "Gram Pradhan",





    },





    "gujarat": {





        "municipal_ward": "Nagar Sevak / Corporator",





        "vidhan_sabha": "Dharasabhya (MLA)",





        "lok_sabha": "Sansad (MP)",





        "rajya_sabha": "Sansad (MP)",





        "gram_panchayat": "Sarpanch",





    },





    "west_bengal_tripura": {





        "municipal_ward": "Ward Councillor / Parshad",





        "vidhan_sabha": "Bidhayak (MLA)",





        "lok_sabha": "Sangsad (MP)",





        "rajya_sabha": "Sangsad (MP)",





        "gram_panchayat": "Gram Panchayat Pradhan",





    },





    "karnataka": {





        "municipal_ward": "Corporator / Nagara Sabhe Sadasya",





        "vidhan_sabha": "Shasaka (MLA)",





        "lok_sabha": "Sansada (MP)",





        "rajya_sabha": "Sansada (MP)",





        "gram_panchayat": "Gram Panchayat Adhyaksha",





    },





    "tamil_nadu_puducherry": {





        "municipal_ward": "Ward Councillor",





        "vidhan_sabha": "MLA",





        "lok_sabha": "MP",





        "rajya_sabha": "MP",





        "gram_panchayat": "Panchayat President (Ooratchi Mandra Thalaivar)",





    },





    "kerala": {





        "municipal_ward": "Ward Member / Councillor",





        "vidhan_sabha": "MLA",





        "lok_sabha": "MP",





        "rajya_sabha": "MP",





        "gram_panchayat": "Grama Panchayat President",





    },





    "ap_telangana": {





        "municipal_ward": "Corporator / Ward Councillor",





        "vidhan_sabha": "MLA",





        "lok_sabha": "MP",





        "rajya_sabha": "MP",





        "gram_panchayat": "Sarpanch",





    },





    "punjab": {





        "municipal_ward": "Councillor (MC)",





        "vidhan_sabha": "Vidhayak (MLA)",





        "lok_sabha": "Sansad (MP)",





        "rajya_sabha": "Sansad (MP)",





        "gram_panchayat": "Sarpanch",





    },





    "odisha": {





        "municipal_ward": "Corporator / Councillor",





        "vidhan_sabha": "Bidhayaka (MLA)",





        "lok_sabha": "Sansada (MP)",





        "rajya_sabha": "Sansada (MP)",





        "gram_panchayat": "Sarpanch",





    },





    "northeast": {





        "municipal_ward": "Ward Commissioner / Councillor",





        "vidhan_sabha": "Bidhayak / MLA",





        "lok_sabha": "MP",





        "rajya_sabha": "MP",





        "gram_panchayat": "Gaon Panchayat President / Village Council President",





    },





    "jk_ladakh": {





        "municipal_ward": "Corporator / Councillor",





        "vidhan_sabha": "MLA",





        "lok_sabha": "MP",





        "rajya_sabha": "MP",





        "gram_panchayat": "Sarpanch",





    },





    "default": {





        "municipal_ward": "Ward Councillor",





        "vidhan_sabha": "MLA",





        "lok_sabha": "MP",





        "rajya_sabha": "MP",





        "gram_panchayat": "Sarpanch",





    },





}





_STATE_GROUP_MAP: Dict[str, str] = {





    "maharashtra": "maharashtra_go",





    "goa": "maharashtra_go",





    "uttar pradesh": "uttar_pradesh",





    "bihar": "bihar_jharkhand",





    "jharkhand": "bihar_jharkhand",





    "madhya pradesh": "mp_group",





    "rajasthan": "mp_group",





    "haryana": "mp_group",





    "chhattisgarh": "mp_group",





    "uttarakhand": "uttarakhand_himachal",





    "himachal pradesh": "uttarakhand_himachal",





    "delhi": "delhi_chandigarh",





    "chandigarh": "delhi_chandigarh",





    "gujarat": "gujarat",





    "west bengal": "west_bengal_tripura",





    "tripura": "west_bengal_tripura",





    "karnataka": "karnataka",





    "tamil nadu": "tamil_nadu_puducherry",





    "puducherry": "tamil_nadu_puducherry",





    "kerala": "kerala",





    "andhra pradesh": "ap_telangana",





    "telangana": "ap_telangana",





    "punjab": "punjab",





    "odisha": "odisha",





    "assam": "northeast",





    "arunachal pradesh": "northeast",





    "manipur": "northeast",





    "meghalaya": "northeast",





    "mizoram": "northeast",





    "nagaland": "northeast",





    "sikkim": "northeast",





    "jammu and kashmir": "jk_ladakh",





    "jammu & kashmir": "jk_ladakh",





    "ladakh": "jk_ladakh",





}





def _state_group(state: Any) -> str:





    key = " ".join(str(state or "").split()).strip().lower()





    if not key:





        return "default"





    for name, group in _STATE_GROUP_MAP.items():





        if name in key or key in name:





            return group





    return "default"





def _level_key(house_or_level: Any, raw_role: str = "") -> str:





    text = " ".join([str(house_or_level or ""), raw_role or ""]).lower()





    if "gram panchayat" in text or "sarpanch" in text or "mukhiya" in text or "pradhan" in text or "village" in text:





        return "gram_panchayat"





    if "rajya sabha" in text:





        return "rajya_sabha"





    if "lok sabha" in text or "sansad" in text or " mp" in (" " + text) or text.endswith(" mp"):





        if "lok" in text or "sansad" in text or "mp" in text.split():





            if "vidhan" not in text and "mla" not in text:





                return "lok_sabha"





    if "vidhan" in text or "mla" in text or "assembly" in text or "dharasabhya" in text or "bidhayak" in text or "shasaka" in text:





        return "vidhan_sabha"





    if "mayor" in text or "mahapaur" in text:





        return "municipal_mayor"





    if "nagar parishad" in text or "nagar palika" in text or "municipal council" in text or "nagaradhyaksha" in text:





        return "nagar_parishad"





    if "ward" in text or "municipal" in text or "corporator" in text or "councillor" in text or "parshad" in text or "nagar sevak" in text:





        return "municipal_ward"





    # fallback by raw house string





    if "mp" in text.split():





        return "lok_sabha"





    return "municipal_ward"





def _resolve_regional_designation(state: Any, house_or_level: Any, raw_role: str = "", name: str = "", status: str = "") -> str:





    # Preserve an already-identified authentic regional title.





    combined = " ".join([str(raw_role or ""), str(name or "")])





    group = _state_group(state)





    # Maharashtra municipal corporators never display "Parshad".





    maharashtra_municipal = group == "maharashtra_go" and (





        "parshad" in combined.lower()





        or "parshad" in str(house_or_level or "").lower()





        or "parshad" in str(raw_role or "").lower()





    )





    if not maharashtra_municipal:





        for title in _AUTHENTIC_REGIONAL_TITLES:





            if re.search(r"(?<![a-z])" + re.escape(title.lower()) + r"(?![a-z])", combined.lower()):





                # return the title with original casing from list





                return title





    mapping = REGIONAL_DESIGNATIONS.get(group, REGIONAL_DESIGNATIONS["default"])





    level = _level_key(house_or_level, raw_role or "")





    title = mapping.get(level, mapping.get("municipal_ward", "Ward Councillor"))





    # Gender handling for Maharashtra/Goa municipal ward





    if group == "maharashtra_go" and level == "municipal_ward":





        low = combined.lower() + " " + str(status or "").lower()





        if "sevika" in low or "female" in low or "woman" in low:





            title = "Nagar Sevika"





        else:





            # Maharashtra municipal corporators never display "Parshad".





            title = "Nagar Sevak"





    elif group == "maharashtra_go" and level in ("municipal_mayor", "nagar_parishad"):





        # Municipal Council President / Mayor in Maharashtra.





        title = "Nagaradhyaksha"





    # Delhi/Chandigarh already mapped to Ward Councillor; keep.





    if group == "default" and level == "municipal_ward":





        title = "Ward Councillor"





    return title





def _post_status_badge(status: Any, regional_post: str) -> str:





    st = str(status or "").strip()





    st_norm = st.lower()





    post = (regional_post or "").strip()





    if st_norm in ("candidate",):





        return f"{post} • Candidate" if post else "Candidate"





    if st_norm in ("former",):





        return f"Former • {post}" if post else "Former"





    if st_norm in ("opposition",):





        return f"Opposition • {post}" if post else "Opposition"





    if st_norm in ("ruling",):





        return f"Ruling • {post}" if post else "Ruling"





    if st_norm in ("incumbent", "active"):





        return f"Current {post}" if post else "Current"





    if st_norm in ("deceased",):





        return f"Deceased • {post}" if post else "Deceased"





    return post or st or "Candidate"





# --- end regional designation engine ---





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
        "local_body": d.get("local_body") or d.get("local_area") or "",
        "post": (d.get("post") or "").strip(),
        "governance_level": _infer_governance_level(
            house,
            d.get("post") or "",
            d.get("governance_level") or "",
            d.get("local_body") or d.get("local_area") or "",
        ),
        "status": _infer_leader_status(d),
        "regional_post": "",
        "post_status_badge": "",
        "affidavit_pdf_url": d.get("affidavit_pdf_url") or "",
    }
    item["status"] = _infer_leader_status(d)
    explicit_post = (d.get("post") or "").strip()
    rp = explicit_post or _resolve_regional_designation(
        item.get("state") or "India", item.get("house") or "", "", item.get("name") or "", item.get("status") or ""
    )
    if not item["post"]:
        item["post"] = rp
    item["regional_post"] = rp
    item["post_status_badge"] = _post_status_badge(item.get("status"), rp)





    if confidence is not None:





        item["confidence"] = confidence





    return item





_NAME_STOP_WORDS = {
    "shri", "smt", "kumari", "sri", "thiru", "thirumathi", "adv", "dr", "prof",
    "er", "hon", "late", "chaudhary", "babu", "ji", "chief", "minister",
    "prime", "ex", "former", "mla", "mp", "mlc", "mayor", "sarpanch",
}


def _normalize_person_tokens(name: str) -> Tuple[str, List[str]]:
    clean = " ".join(re.sub(r"[^a-zA-Z\s]", " ", (name or "")).split()).lower()
    tokens = [t for t in clean.split() if len(t) >= 2 and t not in _NAME_STOP_WORDS]
    return " ".join(tokens), tokens


def _score_name_similarity(query_clean: str, cand_name: str) -> float:
    """Compute fuzzy name similarity in [0, 1] combining sequence similarity and token overlap."""
    q_norm, q_toks = _normalize_person_tokens(query_clean)
    c_norm, c_toks = _normalize_person_tokens(cand_name)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0
    seq_sim = difflib.SequenceMatcher(None, q_norm, c_norm).ratio()
    if not q_toks or not c_toks:
        return seq_sim

    # Per-token fuzzy alignment so minor OCR spelling drift aligns while length mismatches penalize.
    matched_sim = 0.0
    for qt in q_toks:
        best_t = max((difflib.SequenceMatcher(None, qt, ct).ratio() for ct in c_toks), default=0.0)
        matched_sim += best_t if best_t >= 0.78 else 0.0
    denom = max(len(q_toks), len(c_toks))
    tok_sim = matched_sim / float(denom)

    # Strong guard: reject single-token queries unless nearly exact full-name match.
    if len(q_toks) == 1 and len(c_toks) > 1:
        return min(seq_sim, tok_sim)
    return 0.55 * seq_sim + 0.45 * tok_sim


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
    tokens = [t.lower() for t in clean.split() if len(t) >= 3 and t.lower() not in _NAME_STOP_WORDS]
    if not tokens:
        return None
    if len(tokens) == 1 and len(tokens[0]) < 5:
        return None
    if len(tokens) > 1:
        cleaned_no_honorifics = " ".join(tokens)
        row = conn.execute(
            "SELECT * FROM politicians WHERE lower(name) = lower(?) ORDER BY id DESC LIMIT 1",
            (cleaned_no_honorifics,),
        ).fetchone()
        if row:
            return row

    state_l = state_hint.strip().lower() if state_hint else ""
    candidates: List[sqlite3.Row] = []
    seen_ids: set = set()

    def _collect(sql: str, params: Sequence[Any]) -> None:
        for r in conn.execute(sql, params).fetchall():
            rid = int(r["id"])
            if rid not in seen_ids:
                seen_ids.add(rid)
                candidates.append(r)

    conds = " AND ".join(["lower(name) LIKE ?" for _ in tokens])
    params = [f"%{t}%" for t in tokens]
    if state_l:
        _collect(
            f"SELECT * FROM politicians WHERE {conds} AND lower(state) LIKE ? ORDER BY id DESC LIMIT 20",
            [*params, f"%{state_l}%"],
        )
    _collect(f"SELECT * FROM politicians WHERE {conds} ORDER BY id DESC LIMIT 25", params)
    if len(tokens) >= 2:
        _collect(
            "SELECT * FROM politicians WHERE lower(name) LIKE ? AND lower(name) LIKE ? ORDER BY id DESC LIMIT 25",
            (f"%{tokens[0]}%", f"%{tokens[-1]}%"),
        )
        # Prefix-anchored fuzzy fallback for single-letter OCR spelling differences.
        p1 = tokens[0][:4] if len(tokens[0]) >= 4 else tokens[0]
        p2 = tokens[-1][:4] if len(tokens[-1]) >= 4 else tokens[-1]
        if p1 and p2:
            _collect(
                "SELECT * FROM politicians WHERE lower(name) LIKE ? AND lower(name) LIKE ? ORDER BY id DESC LIMIT 35",
                (f"%{p1}%", f"%{p2}%"),
            )

    best_row: Optional[sqlite3.Row] = None
    best_score = 0.0
    for cand in candidates:
        sim = _score_name_similarity(clean, str(cand["name"] or ""))
        if sim < NAME_FUZZY_MIN_SIM:
            continue
        bonus = 0.02 if (state_l and state_l in str(cand["state"] or "").lower()) else 0.0
        eff = sim + bonus
        if eff > best_score:
            best_score = eff
            best_row = cand
    return best_row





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
    "prime minister",
    "president of india",
    "vice president",
    "chief minister",
    "deputy chief minister",
    "union minister",
    "cabinet minister",
    "minister",
    "governor",
    "member of parliament",
    "mp",
    "member of legislative assembly",
    "mla",
    "mlc",
    "member of legislative council",
    "lok sabha",
    "rajya sabha",
    "vidhan sabha",
    "vidhan parishad",
    "politician",
    "political leader",
    "party president",
    "national president",
    "state president",
    "sarpanch",
    "mayor",
    "deputy mayor",
    "councillor",
    "corporator",
    "nagar sevak",
    "nagar sevika",
    "nagaradhyaksha",
    "zila parishad",
    "bharatiya janata party",
    "bjp",
    "indian national congress",
    "aam aadmi party",
    "aap",
    "nationalist congress party",
    "shiv sena",
    "trinamool",
    "dmk",
    "aiadmk",
    "samajwadi party",
    "bahujan samaj party",
    "rashtriya janata dal",
    "janata dal",
    "telugu desam",
    "ysr congress",
    "indian politician",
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





        _cache_put_bounded(web_lookup_cache, key, {"ts": now, "value": value})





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
    """3-tile high-resolution top-banner scan (y: 1%..26%).
    Split x: 6%..94% into 3 overlapping tiles, upscale each by 2.5x.
    Only run when <3 faces found and image >=2200px side.
    """
    sh, sw = scan_img.shape[:2]
    out: List[_FaceDet] = []
    # Banner margins: y: 1%..26%, x: 6%..94%
    y1 = int(sh * 0.01)
    y2 = int(sh * 0.26)
    x1 = int(sw * 0.06)
    x2 = int(sw * 0.94)
    if y2 <= y1 or x2 <= x1:
        return out
    banner = scan_img[y1:y2, x1:x2]
    if banner.size == 0:
        return out
    # 3 overlapping tiles across the banner width
    tiles = [
        (0.06, 0.38),   # left tile: 6%..38% of image width
        (0.32, 0.68),   # center tile: 32%..68% of image width
        (0.62, 0.94),   # right tile: 62%..94% of image width
    ]
    for tx0, tx1 in tiles:
        tx1c = int(sw * tx0)
        tx2c = int(sw * tx1)
        if tx2c <= tx1c:
            continue
        tile = scan_img[y1:y2, tx1c:tx2c]
        if tile.size == 0:
            continue
        # Upscale by 2.5x cubic so mini-portraits become ~38-50px faces
        tile_big = cv2.resize(tile, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        for f in _detect_faces_only(app_obj, tile_big):
            box = f.bbox
            # Map coordinates back to full-image pixels
            ox1 = int(tx1c + (box[0] * 2.5))
            oy1 = int(y1 + (box[1] * 2.5))
            ox2 = int(tx1c + (box[2] * 2.5))
            oy2 = int(y1 + (box[3] * 2.5))
            box = [ox1, oy1, ox2, oy2]
            kps = None
            if f.kps is not None:
                kps = []
                for kp in f.kps:
                    kps.append([kp[0] * 2.5, kp[1] * 2.5])
            det = _FaceDet(box, kps, f.det_score)
            # Check thresholds
            if f.det_score < 0.50:
                continue
            _ow = ox2 - ox1
            _oh = oy2 - oy1
            if min(_ow, _oh) < max(10, int(min(sw, sh) * 0.008)):
                continue
            _ratio = _ow / float(_oh)
            if not (0.62 <= _ratio <= 1.55):
                continue
            if kps is not None and not _kps_face_ok(kps, box, float(_ow), strict=False):
                continue
            out.append(det)
        del tile, tile_big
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





# Startup initialization is handled by FastAPI lifespan(_app) so InsightFace & DB face index preload once at boot.


@app.api_route("/", methods=["GET", "HEAD"])
def serve_home(request: Request):
    if not os.path.exists(INDEX_PATH):
        raise HTTPException(status_code=404, detail="index.html not found")
    if request.method == "HEAD":
        return Response(status_code=200, headers={"Cache-Control": "no-store, must-revalidate"})
    return FileResponse(INDEX_PATH, headers={"Cache-Control": "no-store, must-revalidate"})





@app.api_route("/health", methods=["GET", "HEAD"])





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





@app.api_route("/ping", methods=["GET", "HEAD"], include_in_schema=False)
def ping_check():
    return {"status": "ok", "uptime_seconds": int(time.time() - _APP_STARTED_AT)}


def _batch_translate_ui_strings(lang: str, lang_name: str, strings: Dict[str, str]) -> Tuple[Dict[str, str], str]:
    """Translate UI dictionary strings into target Indian language via Gemini or deep-translator fallback."""
    keys = [str(k) for k in strings.keys()]
    clean_strings = {str(k): str(v) for k, v in strings.items()}
    client = _get_fast_gemini_client(timeout_sec=12.0)
    if client is not None:
        properties = {k: {"type": "string"} for k in keys}
        schema = {
            "type": "object",
            "properties": properties,
            "required": keys,
        }
        prompt = (
            f"Translate all UI string values from simple English into natural, everyday {lang_name} "
            f"(language code: {lang}).\n"
            "Rules:\n"
            "- Return ONLY valid JSON with the exact same keys as input.\n"
            "- Keep the brand name 'SmartVoter', symbols ('•', '↗', '+', '←', '→', '×'), "
            "and template placeholders like '{start}', '{end}', '{total}', '{current}', '{pages}', '{n}' unchanged.\n"
            "- Use clear, friendly everyday wording suitable for all citizens.\n\n"
            f"Input JSON:\n{json.dumps(clean_strings, ensure_ascii=False)}"
        )
        for model, tlevel in (
            ("gemini-3.5-flash-lite", "minimal"),
            ("gemini-3.1-flash-lite", "minimal"),
            ("gemini-4-hydrogen", "low"),
        ):
            try:
                resp = client.interactions.create(
                    model=model,
                    input=prompt,
                    generation_config={"thinking_level": tlevel},
                    response_format=schema,
                    store=False,
                    timeout=12.0,
                )
                text = getattr(resp, "output_text", None) or ""
                parsed = _extract_json_block(text)
                if isinstance(parsed, dict):
                    merged = dict(clean_strings)
                    translated_count = 0
                    for k in keys:
                        val = parsed.get(k)
                        if isinstance(val, str) and val.strip():
                            merged[k] = val.strip()
                            translated_count += 1
                    if translated_count > 0:
                        return merged, f"gemini:{model}"
            except Exception as exc:
                print(f"[I18N] Translate {lang} via {model} failed: {exc}", flush=True)

    try:
        GoogleTranslator = getattr(importlib.import_module("deep_translator"), "GoogleTranslator")
        gt_code = {"brx": "hi", "doi": "hi", "kok": "mr", "mai": "hi", "sat": "hi", "ks": "ur"}.get(lang, lang)
        tr = GoogleTranslator(source="en", target=gt_code)
        merged = {}
        for k, v in clean_strings.items():
            try:
                out = tr.translate(v)
                merged[k] = out if isinstance(out, str) and out.strip() else v
            except Exception:
                merged[k] = v
        return merged, "deep-translator"
    except Exception:
        pass
    return clean_strings, "fallback"


@app.post("/translate-ui")
async def translate_ui(request: Request):
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Expected JSON object")

    lang = str(payload.get("lang") or "").strip().lower()
    if lang not in SUPPORTED_UI_LANGS:
        raise HTTPException(status_code=400, detail=f"Unsupported language code: {lang}")

    raw_strings = payload.get("strings") or payload.get("texts") or {}
    if not isinstance(raw_strings, dict) or not raw_strings:
        raise HTTPException(status_code=400, detail="Missing strings dictionary")

    clean_strings = {str(k): str(v) for k, v in list(raw_strings.items())[:120]}
    if lang == "en":
        return {"lang": "en", "translations": clean_strings, "engine": "static", "cached": True}

    digest = hashlib.sha256(
        json.dumps(clean_strings, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    cache_key = f"{lang}:{digest}"
    with _ui_translation_lock:
        cached = _ui_translation_cache.get(cache_key)
    if cached is not None:
        return {"lang": lang, "translations": dict(cached), "engine": "cache", "cached": True}

    lang_name = str(payload.get("lang_name") or "").strip() or SUPPORTED_UI_LANGS[lang]
    translated, engine = _batch_translate_ui_strings(lang, lang_name, clean_strings)
    if engine != "fallback":
        with _ui_translation_lock:
            _cache_put_bounded(_ui_translation_cache, cache_key, dict(translated), _UI_CACHE_MAX)
    return {"lang": lang, "translations": translated, "engine": engine, "cached": False}


def _batch_translate_dynamic_list(lang: str, lang_name: str, texts: List[str]) -> Tuple[Dict[str, str], str]:
    """Translate/transliterate dynamic strings (names, posts, parties, summaries) in one fast Gemini call."""
    if not texts:
        return {}, "empty"
    mapping: Dict[str, str] = {t: t for t in texts}
    client = _get_fast_gemini_client(timeout_sec=10.0)
    if client is not None:
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
            "required": ["items"],
        }
        prompt = (
            f"Translate and transliterate ALL {len(texts)} items below into {lang_name} "
            f"(language code: {lang}) in the EXACT SAME ORDER.\n"
            "Strict Script Rules:\n"
            f"- Return ONLY JSON `{{\"items\": [...]}}` with exactly {len(texts)} strings matching input length.\n"
            f"- PERSON & POLITICIAN NAMES (e.g. 'Mamata Banerjee', 'Alam Hosen', 'Narendra Modi'): You MUST "
            f"phonetically transliterate and write EVERY person's full name in {lang_name}'s native script "
            "(Devanagari for hi/mr/ne/sa/mai/kok/brx/doi, Bengali for bn/as, Tamil for ta, Telugu for te, "
            "Gujarati for gu, Gurmukhi for pa, Kannada for kn, Malayalam for ml, Odia for or, Urdu/Arabic for ur/ks/sd, "
            "Ol Chiki for sat, Bengali/Meitei for mni). NEVER leave a person name in Roman/English letters.\n"
            f"- POLITICAL PARTIES, POSTS, CONSTITUENCIES & STATES (e.g. 'BJP', 'Nagaradhyaksha', 'Sarpanch', "
            f"'MLA', 'Varanasi', 'West Bengal'): Write/translate all of them naturally into {lang_name}'s native script.\n"
            f"- UI PHRASES & SUMMARIES: Translate clearly into natural everyday {lang_name}.\n"
            "- Only preserve pure numbers, currency figures, and URLs.\n\n"
            f"Input list:\n{json.dumps(texts, ensure_ascii=False)}"
        )
        for model, tlevel in (
            ("gemini-3.5-flash-lite", "minimal"),
            ("gemini-3.1-flash-lite", "minimal"),
            ("gemini-4-hydrogen", "low"),
        ):
            try:
                resp = client.interactions.create(
                    model=model,
                    input=prompt,
                    generation_config={"thinking_level": tlevel},
                    response_format=schema,
                    store=False,
                    timeout=10.0,
                )
                raw_text = getattr(resp, "output_text", None) or ""
                parsed = _extract_json_block(raw_text)
                items = parsed.get("items") if isinstance(parsed, dict) else None
                if isinstance(items, list) and len(items) == len(texts):
                    changed = 0
                    for orig, tr_val in zip(texts, items):
                        if isinstance(tr_val, str) and tr_val.strip():
                            mapping[orig] = tr_val.strip()
                            changed += 1
                    if changed > 0:
                        return mapping, f"gemini:{model}"
            except Exception as exc:
                print(f"[I18N] Batch translate {lang} via {model} failed: {exc}", flush=True)

    # Fallback to deep_translator if installed
    try:
        GoogleTranslator = getattr(importlib.import_module("deep_translator"), "GoogleTranslator")
        gt_code = {"brx": "hi", "doi": "hi", "kok": "mr", "mai": "hi", "sat": "hi", "ks": "ur"}.get(lang, lang)
        tr = GoogleTranslator(source="en", target=gt_code)
        for orig in texts:
            try:
                out = tr.translate(orig)
                if isinstance(out, str) and out.strip():
                    mapping[orig] = out.strip()
            except Exception:
                pass
        return mapping, "deep-translator"
    except Exception:
        pass
    return mapping, "fallback"


@app.post("/translate-batch")
async def translate_batch(request: Request):
    """Fast batch translation/transliteration endpoint with per-string server cache."""
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Expected JSON object")

    lang = str(payload.get("lang") or "").strip().lower()
    if lang not in SUPPORTED_UI_LANGS:
        raise HTTPException(status_code=400, detail=f"Unsupported language code: {lang}")

    raw_texts = payload.get("texts")
    if raw_texts is None:
        raw_texts = payload.get("strings")
    if isinstance(raw_texts, dict):
        raw_list = [str(v) for v in raw_texts.values()]
    elif isinstance(raw_texts, list):
        raw_list = [str(x) for x in raw_texts]
    else:
        raise HTTPException(status_code=400, detail="Expected texts list")

    clean_inputs = [t.strip() for t in raw_list[:120]]
    if lang == "en" or not any(clean_inputs):
        return {
            "lang": lang,
            "translations": clean_inputs,
            "map": {t: t for t in clean_inputs if t},
            "engine": "static",
            "cached": True,
        }

    unique_nonempty: List[str] = []
    seen_u: set = set()
    for t in clean_inputs:
        if t and t not in seen_u:
            seen_u.add(t)
            unique_nonempty.append(t)

    resolved: Dict[str, str] = {}
    uncached: List[str] = []
    with _dyn_translation_lock:
        for t in unique_nonempty:
            hit = _dyn_translation_cache.get((lang, t))
            if hit is not None:
                resolved[t] = hit
            else:
                uncached.append(t)

    if not uncached:
        return {
            "lang": lang,
            "translations": [resolved.get(t, t) for t in clean_inputs],
            "map": resolved,
            "engine": "cache",
            "cached": True,
        }

    lang_name = str(payload.get("lang_name") or "").strip() or SUPPORTED_UI_LANGS[lang]
    translated_map, engine = _batch_translate_dynamic_list(lang, lang_name, uncached[:80])
    for orig, tr_val in translated_map.items():
        resolved[orig] = tr_val

    if engine != "fallback":
        with _dyn_translation_lock:
            for orig, tr_val in translated_map.items():
                _cache_put_bounded(_dyn_translation_cache, (lang, orig), tr_val, _DYN_CACHE_MAX)

    return {
        "lang": lang,
        "translations": [resolved.get(t, t) for t in clean_inputs],
        "map": resolved,
        "engine": engine,
        "cached": False,
    }





@app.get("/profiles")





def list_profiles(
    state: str = Query("ALL"),
    party: str = Query("ALL"),
    house: str = Query("ALL"),
    governance_level: str = Query("ALL"),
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
            where_clauses.append("lower(state) = lower(?)")
            params.append(state.strip())
        if party and party != "ALL":
            where_clauses.append("party = ?")
            params.append(party)

        effective_level = (governance_level or "").strip()
        if not effective_level or effective_level == "ALL":
            if house and house != "ALL":
                low_h = house.strip().lower()
                if any(v.lower() == low_h for v in VALID_GOVERNANCE_LEVELS) or low_h in (
                    "national", "state", "urban", "rural", "urban local", "rural & district"
                ):
                    effective_level = house.strip()

        if effective_level and effective_level != "ALL":
            norm_lvl = _infer_governance_level("", "", effective_level, "")
            where_clauses.append("governance_level = ?")
            params.append(norm_lvl)
        elif house and house != "ALL":
            if house == "Lok Sabha":
                where_clauses.append("house LIKE ?")
                params.append("Lok Sabha%")
            else:
                where_clauses.append("house = ?")
                params.append(house)

        order_sql = "COALESCE(is_local, 0) DESC, id DESC"
        if q and q.strip():
            q_clean = " ".join(q.strip().split())
            q_tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", q_clean.lower()) if len(t) >= 2][:5]
            role_sql_map = {
                "cm": "(lower(COALESCE(post, '')) LIKE '%chief minister%' OR lower(COALESCE(career_brief, '')) LIKE '%chief minister%')",
                "pm": "(lower(COALESCE(post, '')) LIKE '%prime minister%' OR lower(COALESCE(career_brief, '')) LIKE '%prime minister%')",
                "mla": "(lower(COALESCE(post, '')) = 'mla' OR lower(COALESCE(house, '')) LIKE '%vidhan sabha%')",
                "mp": "(lower(COALESCE(post, '')) = 'mp' OR lower(COALESCE(house, '')) LIKE '%lok sabha%' OR lower(COALESCE(house, '')) LIKE '%rajya sabha%')",
            }
            if len(q_tokens) >= 2:
                tok_sql_parts: List[str] = []
                for tok in q_tokens:
                    if tok in role_sql_map:
                        tok_sql_parts.append(role_sql_map[tok])
                        continue
                    pat = f"%{tok}%"
                    tok_sql_parts.append(
                        "(lower(name) LIKE lower(?) OR lower(party) LIKE lower(?) OR lower(constituency) LIKE lower(?) "
                        "OR lower(state) LIKE lower(?) OR lower(COALESCE(house, '')) LIKE lower(?) "
                        "OR lower(COALESCE(post, '')) LIKE lower(?) OR lower(COALESCE(governance_level, '')) LIKE lower(?) "
                        "OR lower(COALESCE(local_body, '')) LIKE lower(?) OR lower(COALESCE(local_area, '')) LIKE lower(?) "
                        "OR COALESCE(election_year, '') LIKE ?)"
                    )
                    params.extend([pat] * 10)
                where_clauses.append("(" + " AND ".join(tok_sql_parts) + ")")
            else:
                low_q = q_clean.lower()
                if low_q in role_sql_map:
                    where_clauses.append(role_sql_map[low_q])
                else:
                    term = f"%{q_clean}%"
                    where_clauses.append(
                        "(lower(name) LIKE lower(?) OR lower(party) LIKE lower(?) OR lower(constituency) LIKE lower(?) "
                        "OR lower(state) LIKE lower(?) OR lower(COALESCE(house, '')) LIKE lower(?) "
                        "OR lower(COALESCE(post, '')) LIKE lower(?) OR lower(COALESCE(governance_level, '')) LIKE lower(?) "
                        "OR lower(COALESCE(local_body, '')) LIKE lower(?) OR lower(COALESCE(local_area, '')) LIKE lower(?) "
                        "OR COALESCE(election_year, '') LIKE ?)"
                    )
                    params.extend([term] * 10)
            order_sql = "CASE WHEN lower(COALESCE(post, '')) = 'chief minister' THEN 0 ELSE 1 END, COALESCE(is_local, 0) DESC, id DESC"

        where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        total = int(conn.execute(f"SELECT COUNT(*) FROM politicians{where_sql}", params).fetchone()[0] or 0)
        rows = conn.execute(
            f"""
            SELECT * FROM politicians
            {where_sql}
            ORDER BY {order_sql}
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





        parties_by_state: Dict[str, List[str]] = {}





        for pr in conn.execute(





            """





            SELECT state, party





            FROM politicians





            WHERE state IS NOT NULL AND trim(state) != ''





              AND party IS NOT NULL AND trim(party) != ''





            GROUP BY state, party





            ORDER BY state ASC, COUNT(*) DESC, party ASC





            """





        ).fetchall():





            parties_by_state.setdefault(pr["state"], []).append(pr["party"])





        return {





            "total": total,





            "limit": limit,





            "offset": offset,





            "states": states,





            "parties": parties,





            "parties_by_state": parties_by_state,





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
    local_body: str = Form(""),
    governance_level: str = Form(""),
    post: str = Form(""),
    status: str = Form("Candidate"),





    affidavit_pdf: Optional[UploadFile] = File(None),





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





    status_clean = _normalize_leader_status(status, "Candidate")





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





    affidavit_pdf_url = ""





    if affidavit_pdf and affidavit_pdf.filename:





        pdf_name_in = affidavit_pdf.filename.strip()





        pdf_ctype = (affidavit_pdf.content_type or "").lower()





        if not pdf_name_in.lower().endswith(".pdf"):





            raise HTTPException(status_code=400, detail="Affidavit file must be a .pdf file.")





        if pdf_ctype not in ("application/pdf", "application/x-pdf"):





            raise HTTPException(status_code=400, detail="Affidavit file must be a PDF (application/pdf).")





        pdf_raw = await affidavit_pdf.read(10 * 1024 * 1024 + 1)





        if len(pdf_raw) > 10 * 1024 * 1024:





            raise HTTPException(status_code=400, detail="Affidavit PDF size must be under 10 MB.")





        if not pdf_raw.startswith(b"%PDF"):





            raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")





        os.makedirs(AFFIDAVIT_UPLOADS_DIR, exist_ok=True)





        pdf_name_saved = f"{uuid.uuid4().hex}.pdf"





        with open(os.path.join(AFFIDAVIT_UPLOADS_DIR, pdf_name_saved), "wb") as pdf_fp:





            pdf_fp.write(pdf_raw)





        affidavit_pdf_url = f"/uploads/affidavits/{pdf_name_saved}"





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





                previous_parties, is_local, local_area, photo_blob, photo_mime,
                status, affidavit_pdf_url, governance_level, local_body, post
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?)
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
                (local_body or area_clean).strip(),
                photo_bytes,
                photo_mime,
                status_clean,
                affidavit_pdf_url,
                _infer_governance_level(house_clean, post, governance_level, local_body or area_clean),
                (local_body or area_clean).strip(),
                (post or "").strip(),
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





@app.get("/uploads/affidavits/{filename}")





def get_affidavit_pdf(filename: str):





    if not re.fullmatch(r"[A-Za-z0-9_-]+\.pdf", filename) or os.path.basename(filename) != filename:





        raise HTTPException(status_code=404, detail="Affidavit PDF not found")





    pdf_path = os.path.join(AFFIDAVIT_UPLOADS_DIR, filename)





    if not os.path.isfile(pdf_path):





        raise HTTPException(status_code=404, detail="Affidavit PDF not found")





    return FileResponse(pdf_path, media_type="application/pdf")





def _reverse_geocode_location(lat: float, lon: float) -> Tuple[str, str, str, str]:





    url = (





        "https://nominatim.openstreetmap.org/reverse?format=json"





        f"&lat={urllib.parse.quote(str(lat))}&lon={urllib.parse.quote(str(lon))}"





        "&zoom=14&addressdetails=1"





    )





    req = urllib.request.Request(url, headers={"User-Agent": "SmartVoterApp/1.0"})





    try:





        with urllib.request.urlopen(req, timeout=8) as resp:





            data = json.loads(resp.read().decode("utf-8"))





    except Exception:





        return "", "", "", ""





    addr = data.get("address") or {}





    village = str(





        addr.get("village") or addr.get("hamlet") or addr.get("suburb") or ""





    ).strip()





    town = str(





        addr.get("town") or addr.get("city") or addr.get("municipality") or ""





    ).strip()





    county = str(addr.get("county") or "").strip()





    district = str(addr.get("state_district") or county or "").strip()





    state_name = str(addr.get("state") or "").strip()





    place = village or town





    context_parts: List[str] = []





    if place:





        context_parts.append(place)





    if county and county.lower() not in [p.lower() for p in context_parts]:





        county_text = county





        if "taluka" not in county.lower() and "tehsil" not in county.lower() and "block" not in county.lower():





            county_text = f"{county} Taluka"





        context_parts.append(county_text)





    if district and district.lower() not in [p.lower() for p in context_parts]:





        context_parts.append(district)





    if state_name and state_name.lower() not in [p.lower() for p in context_parts]:





        context_parts.append(state_name)





    if not context_parts and town:





        context_parts.append(town)





    context = ", ".join(context_parts)





    return place, district, state_name, context





def _gemini_live_local_candidates(query: str) -> List[Dict[str, Any]]:





    client = get_gemini_client()





    if client is None:





        return []





    try:





        from google.genai import types





    except Exception:





        return []





    model_name = os.environ.get("GEMINI_SEARCH_MODEL", GEMINI_VISION_MODEL).strip() or GEMINI_VISION_MODEL





    prompt = (





        f"Search the live web for the latest local body election candidates in {query}. "





        "Return strict JSON only: {\"candidates\": [{\"name\": \"...\", \"party\": \"...\", "





        "\"ward_or_post\": \"...\", \"election_year\": \"...\", \"source_url\": \"https://...\"}]}. "





        "Only include real, verifiable people from real web sources with a working source_url. "





        "Return an empty candidates list if none are found."





    )





    def call() -> str:





        for model_name in _gemini_search_model_list():





            try:





                config = _gemini_search_config()





                resp = client.models.generate_content(model=model_name, contents=prompt, config=config)





                return resp.text or ""





            except Exception as exc:





                print(f"Gemini local search model error ({model_name}): {exc}", flush=True)





                continue





        return ""





    text = _call_with_timeout(call, 9.0, default="")





    if not text or isinstance(text, tuple):





        return []





    parsed = _extract_json_block(text)





    if not parsed or not isinstance(parsed.get("candidates"), list):





        return []





    out: List[Dict[str, Any]] = []





    for item in parsed["candidates"]:





        if not isinstance(item, dict):





            continue





        name = " ".join(str(item.get("name") or "").split())





        source_url = str(item.get("source_url") or "").strip()





        if not name or not re.match(r"^https?://", source_url, flags=re.I):





            continue





        out.append({





            "name": name,





            "party": " ".join(str(item.get("party") or "").split()),





            "ward_or_post": " ".join(str(item.get("ward_or_post") or "").split()),





            "election_year": str(item.get("election_year") or "").strip(),





            "source_url": source_url,





        })





        if len(out) >= 10:





            break





    return out





def _gemini_live_local_lookup(election_query: str, leadership_query: str) -> Dict[str, List[Dict[str, Any]]]:





    empty: Dict[str, List[Dict[str, Any]]] = {"candidates": [], "ruling": [], "opposition": []}





    client = get_gemini_client()





    if client is None:





        return empty





    try:





        from google.genai import types





    except Exception:





        return empty





    model_name = os.environ.get("GEMINI_SEARCH_MODEL", GEMINI_VISION_MODEL).strip() or GEMINI_VISION_MODEL





    prompt = (





        f"Search the live web for local body election candidates in {election_query}. "





        f"Also search who currently holds ruling power and who are the key opposition leaders in {leadership_query}. "





        "Return strict JSON only in this shape: "





        "{\"candidates\": [{\"name\": \"...\", \"party\": \"...\", \"ward_or_post\": \"...\", \"election_year\": \"...\", \"source_url\": \"https://...\"}], "





        "\"ruling\": [{\"name\": \"...\", \"party\": \"...\", \"role\": \"...\", \"source_url\": \"https://...\"}], "





        "\"opposition\": [{\"name\": \"...\", \"party\": \"...\", \"role\": \"...\", \"source_url\": \"https://...\"}]}. "





        "Rules: use only real, verifiable people from real web sources. "





        "Every item must include a working http(s) source_url. "





        "If no active election is underway, return an empty candidates list. "





        "Never mark a living leader as Deceased. Never guess Ruling or Opposition status without verifiable current data. "





        "Return an empty list for any section you cannot verify."





    )





    def call() -> str:





        for model_name in _gemini_search_model_list():





            try:





                config = _gemini_search_config()





                resp = client.models.generate_content(model=model_name, contents=prompt, config=config)





                return resp.text or ""





            except Exception as exc:





                print(f"Gemini local search model error ({model_name}): {exc}", flush=True)





                continue





        return ""





    text = _call_with_timeout(call, 9.0, default="")





    if not text or isinstance(text, tuple):





        return empty





    parsed = _extract_json_block(text)





    if not parsed:





        return empty





    def clean_items(





        raw_items: Any, limit: int, with_ward: bool = False, status: str = ""





    ) -> List[Dict[str, Any]]:





        out: List[Dict[str, Any]] = []





        if not isinstance(raw_items, list):





            return out





        for item in raw_items:





            if not isinstance(item, dict):





                continue





            name = " ".join(str(item.get("name") or "").split())





            source_url = str(item.get("source_url") or "").strip()





            if not name or not re.match(r"^https?://", source_url, flags=re.I):





                continue





            if with_ward:





                out.append({





                    "name": name,





                    "party": " ".join(str(item.get("party") or "").split()),





                    "ward_or_post": " ".join(str(item.get("ward_or_post") or "").split()),





                    "election_year": str(item.get("election_year") or "").strip(),





                    "source_url": source_url,





                })





            else:





                out.append({





                    "name": name,





                    "party": " ".join(str(item.get("party") or "").split()),





                    "role": " ".join(str(item.get("role") or "").split()),





                    "status": status,





                    "source_url": source_url,





                })





            if len(out) >= limit:





                break





        return out





    return {





        "candidates": clean_items(parsed.get("candidates"), 10, with_ward=True),





        "ruling": clean_items(parsed.get("ruling"), 6, status="Ruling"),





        "opposition": clean_items(parsed.get("opposition"), 6, status="Opposition"),





    }





def _gemini_search_model_list() -> List[str]:
    models: List[str] = []
    env_model = os.environ.get("GEMINI_SEARCH_MODEL", "").strip()
    if env_model:
        models.append(env_model)
    for m in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash-lite", "gemini-4-hydrogen"):
        if m not in models:
            models.append(m)
    return models

def _gemini_search_config() -> Any:





    # Valid google-genai SDK grounding tool syntax (google_search).





    # REST equivalent: "tools": [{"google_search": {}}] with





    # "generationConfig": {"temperature": 0.1} (do NOT set





    # responseMimeType "application/json" alongside google_search).





    from google.genai import types





    grounding_tool = types.Tool(google_search=types.GoogleSearch())





    return types.GenerateContentConfig(tools=[grounding_tool], temperature=0.1)





def _grounding_stats(resp: Any) -> Dict[str, Any]:





    stats = {"web_search_queries": False, "grounding_chunk_count": 0}





    def _add(gm: Any) -> None:





        if gm is None:





            return





        wsq = getattr(gm, "web_search_queries", None)





        if wsq is None and isinstance(gm, dict):





            wsq = gm.get("web_search_queries")





        if wsq:





            stats["web_search_queries"] = True





        chunks = getattr(gm, "grounding_chunks", None)





        if chunks is None and isinstance(gm, dict):





            chunks = gm.get("grounding_chunks")





        if chunks:





            if isinstance(chunks, dict):





                chunks = [chunks]





            if isinstance(chunks, list):





                stats["grounding_chunk_count"] += len(chunks)





    try:





        gm = getattr(resp, "grounding_metadata", None)





        if gm is not None:





            _add(gm)





    except Exception:





        pass





    try:





        cands = getattr(resp, "candidates", None) or []





        if isinstance(cands, list):





            for cand in cands:





                gm = getattr(cand, "grounding_metadata", None)





                if gm is not None:





                    _add(gm)





        elif isinstance(cands, dict):





            gm = cands.get("grounding_metadata")





            if gm is not None:





                _add(gm)





    except Exception:





        pass





    if isinstance(resp, dict):





        gm = resp.get("grounding_metadata")





        if gm is not None:





            _add(gm)





    return stats





_GROUNDING_FORCE_INSTRUCTIONS = (





    "You MUST use the google_search tool to look up the LATEST 2025-2026 Indian election results, Wikipedia, MyNeta, and regional Marathi/Hindi/English news before answering. "





    "NEVER guess or answer from memory. NEVER invent a city, party, or source name. "





    "If google_search finds no reliable match for this person, return an empty leaders list and say no verified public record was found."





)





def _extract_grounding_sources(resp: Any) -> List[Dict[str, str]]:





    out: List[Dict[str, str]] = []





    seen: set = set()





    def _chunk_uri_title(chunk: Any) -> Tuple[str, str]:





        uri = ""





        title = ""





        if isinstance(chunk, dict):





            web = chunk.get("web") or {}





            uri = str(web.get("uri") or "").strip()





            title = str(web.get("title") or "").strip()





        else:





            web = getattr(chunk, "web", None)





            if web is not None:





                uri = str(getattr(web, "uri", "") or "").strip()





                title = str(getattr(web, "title", "") or "").strip()





        return uri, title





    def _add_chunks(chunks: Any) -> None:





        if not chunks:





            return





        if isinstance(chunks, dict):





            chunks = [chunks]





        if not isinstance(chunks, list):





            return





        for chunk in chunks:





            uri, title = _chunk_uri_title(chunk)





            if uri and re.match(r"^https?://", uri, flags=re.I) and uri not in seen:





                seen.add(uri)





                out.append({"title": title or uri, "url": uri})





    def _gm_chunks(gm: Any) -> Any:





        if isinstance(gm, dict):





            return gm.get("grounding_chunks")





        return getattr(gm, "grounding_chunks", None)





    gms: List[Any] = []





    try:





        gm = getattr(resp, "grounding_metadata", None)





        if gm is not None:





            gms.append(gm)





    except Exception:





        pass





    try:





        cands = getattr(resp, "candidates", None) or []





        if isinstance(cands, list):





            for cand in cands:





                gm = getattr(cand, "grounding_metadata", None)





                if gm is not None:





                    gms.append(gm)





        elif isinstance(cands, dict):





            gm = cands.get("grounding_metadata")





            if gm is not None:





                gms.append(gm)





    except Exception:





        pass





    if isinstance(resp, dict):





        gm = resp.get("grounding_metadata")





        if gm is not None:





            gms.append(gm)





    for gm in gms:





        _add_chunks(_gm_chunks(gm))





    return out





def _gemini_grounded_text(prompt: str, timeout: float = 12.0) -> Tuple[str, List[Dict[str, str]], str, bool]:





    """Gemini call with the native google_search grounding tool.





    Kept for the optional native grounding fallback (ENABLE_GEMINI_GROUNDING).





    The new default free pipeline in _live_ai_overview / _live_leader_biodata





    uses _fetch_live_web_snippets + _gemini_plain_text instead."""





    client = get_gemini_client()





    if client is None:





        msg = "GEMINI_API_KEY not set or Gemini client init failed"





        print("Gemini grounded search skipped: " + msg, flush=True)





        return "", [], msg, False





    try:





        from google.genai import types  # noqa: F401





    except Exception as exc:





        print("Gemini import error:", exc, flush=True)





        return "", [], f"Gemini import error: {exc}", False





    model_candidates = _gemini_search_model_list()





    sources: List[Dict[str, str]] = []





    last_error: List[str] = [""]





    grounded = False





    def call() -> str:





        nonlocal sources, grounded





        try:





            for model_name in model_candidates:





                try:





                    config = _gemini_search_config()





                    resp = client.models.generate_content(model=model_name, contents=prompt, config=config)





                    sources = _extract_grounding_sources(resp)





                    stats = _grounding_stats(resp)





                    print(





                        f"Gemini grounding for model {model_name}: web_search_queries="





                        f"{'yes' if stats['web_search_queries'] else 'no'}, grounding_chunks="





                        f"{stats['grounding_chunk_count']} (sources={len(sources)})",





                        flush=True,





                    )





                    if stats["grounding_chunk_count"] > 0 or stats["web_search_queries"] or sources:





                        grounded = True





                    return resp.text or ""





                except Exception as exc:





                    print(f"Gemini grounded search error for model {model_name}: {exc}", flush=True)





                    continue





            raise RuntimeError("All Gemini search models failed")





        except Exception as exc:





            print("Gemini grounded search error:", exc, flush=True)





            last_error[0] = str(exc)





            return ""





    text = _call_with_timeout(call, timeout, default=None)





    if text is None:





        msg = f"Gemini grounded search timeout after {timeout:.0f}s"





        print(msg, flush=True)





        return "", sources, msg, False





    if isinstance(text, tuple):





        # _call_with_timeout wraps exceptions as ("error", str)





        err = str(text[1] if len(text) > 1 else text)





        print("Gemini grounded search error:", err, flush=True)





        return "", sources, err, False





    err = last_error[0]





    if err and not str(text or "").strip():





        return "", sources, err, False





    return str(text or ""), sources, "", grounded





def _clean_live_leaders(raw: Any, status: str, limit: int = 8, state: str = "") -> List[Dict[str, Any]]:





    out: List[Dict[str, Any]] = []





    if not isinstance(raw, list):





        return out





    for item in raw:





        if not isinstance(item, dict):





            continue





        name = " ".join(str(item.get("name") or "").split())





        if not name:





            continue





        party = " ".join(str(item.get("party") or "").split())





        if party.lower() in ("unknown", "unknown / local body", "unknown/local body"):





            party = ""





        role = " ".join(str(item.get("role") or item.get("ward_or_post") or "").split())





        if role.lower() in ("unknown / local body", "unknown/local body"):





            role = ""





        area = " ".join(str(item.get("area") or item.get("constituency") or "").split())





        if area.lower() in ("unknown / local body", "unknown/local body"):





            area = ""





        level = str(item.get("level") or "Local").strip() or "Local"





        if level.lower() in ("unknown / local body", "unknown/local body"):





            level = "Local"





        # preserve grounded regional_post if present





        grounded_rp = " ".join(str(item.get("regional_post") or "").split())





        if grounded_rp:





            regional_post = grounded_rp





        else:





            regional_post = _resolve_regional_designation(state, level or role or "", role, name, status)





        # also honor status from item if provided





        item_status = str(item.get("status") or "").strip()





        final_status = item_status if item_status else status





        final_status = _normalize_leader_status(final_status, default=status)





        source_url = str(item.get("source_url") or "").strip()





        out.append(





            {





                "name": name,





                "party": party,





                "role": role,





                "area": area,





                "level": level,





                "status": final_status,





                "regional_post": regional_post,





                "post_status_badge": _post_status_badge(final_status, regional_post),





                "summary": " ".join(str(item.get("summary") or "").split()),





                "source_url": source_url,





                "ward_or_post": role,





            }





        )





        if len(out) >= limit:





            break





    return out





def _clean_live_candidates(raw: Any, limit: int = 10, state: str = "") -> List[Dict[str, Any]]:





    out: List[Dict[str, Any]] = []





    if not isinstance(raw, list):





        return out





    for item in raw:





        if not isinstance(item, dict):





            continue





        name = " ".join(str(item.get("name") or "").split())





        if not name:





            continue





        party = " ".join(str(item.get("party") or "").split())





        if party.lower() in ("unknown", "unknown / local body", "unknown/local body"):





            party = ""





        ward_or_post = " ".join(str(item.get("ward_or_post") or item.get("role") or "").split())





        if ward_or_post.lower() in ("unknown / local body", "unknown/local body"):





            ward_or_post = ""





        level = str(item.get("level") or "Local").strip() or "Local"





        if level.lower() in ("unknown / local body", "unknown/local body"):





            level = "Local"





        status = str(item.get("status") or "Candidate").strip() or "Candidate"





        status = _normalize_leader_status(status, default="Candidate")





        grounded_rp = " ".join(str(item.get("regional_post") or "").split())





        if grounded_rp:





            regional_post = grounded_rp





        else:





            regional_post = _resolve_regional_designation(state, level or ward_or_post or "", ward_or_post, name, status)





        out.append(





            {





                "name": name,





                "party": party,





                "ward_or_post": ward_or_post,





                "role": ward_or_post,





                "election_year": str(item.get("election_year") or "").strip(),





                "level": level,





                "status": status,





                "regional_post": regional_post,





                "post_status_badge": _post_status_badge(status, regional_post),





                "summary": " ".join(str(item.get("summary") or "").split()),





                "source_url": str(item.get("source_url") or "").strip(),





            }





        )





        if len(out) >= limit:





            break





    return out





def _official_election_links() -> List[Dict[str, str]]:





    return [





        {"label": "Election Commission of India", "url": "https://www.eci.gov.in/"},





        {"label": "MyNeta Affidavit Archive", "url": "https://www.myneta.info/"},





    ]





_CIVIC_ROLE_EXPANSIONS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("nagaradhyaksha", ("municipal council president", "nagar parishad president")),
    ("nagar adhyaksha", ("municipal council president", "nagar parishad president")),
    ("nagarpalika president", ("municipal council president", "nagar palika president")),
    ("nagarpalika adhyaksha", ("municipal council president", "nagar palika president")),
    ("nagar parishad president", ("municipal council president", "nagaradhyaksha")),
    ("nagar panchayat president", ("nagar panchayat nagaradhyaksha", "nagar panchayat chairman ward members")),
    ("nagar parishad", ("municipal council nagaradhyaksha president", "municipal council corporators")),
    ("nagar palika", ("municipal council nagaradhyaksha president", "municipal council corporators")),
    ("nagarpalika", ("municipal council nagaradhyaksha president", "municipal council corporators")),
    ("nagar panchayat", ("nagar panchayat president nagaradhyaksha", "nagar panchayat ward members")),
    ("mahanagarpalika", ("municipal corporation mayor", "municipal corporation corporator")),
    ("maha nagar palika", ("municipal corporation mayor", "municipal corporation corporator")),
    ("zilla parishad", ("zilla parishad president", "zilla parishad members")),
    ("zila parishad", ("zilla parishad president", "zila parishad members")),
    ("gram panchayat", ("sarpanch gram panchayat", "panchayat samiti sarpanch")),
    ("nagarsevak", ("corporator", "municipal councillor")),
    ("nagar sevak", ("corporator", "municipal councillor")),
    ("nagarsevika", ("corporator", "municipal councillor")),
    ("nagar sevika", ("corporator", "municipal councillor")),
    ("khasdar", ("MP", "Member of Parliament")),
    ("sansad", ("MP", "Member of Parliament")),
    ("amdar", ("MLA", "Member of Legislative Assembly")),
    ("vidhayak", ("MLA", "Member of Legislative Assembly")),
    ("sarpanch", ("gram panchayat sarpanch", "panchayat samiti")),
    ("parshad", ("ward councillor", "municipal councillor")),
    ("mahapaur", ("mayor", "municipal corporation mayor")),
    ("sabhadhipati", ("zila parishad president",)),
    ("mukhiya", ("gram panchayat mukhiya",)),
    ("pradhan", ("gram panchayat pradhan",)),
    ("cm", ("Chief Minister",)),
    ("mla", ("Member of Legislative Assembly", "Vidhan Sabha MLA")),
    ("mp", ("Member of Parliament", "Lok Sabha MP")),
)


def _civic_term_matches(text_lower: str, term: str) -> bool:
    if len(term) <= 3:
        return bool(re.search(rf"\b{re.escape(term)}\b", text_lower))
    return term in text_lower


def _has_civic_role_term(text: str) -> bool:
    low = " ".join((text or "").lower().split())
    return any(_civic_term_matches(low, term) for term, _ in _CIVIC_ROLE_EXPANSIONS)


def _expand_civic_queries(query_text: str, state_name: str = "") -> List[str]:
    """Expand Indian regional civic post terms into focused pan-India search queries."""
    base = " ".join((query_text or "").split()).strip()
    state = " ".join((state_name or "").split()).strip()
    if not base:
        return []
    out: List[str] = []
    seen: set = set()

    def _push(q: str) -> None:
        qn = " ".join(q.split()).strip()
        if qn and qn.lower() not in seen:
            seen.add(qn.lower())
            out.append(qn)

    with_state = base if (not state or state.lower() in base.lower()) else f"{base} {state}"
    _push(with_state)

    low_base = base.lower()
    for term, synonyms in _CIVIC_ROLE_EXPANSIONS:
        if _civic_term_matches(low_base, term):
            pat = re.compile(rf"\b{re.escape(term)}\b" if len(term) <= 3 else re.escape(term), flags=re.I)
            for syn in synonyms:
                replaced = pat.sub(syn, base, count=1).strip()
                q_cand = replaced if (not state or state.lower() in replaced.lower()) else f"{replaced} {state}"
                _push(q_cand)
                if len(out) >= 3:
                    return out[:3]
    return out[:3]


def _lookup_db_for_live_overview(query_text: str, state_hint: str = "") -> List[Dict[str, Any]]:
    """Fast local SQLite lookup for exact/partial leader names, constituencies, civic bodies, or parties."""
    q_clean = " ".join((query_text or "").split()).strip()
    if not q_clean:
        return []
    stop_tokens = {
        "nagaradhyaksha", "nagar", "adhyaksha", "nagarpalika", "parishad", "president",
        "nagarsevak", "nagarsevika", "sevak", "sevika", "corporator", "councillor",
        "khasdar", "sansad", "amdar", "vidhayak", "sarpanch", "gram", "panchayat",
        "municipal", "council", "corporation", "mahanagarpalika", "palika", "zilla", "zila",
        "ward", "member", "mayor", "mahapaur", "parshad", "sabhadhipati", "mukhiya",
        "pradhan", "election", "leader", "mla", "mp", "cm", "india", "live",
        "current", "present", "result", "results",
    }
    raw_tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", q_clean.lower()) if len(t) >= 2]
    tokens = [t for t in raw_tokens if len(t) >= 3 and t not in stop_tokens][:4]
    role_aliases: List[str] = []
    if "cm" in raw_tokens:
        role_aliases.append("Chief Minister")
    if "mla" in raw_tokens:
        role_aliases.append("Vidhan Sabha")
    if "mp" in raw_tokens:
        role_aliases.append("Lok Sabha")

    matched_rows: List[sqlite3.Row] = []
    seen_ids: set = set()
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = get_db_connection()
        exact = _lookup_db_by_name(conn, q_clean, state_hint)
        if exact is not None:
            matched_rows.append(exact)
            seen_ids.add(int(exact["id"]))
        # Multi-token intersection when query has e.g. "<State> CM" or "<Name> <Constituency>"
        if role_aliases and tokens:
            for alias in role_aliases:
                t_like = f"%{tokens[0]}%"
                a_like = f"%{alias}%"
                rows = conn.execute(
                    """
                    SELECT * FROM politicians
                    WHERE (lower(state) LIKE lower(?) OR lower(constituency) LIKE lower(?) OR lower(name) LIKE lower(?))
                      AND (lower(COALESCE(post, '')) LIKE lower(?) OR lower(COALESCE(house, '')) LIKE lower(?) OR lower(COALESCE(governance_level, '')) LIKE lower(?))
                    LIMIT 6
                    """,
                    (t_like, t_like, t_like, a_like, a_like, a_like),
                ).fetchall()
                for r in rows:
                    rid = int(r["id"])
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        matched_rows.append(r)

        for tok in ([q_clean] if len(tokens) != 1 else []) + tokens:
            if len(matched_rows) >= 6:
                break
            like_pat = f"%{tok}%"
            rows = conn.execute(
                """
                SELECT * FROM politicians
                WHERE lower(name) LIKE lower(?)
                   OR lower(constituency) LIKE lower(?)
                   OR lower(party) LIKE lower(?)
                   OR lower(state) LIKE lower(?)
                   OR lower(COALESCE(post, '')) LIKE lower(?)
                   OR lower(COALESCE(local_body, '')) LIKE lower(?)
                   OR lower(COALESCE(local_area, '')) LIKE lower(?)
                   OR lower(COALESCE(career_brief, '')) LIKE lower(?)
                ORDER BY
                    CASE WHEN lower(name) LIKE lower(?) THEN 0
                         WHEN lower(constituency) LIKE lower(?) THEN 1
                         WHEN lower(COALESCE(post, '')) LIKE '%chief minister%' THEN 2
                         ELSE 3 END,
                    id DESC
                LIMIT 6
                """,
                (like_pat, like_pat, like_pat, like_pat, like_pat, like_pat, like_pat, like_pat, like_pat, like_pat),
            ).fetchall()
            for r in rows:
                rid = int(r["id"])
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    matched_rows.append(r)
                if len(matched_rows) >= 6:
                    break
    except Exception as exc:
        print(f"[LIVE DB] Lookup warning: {exc}", flush=True)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    results: List[Dict[str, Any]] = []
    for r in matched_rows[:6]:
        p = row_to_profile(r)
        area_lbl = ", ".join(x for x in (p.get("constituency"), p.get("state")) if x)
        post_lbl = (p.get("post") or p.get("regional_post") or p.get("house") or "").strip()
        summary_bits = []
        if post_lbl:
            summary_bits.append(post_lbl)
        if p.get("party"):
            summary_bits.append(str(p.get("party")))
        if area_lbl:
            summary_bits.append(area_lbl)
        if p.get("criminal_cases") is not None:
            summary_bits.append(f"Cases: {p.get('criminal_cases')}")
        if p.get("assets") and p.get("assets") != "N/A":
            summary_bits.append(f"Assets: {p.get('assets')}")
        results.append({
            "name": str(p.get("name") or "").strip(),
            "party": str(p.get("party") or "").strip(),
            "role": post_lbl or str(p.get("house") or "").strip(),
            "regional_post": post_lbl,
            "governance_level": str(p.get("governance_level") or "").strip(),
            "local_body": str(p.get("local_body") or "").strip(),
            "area": str(p.get("constituency") or "").strip(),
            "state": str(p.get("state") or "").strip(),
            "level": str(p.get("house") or "").strip(),
            "status": str(p.get("status") or "Verified (DB)").strip(),
            "summary": " • ".join(summary_bits) + " [Verified in SmartVoter DB]",
            "source_url": str(p.get("source_url") or "").strip(),
            "election_year": str(p.get("election_year") or "").strip(),
            "from_db": True,
        })
    return results


def _build_web_queries(
    query_type: str, detected_area: str, place: str, local_body: str,
    state_name: str, house_clean: str,
) -> List[str]:
    area = (detected_area or "").strip()
    state = (state_name or "").strip()
    expanded = _expand_civic_queries(area, state)
    if _has_civic_role_term(area):
        base_words = [
            w for w in area.split()
            if w.lower() not in {t for k, _ in _CIVIC_ROLE_EXPANSIONS for t in k.split()}
        ]
        town_hint = " ".join(base_words).strip()
        if town_hint and len(expanded) < 3:
            council_q = f"{town_hint} municipal council {state}".strip()
            if council_q.lower() not in {q.lower() for q in expanded}:
                expanded.append(council_q)
        return expanded[:3]
    if query_type == "person":
        out = [
            f"{area} {state} India politician leader".strip(),
            f'"{area}" election constituency party'.strip(),
        ]
        return out[:2]
    lb = (local_body or place or area).strip()
    out = [
        f"{area} {state} municipal president mayor MLA".strip(),
        f"{area} {lb} election winner".strip(),
    ]
    return out[:2]









def _build_person_web_queries(name: str, state: str) -> List[str]:
    name_clean = (name or "").strip()
    state_clean = (state or "").strip()
    base = f'"{name_clean}"'.strip()
    first = base if (not state_clean or state_clean.lower() in base.lower()) else f"{base} {state_clean}"
    return [
        first.strip(),
        f'"{name_clean}" election'.strip(),
    ]









def _clean_wiki_markup(text: str) -> str:
    if not text:
        return ""
    t = str(text)
    t = re.sub(r"<ref[^>]*>.*?</ref>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<ref[^>]*/>", " ", t, flags=re.I)
    t = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", " ", t, flags=re.I)
    t = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", t)
    t = re.sub(r"\[\[([^\]]+)\]\]", r"\1", t)
    t = t.replace("{{", " ").replace("}}", " ").replace("|", " ")
    t = re.sub(r"'{2,3}", "", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    return t


def _wiki_search_snippet(query: str, timeout_sec: float = 3.5) -> List[Dict[str, str]]:
    req_timeout = max(1.0, min(3.5, float(timeout_sec or 3.5)))
    started = time.monotonic()
    q_enc = urllib.parse.quote(query)
    search_url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
        f"&srlimit=2&srsearch={q_enc}"
    )
    req = urllib.request.Request(search_url, headers={"User-Agent": "SmartVoterApp/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=req_timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print("Wikipedia API error:", exc, flush=True)
        return []
    hits = (data.get("query") or {}).get("search") or []
    if not hits:
        return []

    q_words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2]
    gov_words = (
        "president", "nagaradhyaksha", "nagar sevika", "mayor", "sarpanch",
        "mla", "mp", "bjp", "congress", "inc", "ncp", "shiv sena",
    )

    out: List[Dict[str, str]] = []
    for hit in hits[:2]:
        title = str(hit.get("title") or "").strip()
        snippet = str(hit.get("snippet") or "").strip()
        snippet = re.sub(r"<[^>]+>", "", snippet)
        wiki_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="")
        parts: List[str] = []
        if snippet:
            parts.append(snippet)
        rem = float(timeout_sec or 3.0) - (time.monotonic() - started)
        if rem >= 1.2:
            try:
                title_q = urllib.parse.quote(title.replace(" ", "_"), safe="")
                rev_url = (
                    "https://en.wikipedia.org/w/api.php?action=query&format=json"
                    "&prop=revisions&rvprop=content&rvslots=main"
                    f"&titles={title_q}"
                )
                rr = urllib.request.Request(rev_url, headers={"User-Agent": "SmartVoterApp/1.0"})
                with urllib.request.urlopen(rr, timeout=min(2.0, rem)) as rresp:
                    rdata = json.loads(rresp.read().decode("utf-8"))
                pages = (rdata.get("query") or {}).get("pages") or {}
                page = next(iter(pages.values()), {})
                revs = page.get("revisions") or []
                raw = ""
                if revs:
                    slots = revs[0].get("slots") or {}
                    main_slot = slots.get("main") or {}
                    raw = str(main_slot.get("*") or revs[0].get("*") or "")
                clean = _clean_wiki_markup(raw)
                clean = re.sub(r"[ \t]+", " ", clean)
                clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
                if clean:
                    parts.append(clean[:600])
                    wlines = clean.split("\n")
                    picked: List[str] = []
                    used_ranges: List[tuple] = []
                    for idx, line in enumerate(wlines):
                        low = line.lower()
                        if not line.strip():
                            continue
                        matched = any(w in low for w in q_words) or any(g in low for g in gov_words)
                        if not matched:
                            continue
                        lo = max(0, idx - 3)
                        hi = min(len(wlines), idx + 4)
                        if any(lo >= r[0] and hi <= r[1] for r in used_ranges):
                            continue
                        used_ranges.append((lo, hi))
                        picked.append("\n".join(wlines[lo:hi]).strip())
                    if picked:
                        parts.append("\n...\n".join(picked)[:1500])
            except Exception as exc:
                print("Wikipedia revision error for %r: %s" % (title, exc), flush=True)
        snippet_text = "\n".join(x for x in parts if x).strip()[:1500]
        out.append({
            "title": title,
            "url": wiki_url,
            "snippet": snippet_text or snippet,
        })
    return out




def _ddgs_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:


    try:


        from ddgs import DDGS


        try:
            client = DDGS(timeout=4)
        except TypeError:
            client = DDGS()


        res = client.text(


            query, region="in-en", max_results=max_results,


        )


        if isinstance(res, list):


            items = []


            for item in res:


                if isinstance(item, dict):


                    href = str(item.get("href") or "").strip()


                    title = str(item.get("title") or "").strip()


                    body = str(item.get("body") or "").strip()


                    if href and not href.startswith("http"):


                        href = "https://duckduckgo.com" + href


                    items.append({


                        "title": title,


                        "url": href,


                        "snippet": body,


                    })


            return items


    except Exception as exc:


        print("DDGS search error for %r: %s" % (query, exc), flush=True)


    return []




def _html_duckduckgo_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:


    try:


        data = urllib.parse.urlencode({"q": query}).encode("utf-8")


        req = urllib.request.Request(


            "https://html.duckduckgo.com/html/",


            data=data,


            headers={


                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",


                "Content-Type": "application/x-www-form-urlencoded",


            },


            method="POST",


        )


        with urllib.request.urlopen(req, timeout=4) as resp:


            html = resp.read().decode("utf-8", "replace")


        results = []


        for m in re.finditer(


            r"<a[^>]+class=\"result__a\"[^>]*href=\"(https?://[^\"]+)\"[^>]*>([^<]*)<",


            html,


            flags=re.I|re.S,


        ):


            url = m.group(1).strip()


            title = html.unescape(m.group(2).strip())


            if re.match(r"^https?://", url) and title:


                snippet = ""


                sm = re.search(


                    r"<a[^>]+class=\"result__snippet\"[^>]*>([^<]*)<",


                    html[m.start():m.start()+1500],


                    flags=re.I|re.S,


                )


                if sm:


                    snippet = html.unescape(sm.group(1).strip())


                results.append({


                    "title": title,


                    "url": url,


                    "snippet": snippet[:400],


                })


                if len(results) >= max_results:


                    break


        return results[:max_results]


    except Exception as exc:


        print("DuckDuckGo HTML search error for %r: %s" % (query, exc), flush=True)


    return []




def _fetch_live_web_snippets(
    queries: List[str],
    max_results: int = 8,
    timeout_sec: float = 8.0,
) -> List[Dict[str, str]]:
    """Free pan-India live web search: Wikipedia + DDGS + bounded fallback within strict timeout."""
    results: List[Dict[str, str]] = []
    seen: set = set()
    budget = min(8.0, max(1.5, float(timeout_sec or 8.0)))
    deadline = time.monotonic() + budget

    def _add(item: Dict[str, str]) -> None:
        url = (item.get("url") or "").strip()
        title = (item.get("title") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        if not url or not re.match(r"^https?://", url, flags=re.I):
            return
        if not title and not snippet:
            return
        low = f"{title} {snippet} {url}".lower()
        if any(kw in low for kw in ("http error", "error 404", "not found", "403 forbidden")):
            return
        if not snippet or len(snippet) < 12:
            snippet = title or url
        if url in seen:
            return
        seen.add(url)
        results.append({
            "title": title or url,
            "url": url,
            "snippet": snippet,
        })

    wiki_count = 0
    ddgs_count = 0
    qs = [str(q).strip() for q in (queries or []) if str(q).strip()][:3]
    if not qs:
        return []

    search_started = time.monotonic()
    wiki_cap = min(3.5, max(2.0, budget - 1.0))
    wiki_queries = list(dict.fromkeys([qs[0]] + ([qs[-1]] if len(qs) > 1 else [])))
    ddgs_queries = qs[:2]
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        fut_map = {}
        for q in wiki_queries:
            fut_map[pool.submit(_wiki_search_snippet, q, wiki_cap)] = ("wiki", q)
        for q in ddgs_queries:
            fut_map[pool.submit(_ddgs_search, q, 5)] = ("ddgs", q)
        try:
            for fut in as_completed(fut_map, timeout=max(0.2, deadline - time.monotonic())):
                kind, _q = fut_map[fut]
                try:
                    items = fut.result()
                except Exception as exc:
                    print("live web fetch error: %s" % exc, flush=True)
                    continue
                if kind == "wiki":
                    for item in (items if isinstance(items, list) else [items]):
                        if isinstance(item, dict):
                            _add(item)
                            wiki_count += 1
                else:
                    for item in (items or []):
                        _add(item)
                        ddgs_count += 1
                # Return early once we have healthy snippets instead of stalling on one slow socket.
                elapsed_s = time.monotonic() - search_started
                if len(results) >= 4 and elapsed_s >= 2.2:
                    deadline = min(deadline, time.monotonic() + 0.5)
                    break
        except Exception:
            pass
    finally:
        # Never block on slow sockets after deadline expires.
        pool.shutdown(wait=False, cancel_futures=True)

    print("wiki=%d ddgs=%d" % (wiki_count, ddgs_count), flush=True)

    # Fast single HTML fallback only if <2 results and >=1.8s remains inside 8s budget.
    if len(results) < 2 and (deadline - time.monotonic()) >= 1.8:
        try:
            q_html = qs[0].replace('"', "").strip()
            for item in _html_duckduckgo_search(q_html, max_results=5):
                _add(item)
        except Exception as exc:
            print("DuckDuckGo HTML search error: %s" % exc, flush=True)

    _HARD_JUNK_DOMAINS = (
        "baike.baidu.com", "baidu.com", "zhihu.com", "quora.com", "pinterest.",
        "brainly.", "chegg.com", "scribd.com", "coursehero.com", "tiktok.com",
        "imdb.com", "fandom.com",
    )
    _SOCIAL_NOISE_DOMAINS = (
        "linkedin.com", "facebook.com", "instagram.com", "reddit.com",
        "twitter.com", "x.com", "youtube.com", "youtu.be",
    )
    results = [r for r in results if not any(j in r["url"].lower() for j in _HARD_JUNK_DOMAINS)]
    good = [r for r in results if not any(n in r["url"].lower() for n in _SOCIAL_NOISE_DOMAINS)]
    if good:
        results = good

    q_words = [w for w in re.findall(r"[a-z0-9]+", qs[0].lower()) if len(w) > 2]
    if q_words:
        def _rank(r: Dict[str, str]) -> int:
            blob = (r.get("title", "") + " " + r.get("snippet", "")).lower()
            return sum(1 for w in q_words if w in blob)
        results.sort(key=_rank, reverse=True)

    return results[:max_results]





def _serper_search(query: str, max_results: int) -> Dict[str, str]:


    serper_key = os.environ.get("SERPER_API_KEY", "").strip()


    if not serper_key:


        return {"title": "", "url": "", "snippet": ""}


    req = urllib.request.Request(


        "https://google.serper.dev/search?q=" + urllib.parse.quote(query),


        headers={


            "X-API-KEY": serper_key,


            "Content-Type": "application/json",


        },


    )


    try:


        with urllib.request.urlopen(req, timeout=6) as resp:


            data = json.loads(resp.read().decode("utf-8"))


    except Exception as exc:


        print("SERPER error:", exc, flush=True)


        return {"title": "", "url": "", "snippet": ""}


    organic = (data.get("organic") or [])[:max_results]


    if not organic:


        return {"title": "", "url": "", "snippet": ""}


    item = organic[0]


    return {


        "title": str(item.get("title") or "").strip(),


        "url": str(item.get("link") or "").strip(),


        "snippet": str(item.get("snippet") or "").strip(),


    }





def _tavily_search(query: str, max_results: int) -> Dict[str, str]:


    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()


    if not tavily_key:


        return {"title": "", "url": "", "snippet": ""}


    payload = json.dumps({


        "api_key": tavily_key,


        "query": query,


        "max_results": max_results,


    }).encode("utf-8")


    req = urllib.request.Request(


        "https://api.tavily.com/search",


        data=payload,


        headers={


            "Content-Type": "application/json",


        },


        method="POST",


    )


    try:


        with urllib.request.urlopen(req, timeout=6) as resp:


            data = json.loads(resp.read().decode("utf-8"))


    except Exception as exc:


        print("TAVILY error:", exc, flush=True)


        return {"title": "", "url": "", "snippet": ""}


    results = (data.get("results") or [])[:max_results]


    if not results:


        return {"title": "", "url": "", "snippet": ""}


    item = results[0]


    return {


        "title": str(item.get("title") or "").strip(),


        "url": str(item.get("url") or "").strip(),


        "snippet": str(item.get("content") or "").strip(),


    }





def _gemini_plain_text(prompt: str, timeout: float = 4.0) -> Tuple[str, str]:
    """Fast timeout-bounded Gemini summarization via gemini-3.5-flash-lite."""
    budget = min(4.0, max(1.5, float(timeout or 4.0)))
    deadline = time.monotonic() + budget
    client = _get_fast_gemini_client(timeout_sec=budget)
    if client is None:
        return "", "GEMINI_API_KEY not set or Gemini client init failed"
    last_error = ""
    for model_name, tlevel in (
        ("gemini-3.5-flash-lite", "minimal"),
        ("gemini-3.1-flash-lite", "minimal"),
        ("gemini-4-hydrogen", "low"),
    ):
        rem = deadline - time.monotonic()
        if rem < 1.2:
            break
        try:
            resp = client.interactions.create(
                model=model_name,
                input=prompt,
                generation_config={"thinking_level": tlevel},
                store=False,
                timeout=max(1.2, min(budget, rem)),
            )
            out_txt = getattr(resp, "output_text", None) or ""
            if out_txt.strip():
                print(
                    "Free RAG Gemini model=%s success for prompt of %d chars" % (model_name, len(prompt)),
                    flush=True,
                )
                return out_txt, ""
        except Exception as exc:
            print("Free RAG Gemini model=%s error: %s" % (model_name, exc), flush=True)
            last_error = str(exc)
    return "", last_error or "Gemini summary skipped/timed out"





def _live_ai_overview_no_snippets(


    area_input: str, state_name: str, house_clean: str, detected_area: str, local_body: str,


) -> Dict[str, Any]:


    """Fast path when 0 live web snippets are found AND native grounding disabled.


    """


    return {


        "query": area_input,


        "state": state_name,


        "house_type": house_clean,


        "detected_area": detected_area,


        "local_body": local_body,


        "overview": "",


        "fetched_at": _utc_now_iso(),


        "from_cache": False,


        "grounded": False,


        "ruling": [],


        "opposition": [],


        "candidates": [],


        "sources": [],


        "live_updates": [],


        "official_links": _official_election_links(),


        "message": "No verified public web records matched this query yet. Try adding town/district name or check ECI / MyNeta links.",


    }





def _live_leader_biodata_no_snippets(


    name: str, area: str, party: str, role: str, state: str,


) -> Dict[str, Any]:


    """Fast path when 0 live web snippets are found AND native grounding disabled.


    """


    return {


        "name": name,


        "role": role or "Live Web Leader",


        "area": area,


        "state": state or "India",


        "house": "",


        "party": party or "Unknown",


        "regional_post": "",


        "post_status_badge": "",


        "previous_parties": [],


        "status": "Active",


        "education": "Not publicly disclosed",


        "assets": "Not publicly disclosed",


        "liabilities": "Not publicly disclosed",


        "criminal_cases": "Not publicly disclosed",


        "bio_summary": "",


        "track_record": [],


        "affidavit_url": "",


        "sources": [],


        "grounded": False,


        "fetched_at": _utc_now_iso(),


        "from_cache": False,


        "message": "No verified public web records matched this query yet. Try adding town/district name or check ECI / MyNeta links.",


    }





def _live_ai_overview(
    q: Optional[str] = None,
    state: Optional[str] = None,
    house_type: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    route_started = time.monotonic()
    LIVE_ROUTE_BUDGET = 12.0

    area_input = (q or "").strip()
    state_clean = (state or "").strip()
    house_clean = (house_type or "Municipal Ward").strip() or "Municipal Ward"

    # Detect whether this is a location/civic-role query or a person-name query.
    _PLACE_KEYWORDS = (
        "nagar parishad", "gram panchayat", "ward", "taluka", "district",
        "municipality", "constituency", "nagar palika", "municipal council",
        "municipal corporation", "panchayat", "village", "city", "town",
        "nagaradhyaksha", "nagar adhyaksha", "nagarsevak", "nagar sevak",
        "nagarsevika", "nagar sevika", "sarpanch", "mahapaur", "parshad",
        "khasdar", "amdar", "vidhayak", "sansad", "mukhiya", "pradhan",
        "mayor", "corporator", "councillor", "mla", "mp",
    )
    is_civic_role = _has_civic_role_term(area_input)
    is_location_query = (lat is not None and lon is not None) or is_civic_role or any(
        kw in area_input.lower() for kw in _PLACE_KEYWORDS
    )





    query_type = "location" if is_location_query else "person"





    place = ""





    district = ""





    state_name = state_clean





    context = ""





    if area_input:





        parts = [p.strip() for p in area_input.split(",") if p.strip()]





        if len(parts) > 1:





            place = parts[0]





            district = parts[1]





            state_name = parts[-1] if len(parts) > 2 else (state_clean or parts[-1])





            context = ", ".join(parts)





        else:





            place = area_input





            context = area_input if not state_clean else f"{area_input}, {state_clean}"





    elif lat is not None and lon is not None:





        place, district, state_name, context = _reverse_geocode_location(lat, lon)





        if state_clean:





            state_name = state_clean





            if context and state_clean.lower() not in context.lower():





                context = f"{context}, {state_clean}"





    if not context:





        context = ", ".join([p for p in (place, district, state_name) if p])





    if not context:





        context = area_input or "Unknown area"





    detected_area = context





    cache_key = f"{_normalize_area_key(detected_area)}|{house_clean.lower()}|{state_clean.lower()}"





    if not force_refresh:





        with live_ai_overview_cache_lock:





            entry = live_ai_overview_cache.get(cache_key)





        if entry and (time.time() - float(entry.get("ts", 0.0))) < LIVE_AI_OVERVIEW_TTL:





            cached_payload = dict(entry.get("data") or {})





            cached_payload["from_cache"] = True





            return cached_payload





    local_body = ""





    if query_type == "location" and place:





        if house_clean == "Gram Panchayat":





            local_body = f"{place} Gram Panchayat"





        else:





            local_body = f"{place} Nagar Parishad / Municipal Council"





    if query_type == "person":





        focus = (





            f"Person query: {detected_area}. Find who this Indian leader is, current/former role, party, "





            f"town/constituency/district, status (Ruling/Opposition/Former/Candidate/Incumbent), and key context. "





        )





    else:





        focus = (





            f"Location query: {detected_area}. Return current governing leader(s) as ruling and key opposition leaders as opposition. "





        )





    prompt = (





        "You are a live web research assistant for Indian politics. Use Google Search grounding. "





        "Search Indian and regional-language news (Marathi, Hindi, Gujarati, Tamil, Telugu, Bengali, Kannada). "





        f"{focus} State hint: {state_name or 'India'}. House/level: {house_clean}. "





        "Return STRICT JSON only, no markdown, shape: "





        "{\"overview\":\"2-4 sentence summary\",\"ruling\":[{\"name\":\"...\",\"party\":\"...\",\"role\":\"...\",\"area\":\"...\",\"level\":\"...\",\"regional_post\":\"...\",\"state\":\"...\",\"status\":\"Ruling|Incumbent\",\"summary\":\"one line\",\"source_url\":\"https://...\"}],"





        "\"opposition\":[{\"name\":\"...\",\"party\":\"...\",\"role\":\"...\",\"area\":\"...\",\"level\":\"...\",\"regional_post\":\"...\",\"state\":\"...\",\"status\":\"Opposition|Candidate\",\"summary\":\"one line\",\"source_url\":\"https://...\"}],"





        "\"candidates\":[{\"name\":\"...\",\"party\":\"...\",\"ward_or_post\":\"...\",\"election_year\":\"...\",\"level\":\"...\",\"status\":\"Candidate\",\"regional_post\":\"...\",\"state\":\"...\",\"summary\":\"one line\",\"source_url\":\"https://...\"}],"





        "\"sources\":[{\"title\":\"...\",\"url\":\"https://...\"}]} "





        "Rules: never fabricate. Distinguish current/former/candidate. Use exact regional post (Nagar Sevika, Nagaradhyaksha, Sarpanch, Parshad, Vidhayak, MLA, MP). "





        "Return state, party, regional_post, ward_or_body. Leave party empty if unverified. Return empty lists if not verified."





    )





    today = datetime.now().strftime("%B %d, %Y")





    grounding_instructions = (





        f"Current date: {today}. "





        "You MUST use the google_search tool to look up the LATEST 2025-2026 Indian election results, Wikipedia, MyNeta, and regional Marathi/Hindi/English news before answering. "





        "NEVER guess or answer from memory. NEVER invent a city, party, or source name. "





                "If google_search finds no reliable match for this person, return an empty leaders list and say no verified public record was found."





    )





    if query_type == "person":





        grounding_instructions += (





            " For this person query, also search English and regional election terms (Nagar Parishad, Nagaradhyaksha, "





            "Municipal Council, Sarpanch, MLA, election results 2025 2026) and also optionally include the user's detected town/district if known, "





            "without forcing it if the person is from another city."





        )





    prompt = prompt + " " + grounding_instructions





    # Step 1: Check smartvoter.db first for instant verified records (< 20ms).
    db_leaders = _lookup_db_for_live_overview(area_input or detected_area, state_name)
    db_context_lines: List[str] = []
    for idx_d, d_item in enumerate(db_leaders, start=1):
        db_context_lines.append(
            f"[DB-{idx_d}] {d_item['name']} | Post: {d_item.get('regional_post') or d_item.get('role') or ''} "
            f"| Party: {d_item.get('party') or ''} | Area: {d_item.get('area') or ''}, {d_item.get('state') or ''} "
            f"| {d_item.get('summary') or ''}"
        )

    # Step 2: Expanded pan-India web + Wikipedia search within <= 8.0s strict cap.
    web_queries = _build_web_queries(query_type, detected_area, place, local_body, state_name, house_clean)
    elapsed_now = time.monotonic() - route_started
    search_budget = min(8.0, max(2.0, LIVE_ROUTE_BUDGET - elapsed_now - 4.0))
    snippets = _fetch_live_web_snippets(web_queries, max_results=8, timeout_sec=search_budget)
    print(
        f"Live web snippet fetch: {len(snippets)} snippets, {len(db_leaders)} DB hits for {detected_area} in {time.monotonic() - route_started:.2f}s",
        flush=True,
    )

    if snippets or db_leaders:
        numbered_parts = list(db_context_lines)
        for i, s in enumerate(snippets[:6], start=1):
            numbered_parts.append(f"[{i}] {s['title']} | {s['url']} | {s['snippet'][:260]}")
        numbered = "\n".join(numbered_parts)
        rag_prompt = (
            f"Today is {today}. Query: {detected_area!r} (state={state_name or 'India'}, house={house_clean}).\n"
            "Using STRICTLY the verified DB & web snippets below (never invent names, parties, or URLs), return ONLY JSON:\n"
            '{"overview":"2-3 crisp sentences","ruling":[{"name":"","party":"","role":"","area":"","regional_post":"","state":"","status":"Ruling","summary":"","source_url":""}],'
            '"opposition":[{"name":"","party":"","role":"","area":"","regional_post":"","state":"","status":"Opposition","summary":"","source_url":""}],'
            '"candidates":[{"name":"","party":"","ward_or_post":"","election_year":"","regional_post":"","state":"","status":"Candidate","summary":"","source_url":""}]}\n'
            "Use exact civic roles if present (Nagaradhyaksha, Municipal Council President, Nagarsevak, Corporator, Sarpanch, MLA, MP). Only use snippet URLs.\n\n"
            + numbered
        )





        remaining_for_gemini = LIVE_ROUTE_BUDGET - (time.monotonic() - route_started) - 0.25
        gemini_budget = min(4.0, remaining_for_gemini)
        if gemini_budget >= 1.5:
            rag_text, rag_error = _gemini_plain_text(rag_prompt, timeout=gemini_budget)
        else:
            rag_text, rag_error = "", ""
        print(
            "Free RAG result for %s: error=%r (total=%.2fs)" % (detected_area, rag_error, time.monotonic() - route_started),
            flush=True,
        )
        text = rag_text if rag_text else ""
        gemini_sources = [{"title": s["title"], "url": s["url"]} for s in snippets]
        gemini_error = rag_error or ""
        if not text:
            _parts = []
            for d_item in db_leaders[:2]:
                _parts.append(d_item.get("summary") or f"{d_item.get('name')} ({d_item.get('party') or 'DB record'})")
            for _s in snippets[:3]:
                _t = str(_s.get("snippet") or "").strip()
                if _t:
                    _parts.append(_t[:280])
                elif _s.get("title"):
                    _parts.append(str(_s.get("title") or "").strip())
            text = " ".join(_parts).strip()[:1200]


        grounded = True
    else:
        return _live_ai_overview_no_snippets(area_input, state_name, house_clean, detected_area, local_body)





    parsed = _extract_json_block(text) if text else None





    overview = ""





    ruling: List[Dict[str, Any]] = []





    opposition: List[Dict[str, Any]] = []





    candidates: List[Dict[str, Any]] = []





    sources: List[Dict[str, str]] = list(gemini_sources)





    if parsed:





        overview = " ".join(str(parsed.get("overview") or "").split())





        ruling = _clean_live_leaders(parsed.get("ruling"), "Ruling", state=state_name)





        opposition = _clean_live_leaders(parsed.get("opposition"), "Opposition", state=state_name)





        candidates = _clean_live_candidates(parsed.get("candidates"), state=state_name)





    else:





        if text and text.strip():





            overview = text.strip()[:1200]





    # Merge verified smartvoter.db matches without duplicating leaders already extracted.
    seen_live_names = {
        _name_key(item.get("name") or "")
        for item in (ruling + opposition + candidates)
        if isinstance(item, dict) and item.get("name")
    }
    for d_item in db_leaders:
        dk = _name_key(d_item.get("name") or "")
        if dk and dk not in seen_live_names:
            seen_live_names.add(dk)
            if str(d_item.get("status") or "").lower() in ("ruling", "incumbent"):
                ruling.insert(0, d_item)
            else:
                candidates.insert(0, d_item)

    if not overview and text and text.strip():
        overview = text.strip()[:1200]





    # Top-level sources come only from verified grounding chunks.





    # Model-invented "sources" entries inside the JSON text are never trusted.





    real_urls = {s.get("url") for s in sources}





    # Backfill source_url from grounding sources when an item omitted it,





    # then drop any model-invented source_url that is not verified.





    fallback_source = sources[0]["url"] if sources else ""





    for item in ruling + opposition + candidates:





        if not item.get("source_url") and fallback_source:





            item["source_url"] = fallback_source





        if item.get("source_url") and item["source_url"] not in real_urls:





            item["source_url"] = ""





    official_links = _official_election_links()





    if gemini_error and not (overview or ruling or opposition or candidates):





        print("Gemini live overview error:", gemini_error, flush=True)





        message = f"Live web search unavailable: {str(gemini_error)[:120]}"





        overview = ""





    else:





        if not overview:





            overview = f"No verified live web results found for {detected_area} yet."





        found_bits: List[str] = []





        if candidates:





            found_bits.append(f"{len(candidates)} matched leader/candidate result(s)")





        if ruling:





            found_bits.append(f"{len(ruling)} ruling record(s)")





        if opposition:





            found_bits.append(f"{len(opposition)} opposition record(s)")





        if found_bits:





            message = f"Found {', '.join(found_bits)} for {detected_area}."





        else:





            message = f"No live candidates or recent election updates found for {detected_area} yet."





    fetched_at = _utc_now_iso()





    payload = {





        "query": area_input,





        "state": state_name,





        "house_type": house_clean,





        "detected_area": detected_area,





        "local_body": local_body,





        "overview": overview,





        "fetched_at": fetched_at,





        "from_cache": False,





        "grounded": True,





        "ruling": ruling,





        "opposition": opposition,





        "candidates": candidates,





        "sources": sources,





        "live_updates": [],





        "official_links": official_links,





        "message": message,





    }





    if grounded and (overview or ruling or opposition or candidates):
        with live_ai_overview_cache_lock:
            _cache_put_bounded(
                live_ai_overview_cache,
                cache_key,
                {"ts": time.time(), "data": dict(payload)},
                _BOUNDED_CACHE_MAX,
            )

    return payload





def _live_leader_biodata(





    name: str,





    area: Optional[str] = None,





    party: Optional[str] = None,





    role: Optional[str] = None,





    state: Optional[str] = None,





    force_refresh: bool = False,





) -> Dict[str, Any]:





    clean_name = " ".join(str(name or "").split())





    area_clean = " ".join(str(area or "").split())





    party_clean = " ".join(str(party or "").split())





    role_clean = " ".join(str(role or "").split())





    state_clean = " ".join(str(state or "").split())





    cache_key = _name_key(clean_name) + "|" + _normalize_area_key(area_clean) + "|" + party_clean.lower()





    if not force_refresh:





        with live_leader_biodata_cache_lock:





            entry = live_leader_biodata_cache.get(cache_key)





        if entry and (time.time() - float(entry.get("ts", 0.0))) < LIVE_LEADER_BIODATA_TTL:





            cached = dict(entry.get("data") or {})





            cached["from_cache"] = True





            return cached





    today = datetime.now().strftime("%B %d, %Y")





    prompt = (





        "You are a careful live web research assistant for Indian politicians. "





        "Use Google Search grounding to gather all verifiable public biodata for this exact person. "





        f"Name: {clean_name}. Area/constituency: {area_clean or 'Unknown'}. Party: {party_clean or 'Unknown'}. "





        f"Role: {role_clean or 'Unknown'}. State: {state_clean or 'India'}. "





        "Check ECI, MyNeta, Wikipedia, official portals, and English/regional Indian news. "





        "Return STRICT JSON only, no markdown fences, in this exact shape: "





        "{\"name\": \"...\", \"role\": \"...\", \"area\": \"...\", \"state\": \"...\", \"house\": \"...\", "





        "\"party\": \"...\", \"previous_parties\": [], \"status\": \"Ruling|Opposition|Former|Candidate|Deceased|Active\", "





        "\"regional_post\": \"...\", \"ward_or_body\": \"...\", "





        "\"education\": \"...\", \"assets\": \"...\", \"liabilities\": \"...\", \"criminal_cases\": \"...\", "





        "\"bio_summary\": \"3-5 sentence factual biography\", "





        "\"track_record\": [{\"year\": \"...\", \"house\": \"...\", \"role\": \"...\", \"constituency\": \"...\", \"state\": \"...\", \"party\": \"...\", \"assets\": \"...\", \"cases\": \"...\"}], "





        "\"affidavit_url\": \"https://... or empty\", \"sources\": [{\"title\": \"...\", \"url\": \"https://...\"}]}\". "





        "Rules: search regional Indian language portals (Marathi, Hindi, Gujarati, Tamil, Telugu, Bengali, Kannada, etc.) "





        "and local civic/municipal council websites, not just national English archives. "





        "Distinguish: (1) Current/Sitting/Elected office-holder -> status Ruling/Opposition/Incumbent (NOT Candidate) "





        "with regional_post exact local post (Nagar Sevika, Nagaradhyaksha, Sarpanch, Parshad, Vidhayak, MLA, MP). "





        "(2) Former office-holder -> status Former and regional_post past post. "





        "(3) Contesting/runner-up candidate -> status Candidate or Opposition. "





        "Return state, party, regional_post, ward_or_body cleanly. "





        "never guess asset numbers, criminal case counts, or fake election terms. "





        "If a field is not publicly found online, return \"Not publicly disclosed\" (or [] for track_record). "





        "Always return a verified bio_summary and sources when web results exist. "





        "previous_parties must be a list of past parties if switched, else []. "





        f"Current date: {today}. "





        "You MUST use the google_search tool to look up the LATEST 2025-2026 Indian election results, Wikipedia, MyNeta, and regional Marathi/Hindi/English news before answering. "





        "NEVER guess or answer from memory. NEVER invent a city, party, or source name. "





                "If google_search finds no reliable match for this person, return an empty leaders list and say no verified public record was found. "





        "For this person query, also search English and regional election terms (Nagar Parishad, Nagaradhyaksha, Municipal Council, Sarpanch, MLA, election results 2025 2026) and optionally the detected town/district if known, without forcing it if the person is from another city."





    )





    # Free-Tier RAG pipeline (Step 1): fetch real live web snippets first.





    web_queries = _build_person_web_queries(clean_name, state_clean)





    snippets = _fetch_live_web_snippets(web_queries)





    print(





        f"Live web snippet fetch: {len(snippets)} snippets for {clean_name}",





        flush=True,





    )





    if snippets:





        numbered = "\n".join(





            f"[{i}] {s['title']} | {s['url']} | {s['snippet']}"





            for i, s in enumerate(snippets, start=1)





        )





        rag_prompt = (





            prompt





            + "\n\n"





            + f"Today's date is {today}. "





            + "Answer STRICTLY and ONLY using the SmartVoter DB records and live web search snippets provided below. "
            + "NEVER guess or invent facts, cities, parties, or titles from memory. "
            + "If the evidence mentions current or past office-holders (e.g., Nagaradhyaksha, Municipal Council President, Nagar Sevika, Nagarsevak, Corporator, Sarpanch, MLA, MP) "
            + "or opposition/candidate leaders, extract BOTH ruling and opposition accurately. "
            + "Return valid JSON. "
            + "Valid source URLs are strictly limited to the snippet URLs below. "
            + "If a field has no supporting snippet URL, leave source_url empty (do not invent)."
            + "\n\nVerified Evidence & Live Web Search Snippets:\n"





            + numbered





            + "\n"





        )





        rag_text, rag_error = _gemini_plain_text(rag_prompt, timeout=15.0)





        print(


            "Free RAG biodata result for %s: error=%r"


            % (clean_name, rag_error),


            flush=True,


        )





        text = rag_text if rag_text else ""





        gemini_sources = [{"title": s["title"], "url": s["url"]} for s in snippets]





        gemini_error = rag_error or ""





        grounded = True





    else:





        # Step 2 (Optional native grounding fallback) only if explicitly enabled.





        if os.environ.get("ENABLE_GEMINI_GROUNDING", "").strip().lower() in ("true", "1", "yes"):





            text, gemini_sources, gemini_error, grounded = _gemini_grounded_text(prompt, timeout=15.0)





            if not grounded and not gemini_error:





                forced_prompt = prompt + " " + _GROUNDING_FORCE_INSTRUCTIONS





                text, gemini_sources, gemini_error, grounded = _gemini_grounded_text(forced_prompt, timeout=15.0)





        else:





            return _live_leader_biodata_no_snippets(clean_name, area_clean, party_clean, role_clean, state_clean)





    if not grounded:





        # Zero-grounding guard tripped: do not display hallucinated bio/cards.





        if gemini_error:





            message = f"Live web search unavailable: {str(gemini_error)[:120]}"





        else:





            message = "Could not verify live web records right now. Please tap Refresh Live or check ECI / MyNeta links."





        payload_data = {





            "name": clean_name,





            "role": role_clean or "Live Web Leader",





            "area": area_clean,





            "state": state_clean or "India",





            "house": role_clean or "Live Web",





            "party": party_clean or "Unknown",





            "regional_post": "",





            "post_status_badge": "",





            "previous_parties": [],





            "status": "Active",





            "education": "Not publicly disclosed",





            "assets": "Not publicly disclosed",





            "liabilities": "Not publicly disclosed",





            "criminal_cases": "Not publicly disclosed",





            "bio_summary": "",





            "track_record": [],





            "affidavit_url": "",





            "sources": [],





            "grounded": False,





            "fetched_at": _utc_now_iso(),





            "from_cache": False,





            "message": message,





        }





        return payload_data





    if gemini_error:





        print("Gemini biodata error:", gemini_error, flush=True)





    parsed = _extract_json_block(text) if text else None





    sources = list(gemini_sources)





    payload_data: Dict[str, Any] = {





        "name": clean_name,





        "role": role_clean or "Live Web Leader",





        "area": area_clean,





        "state": state_clean or "India",





        "house": role_clean or "Live Web",





        "party": party_clean or "Unknown",





        "regional_post": "",





        "post_status_badge": "",





        "previous_parties": [],





        "status": "Active",





        "education": "Not publicly disclosed",





        "assets": "Not publicly disclosed",





        "liabilities": "Not publicly disclosed",





        "criminal_cases": "Not publicly disclosed",





        "bio_summary": "",





        "track_record": [],





        "affidavit_url": "",





        "sources": sources,





        "grounded": True,





    }





    if parsed:





        for key in (





            "name",





            "role",





            "area",





            "state",





            "house",





            "party",





            "status",





            "education",





            "assets",





            "liabilities",





            "criminal_cases",





            "bio_summary",





            "affidavit_url",





            "regional_post",





        ):





            if parsed.get(key) not in (None, ""):





                payload_data[key] = parsed.get(key)





        if isinstance(parsed.get("previous_parties"), list):





            payload_data["previous_parties"] = parsed.get("previous_parties")





        if isinstance(parsed.get("track_record"), list):





            payload_data["track_record"] = parsed.get("track_record")





        # Top-level sources come only from verified grounding chunks;





        # model-invented "sources" entries inside the JSON text are never trusted.





        payload_data["sources"] = sources





        # Drop model-invented affidavit_url unless it is a verified source.





        real_urls = {s.get("url") for s in sources}





        affidavit = str(payload_data.get("affidavit_url") or "").strip()





        if affidavit and affidavit not in real_urls:





            payload_data["affidavit_url"] = ""





    else:





        if text and text.strip():





            payload_data["bio_summary"] = text.strip()[:1200]





    if not payload_data.get("bio_summary"):





        payload_data["bio_summary"] = "No verified public biodata found online yet."





    payload_data["sources"] = sources





    # Clean 'Unknown / Local Body' duplication.





    for fld in ("role", "house"):





        val = str(payload_data.get(fld) or "").strip()





        if val.lower() in ("unknown", "unknown / local body", "unknown/local body"):





            payload_data[fld] = ""





    pval = str(payload_data.get("party") or "").strip()





    if pval.lower() in ("unknown", "unknown / local body", "unknown/local body", ""):





        payload_data["party"] = "Independent / Party Unverified"





    # Resolve regional post if not provided.





    rp = str(payload_data.get("regional_post") or "").strip()





    if not rp:





        rp = _resolve_regional_designation(





            payload_data.get("state") or state_clean or "India",





            payload_data.get("house") or payload_data.get("role") or "",





            payload_data.get("role") or "",





            payload_data.get("name") or clean_name,





            payload_data.get("status") or "",





        )





    payload_data["regional_post"] = rp





    payload_data["post_status_badge"] = _post_status_badge(payload_data.get("status"), rp)





    # normalize status





    payload_data["status"] = _normalize_leader_status(payload_data.get("status"), default="Active")





    # Ensure affidavit_url fallback search link if empty.





    if not str(payload_data.get("affidavit_url") or "").strip():





        payload_data["official_links"] = [





            {





                "label": "MyNeta Search",





                "url": f"https://www.google.com/search?q={urllib.parse.quote(f'site:myneta.info {clean_name} {area_clean}')}",





            },





            {





                "label": "ECI Search",





                "url": f"https://www.google.com/search?q={urllib.parse.quote(f'site:eci.gov.in {clean_name}')}",





            },





            {





                "label": "Google News",





                "url": f"https://news.google.com/search?q={urllib.parse.quote(clean_name + ' ' + area_clean)}&hl=en-IN&gl=IN&ceid=IN:en",





            },





        ]





    else:





        payload_data["official_links"] = [





            {"label": "Verified Affidavit Source", "url": payload_data["affidavit_url"]},





            {





                "label": "Google News",





                "url": f"https://news.google.com/search?q={urllib.parse.quote(clean_name + ' ' + area_clean)}&hl=en-IN&gl=IN&ceid=IN:en",





            },





        ]





    payload_data["fetched_at"] = _utc_now_iso()





    payload_data["from_cache"] = False





    if bool(payload_data.get("grounded")) and (





        (str(payload_data.get("bio_summary") or "").strip()





            and str(payload_data.get("bio_summary")).strip() != "No verified public biodata found online yet.")





        or bool(payload_data.get("sources"))):





        with live_leader_biodata_cache_lock:





            _cache_put_bounded(live_leader_biodata_cache, cache_key, {"ts": time.time(), "data": dict(payload_data)})





    return payload_data





@app.get("/api/live-ai-overview")





def live_ai_overview(





    q: Optional[str] = Query(None),





    state: Optional[str] = Query(None),





    house_type: Optional[str] = Query(None),





    lat: Optional[float] = Query(None),





    lon: Optional[float] = Query(None),





    force_refresh: bool = Query(False),





):





    return _live_ai_overview(





        q=q,





        state=state,





        house_type=house_type,





        lat=lat,





        lon=lon,





        force_refresh=force_refresh,





    )





@app.get("/api/live-leader-biodata")





def live_leader_biodata(





    name: str = Query(...),





    area: Optional[str] = Query(None),





    party: Optional[str] = Query(None),





    role: Optional[str] = Query(None),





    state: Optional[str] = Query(None),





    force_refresh: bool = Query(False),





):





    return _live_leader_biodata(





        name=name,





        area=area,





        party=party,





        role=role,





        state=state,





        force_refresh=force_refresh,





    )





@app.get("/api/local-live-candidates")





def local_live_candidates(





    lat: Optional[float] = None,





    lon: Optional[float] = None,





    area: Optional[str] = None,





    house_type: str = "Municipal Ward",





    q: Optional[str] = None,





    state: Optional[str] = None,





    force_refresh: bool = False,





):





    query = (q or area or "").strip()





    return _live_ai_overview(





        q=query,





        state=state,





        house_type=house_type,





        lat=lat,





        lon=lon,





        force_refresh=force_refresh,





    )





@app.delete("/profiles/{leader_id}")
def delete_profile(leader_id: int):
    global face_index, face_matrix, face_ids, face_names, face_names_arr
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
        face_names = [str(item.get("name_key") or "") for item in kept]
        face_names_arr = np.asarray(face_names, dtype=object) if face_names else None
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





def _image_laplacian_variance(img: np.ndarray) -> float:
    """Grayscale Laplacian variance on a <= 1000 px copy of the image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    max_side = 1000
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    var = float(np.var(lap.astype(np.float64))) if lap.size else 0.0
    del gray, lap
    return var


def _blurry_scan_response() -> JSONResponse:
    return JSONResponse(
        status_code=200,
        content={
            "blurry": True,
            "message": "This photo looks too blurry. Please upload a clearer picture so faces and text can be read properly.",
            "faces": [],
        },
    )


def _downscale_scan_image(img: np.ndarray, max_dim: int = SCAN_WORKING_MAX_DIM) -> np.ndarray:
    h, w = img.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return img
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _kps_face_ok(kps: Any, box: Sequence[float], w: float, strict: bool = True) -> bool:
    """5-point landmark check: eyes above nose above mouth, eyes apart, landmarks inside box."""
    if kps is None:
        return False
    try:
        pts = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
    except Exception:
        return False
    if pts.shape[0] < 5:
        return False
    eye_y_avg = float(np.mean([pts[0, 1], pts[1, 1]]))
    nose_y = float(pts[2, 1])
    mouth_y_avg = float(np.mean([pts[3, 1], pts[4, 1]]))
    if not (eye_y_avg < nose_y < mouth_y_avg):
        return False
    eye_min_ratio = 0.18 if strict else 0.08
    if abs(float(pts[1, 0]) - float(pts[0, 0])) < eye_min_ratio * float(w):
        return False
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    pad_frac = 0.12 if strict else 0.35
    pad_x = max(1.0, (x2 - x1) * pad_frac)
    pad_y = max(1.0, (y2 - y1) * pad_frac)
    for pt in pts[:5]:
        if pt[0] < x1 - pad_x or pt[0] > x2 + pad_x or pt[1] < y1 - pad_y or pt[1] > y2 + pad_y:
            return False
    return True


def _box_area(b: Sequence[float]) -> float:
    return max(0.0, (float(b[2]) - float(b[0]))) * max(0.0, (float(b[3]) - float(b[1])))


def _nms_keep(dets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort by area (desc) and drop spatial duplicates with 3 rules."""
    ordered = sorted(dets, key=lambda d: _box_area(d["bbox"]), reverse=True)
    kept: List[Dict[str, Any]] = []
    for d in ordered:
        dup = False
        a = d["bbox"]
        area_a = _box_area(a)
        for k in kept:
            b = k["bbox"]
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            if inter <= 0:
                continue
            area_b = _box_area(b)
            union = area_a + area_b - inter
            if union > 0 and (inter / union) > 0.25:
                dup = True
                break
            min_area = min(area_a, area_b)
            if min_area > 0 and (inter / min_area) > 0.50:
                dup = True
                break
            ca = ((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0)
            cb = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
            mind = min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
            if mind > 0:
                dx = ca[0] - cb[0]
                dy = ca[1] - cb[1]
                if (dx * dx + dy * dy) < (0.50 * mind) * (0.50 * mind):
                    dup = True
                    break
        if not dup:
            kept.append(d)
    return kept


def _run_retinaface_detect(det_model: Any, image: np.ndarray) -> Tuple[Any, Any]:
    """Call InsightFace detector with explicit (640, 640) input_size and fallback."""
    try:
        return det_model.detect(image, input_size=(640, 640), max_num=0)
    except TypeError:
        try:
            return det_model.detect(image, max_num=0)
        except TypeError:
            try:
                return det_model.detect(image)
            except Exception:
                return None, None
        except Exception:
            return None, None
    except Exception:
        return None, None


def _prepare_aligned_face_crop(
    img_bgr: np.ndarray, bbox: Sequence[float], kps: Any
) -> Optional[np.ndarray]:
    """Align one face crop to FACE_ALIGN_SIZE x FACE_ALIGN_SIZE for batched ArcFace inference."""
    try:
        ih, iw = img_bgr.shape[:2]
        bounds = _padded_crop_bounds(list(bbox), iw, ih)
        if bounds is None:
            return None
        cx1, cy1, cx2, cy2 = [int(round(v)) for v in bounds]
        crop = img_bgr[cy1:cy2, cx1:cx2]
        if crop is None or crop.size == 0:
            return None
        crop, up = _upscale_face_crop(crop)
        if crop is None or crop.size == 0:
            return None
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
            aligned = cv2.resize(crop, (FACE_ALIGN_SIZE, FACE_ALIGN_SIZE), interpolation=cv2.INTER_LINEAR)
        if aligned is None or aligned.size == 0:
            return None
        return aligned
    except Exception:
        return None


def _batch_face_embeddings(
    img_bgr: np.ndarray, dets: List[Dict[str, Any]], max_faces: int = SCAN_MAX_EMBED_FACES
) -> None:
    """Compute L2-normalized ArcFace embeddings in ONE batched forward pass for top-N faces."""
    if not dets:
        return
    for d in dets:
        d["embedding"] = None
    rec_model = _recognition_model()
    if rec_model is None or not hasattr(rec_model, "get_feat"):
        return

    cap = max(1, int(max_faces or SCAN_MAX_EMBED_FACES))
    aligned_list: List[np.ndarray] = []
    target_indices: List[int] = []
    for idx, d in enumerate(dets[:cap]):
        aligned = _prepare_aligned_face_crop(img_bgr, d["bbox"], d.get("kps"))
        if aligned is not None:
            aligned_list.append(aligned)
            target_indices.append(idx)
    if not aligned_list:
        return

    try:
        feats = rec_model.get_feat(aligned_list)
        arr = np.asarray(feats, dtype=np.float32)
        if arr.ndim == 1 and len(aligned_list) == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim > 2:
            arr = arr.reshape(len(aligned_list), -1)
        if arr.shape[0] == len(target_indices):
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            normed = (arr / norms).astype(np.float32)
            for row_i, det_idx in enumerate(target_indices):
                dets[det_idx]["embedding"] = normed[row_i]
            return
    except Exception:
        pass

    # Fallback if an older ONNX wrapper rejects multi-image batching.
    for crop, det_idx in zip(aligned_list, target_indices):
        try:
            f = rec_model.get_feat(crop)
            v = _normalize_vec(np.asarray(f, dtype=np.float32).reshape(-1))
            dets[det_idx]["embedding"] = v
        except Exception:
            pass


def _extract_valid_face_detections(
    bboxes: Any,
    kpss: Any,
    scale: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    min_px: float = 20.0,
    ar_range: Tuple[float, float] = (0.60, 1.55),
    min_score_fn: Any = None,
    pass_id: int = 1,
    strict_min_px: float = 20.0,
) -> List[Dict[str, Any]]:
    """Filter RetinaFace detections by pixel size, aspect ratio, confidence, and 5-pt landmarks."""
    out: List[Dict[str, Any]] = []
    if bboxes is None:
        return out
    ar_lo, ar_hi = ar_range
    inv_scale = 1.0 / float(scale) if scale and scale != 1.0 else 1.0
    for i in range(len(bboxes)):
        row = bboxes[i]
        if row is None or len(row) < 5:
            continue
        try:
            bx1, by1, bx2, by2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        except Exception:
            continue
        score = float(row[4])
        ax1 = bx1 * inv_scale + offset_x
        ay1 = by1 * inv_scale + offset_y
        ax2 = bx2 * inv_scale + offset_x
        ay2 = by2 * inv_scale + offset_y
        w = max(0.0, ax2 - ax1)
        h = max(0.0, ay2 - ay1)
        if w <= 0.0 or h <= 0.0 or min(w, h) < min_px:
            continue
        ar = w / float(h)
        if not (ar_lo <= ar <= ar_hi):
            continue
        thresh = float(min_score_fn(w, h)) if min_score_fn else 0.40
        if score < thresh:
            continue
        raw_kps = kpss[i] if kpss is not None and i < len(kpss) else None
        mapped_kps = None
        if raw_kps is not None:
            try:
                mapped_kps = np.asarray(raw_kps, dtype=np.float32).reshape(-1, 2).copy()
                if inv_scale != 1.0:
                    mapped_kps *= inv_scale
                if offset_x or offset_y:
                    mapped_kps[:, 0] += float(offset_x)
                    mapped_kps[:, 1] += float(offset_y)
            except Exception:
                mapped_kps = None
        if not _kps_face_ok(mapped_kps, [ax1, ay1, ax2, ay2], w, strict=(min(w, h) >= strict_min_px)):
            continue
        out.append({"bbox": [ax1, ay1, ax2, ay2], "score": score, "kps": mapped_kps, "pass": pass_id})
    return out


def _tag_poster_faces(img_bgr: np.ndarray, dets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ih, iw = img_bgr.shape[:2]
    out: List[Dict[str, Any]] = []
    for i, d in enumerate(dets[:SCAN_MAX_DETECT_FACES], start=1):
        bx1, by1, bx2, by2 = d["bbox"]
        x1 = max(0, min(iw - 1, int(round(bx1)))) if iw else 0
        y1 = max(0, min(ih - 1, int(round(by1)))) if ih else 0
        x2 = max(x1 + 1, min(iw, int(round(bx2)))) if iw else 1
        y2 = max(y1 + 1, min(ih, int(round(by2)))) if ih else 1
        x_pct = (x1 / iw) * 100.0 if iw else 0.0
        y_pct = (y1 / ih) * 100.0 if ih else 0.0
        y_zone = "top-strip" if y_pct < 26.0 else "foreground"
        out.append({
            "face_id": i,
            "bbox": [x1, y1, x2, y2],
            "x_pct": round(x_pct, 2),
            "y_pct": round(y_pct, 2),
            "y_zone": y_zone,
            "match": None,
            "_embedding": d.get("embedding"),
            "_db_debug": {"det_score": round(float(d.get("score", 0.0)), 4)},
        })
    return out


def _detect_poster_faces(img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """Fast multi-scale face detection:
    Pass 1: full-frame scan (filters out tiny noise below SCAN_MIN_FACE_PX).
    Pass 2 (conditional): runs 2 compact 2.0x top-strip tiles ONLY when top strip has < 3 Pass 1 faces.
    Caps ArcFace embeddings to top SCAN_MAX_EMBED_FACES largest faces and vectorizes repeat suppression.
    """
    app_obj = get_face_app()
    if app_obj is None:
        return []
    ih, iw = img_bgr.shape[:2]
    det_model = getattr(app_obj, "det_model", None)
    if det_model is None and hasattr(app_obj, "get_module"):
        try:
            det_model = app_obj.get_module("detection")
        except Exception:
            det_model = None
    if det_model is None or not hasattr(det_model, "detect"):
        return []

    # Pass 1: full frame
    bboxes, kpss = _run_retinaface_detect(det_model, img_bgr)
    min_p1 = max(float(SCAN_MIN_FACE_PX), float(int(min(iw, ih) * 0.018)))
    raw = _extract_valid_face_detections(
        bboxes,
        kpss,
        scale=1.0,
        min_px=min_p1,
        ar_range=(0.60, 1.55),
        min_score_fn=lambda w, h: 0.40 if min(w, h) >= 36 else 0.46,
        pass_id=1,
        strict_min_px=0.0,
    )

    # Conditional Pass 2: skip redundant tile upscaling unless top strip portraits look sparse.
    top_strip_hits = sum(1 for d in raw if d["bbox"][1] < ih * 0.28)
    if SCAN_TILE_DETECT and iw >= 600 and ih >= 300 and (top_strip_hits < 3 or len(raw) < 2):
        y0 = int(ih * 0.01)
        y1t = int(ih * 0.28)
        for ta, tb in ((0.04, 0.52), (0.46, 0.96)):
            cx0 = max(int(iw * 0.04), int(iw * ta))
            cx1 = min(int(iw * 0.96), int(iw * tb))
            if cx1 <= cx0 or y1t <= y0:
                continue
            crop = img_bgr[y0:y1t, cx0:cx1]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
            try:
                bboxes2, kpss2 = _run_retinaface_detect(det_model, up)
                raw.extend(
                    _extract_valid_face_detections(
                        bboxes2,
                        kpss2,
                        scale=2.0,
                        offset_x=float(cx0),
                        offset_y=float(y0),
                        min_px=14.0,
                        ar_range=(0.58, 1.60),
                        min_score_fn=lambda _w, _h: 0.40,
                        pass_id=2,
                        strict_min_px=20.0,
                    )
                )
            finally:
                del crop, up

    # Spatial deduplication sorted descending by bbox area, capped to prominent detections.
    spatial_kept = _nms_keep(raw)[:SCAN_MAX_DETECT_FACES]
    if not spatial_kept:
        return []

    # Batched ArcFace extraction ONLY for top SCAN_MAX_EMBED_FACES largest faces.
    _batch_face_embeddings(img_bgr, spatial_kept, max_faces=SCAN_MAX_EMBED_FACES)

    # Vectorized cosine repeat suppression among embedded faces (largest kept first).
    emb_indices = [i for i, d in enumerate(spatial_kept) if d.get("embedding") is not None]
    drop_indices: set = set()
    if len(emb_indices) >= 2:
        emb_mat = np.vstack([spatial_kept[i]["embedding"] for i in emb_indices]).astype(np.float32)
        sim_mat = emb_mat @ emb_mat.T
        for a_pos in range(len(emb_indices)):
            if emb_indices[a_pos] in drop_indices:
                continue
            for b_pos in range(a_pos + 1, len(emb_indices)):
                if sim_mat[a_pos, b_pos] >= REPEAT_PORTRAIT_SIM:
                    drop_indices.add(emb_indices[b_pos])

    collapsed = [d for i, d in enumerate(spatial_kept) if i not in drop_indices]
    return _tag_poster_faces(img_bgr, collapsed)


def _match_face_embeddings_to_db(conn: sqlite3.Connection, faces: List[Dict[str, Any]]) -> None:
    """Vectorized NumPy cosine matching (Q @ mat.T) for top-N prominent faces with batched SQLite lookup."""
    if not faces:
        return
    ensure_face_index()
    with face_index_lock:
        mat = face_matrix
        ids_snap = list(face_ids)
        names_arr = face_names_arr
    if mat is None or not ids_snap:
        return
    if names_arr is None or len(names_arr) != len(ids_snap):
        names_arr = np.asarray(ids_snap, dtype=object)

    query_positions: List[int] = []
    query_vecs: List[np.ndarray] = []
    dim = int(mat.shape[1])
    for idx, lf in enumerate(faces[:SCAN_MAX_EMBED_FACES]):
        emb = lf.get("_embedding")
        dbg = lf.setdefault("_db_debug", {})
        if emb is None:
            dbg.update({"accepted": False, "reason": "no face embedding computed"})
            continue
        if int(emb.shape[0]) != dim:
            dbg.update({"accepted": False, "reason": f"dim mismatch db={dim} face={emb.shape[0]}"})
            continue
        q_vec = np.asarray(emb, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12 and abs(q_norm - 1.0) > 1e-3:
            q_vec = q_vec / q_norm
        query_positions.append(idx)
        query_vecs.append(q_vec)

    if not query_vecs:
        return

    Q = np.vstack(query_vecs).astype(np.float32)
    scores_mat = Q @ mat.T  # Single vectorized BLAS cosine matrix multiply

    cand_info: List[Tuple[int, int, float, float]] = []
    cand_ids_set: set = set()
    for row_i, face_idx in enumerate(query_positions):
        scores = scores_mat[row_i]
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        best_id = int(ids_snap[best_idx])
        best_nkey = names_arr[best_idx]

        other_mask = names_arr != best_nkey
        second_score = float(np.max(scores[other_mask])) if np.any(other_mask) else -1.0
        margin = best_score - second_score if second_score >= 0.0 else best_score
        cand_info.append((face_idx, best_id, best_score, margin))
        cand_ids_set.add(best_id)

    matched_rows: Dict[int, sqlite3.Row] = {}
    if cand_ids_set:
        id_list = sorted(cand_ids_set)
        placeholders = ",".join("?" for _ in id_list)
        for row in conn.execute(f"SELECT * FROM politicians WHERE id IN ({placeholders})", id_list).fetchall():
            matched_rows[int(row["id"])] = row

    for face_idx, best_id, best_score, margin in cand_info:
        lf = faces[face_idx]
        dbg = lf.setdefault("_db_debug", {})
        cand_row = matched_rows.get(best_id)
        cand_name = cand_row["name"] if cand_row else ""
        dbg.update({
            "candidate_id": best_id,
            "candidate_name": cand_name,
            "similarity": round(best_score, 4),
            "margin": round(margin, 4),
            "threshold": FACE_EMBED_MIN_SIM,
        })
        if best_score >= FACE_EMBED_MIN_SIM and margin >= FACE_EMBED_MARGIN and cand_row is not None:
            conf_pct = round(max(0.0, min(100.0, best_score * 100.0)), 1)
            profile = row_to_profile(cand_row, confidence=conf_pct)
            profile["source"] = "Verified (DB)"
            lf["match"] = profile
            dbg["accepted"] = True
            dbg["reason"] = f"sim {best_score:.3f} >= {FACE_EMBED_MIN_SIM:.2f}, margin {margin:.3f} >= {FACE_EMBED_MARGIN:.2f}"
        else:
            dbg["accepted"] = False
            dbg["reason"] = f"sim {best_score:.3f} / margin {margin:.3f} below threshold"


def _build_numbered_box_poster(img_bgr: np.ndarray, faces: List[Dict[str, Any]]) -> Optional[bytes]:
    """Annotated JPEG copy (max_dim=1280, quality=85) with bright numbered green boxes."""
    if img_bgr is None or not faces:
        return None
    annotated = img_bgr.copy()
    ih, iw = annotated.shape[:2]
    for i, f in enumerate(faces, start=1):
        bbox = f.get("bbox") or []
        if len(bbox) < 4:
            continue
        x1 = max(0, min(iw - 1, int(bbox[0])))
        y1 = max(0, min(ih - 1, int(bbox[1])))
        x2 = max(x1 + 1, min(iw - 1, int(bbox[2])))
        y2 = max(y1 + 1, min(ih - 1, int(bbox[3])))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"#{i}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(th + 4, y1)
        cv2.rectangle(annotated, (x1, max(0, ly - th - 4)), (min(iw - 1, x1 + tw + 6), ly + 2), (0, 140, 0), -1)
        cv2.putText(annotated, label, (x1 + 3, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    out = _encode_jpeg(annotated, 1280, quality=85)
    del annotated
    return out


def _gemini_vision_models() -> List[Tuple[str, str]]:
    """Ordered non-deprecated vision models with compatible thinking_level."""
    deprecated_prefixes = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-", "gemini-1.0-", "gemini-4-argon")
    candidates: List[str] = []
    for env_var in ("GEMINI_VISION_MODEL", "GEMINI_MODEL"):
        val = os.environ.get(env_var, "").strip()
        if val and not any(val.startswith(p) for p in deprecated_prefixes):
            if val not in candidates:
                candidates.append(val)
    for m in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"):
        if m not in candidates:
            candidates.append(m)
    out: List[Tuple[str, str]] = []
    for m in candidates:
        tlevel = "minimal" if "flash-lite" in m else "low"
        out.append((m, tlevel))
    return out


def _numbered_box_prompt(box_count: int) -> str:
    return (
        "You are a factual Indian political poster reader covering all Indian states, union territories, and scripts "
        "(Devanagari, Tamil, Telugu, Bengali, Gujarati, Gurmukhi, Kannada, Malayalam, Odia, Assamese, Urdu, English, etc.).\n"
        f"This poster has {box_count} numbered green face boxes (#1 to #{box_count}).\n\n"
        "Return ONLY valid JSON with keys: poster_party, poster_constituency, faces.\n"
        "For EACH numbered box #1..#N, output one object in `faces`:\n"
        "- `face_id`: integer box number 1..N (or `null` ONLY for a prominent printed leader name that has no face box).\n"
        "- `recognition_source`:\n"
        "  1) `\"poster_text\"`: A name is visibly printed next to, below, above, or in a callout box beside that face. "
        "Transcribe ONLY what is visibly printed! Extract BOTH `name_en` (clean English transliteration preserving honorifics like Shri/Smt/Adv/Dr if printed) "
        "AND `name_local` (exact verbatim local script text as printed, or same as name_en if printed in English), "
        "plus printed `post_title`, `party`, and `constituency` (leave empty string if not printed).\n"
        "  2) `\"visual_public_figure\"`: No name is printed beside that box (including in top leadership strips or top-center collages), "
        "AND you clearly recognize the portrait as a prominent Indian political officeholder or national/state party leader "
        "(e.g., Prime Minister, President, Union/Cabinet Minister, Chief Minister, Deputy CM, national/state party president). "
        "Provide `name_en`, `post_title`, and `party` (Backend DB/Web search will verify it and discard unverified guesses).\n"
        "  3) `\"unknown\"`: No name is printed beside that face AND it is NOT a clearly recognizable public political leader. "
        "Set `name_en`, `name_local`, `post_title`, `party`, `constituency` to empty strings `\"\"`.\n\n"
        "Also extract poster-wide `poster_party` (party name/banner printed on the poster) and `poster_constituency` (ward/constituency/city/state printed on the poster).\n"
        "NEVER invent criminal cases, assets, or unseen text."
    )


def _ground_poster_with_vision(
    img_bgr: np.ndarray, faces: List[Dict[str, Any]], started: float
) -> Tuple[Optional[Dict[str, Any]], str, str]:
    """Send numbered-box poster to Gemini Vision via Interactions API with 10s per-model timeout."""
    boxed = _build_numbered_box_poster(img_bgr, faces)
    if boxed is None:
        return None, "insightface-only", "failed to build numbered poster preview"
    client = _get_fast_gemini_client(timeout_sec=10.0)
    if client is None:
        return None, "insightface-only", "no GEMINI_API_KEY configured"

    b64_img = base64.b64encode(boxed).decode("ascii")
    del boxed
    prompt = _numbered_box_prompt(len(faces))
    schema = {
        "type": "object",
        "properties": {
            "poster_party": {"type": "string"},
            "poster_constituency": {"type": "string"},
            "faces": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "face_id": {"type": ["integer", "null"]},
                        "recognition_source": {
                            "type": "string",
                            "enum": ["poster_text", "visual_public_figure", "unknown"],
                        },
                        "name_en": {"type": "string"},
                        "name_local": {"type": "string"},
                        "post_title": {"type": "string"},
                        "party": {"type": "string"},
                        "constituency": {"type": "string"},
                    },
                    "required": [
                        "face_id", "recognition_source", "name_en",
                        "name_local", "post_title", "party", "constituency",
                    ],
                },
            },
        },
        "required": ["poster_party", "poster_constituency", "faces"],
    }

    last_err = ""
    for model, tlevel in _gemini_vision_models():
        remaining = SCAN_REQUEST_BUDGET - (time.monotonic() - started)
        if remaining < 4.0:
            last_err = "scan time budget reached before vision call"
            break
        per_model_timeout = min(10.0, max(3.5, remaining - 2.0))

        def _call_one(m=model, tl=tlevel, to=per_model_timeout):
            return client.interactions.create(
                model=m,
                input=[
                    {"type": "image", "mime_type": "image/jpeg", "data": b64_img},
                    {"type": "text", "text": prompt},
                ],
                generation_config={"thinking_level": tl},
                response_format=schema,
                store=False,
                timeout=to,
            )

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(_call_one)
            resp = fut.result(timeout=per_model_timeout + 0.5)
            text = getattr(resp, "output_text", None) or ""
            data = _extract_json_block(text)
            if isinstance(data, dict) and isinstance(data.get("faces"), list):
                return data, f"gemini:{model}", ""
            last_err = f"{model}: empty or invalid JSON response"
        except Exception as exc:
            last_err = f"{model}: {type(exc).__name__}: {str(exc)[:140]}"
            print(f"[SCAN] Vision model {model} failed: {last_err}", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    return None, "insightface-only", last_err or "all vision models failed"


def _parallel_ocr_prompt() -> str:
    return (
        "Read Indian political poster text across all Indian scripts (Devanagari, Tamil, Telugu, Bengali, "
        "Gujarati, Gurmukhi, Kannada, Malayalam, Odia, Urdu, English). Return ONLY valid JSON matching schema.\n"
        "For each clearly visible printed leader name or prominent recognizable political leader:\n"
        "- box_2d: [ymin, xmin, ymax, xmax] in 0..1000 around the portrait/face (or null if unboxed text only).\n"
        "- recognition_source: 'poster_text' (printed name visible), 'visual_public_figure' (no printed name, clearly known national/state leader), or 'unknown'.\n"
        "- name_en, name_local, post_title, party, constituency: exact visible/known values, or null if unclear/unprinted.\n"
        "Set poster_party and poster_constituency to banner-wide text or null if unclear. Never guess or invent records."
    )


def _clean_nullable_text(val: Any) -> str:
    if val is None:
        return ""
    s = " ".join(str(val).split()).strip()
    if s.lower() in ("", "null", "none", "n/a", "na", "unknown", "nil"):
        return ""
    return s


def _extract_poster_ocr_parallel(
    ocr_jpg: Optional[bytes], img_w: int, img_h: int, started: float
) -> Tuple[Optional[Dict[str, Any]], str, str, float]:
    """Run fast parallel Gemini Vision OCR/entity extraction with temperature=0 and strict nullable JSON."""
    t0 = time.monotonic()
    if not ocr_jpg:
        return None, "insightface-only", "empty vision payload", 0.0
    if not _active_gemini_key():
        return None, "insightface-only", "no GEMINI_API_KEY configured", round((time.monotonic() - t0) * 1000.0, 1)

    try:
        from google.genai import types
    except Exception as exc:
        return None, "insightface-only", f"genai import failed: {exc}", round((time.monotonic() - t0) * 1000.0, 1)

    schema = {
        "type": "OBJECT",
        "properties": {
            "poster_party": {"type": "STRING", "nullable": True},
            "poster_constituency": {"type": "STRING", "nullable": True},
            "faces": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}, "nullable": True},
                        "recognition_source": {
                            "type": "STRING",
                            "enum": ["poster_text", "visual_public_figure", "unknown"],
                        },
                        "name_en": {"type": "STRING", "nullable": True},
                        "name_local": {"type": "STRING", "nullable": True},
                        "post_title": {"type": "STRING", "nullable": True},
                        "party": {"type": "STRING", "nullable": True},
                        "constituency": {"type": "STRING", "nullable": True},
                    },
                    "required": [
                        "box_2d", "recognition_source", "name_en",
                        "name_local", "post_title", "party", "constituency",
                    ],
                },
            },
        },
        "required": ["poster_party", "poster_constituency", "faces"],
    }
    prompt = _parallel_ocr_prompt()
    last_err = ""
    for model, tlevel in _gemini_vision_models():
        remaining = SCAN_REQUEST_BUDGET - (time.monotonic() - started)
        if remaining < 3.5:
            last_err = "scan time budget reached before vision call"
            break
        per_model_timeout = min(9.0, max(3.5, remaining - 1.5))
        client = _get_fast_gemini_client(timeout_sec=per_model_timeout)
        if client is None:
            last_err = "no GEMINI_API_KEY configured"
            break

        def _call_one(m=model, tl=tlevel, cl=client):
            return cl.models.generate_content(
                model=m,
                contents=[types.Part.from_bytes(data=ocr_jpg, mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=schema,
                    thinking_config=types.ThinkingConfig(thinking_level=tl),
                ),
            )

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(_call_one)
            resp = fut.result(timeout=per_model_timeout + 0.5)
            text = getattr(resp, "text", None) or getattr(resp, "output_text", None) or ""
            data = _extract_json_block(text)
            if isinstance(data, dict) and isinstance(data.get("faces"), list):
                return data, f"gemini:{model}", "", round((time.monotonic() - t0) * 1000.0, 1)
            last_err = f"{model}: empty or invalid JSON response"
        except Exception as exc:
            last_err = f"{model}: {type(exc).__name__}: {str(exc)[:140]}"
            print(f"[SCAN] Vision model {model} failed: {last_err}", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    return None, "insightface-only", last_err or "all vision models failed", round((time.monotonic() - t0) * 1000.0, 1)


def _pair_vision_to_faces(
    vision_data: Optional[Dict[str, Any]],
    local_faces: List[Dict[str, Any]],
    iw: int,
    ih: int,
) -> Tuple[str, str, Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    """Spatially align Vision box_2d entries onto detected InsightFace bboxes + collect unboxed banner items."""
    poster_party = ""
    poster_constituency = ""
    vision_map: Dict[int, Dict[str, Any]] = {}
    banner_items: List[Dict[str, Any]] = []
    if not isinstance(vision_data, dict):
        return poster_party, poster_constituency, vision_map, banner_items

    poster_party = _clean_nullable_text(vision_data.get("poster_party"))
    poster_constituency = _clean_nullable_text(vision_data.get("poster_constituency"))
    raw_faces = vision_data.get("faces") or []
    if not isinstance(raw_faces, list):
        return poster_party, poster_constituency, vision_map, banner_items

    parsed: List[Dict[str, Any]] = []
    for item in raw_faces:
        if not isinstance(item, dict):
            continue
        src = _clean_nullable_text(item.get("recognition_source")) or "unknown"
        if src not in ("poster_text", "visual_public_figure", "unknown"):
            src = "unknown"
        name_en = _clean_person_name(_clean_nullable_text(item.get("name_en")))
        name_local = _clean_nullable_text(item.get("name_local"))
        if _name_looks_like_ui_junk(name_en):
            name_en = ""
        if _name_looks_like_ui_junk(name_local):
            name_local = ""
        post_title = _clean_nullable_text(item.get("post_title"))
        party = _clean_nullable_text(item.get("party"))
        constituency = _clean_nullable_text(item.get("constituency"))
        if src == "poster_text":
            if not party and poster_party:
                party = poster_party
            if not constituency and poster_constituency:
                constituency = poster_constituency

        b2 = item.get("box_2d")
        v_box = None
        if isinstance(b2, (list, tuple)) and len(b2) == 4 and iw > 0 and ih > 0:
            try:
                ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) for v in b2]
                if ymax > ymin and xmax > xmin:
                    v_box = [
                        (xmin / 1000.0) * iw,
                        (ymin / 1000.0) * ih,
                        (xmax / 1000.0) * iw,
                        (ymax / 1000.0) * ih,
                    ]
            except Exception:
                v_box = None

        parsed.append({
            "recognition_source": src,
            "name_en": name_en if src in ("poster_text", "visual_public_figure") else "",
            "name_local": name_local if src == "poster_text" else "",
            "post_title": post_title if src in ("poster_text", "visual_public_figure") else "",
            "party": party if src in ("poster_text", "visual_public_figure") else "",
            "constituency": constituency if src == "poster_text" else "",
            "v_box": v_box,
        })

    # Score candidate Vision-box <-> InsightFace-bbox pairs and assign greedily 1-to-1.
    pairs: List[Tuple[float, int, int]] = []
    if local_faces and iw > 0 and ih > 0:
        min_side = float(min(iw, ih))
        for vi, p_item in enumerate(parsed):
            vb = p_item.get("v_box")
            if vb is None or p_item["recognition_source"] == "unknown":
                continue
            vx1, vy1, vx2, vy2 = vb
            v_area = max(1.0, (vx2 - vx1) * (vy2 - vy1))
            v_cx, v_cy = (vx1 + vx2) * 0.5, (vy1 + vy2) * 0.5
            v_diag = float(np.hypot(vx2 - vx1, vy2 - vy1))
            pad_vx = (vx2 - vx1) * 0.18
            pad_vy = (vy2 - vy1) * 0.18

            for fi, lf in enumerate(local_faces):
                fb = lf.get("bbox") or []
                if len(fb) < 4:
                    continue
                fx1, fy1, fx2, fy2 = float(fb[0]), float(fb[1]), float(fb[2]), float(fb[3])
                f_area = max(1.0, (fx2 - fx1) * (fy2 - fy1))
                f_cx, f_cy = (fx1 + fx2) * 0.5, (fy1 + fy2) * 0.5
                f_diag = float(np.hypot(fx2 - fx1, fy2 - fy1))

                ix = max(0.0, min(vx2, fx2) - max(vx1, fx1))
                iy = max(0.0, min(vy2, fy2) - max(vy1, fy1))
                inter = ix * iy
                union = v_area + f_area - inter
                iou = (inter / union) if union > 0 else 0.0
                center_in_v = (vx1 - pad_vx <= f_cx <= vx2 + pad_vx) and (vy1 - pad_vy <= f_cy <= vy2 + pad_vy)
                v_center_in_f = (fx1 - (fx2 - fx1) * 0.18 <= v_cx <= fx2 + (fx2 - fx1) * 0.18) and (
                    fy1 - (fy2 - fy1) * 0.18 <= v_cy <= fy2 + (fy2 - fy1) * 0.18
                )
                inside = center_in_v or v_center_in_f
                dist = float(np.hypot(v_cx - f_cx, v_cy - f_cy))
                norm_scale = max(v_diag, f_diag, min_side * 0.14)
                rel_dist = dist / norm_scale
                if iou < 0.06 and not inside and rel_dist > 0.70:
                    continue
                aff = iou * 1.4 + (0.45 if inside else 0.0) - 0.35 * min(2.0, rel_dist)
                if aff >= 0.12:
                    pairs.append((aff, vi, fi))

    pairs.sort(key=lambda t: t[0], reverse=True)
    used_v: set = set()
    used_f: set = set()
    for _aff, vi, fi in pairs:
        if vi in used_v or fi in used_f:
            continue
        used_v.add(vi)
        used_f.add(fi)
        p_item = parsed[vi]
        bid = fi + 1
        vision_map[bid] = {
            "box_id": bid,
            "recognition_source": p_item["recognition_source"],
            "name_en": p_item["name_en"],
            "name_local": p_item["name_local"],
            "post_title": p_item["post_title"],
            "party": p_item["party"],
            "constituency": p_item["constituency"],
        }

    # Any unpaired item with a printed/known name becomes a Banner Leader card cleanly.
    for vi, p_item in enumerate(parsed):
        if vi in used_v:
            continue
        disp = p_item["name_en"] or p_item["name_local"]
        if disp and p_item["recognition_source"] in ("poster_text", "visual_public_figure"):
            banner_items.append({
                "recognition_source": p_item["recognition_source"],
                "name_en": p_item["name_en"],
                "name_local": p_item["name_local"],
                "post_title": p_item["post_title"],
                "party": p_item["party"] or poster_party,
                "constituency": p_item["constituency"],
            })

    return poster_party, poster_constituency, vision_map, banner_items


def _verify_name_via_live_web(
    name: str,
    started: float,
    party_hint: str = "",
    post_hint: str = "",
) -> Optional[Dict[str, Any]]:
    """Verify a public political leader via Wikipedia + ddgs within scan budget.

    Returns confirmed {name, summary, source_url, party, post_title, source} or None.
    """
    clean_name = _clean_person_name(name)
    if not clean_name or _name_looks_like_ui_junk(clean_name):
        return None
    cache_key = f"verify:{_name_key(clean_name)}"
    now = time.time()
    with web_lookup_lock:
        cached = web_lookup_cache.get(cache_key)
        if cached and (now - float(cached.get("ts", 0.0))) < WEB_LOOKUP_TTL:
            return cached.get("value")

    if (time.monotonic() - started) > (SCAN_REQUEST_BUDGET - 1.0):
        return None

    snippets: List[Dict[str, str]] = []
    # 1. Fast Wikipedia REST summary check
    try:
        summary = _wiki_summary(clean_name)
        if not summary or summary.get("type") == "disambiguation":
            title = _wiki_search_title(clean_name)
            summary = _wiki_summary(title) if title else None
        if summary and summary.get("type") != "disambiguation":
            extract = str(summary.get("extract") or "").strip()
            desc = str(summary.get("description") or "").strip()
            page_title = str(summary.get("title") or clean_name).strip()
            wiki_url = (
                ((summary.get("content_urls") or {}).get("desktop") or {}).get("page")
                or ("https://en.wikipedia.org/wiki/" + urllib.parse.quote(page_title.replace(" ", "_")))
            )
            if extract or desc:
                snippets.append({
                    "title": f"{page_title} ({desc})".strip(),
                    "url": wiki_url,
                    "snippet": extract or desc,
                })
    except Exception:
        pass

    # 2. Live ddgs + Wikipedia search (with civic role expansion & junk-domain blocklist) if needed
    if not snippets and (time.monotonic() - started) <= (SCAN_REQUEST_BUDGET - 1.5):
        try:
            role_ctx = ""
            if post_hint and _has_civic_role_term(post_hint):
                expanded = _expand_civic_queries(f"{clean_name} {post_hint}")
                if len(expanded) > 1:
                    role_ctx = expanded[1]
            queries = [
                f'"{clean_name}" Indian politician',
                role_ctx or f'"{clean_name}" India MP MLA CM sarpanch nagaradhyaksha',
            ]
            snippets.extend(_fetch_live_web_snippets(queries, max_results=5, timeout_sec=min(5.0, max(2.0, SCAN_REQUEST_BUDGET - (time.monotonic() - started) - 1.0))) or [])
        except Exception:
            pass

    stop_tokens = {"shri", "smt", "kumari", "sri", "thiru", "adv", "dr", "prof", "hon"}
    name_tokens = [
        t for t in re.findall(r"[a-z]+", clean_name.lower())
        if len(t) >= 3 and t not in stop_tokens
    ]
    if not name_tokens:
        return None

    verified_result: Optional[Dict[str, Any]] = None
    for item in snippets:
        url = (item.get("url") or "").strip()
        if not url:
            continue
        title = (item.get("title") or "").strip()
        snip = (item.get("snippet") or "").strip()
        blob = f"{title} {snip}"
        low_blob = blob.lower()

        token_hits = sum(1 for t in name_tokens if t in low_blob)
        name_ok = (
            clean_name.lower() in low_blob
            or (len(name_tokens) >= 2 and token_hits >= 2)
            or (len(name_tokens) == 1 and token_hits == 1)
        )
        if not name_ok:
            continue
        if not _mentions_politician(blob):
            continue

        # Clean summary to 1-2 crisp sentences
        clean_snip = re.sub(r"\s+", " ", snip).strip()
        if len(clean_snip) > 260:
            cut = clean_snip[:260]
            dot = cut.rfind(".")
            clean_snip = cut[: dot + 1] if dot > 80 else (cut.rstrip() + "...")
        verified_result = {
            "name": clean_name,
            "summary": clean_snip,
            "source_url": url,
            "party": party_hint.strip(),
            "post_title": post_hint.strip(),
            "source": "Verified (Internet)",
        }
        break

    with web_lookup_lock:
        _cache_put_bounded(web_lookup_cache, cache_key, {"ts": now, "value": verified_result})
    return verified_result


def _has_resolved_face_info(match: Any) -> bool:
    """Return True only when a match contains a real name or public record."""
    if not isinstance(match, dict):
        return False
    nm = str(match.get("name") or match.get("name_local") or "").strip()
    if not nm:
        return False
    if nm.lower() in (
        "unknown",
        "no name printed beside this face",
        "party leadership (top banner)",
        "poster name could not be read.",
    ):
        return False
    return True


def _build_banner_leader_match(
    item: Dict[str, Any],
    conn: sqlite3.Connection,
    web_verified: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build a match dict for a printed primary leader without a face box (Banner Leader card)."""
    src = str(item.get("recognition_source") or "").strip()
    name_en = _clean_person_name(item.get("name_en") or "")
    name_local = str(item.get("name_local") or "").strip()
    display_name = name_en or name_local
    if not display_name or _name_looks_like_ui_junk(display_name):
        return None
    post_title = str(item.get("post_title") or "").strip()
    party = str(item.get("party") or "").strip()
    constituency = str(item.get("constituency") or "").strip()

    db_row = _lookup_db_by_name(conn, display_name, constituency)
    if db_row is not None:
        profile = row_to_profile(db_row)
        profile["source"] = "Verified (DB)"
        if name_local and name_local != profile.get("name"):
            profile["name_local"] = name_local
        if post_title and not profile.get("regional_post"):
            profile["post"] = post_title
        if constituency and (not profile.get("constituency") or profile.get("constituency") == "General"):
            profile["constituency"] = constituency
        if web_verified and not profile.get("source_url"):
            profile["source_url"] = web_verified.get("source_url") or ""
        if web_verified and web_verified.get("summary") and not profile.get("summary"):
            profile["summary"] = web_verified.get("summary") or ""
        return profile

    if src == "poster_text":
        out = {
            "id": None,
            "name": display_name,
            "name_local": name_local if name_local and name_local != display_name else "",
            "party": party,
            "constituency": constituency,
            "state": "",
            "post": post_title,
            "source": "Read from Poster",
            "source_url": (web_verified or {}).get("source_url", ""),
            "summary": (web_verified or {}).get("summary", ""),
        }
        return out

    if web_verified:
        return {
            "id": None,
            "name": web_verified.get("name") or display_name,
            "name_local": name_local if name_local and name_local != display_name else "",
            "party": party or web_verified.get("party") or "",
            "constituency": constituency,
            "state": "",
            "post": post_title or web_verified.get("post_title") or "",
            "source": "Verified (Internet)",
            "source_url": web_verified.get("source_url") or "",
            "summary": web_verified.get("summary") or "",
        }
    return None


def _names_share_person(name_a: str, name_b: str) -> bool:
    ka = _name_key(name_a)
    kb = _name_key(name_b)
    if not ka or not kb:
        return False
    if ka == kb or ka in kb or kb in ka:
        return True
    ta = {t for t in re.findall(r"[a-z]+", name_a.lower()) if len(t) >= 3}
    tb = {t for t in re.findall(r"[a-z]+", name_b.lower()) if len(t) >= 3}
    return len(ta & tb) >= 2


def _run_face_detect_and_match_task(img: np.ndarray) -> Tuple[List[Dict[str, Any]], float, float]:
    """Worker thread: acquire ONNX lock, detect top faces, and run vectorized DB similarity match."""
    if not face_infer_lock.acquire(timeout=SCAN_QUEUE_TIMEOUT):
        raise ScanBusyError("The server is busy with another poster. Try again in a few seconds.")
    t_face0 = time.monotonic()
    try:
        local_faces = _detect_poster_faces(img)
    finally:
        face_infer_lock.release()
    face_ms = round((time.monotonic() - t_face0) * 1000.0, 1)

    t_match0 = time.monotonic()
    if local_faces:
        fconn = get_db_connection()
        try:
            _match_face_embeddings_to_db(fconn, local_faces)
        finally:
            fconn.close()
    emb_match_ms = round((time.monotonic() - t_match0) * 1000.0, 1)
    return local_faces, face_ms, emb_match_ms


def _resolve_scan_matches(
    local_faces: List[Dict[str, Any]],
    vision_data: Optional[Dict[str, Any]],
    iw: int,
    ih: int,
    started: float,
) -> Tuple[str, str, List[Dict[str, Any]], int, float]:
    """Tier 1 DB name grounding -> bounded Tier 2 live verification -> strict Tier 3 assembly."""
    t_m0 = time.monotonic()
    poster_party, poster_constituency, vision_map, banner_items = _pair_vision_to_faces(
        vision_data, local_faces, iw, ih
    )

    conn = get_db_connection()
    try:
        web_targets_priority: Dict[str, Tuple[str, str, str]] = {}
        web_targets_secondary: Dict[str, Tuple[str, str, str]] = {}
        for bid, v_item in vision_map.items():
            src = v_item["recognition_source"]
            lookup_name = (v_item["name_en"] or v_item["name_local"] or "").strip()
            if not lookup_name or _name_looks_like_ui_junk(lookup_name):
                continue
            db_row = _lookup_db_by_name(conn, lookup_name, v_item.get("constituency") or "")
            if db_row is not None:
                prof = row_to_profile(db_row)
                prof["source"] = "Verified (DB)"
                v_item["db_profile"] = prof
            elif src == "visual_public_figure":
                lf_match = local_faces[bid - 1].get("match")
                if lf_match is None:
                    nkey = _name_key(lookup_name)
                    if nkey and nkey not in web_targets_priority:
                        web_targets_priority[nkey] = (lookup_name, v_item.get("party") or "", v_item.get("post_title") or "")
            elif src == "poster_text" and len(web_targets_secondary) < 3:
                nkey = _name_key(lookup_name)
                if nkey and nkey not in web_targets_priority and nkey not in web_targets_secondary:
                    web_targets_secondary[nkey] = (lookup_name, v_item.get("party") or "", v_item.get("post_title") or "")

        for b_item in banner_items:
            lookup_name = (b_item.get("name_en") or b_item.get("name_local") or "").strip()
            if not lookup_name:
                continue
            db_row = _lookup_db_by_name(conn, lookup_name, b_item.get("constituency") or "")
            if db_row is not None:
                b_item["db_hit"] = True
            elif len(web_targets_secondary) < 3:
                nkey = _name_key(lookup_name)
                if nkey and nkey not in web_targets_priority and nkey not in web_targets_secondary:
                    web_targets_secondary[nkey] = (lookup_name, b_item.get("party") or "", b_item.get("post_title") or "")

        web_targets: Dict[str, Tuple[str, str, str]] = dict(web_targets_priority)
        remaining_after_vision = SCAN_REQUEST_BUDGET - (time.monotonic() - started)
        if remaining_after_vision > 5.0:
            for k, v in web_targets_secondary.items():
                if len(web_targets) >= 4:
                    break
                web_targets[k] = v

        web_results: Dict[str, Optional[Dict[str, Any]]] = {}
        if web_targets and WEB_LOOKUP_ENABLED:
            remaining_budget = SCAN_REQUEST_BUDGET - (time.monotonic() - started) - 0.5
            web_wait = max(0.0, min(3.5, remaining_budget))
            if web_wait > 0.6:
                pool = ThreadPoolExecutor(max_workers=3)
                try:
                    fut_map = {
                        pool.submit(_verify_name_via_live_web, nm, started, pt, rl): nkey
                        for nkey, (nm, pt, rl) in list(web_targets.items())[:4]
                    }
                    try:
                        for fut in as_completed(fut_map, timeout=web_wait):
                            nkey = fut_map[fut]
                            try:
                                web_results[nkey] = fut.result()
                            except Exception:
                                web_results[nkey] = None
                    except Exception:
                        pass
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)

        detected_faces = len(local_faces)
        results: List[Dict[str, Any]] = []
        for idx, lf in enumerate(local_faces):
            box_id = idx + 1
            lf.pop("_embedding", None)
            stage1_match = lf.get("match")
            v_item = vision_map.get(box_id)
            y_zone = str(lf.get("y_zone") or "foreground")
            src = (v_item or {}).get("recognition_source") or "unknown"
            final_match: Optional[Dict[str, Any]] = None

            if v_item and src == "poster_text" and (v_item["name_en"] or v_item["name_local"]):
                disp_name = v_item["name_en"] or v_item["name_local"]
                nkey = _name_key(disp_name)
                w_info = web_results.get(nkey)
                if v_item.get("db_profile"):
                    final_match = dict(v_item["db_profile"])
                    if v_item["name_local"] and v_item["name_local"] != final_match.get("name"):
                        final_match["name_local"] = v_item["name_local"]
                    if v_item["post_title"] and not final_match.get("regional_post"):
                        final_match["post"] = v_item["post_title"]
                    if v_item["constituency"] and (not final_match.get("constituency") or final_match.get("constituency") == "General"):
                        final_match["constituency"] = v_item["constituency"]
                    if w_info and not final_match.get("source_url"):
                        final_match["source_url"] = w_info.get("source_url") or ""
                    if w_info and w_info.get("summary") and not final_match.get("summary"):
                        final_match["summary"] = w_info.get("summary") or ""
                elif stage1_match and (_names_share_person(stage1_match.get("name") or "", disp_name) or (stage1_match.get("is_local") == 1 and float(stage1_match.get("confidence") or 0) >= 50.0)):
                    final_match = dict(stage1_match)
                    final_match["source"] = "Verified (DB)"
                    if v_item["name_local"] and v_item["name_local"] != final_match.get("name"):
                        final_match["name_local"] = v_item["name_local"]
                else:
                    final_match = {
                        "id": None,
                        "name": disp_name,
                        "name_local": v_item["name_local"] if v_item["name_local"] != disp_name else "",
                        "party": v_item["party"] or "",
                        "constituency": v_item["constituency"] or "",
                        "state": "",
                        "post": v_item["post_title"] or "",
                        "source": "Read from Poster",
                        "source_url": (w_info or {}).get("source_url", ""),
                        "summary": (w_info or {}).get("summary", ""),
                    }
            elif v_item and src == "visual_public_figure" and v_item["name_en"]:
                disp_name = v_item["name_en"]
                nkey = _name_key(disp_name)
                w_info = web_results.get(nkey)
                if v_item.get("db_profile"):
                    final_match = dict(v_item["db_profile"])
                    if v_item["post_title"] and not final_match.get("regional_post"):
                        final_match["post"] = v_item["post_title"]
                elif stage1_match:
                    final_match = dict(stage1_match)
                    final_match["source"] = "Verified (DB)"
                elif w_info:
                    final_match = {
                        "id": None,
                        "name": w_info.get("name") or disp_name,
                        "name_local": "",
                        "party": v_item["party"] or w_info.get("party") or "",
                        "constituency": "",
                        "state": "",
                        "post": v_item["post_title"] or w_info.get("post_title") or "",
                        "source": "Verified (Internet)",
                        "source_url": w_info.get("source_url") or "",
                        "summary": w_info.get("summary") or "",
                    }
                else:
                    final_match = None
            else:
                if stage1_match is not None:
                    final_match = dict(stage1_match)
                    final_match["source"] = "Verified (DB)"

            if not _has_resolved_face_info(final_match):
                continue

            results.append({
                "face_id": lf.get("face_id", box_id),
                "bbox": lf["bbox"],
                "x_pct": lf.get("x_pct"),
                "y_pct": lf.get("y_pct"),
                "y_zone": y_zone,
                "recognition_source": src,
                "match": final_match,
            })

        seen_names: set = set()
        deduped: List[Dict[str, Any]] = []
        for r in results:
            m = r.get("match")
            key = _name_key(m.get("name") or "") if isinstance(m, dict) else ""
            if key:
                if key in seen_names:
                    continue
                seen_names.add(key)
            deduped.append(r)

        for b_item in banner_items:
            lookup_name = (b_item.get("name_en") or b_item.get("name_local") or "").strip()
            nkey = _name_key(lookup_name)
            if nkey and nkey in seen_names:
                continue
            b_match = _build_banner_leader_match(b_item, conn, web_results.get(nkey))
            if _has_resolved_face_info(b_match):
                m_key = _name_key((b_match or {}).get("name") or "")
                if m_key and m_key in seen_names:
                    continue
                if m_key:
                    seen_names.add(m_key)
                deduped.append({
                    "face_id": None,
                    "bbox": [],
                    "x_pct": None,
                    "y_pct": None,
                    "y_zone": "banner",
                    "banner_leader": True,
                    "recognition_source": b_item.get("recognition_source", "poster_text"),
                    "match": b_match,
                })

        deduped.sort(
            key=lambda r: (
                1 if r.get("banner_leader") else 0,
                r["bbox"][0] if r.get("bbox") else 999999,
            )
        )
        return poster_party, poster_constituency, deduped, detected_faces, round((time.monotonic() - t_m0) * 1000.0, 1)
    finally:
        conn.close()


@app.post("/scan")
async def scan_poster(file: UploadFile = File(...)):
    """Scan one poster: single decode/blur gate -> parallel face+OCR -> vectorized DB + verified grounding."""
    started = time.monotonic()
    img: Optional[np.ndarray] = None
    ocr_jpg: Optional[bytes] = None
    raw = b""

    try:
        max_bytes = max(1, SCAN_MAX_UPLOAD_MB) * 1024 * 1024
        try:
            await file.seek(0)
        except Exception:
            pass
        raw = await file.read(max_bytes + 1) or b""
        if not raw:
            return _scan_error(400, "Empty image uploaded")
        if len(raw) > max_bytes:
            print(f"[SCAN] Upload rejected: over {SCAN_MAX_UPLOAD_MB} MB", flush=True)
            return _scan_error(
                413,
                f"Photo is too large (limit {SCAN_MAX_UPLOAD_MB} MB). Send a smaller photo or a lower-quality copy.",
            )

        # Single decode + resize (<= SCAN_WORKING_MAX_DIM), then blur check & OCR JPEG encode from one thumbnail.
        img = _decode_image_bytes(raw, max_side=SCAN_WORKING_MAX_DIM)
        raw = b""
        if img is None:
            return _scan_error(400, "Invalid image format")

        ih, iw = img.shape[:2]
        if min(iw, ih) < 220:
            return _blurry_scan_response()

        ocr_thumb, _ = _resize_for_scan(img, max_dim=1000)
        gray = cv2.cvtColor(ocr_thumb, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        blur_var = float(np.var(lap)) if lap.size else 0.0
        del gray, lap
        if blur_var < 35.0:
            if ocr_thumb is not img:
                del ocr_thumb
            return _blurry_scan_response()

        ok, enc_buf = cv2.imencode(".jpg", ocr_thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            ocr_jpg = enc_buf.tobytes()
        if ocr_thumb is not img:
            del ocr_thumb
        decode_ms = round((time.monotonic() - started) * 1000.0, 1)

        # Run face detection + vectorized embedding DB match in parallel with Gemini OCR/Vision.
        face_res, ocr_res = await asyncio.gather(
            asyncio.to_thread(_run_face_detect_and_match_task, img),
            asyncio.to_thread(_extract_poster_ocr_parallel, ocr_jpg, iw, ih, started),
            return_exceptions=True,
        )
        img = None
        ocr_jpg = None

        if isinstance(face_res, ScanBusyError):
            return _scan_error(503, str(face_res), retry_after=15)
        if isinstance(face_res, BaseException):
            raise face_res
        local_faces, face_ms, emb_match_ms = face_res

        if isinstance(ocr_res, BaseException):
            vision_data, engine_used, err_msg, ocr_ms = None, "insightface-only", f"{type(ocr_res).__name__}: {ocr_res}", 0.0
        else:
            vision_data, engine_used, err_msg, ocr_ms = ocr_res

        vision_err: Optional[str] = err_msg or None
        if vision_err:
            print(f"[SCAN] Vision note: {vision_err}", flush=True)

        poster_party, poster_constituency, results, detected_faces, ground_ms = await asyncio.to_thread(
            _resolve_scan_matches, local_faces, vision_data, iw, ih, started
        )
        match_ms = round(emb_match_ms + ground_ms, 1)
        total_ms = round((time.monotonic() - started) * 1000.0, 1)

        names_log = [r["match"]["name"] for r in results if isinstance(r.get("match"), dict)]
        print(
            f"[SCAN TIMING] decode_ms={decode_ms} face_ms={face_ms} ocr_ms={ocr_ms} "
            f"match_ms={match_ms} total_ms={total_ms} detected={detected_faces} "
            f"resolved={len(names_log)} engine={engine_used} names={names_log}",
            flush=True,
        )

        return JSONResponse(
            status_code=200,
            content={
                "engine": engine_used,
                "vision_error": vision_err,
                "image_width": iw,
                "image_height": ih,
                "poster_party": poster_party,
                "poster_constituency": poster_constituency,
                "detected_faces": detected_faces,
                "faces": results,
                "timings_ms": {
                    "decode_ms": decode_ms,
                    "face_ms": face_ms,
                    "ocr_ms": ocr_ms,
                    "match_ms": match_ms,
                    "total_ms": total_ms,
                },
            },
        )

    except ScanBusyError as exc:
        return _scan_error(503, str(exc), retry_after=15)
    except MemoryError:
        print("[SCAN] MemoryError: photo too large for this instance", flush=True)
        gc.collect()
        return _scan_error(507, "The server ran out of memory for this photo. Try a smaller photo.")
    except HTTPException as exc:
        return _scan_error(exc.status_code, str(exc.detail))
    except Exception as exc:
        print("Scan processing error:\n" + traceback.format_exc(), flush=True)
        return _scan_error(500, f"Scan processing error: {str(exc)[:300]}")
    finally:
        img = None
        ocr_jpg = None
        raw = b""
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


