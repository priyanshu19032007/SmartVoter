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





import json





import re





import shutil





import sqlite3





import threading





import traceback





import time





import uuid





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





        "status": _infer_leader_status(d),





        "regional_post": "",





        "post_status_badge": "",





        "affidavit_pdf_url": d.get("affidavit_pdf_url") or "",





    }





    item["status"] = _infer_leader_status(d)





    rp = _resolve_regional_designation(





        item.get("state") or "India", item.get("house") or "", "", item.get("name") or "", item.get("status") or ""





    )





    item["regional_post"] = rp





    item["post_status_badge"] = _post_status_badge(item.get("status"), rp)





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





                status, affidavit_pdf_url





            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)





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





                status_clean,





                affidavit_pdf_url,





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





def _build_web_queries(
    query_type: str, detected_area: str, place: str, local_body: str,
    state_name: str, house_clean: str,
) -> List[str]:
    area = (detected_area or "").strip()
    state = (state_name or "").strip()
    if query_type == "person":
        return [
            f"{area} {state}".strip(),
            f"{area} election",
        ]
    lb = (local_body or place or area).strip()
    return [
        f"{area} {state}".strip(),
        f"{area} {lb}".strip(),
    ]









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


def _wiki_search_snippet(query: str) -> List[Dict[str, str]]:
    q_enc = urllib.parse.quote(query)
    search_url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
        f"&srlimit=2&srsearch={q_enc}"
    )
    req = urllib.request.Request(search_url, headers={"User-Agent": "SmartVoterApp/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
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
        try:
            title_q = urllib.parse.quote(title.replace(" ", "_"), safe="")
            rev_url = (
                "https://en.wikipedia.org/w/api.php?action=query&format=json"
                "&prop=revisions&rvprop=content&rvslots=main"
                f"&titles={title_q}"
            )
            rr = urllib.request.Request(rev_url, headers={"User-Agent": "SmartVoterApp/1.0"})
            with urllib.request.urlopen(rr, timeout=4) as rresp:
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
            client = DDGS(timeout=5)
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




def _fetch_live_web_snippets(queries: List[str], max_results: int = 8) -> List[Dict[str, str]]:
    '''Free pan-India live web search: Wikipedia + DDGS + DuckDuckGo HTML fallback.
    Returns deduplicated {title, url, snippet} dicts, capped to max_results.
    '''
    results: List[Dict[str, str]] = []
    seen: set = set()

    def _add(item: Dict[str, str]) -> None:
        url = (item.get("url") or "").strip()
        title = (item.get("title") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        if not url or not re.match(r"^https?://", url, flags=re.I):
            return
        if not title and not snippet:
            return
        low = (f"{title} {snippet} {url}").lower()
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

    # Wikipedia + DDGS concurrently; overall deadline ~6s.
    wiki_count = 0
    ddgs_count = 0
    qs = list(queries[:2])

    def _wiki_task(q: str):
        return _wiki_search_snippet(q)

    def _ddgs_task(q: str):
        return _ddgs_search(q, max_results=5)

    deadline = time.time() + 6
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {}
            for q in qs:
                futs[ex.submit(_wiki_task, q)] = "wiki"
                futs[ex.submit(_ddgs_task, q)] = "ddgs"
            for fut in futs:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                try:
                    items = fut.result(timeout=remaining)
                except Exception as exc:
                    print("live web fetch error: %s" % exc, flush=True)
                    continue
                if futs[fut] == "wiki":
                    for item in (items if isinstance(items, list) else [items]):
                        if isinstance(item, dict):
                            _add(item)
                            wiki_count += 1
                else:
                    for item in (items or []):
                        _add(item)
                        ddgs_count += 1
    except Exception as exc:
        print("live web fetch pool error: %s" % exc, flush=True)
    print("wiki=%d ddgs=%d" % (wiki_count, ddgs_count), flush=True)

    # Extra unquoted retry + HTML fallback only if <3 good snippets so far.
    if len(results) < 3:
        if ddgs_count == 0:
            for q in qs:
                if '"' not in q:
                    continue
                try:
                    for item in _ddgs_search(q.replace('"', ""), max_results=5):
                        _add(item)
                        ddgs_count += 1
                except Exception as exc:
                    print("DDGS retry error for %r: %s" % (q, exc), flush=True)
        if ddgs_count == 0 and len(results) < 3:
            html_count = 0
            for q in qs:
                try:
                    items = _html_duckduckgo_search(q, max_results=5)
                    if not items and '"' in q:
                        items = _html_duckduckgo_search(q.replace('"', ""), max_results=5)
                    for item in items:
                        _add(item)
                        html_count += 1
                except Exception as exc:
                    print("DuckDuckGo HTML search error for %r: %s" % (q, exc), flush=True)
            print("html=%d" % html_count, flush=True)

    # Drop noisy social profile sites when better results exist.
    noisy = ("linkedin.com", "facebook.com", "instagram.com")
    good = [r for r in results if not any(n in r["url"].lower() for n in noisy)]
    if good:
        results = good

    # Rank: snippets containing ALL query words first.
    q_words = []
    if queries:
        q_words = [w for w in re.findall(r"[a-z0-9]+", queries[0].lower()) if len(w) > 2]
    if q_words:
        def _rank(r: Dict[str, str]) -> int:
            blob = (r.get("title", "") + " " + r.get("snippet", "")).lower()
            return 1 if all(w in blob for w in q_words) else 0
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





def _gemini_plain_text(prompt: str, timeout: float = 12.0) -> Tuple[str, str]:


    """Plain Gemini call (NO google_search tool, temperature=0.1).


    Returns (text, error). Logs which model succeeded.


    """


    client = get_gemini_client()


    if client is None:


        return "", "GEMINI_API_KEY not set or Gemini client init failed"


    try:


        from google.genai import types


    except Exception as exc:


        print("Gemini import error:", exc, flush=True)


        return "", f"Gemini import error: {exc}"


    models = _gemini_search_model_list()


    last_error = ""


    for model_name in models:


        try:


            # Plain config: NO google_search grounding tool.


                        # Plain Gemini call; no sampling params (3.x/4.x reject them).
            resp = client.models.generate_content(model=model_name, contents=prompt)
            print(
                "Free RAG Gemini model=%s success for prompt of %d chars" % (model_name, len(prompt)),
                flush=True,
            )
            return (resp.text or ""), ""
        except Exception as exc:
            print(
                "Free RAG Gemini model=%s error: %s" % (model_name, exc),
                flush=True,
            )
            last_error = str(exc)
            continue


    return "", last_error or "All Gemini plain-text models failed"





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





    area_input = (q or "").strip()





    state_clean = (state or "").strip()





    house_clean = (house_type or "Municipal Ward").strip() or "Municipal Ward"





    # Detect whether this is a location query or a person-name query.





    _PLACE_KEYWORDS = (





        "nagar parishad", "gram panchayat", "ward", "taluka", "district",





        "municipality", "constituency", "nagar palika", "municipal council",





        "municipal corporation", "panchayat", "village", "city", "town",





    )





    is_location_query = (lat is not None and lon is not None) or any(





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





    # Free-Tier RAG pipeline (Step 1): fetch real live web snippets first.





    web_queries = _build_web_queries(query_type, detected_area, place, local_body, state_name, house_clean)





    snippets = _fetch_live_web_snippets(web_queries)





    print(





        f"Live web snippet fetch: {len(snippets)} snippets for {detected_area}",





        flush=True,





    )





    if snippets:





        # Step 1 (Free RAG): plain Gemini call fed ONLY the fetched snippets.





        numbered = "\n".join(





            f"[{i}] {s['title']} | {s['url']} | {s['snippet']}"





            for i, s in enumerate(snippets, start=1)





        )





        rag_prompt = (





            prompt





            + "\n\n"





            + f"Today's date is {today}. "





            + "Answer STRICTLY and ONLY using the live web search snippets provided below. "





            + "NEVER guess or invent facts, cities, parties, or titles from memory. "





            + "If the snippets mention current office-holders (e.g., Nagaradhyaksha, Nagar Sevika, Sarpanch, MLA, MP) "





            + "and opposition/runner-up leaders, extract BOTH ruling and opposition accurately. "





            + "Return valid JSON. "





            + "Valid source URLs are strictly limited to the snippet URLs below. "





            + "If a field in the JSON you return has no supporting snippet URL, leave source_url empty (do not invent)."





            + "\n\nLive web search snippets:\n"





            + numbered





            + "\n"





        )





        rag_text, rag_error = _gemini_plain_text(rag_prompt, timeout=12.0)





        print(


                        "Free RAG result for %s: error=%r"


            % (detected_area, rag_error),


            flush=True,


        )


        text = rag_text if rag_text else ""


        gemini_sources = [{"title": s["title"], "url": s["url"]} for s in snippets]


        gemini_error = rag_error or ""
        if not text:
            _parts = []
            for _s in snippets[:2]:
                _t = str(_s.get("snippet") or "").strip()
                if _t:
                    _parts.append(_t)
            if not _parts:
                _parts = [
                    "%s: %s" % (
                        str(_s.get("title") or "").strip(),
                        str(_s.get("snippet") or "").strip(),
                    )
                    for _s in snippets[:2]
                ]
            text = " ".join(_parts).strip()[:1200]


        if rag_text:


            parsed = _extract_json_block(rag_text)


            if parsed and isinstance(parsed, dict):


                pass








        grounded = True





    else:





        # Step 2 (Optional native grounding fallback) only if explicitly enabled.





        if os.environ.get("ENABLE_GEMINI_GROUNDING", "").strip().lower() in ("true", "1", "yes"):





            text, gemini_sources, gemini_error, grounded = _gemini_grounded_text(prompt, timeout=12.0)





            if not grounded and not gemini_error:





                forced_prompt = prompt + " " + _GROUNDING_FORCE_INSTRUCTIONS





                text, gemini_sources, gemini_error, grounded = _gemini_grounded_text(forced_prompt, timeout=12.0)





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





    # Wrap grounded prose cleanly into overview if JSON parsing fails.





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





    # Only cache grounded, non-empty responses.





    if grounded and (overview or ruling or opposition or candidates):





        with live_ai_overview_cache_lock:





            live_ai_overview_cache[cache_key] = {"ts": time.time(), "data": dict(payload)}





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





            + "Answer STRICTLY and ONLY using the live web search snippets provided below. "





            + "NEVER guess or invent facts, cities, parties, or titles from memory. "





            + "If the snippets mention current office-holders (e.g., Nagaradhyaksha, Nagar Sevika, Sarpanch, MLA, MP) "





            + "and opposition/runner-up leaders, extract BOTH ruling and opposition accurately. "





            + "Return valid JSON. "





            + "Valid source URLs are strictly limited to the snippet URLs below. "





            + "If a field in the JSON you return has no supporting snippet URL, leave source_url empty (do not invent)."





            + "\n\nLive web search snippets:\n"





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





            live_leader_biodata_cache[cache_key] = {"ts": time.time(), "data": dict(payload_data)}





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


