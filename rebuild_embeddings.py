import os
import sqlite3
import time
import urllib.error
import urllib.request
import cv2
import numpy as np
from insightface.app import FaceAnalysis

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

DB_PATH = os.environ.get("SMARTVOTER_DB", "smartvoter.db")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HEADERS = {
    "User-Agent": "SmartVoterApp/1.0 (https://smartvoter-y4nq.onrender.com)"
}

face_app = FaceAnalysis(
    name="buffalo_sc",
    allowed_modules=["detection", "recognition"],
    providers=["CPUExecutionProvider"],
)
face_app.prepare(ctx_id=-1, det_size=(320, 320))


def download_url(url):
    last_err = "download_failed"
    urls_to_try = [url]
    if "thumb.wikimedia.org" in url:
        urls_to_try.append(url.replace("thumb.wikimedia.org", "upload.wikimedia.org"))
    for target in urls_to_try:
        for attempt in range(3):
            try:
                req = urllib.request.Request(target, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.read(), None
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}"
                if e.code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = str(e)
                break
    return None, last_err


def load_image_bytes(photo_blob, photo_path, leader_id):
    if photo_blob:
        return photo_blob, None
    if photo_path:
        if photo_path.startswith("http://") or photo_path.startswith("https://"):
            time.sleep(0.35)
            return download_url(photo_path)
        if os.path.exists(photo_path):
            with open(photo_path, "rb") as f:
                return f.read(), None
        local_candidate = os.path.join(BASE_DIR, photo_path.lstrip("/\\"))
        if os.path.exists(local_candidate):
            with open(local_candidate, "rb") as f:
                return f.read(), None
    for folder in ("local_photos", "photos", "images"):
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            p1 = os.path.join(BASE_DIR, folder, f"local_{leader_id}{ext}")
            if os.path.exists(p1):
                with open(p1, "rb") as f:
                    return f.read(), None
            p2 = os.path.join(BASE_DIR, folder, f"{leader_id}{ext}")
            if os.path.exists(p2):
                with open(p2, "rb") as f:
                    return f.read(), None
    return None, "no_photo"


conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row
rows = conn.execute(
    "SELECT id, name, photo_blob, photo_path FROM politicians WHERE photo_blob IS NOT NULL OR (photo_path IS NOT NULL AND trim(photo_path) != '')"
).fetchall()

total_all = conn.execute("SELECT COUNT(*) FROM politicians").fetchone()[0]
print(f"Total rows in DB: {total_all} | Rows with photo: {len(rows)}", flush=True)

updated = 0
download_failed = 0
no_face = 0
sample_errors = []

for idx, row in enumerate(rows, 1):
    raw, err = load_image_bytes(row["photo_blob"], row["photo_path"], row["id"])
    if not raw:
        download_failed += 1
        if len(sample_errors) < 5:
            sample_errors.append((row["name"], err))
    else:
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            download_failed += 1
        else:
            faces = face_app.get(img)
            if not faces:
                no_face += 1
            else:
                best_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                emb = getattr(best_face, "normed_embedding", None)
                if emb is None:
                    emb = getattr(best_face, "embedding", None)
                if emb is None:
                    no_face += 1
                else:
                    vec = np.asarray(emb, dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vec = (vec / norm).astype(np.float32)
                    conn.execute("UPDATE politicians SET embedding = ? WHERE id = ?", (vec.tobytes(), row["id"]))
                    updated += 1
    if idx % 20 == 0 or idx == len(rows):
        conn.commit()
        print(f"Progress: {idx}/{len(rows)} | Updated: {updated} | DownloadErr: {download_failed} | NoFace: {no_face}", flush=True)

conn.commit()
conn.close()
print(f"Done. Updated: {updated}, DownloadErr: {download_failed}, NoFace: {no_face}")
if sample_errors:
    print("Sample errors:", sample_errors)
