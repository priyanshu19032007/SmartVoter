import json
import os
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import cv2
import numpy as np
from insightface.app import FaceAnalysis

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

DB_PATH = os.environ.get("SMARTVOTER_DB", "smartvoter.db")
HEADERS = {
    "User-Agent": "SmartVoterApp/1.0 (https://smartvoter-y4nq.onrender.com)"
}

face_app = FaceAnalysis(
    name="buffalo_sc",
    allowed_modules=["detection", "recognition"],
    providers=["CPUExecutionProvider"],
)
face_app.prepare(ctx_id=-1, det_size=(320, 320))


def http_get(url, timeout=12):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except Exception:
            return None
    return None


def find_wiki_photo_url(name, state=""):
    clean_name = " ".join(str(name or "").strip().split())
    if not clean_name:
        return None

    # 1. Direct Wikipedia summary lookup
    title_slug = urllib.parse.quote(clean_name.replace(" ", "_"))
    raw = http_get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{title_slug}")
    if raw:
        try:
            data = json.loads(raw.decode("utf-8"))
            thumb = (data.get("thumbnail") or {}).get("source")
            if thumb:
                return thumb
        except Exception:
            pass

    # 2. Fallback: Wikipedia search with politician context
    query = urllib.parse.quote(f"{clean_name} Indian politician")
    search_url = (
        "https://en.wikipedia.org/w/api.php?action=query&format=json"
        "&prop=pageimages&piprop=thumbnail&pithumbsize=400"
        f"&generator=search&gsrsearch={query}&gsrlimit=1"
    )
    raw = http_get(search_url)
    if raw:
        try:
            data = json.loads(raw.decode("utf-8"))
            pages = (data.get("query") or {}).get("pages") or {}
            for page in pages.values():
                title = (page.get("title") or "").lower()
                # Basic check so unrelated person photo doesn't get attached
                parts = [p.lower() for p in clean_name.split() if len(p) > 2]
                if parts and any(p in title for p in parts):
                    thumb = (page.get("thumbnail") or {}).get("source")
                    if thumb:
                        return thumb
        except Exception:
            pass

    return None


conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row
rows = conn.execute(
    "SELECT id, name, state FROM politicians WHERE embedding IS NULL ORDER BY id ASC"
).fetchall()

total = len(rows)
print(f"Leaders without embedding: {total}", flush=True)

updated = 0
not_found = 0
no_face = 0

for idx, row in enumerate(rows, 1):
    photo_url = find_wiki_photo_url(row["name"], row["state"] or "")
    if not photo_url:
        not_found += 1
    else:
        img_bytes = http_get(photo_url)
        if not img_bytes and "thumb.wikimedia.org" in photo_url:
            img_bytes = http_get(photo_url.replace("thumb.wikimedia.org", "upload.wikimedia.org"))

        if not img_bytes:
            not_found += 1
        else:
            arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                no_face += 1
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
                        conn.execute(
                            "UPDATE politicians SET photo_path = ?, embedding = ? WHERE id = ?",
                            (photo_url, vec.tobytes(), row["id"]),
                        )
                        updated += 1

    time.sleep(0.15)
    if idx % 20 == 0 or idx == total:
        conn.commit()
        print(f"Progress: {idx}/{total} | Added: {updated} | NoWikiPhoto: {not_found} | NoFace: {no_face}", flush=True)

conn.commit()
total_valid = conn.execute("SELECT COUNT(*) FROM politicians WHERE embedding IS NOT NULL").fetchone()[0]
conn.close()
print(f"Done! New added: {updated} | Total matchable leaders in DB now: {total_valid}")
