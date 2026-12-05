import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Lightweight buffalo_s model for fast CPU/GPU inference
face_app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))

def resize_image(img, max_width=640):
    """Downscale images exceeding 640px before InsightFace inference."""
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)))
    return img

def get_face_embeddings(image_path_or_bytes, is_bytes=False):
    """Extracts embeddings and bboxes for all faces detected in the image."""
    if is_bytes:
        nparr = np.frombuffer(image_path_or_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(image_path_or_bytes)

    if img is None:
        return []

    img = resize_image(img, max_width=640)
    faces = face_app.get(img)
    
    results = []
    for face in faces:
        emb = face.normed_embedding.tolist()
        bbox = face.bbox.astype(int).tolist()
        # Also store crop of the face for base64 preview
        h, w = img.shape[:2]
        ymin, xmin, ymax, xmax = max(0, bbox[1]), max(0, bbox[0]), min(h, bbox[3]), min(w, bbox[2])
        # Note: InsightFace bbox is [x1, y1, x2, y2]
        xmin, ymin, xmax, ymax = max(0, int(face.bbox[0])), max(0, int(face.bbox[1])), min(w, int(face.bbox[2])), min(h, int(face.bbox[3]))
        
        crop_base64 = ""
        if xmax > xmin and ymax > ymin:
            face_crop = img[ymin:ymax, xmin:xmax]
            if face_crop.size > 0:
                success, encoded_img = cv2.imencode('.jpg', face_crop)
                if success:
                    import base64
                    crop_base64 = base64.b64encode(encoded_img).decode('utf-8')

        results.append({
            "embedding": emb,
            "bbox": [xmin, ymin, xmax, ymax],
            "crop_base64": crop_base64
        })
        
    return results

def compute_similarity(emb1, emb2):
    """Computes cosine similarity between two L2-normalized face embeddings."""
    v1 = np.array(emb1, dtype=np.float32)
    v2 = np.array(emb2, dtype=np.float32)
    return float(np.dot(v1, v2))

if __name__ == "__main__":
    print("Face engine (buffalo_s) ready!")
