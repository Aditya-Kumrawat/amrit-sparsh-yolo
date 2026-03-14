"""
Amrit Sparsh — Lightweight Handshake / Contact Recognition
Pure OpenCV + YOLOv8 + SFace (accurate face recognition)
No TensorFlow, No Streamlit

Run:  python app_lite.py
Quit: Press 'q'
"""

import os
import cv2
import math
import time
import numpy as np
import urllib.request
from ultralytics import YOLO

# ============================================================
# Configuration
# ============================================================
FACE_MODEL_PATH = "weights/yolov8n-face-lindevs.pt"
HAND_MODEL_PATH = "hand_yolov8n.pt"
KNOWN_DB_DIR = "people faces"
CONTACT_FACES_DIR = "contact_faces"
MODELS_DIR = "models"

CAMERA_LOCATION = "Ward A"
FLAGGED_PEOPLE = {
    "aditya kumrawat": "Potential MDR Patient",
    # "john doe": "Quarantine Required",
}

CONTACT_THRESHOLD = 250          # px distance between hand centers
CAPTURE_COOLDOWN = 3.0           # seconds between face captures
INFER_SIZE = 320                 # YOLO inference resolution
CONF_THRESHOLD = 0.45            # YOLO detection confidence
SKIP_FRAMES = 2                  # run detection every N frames
FACE_MATCH_THRESHOLD = 0.363     # SFace cosine similarity threshold (OpenCV recommended)
WINDOW_NAME = "Amrit Sparsh - Contact Detection"

# SFace model files (auto-downloaded on first run)
YUNET_MODEL = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


# ============================================================
# Auto-download SFace models
# ============================================================
def download_if_missing(url, path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[↓] Downloading {os.path.basename(path)} (~{('37MB' if 'sface' in path else '230KB')})...")
    urllib.request.urlretrieve(url, path)
    print(f"[✓] Saved to {path}")


# ============================================================
# YOLO Model Loading
# ============================================================
print("[*] Loading YOLO models...")

if os.path.exists(FACE_MODEL_PATH):
    face_model = YOLO(FACE_MODEL_PATH)
    print(f"    Face model: {FACE_MODEL_PATH}")
else:
    face_model = YOLO("yolov8n.pt")
    print("    Face model: yolov8n.pt (fallback)")

hand_model = YOLO(HAND_MODEL_PATH)
print(f"    Hand model: {HAND_MODEL_PATH}")
print("[✓] YOLO models loaded.\n")


# ============================================================
# SFace-based Face Recognition (99.6% accuracy on LFW)
# Uses OpenCV's built-in FaceDetectorYN + FaceRecognizerSF
# ============================================================
print("[*] Setting up SFace recognition...")
download_if_missing(YUNET_URL, YUNET_MODEL)
download_if_missing(SFACE_URL, SFACE_MODEL)

# Create OpenCV face detector (for alignment within crops)
face_detector_cv = cv2.FaceDetectorYN.create(
    YUNET_MODEL, "", (0, 0),
    score_threshold=0.5,
    nms_threshold=0.3,
    top_k=5000,
)

# Create OpenCV face recognizer (SFace neural embeddings)
face_recognizer = cv2.FaceRecognizerSF.create(SFACE_MODEL, "")
print("[✓] SFace recognizer ready.\n")

# Known face database: {name: [feature_vector, ...]}
known_features = {}


def extract_face_feature(bgr_img):
    """
    Extract a 128-D face embedding from a BGR image.
    Uses YuNet for face detection/alignment, then SFace for embedding.
    Returns the feature vector or None if no face detected.
    """
    if bgr_img is None or bgr_img.size == 0:
        return None

    h, w = bgr_img.shape[:2]
    if h < 20 or w < 20:
        return None

    # Pad the image to give the detector some margin
    pad = int(max(h, w) * 0.2)
    padded = cv2.copyMakeBorder(bgr_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    ph, pw = padded.shape[:2]

    face_detector_cv.setInputSize((pw, ph))
    _, faces = face_detector_cv.detect(padded)

    if faces is None or len(faces) == 0:
        # Try without padding as fallback
        face_detector_cv.setInputSize((w, h))
        _, faces = face_detector_cv.detect(bgr_img)
        if faces is None or len(faces) == 0:
            return None
        aligned = face_recognizer.alignCrop(bgr_img, faces[0])
    else:
        aligned = face_recognizer.alignCrop(padded, faces[0])

    feature = face_recognizer.feature(aligned)
    return feature


def load_known_faces():
    """Load reference face images from KNOWN_DB_DIR and extract embeddings."""
    if not os.path.exists(KNOWN_DB_DIR):
        print(f"[!] Directory '{KNOWN_DB_DIR}' not found. Face ID disabled.")
        return

    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    loaded = 0

    for entry in os.listdir(KNOWN_DB_DIR):
        full = os.path.join(KNOWN_DB_DIR, entry)
        ext = os.path.splitext(entry)[1].lower()

        if os.path.isfile(full) and ext in valid_ext:
            # Image directly in db root → name from filename
            name = os.path.splitext(entry)[0]
            img = cv2.imread(full)
            if img is not None:
                feat = extract_face_feature(img)
                if feat is not None:
                    known_features.setdefault(name, []).append(feat)
                    loaded += 1
                    print(f"    ✓ Enrolled: {name}")
                else:
                    print(f"    ✗ No face detected in: {entry}")

        elif os.path.isdir(full):
            # Subfolder = person name
            name = entry
            for f in os.listdir(full):
                fext = os.path.splitext(f)[1].lower()
                if fext not in valid_ext:
                    continue
                img = cv2.imread(os.path.join(full, f))
                if img is not None:
                    feat = extract_face_feature(img)
                    if feat is not None:
                        known_features.setdefault(name, []).append(feat)
                        loaded += 1
                        print(f"    ✓ Enrolled: {name} / {f}")

    print(f"[✓] Enrolled {loaded} face(s) for {len(known_features)} person(s): {list(known_features.keys())}\n")


def identify_face(face_crop):
    """
    Compare a face crop against the enrolled database using SFace cosine similarity.
    Returns (name, confidence) or ("Unknown", 0.0).
    """
    if not known_features:
        return "Unknown", 0.0

    feat = extract_face_feature(face_crop)
    if feat is None:
        return "Unknown", 0.0

    best_name = "Unknown"
    best_score = -1

    for name, feats in known_features.items():
        for ref_feat in feats:
            score = face_recognizer.match(feat, ref_feat, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_score = score
                best_name = name

    if best_score < FACE_MATCH_THRESHOLD:
        return "Unknown", best_score

    return best_name, best_score


# ============================================================
# Drawing Helpers
# ============================================================
COLORS = {
    "face":    (255, 120, 0),
    "hand":    (0, 220, 0),
    "contact": (0, 0, 255),
    "id":      (0, 255, 180),
    "unknown": (100, 100, 255),
    "text_bg": (30, 30, 30),
    "alert":   (0, 0, 255), # Red for alerts
}


def draw_label(img, text, pos, color, scale=0.6, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y + 4), COLORS["text_bg"], -1)
    cv2.putText(img, text, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_fps(img, fps):
    draw_label(img, f"FPS: {fps:.0f}", (10, 30), (0, 255, 255), 0.7, 2)


# ============================================================
# Main Loop
# ============================================================
def main():
    load_known_faces()
    os.makedirs(CONTACT_FACES_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0
    last_capture_time = 0
    last_identified = []  # List of (name, conf_score, box)
    last_id_time = 0

    # Cached detection results (for frame-skipping)
    cached_face_boxes = []
    cached_hand_centers = []
    contact = False
    closest_pair = None

    prev_time = time.time()
    print(f"[*] Webcam opened. Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        h, w = frame.shape[:2]
        display = frame.copy()

        # ------- Run YOLO detection (with frame skipping) -------
        run_detection = (frame_count % SKIP_FRAMES == 0)

        if run_detection:
            results_face = face_model(frame, verbose=False, conf=CONF_THRESHOLD, imgsz=INFER_SIZE)
            results_hand = hand_model(frame, verbose=False, conf=CONF_THRESHOLD, imgsz=INFER_SIZE)

            cached_face_boxes = []
            for box in results_face[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cached_face_boxes.append((x1, y1, x2, y2, conf))

            cached_hand_centers = []
            for box in results_hand[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cached_hand_centers.append((cx, cy))

            # Contact detection
            contact = False
            closest_pair = None
            if len(cached_hand_centers) >= 2:
                min_dist = float('inf')
                for i in range(len(cached_hand_centers)):
                    for j in range(i + 1, len(cached_hand_centers)):
                        d = math.dist(cached_hand_centers[i], cached_hand_centers[j])
                        if d < min_dist:
                            min_dist = d
                            closest_pair = (cached_hand_centers[i], cached_hand_centers[j])
                contact = min_dist < CONTACT_THRESHOLD

        # ------- Draw faces -------
        for (x1, y1, x2, y2, conf) in cached_face_boxes:
            cv2.rectangle(display, (x1, y1), (x2, y2), COLORS["face"], 2)
            draw_label(display, f"Face {conf:.0%}", (x1, y1 - 4), COLORS["face"], 0.5, 1)

        # ------- Draw hands -------
        for (cx, cy) in cached_hand_centers:
            cv2.circle(display, (cx, cy), 6, COLORS["hand"], -1)

        # ------- Contact / Handshake -------
        if contact and closest_pair:
            cv2.line(display, closest_pair[0], closest_pair[1], COLORS["contact"], 4)
            draw_label(display, "CONTACT DETECTED!", (50, 100), COLORS["contact"], 1.2, 3)

            now = time.time()
            if now - last_capture_time > CAPTURE_COOLDOWN and cached_face_boxes:
                last_capture_time = now
                last_identified = []

                for box in cached_face_boxes:
                    # Add 20% margin around face for better recognition
                    fw, fh = box[2] - box[0], box[3] - box[1]
                    mx, my = int(fw * 0.2), int(fh * 0.2)
                    fx1 = max(0, box[0] - mx)
                    fy1 = max(0, box[1] - my)
                    fx2 = min(w, box[2] + mx)
                    fy2 = min(h, box[3] + my)
                    face_crop = frame[fy1:fy2, fx1:fx2]

                    if face_crop.size > 0:
                        # Identify with SFace
                        name, conf_score = identify_face(face_crop)
                        
                        if name != "Unknown":
                            print(f"[✅] Match: {name} (confidence: {conf_score:.2f})")
                            last_identified.append((name, conf_score, box))
                            
                            ts = time.strftime("%Y%m%d_%H%M%S")
                            
                            # Check if person is flagged
                            name_lower = name.lower()
                            flagged_lower = {k.lower(): v for k, v in FLAGGED_PEOPLE.items()}
                            
                            if name_lower in flagged_lower:
                                warning = flagged_lower[name_lower]
                                alert_msg = f"ALERT: {name} - {warning} | Loc: {CAMERA_LOCATION}"
                                print(f"[⚠️ WARNING] {alert_msg}")
                                # Save alert crop
                                alert_path = os.path.join(CONTACT_FACES_DIR, f"ALERT_{name}_{ts}.jpg")
                                cv2.imwrite(alert_path, face_crop)
                                print(f"    [!] Saved live capture to {alert_path}")
                                
                                # Find original image in KNOWN_DB_DIR
                                for ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp']:
                                    possible_path = os.path.join(KNOWN_DB_DIR, f"{name}{ext}")
                                    if os.path.exists(possible_path):
                                        print(f"    [!] Reference image: {possible_path}")
                                        break
                                else:
                                    # Try checking subdirectories
                                    person_dir = os.path.join(KNOWN_DB_DIR, name)
                                    if os.path.isdir(person_dir):
                                        for fname in os.listdir(person_dir):
                                            print(f"    [!] Reference image: {os.path.join(person_dir, fname)}")
                                            break

                            else:
                                # Normal save
                                path = os.path.join(CONTACT_FACES_DIR, f"{name}_{ts}.jpg")
                                cv2.imwrite(path, face_crop)
                                print(f"[📸] Face captured → {path}")

                        else:
                            print(f"[❌] Unknown (best score: {conf_score:.2f}, threshold: {FACE_MATCH_THRESHOLD})")
                            
                last_id_time = now

        elif closest_pair:
            cv2.line(display, closest_pair[0], closest_pair[1], (255, 255, 0), 2)

        # ------- Show last identifications (persist for 6 seconds) -------
        if time.time() - last_id_time < 6:
            y_offset = 150
            for (id_name, id_conf, box) in last_identified:
                name_lower = id_name.lower()
                flagged_lower = {k.lower(): v for k, v in FLAGGED_PEOPLE.items()}
                
                if name_lower in flagged_lower:
                    color = COLORS["alert"]
                    text = f"ALERT: {id_name} ({flagged_lower[name_lower]}) - {CAMERA_LOCATION}"
                    draw_label(display, text, (50, y_offset), color, 0.8, 2)
                else:
                    color = COLORS["id"]
                    text = f"ID: {id_name} ({id_conf:.0%})"
                    draw_label(display, text, (50, y_offset), color, 0.8, 2)
                y_offset += 40

        # ------- FPS -------
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        draw_fps(display, fps)

        # ------- Status bar -------
        faces_n = len(cached_face_boxes)
        hands_n = len(cached_hand_centers)
        db_n = len(known_features)
        status = f"Faces: {faces_n}  |  Hands: {hands_n}  |  DB: {db_n} person(s)"
        draw_label(display, status, (10, h - 15), (200, 200, 200), 0.5, 1)

        # ------- Show -------
        cv2.imshow(WINDOW_NAME, display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[*] Exited cleanly.")


if __name__ == "__main__":
    main()
