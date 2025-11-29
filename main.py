import os
import csv
import time
import math
from datetime import datetime

import cv2
import numpy as np

# ----------------------------- Config -----------------------------
# MODIFIED: Use cv2.data.haarcascades path for reliable loading
FACE_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
EYE_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
DATASET_DIR = "dataset"
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")
SEQUENCE_LENGTH = 30  # frames recorded per example
TARGET_POINTS = 6     # number of landmark points to pack into feature vector

# skin HSV ranges (tune to your lighting if needed)
LOWER_SKIN = np.array([0, 30, 60], dtype=np.uint8)
UPPER_SKIN = np.array([20, 150, 255], dtype=np.uint8)

MIN_HAND_AREA = 2000
MAX_HAND_AREA = 800000
GOOD_FEATURES_MAX = 40

# ----------------------------- Utilities -----------------------------

def ensure_dataset_dir():
    os.makedirs(DATASET_DIR, exist_ok=True)
    if not os.path.exists(LABELS_CSV):
        with open(LABELS_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label"])


def save_sequence(sequence, label):
    """Saves sequence (list/array of frame feature vectors) under dataset/<label>/timestamp.npy
    and appends an entry to labels.csv"""
    folder = os.path.join(DATASET_DIR, label)
    os.makedirs(folder, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"seq_{ts}.npy"
    path = os.path.join(folder, fname)
    np.save(path, np.array(sequence, dtype=np.float32))
    with open(LABELS_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([path, label])
    print(f"[DATASET] saved: {path}")


def load_dataset():
    """Load all sequences and labels from labels.csv. Returns lists of arrays and labels."""
    seqs = []
    labels = []
    if not os.path.exists(LABELS_CSV):
        return seqs, labels
    with open(LABELS_CSV, 'r', newline='') as f:
        reader = csv.reader(f)
        rows = list(reader)
    # skip header
    for row in rows[1:]:
        if len(row) < 2:
            continue
        path, label = row[0], row[1]
        if os.path.exists(path):
            try:
                arr = np.load(path, allow_pickle=True)
                # Ensure shape is (T, D)
                arr = np.array(arr, dtype=np.float32)
                seqs.append(arr)
                labels.append(label)
            except Exception as e:
                print(f"[WARN] failed to load {path}: {e}")
    print(f"[DATASET] loaded {len(seqs)} sequences for {len(set(labels))} labels")
    return seqs, labels

# ----------------------------- Landmark extraction -----------------------------

def skin_mask_hsv(frame_bgr):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (7,7), 0)
    _, mask = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)
    return mask


def find_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if MIN_HAND_AREA < area < MAX_HAND_AREA:
        return largest
    return None


def angle_between(a, b, c):
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    if denom == 0:
        return 180.0
    cos = (ba @ bc) / denom
    cos = float(np.clip(cos, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def approximate_hand_landmarks(frame_bgr):
    """Returns (landmarks_list, mask). Landmarks are [(x,y), ...] with wrist proxy first."""
    mask = skin_mask_hsv(frame_bgr)
    contour = find_largest_contour(mask)
    if contour is None:
        return [], mask
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return [], mask
    defects = cv2.convexityDefects(contour, hull)
    M = cv2.moments(contour)
    if M.get('m00', 0) == 0:
        cx, cy = 0, 0
    else:
        cx = int(M['m10'] / M['m00']); cy = int(M['m01'] / M['m00'])
    fingertips = []
    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i,0]
            start = tuple(contour[s][0]); end = tuple(contour[e][0]); far = tuple(contour[f][0])
            ang = angle_between(np.array(start), np.array(far), np.array(end))
            if ang < 90:
                fingertips.append(start); fingertips.append(end)
    if fingertips:
        pts = np.array(fingertips)
        rounded = np.unique((pts // 10) * 10, axis=0)
        fingertips = [tuple(p) for p in rounded]
    contour_pts = contour.reshape(-1,2)
    topk = sorted(contour_pts, key=lambda p: p[1])[:6]
    candidates = {tuple(p) for p in topk}
    for f in fingertips:
        candidates.add(tuple(f))
    candidate_list = sorted(list(candidates), key=lambda p: p[0])
    fingertips_sorted = sorted(candidate_list, key=lambda p: p[1])[:5]
    landmarks = [(cx, cy)] + fingertips_sorted
    return landmarks, mask


def load_cascades():
    """Loads Haar Cascade classifiers using system-installed paths."""
    # Check if files exist to provide better error messages
    if not os.path.exists(FACE_CASCADE_PATH):
        print(f"[ERROR] Face cascade file not found at: {FACE_CASCADE_PATH}")
        return cv2.CascadeClassifier(), cv2.CascadeClassifier()
    if not os.path.exists(EYE_CASCADE_PATH):
        print(f"[ERROR] Eye cascade file not found at: {EYE_CASCADE_PATH}")
        return cv2.CascadeClassifier(), cv2.CascadeClassifier()

    face_c = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    eye_c = cv2.CascadeClassifier(EYE_CASCADE_PATH)

    if face_c.empty():
         print(f"[WARN] Face Cascade loaded empty. Check file integrity: {FACE_CASCADE_PATH}")
    if eye_c.empty():
         print(f"[WARN] Eye Cascade loaded empty. Check file integrity: {EYE_CASCADE_PATH}")

    return face_c, eye_c


def approximate_face_landmarks(frame_bgr, face_cascade, eye_cascade):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    
    # Check if classifiers are valid (to avoid the original OpenCV error)
    if face_cascade.empty() or eye_cascade.empty():
        return [], None
        
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
    if len(faces) == 0:
        return [], None
    faces_sorted = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
    x,y,w,h = faces_sorted[0]
    roi_gray = gray[y:y+h, x:x+w]
    corners = cv2.goodFeaturesToTrack(roi_gray, maxCorners=GOOD_FEATURES_MAX, qualityLevel=0.01, minDistance=5)
    landmarks = []
    if corners is not None:
        for c in corners:
            cx, cy = int(c[0][0] + x), int(c[0][1] + y)
            landmarks.append((cx, cy))
    landmarks.extend([(x, y), (x+w, y), (x, y+h), (x+w, y+h)])
    eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.05, minNeighbors=6, minSize=(20,20))
    for (ex,ey,ew,eh) in eyes:
        landmarks.append((x + ex + ew//2, y + ey + eh//2))
    return landmarks, (x,y,w,h)

# ----------------------------- Feature vector & DTW -----------------------------

def landmarks_to_feature_vector(landmarks, target_points=TARGET_POINTS):
    vec = []
    for (x,y) in landmarks[:target_points]:
        vec.extend([float(x), float(y)])
    while len(vec) < target_points*2:
        vec.extend([0.0, 0.0])
    return np.array(vec, dtype=np.float32)


def dtw_distance(s1, s2):
    n, m = s1.shape[0], s2.shape[0]
    D = np.full((n+1, m+1), np.inf, dtype=np.float32)
    D[0,0] = 0.0
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = np.linalg.norm(s1[i-1] - s2[j-1])
            D[i,j] = cost + min(D[i-1,j], D[i,j-1], D[i-1,j-1])
    return float(D[n,m])


def knn_dtw_predict(dataset_seqs, dataset_labels, query_seq, k=3):
    if len(dataset_seqs) == 0:
        return None, None
    dists = []
    q = np.array(query_seq, dtype=np.float32)
    for seq, lab in zip(dataset_seqs, dataset_labels):
        s = np.array(seq, dtype=np.float32)
        dist = dtw_distance(s, q)
        dists.append((dist, lab))
    dists = sorted(dists, key=lambda x: x[0])
    topk = dists[:k]
    votes = {}
    for dist, lab in topk:
        votes[lab] = votes.get(lab, 0) + 1
    winner = max(votes.items(), key=lambda x: (x[1], -sum(d for d,l in topk if l==x[0])))[0]
    return winner, topk[0][0]

# ----------------------------- Main loop -----------------------------

def main():
    ensure_dataset_dir()
    face_cascade, eye_cascade = load_cascades()

    # The error check in load_cascades ensures these are valid or empty (but not None)
    if face_cascade.empty() or eye_cascade.empty():
         print("[FATAL] Exiting due to failure to load cascade classifiers.")
         return 

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] cannot open camera")
        return

    dataset_seqs, dataset_labels = load_dataset()
    recognizing = False
    seq_buffer = []
    label_history = []
    smoothed_label = None
    current_label = "default"

    print("Controls: l=set label, c=capture, t=toggle recognition, u=reload dataset, q=quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 480))

        hand_landmarks, mask = approximate_hand_landmarks(frame)
        face_landmarks, face_box = approximate_face_landmarks(frame, face_cascade, eye_cascade)

        if hand_landmarks and len(hand_landmarks) > 0:
            fv = landmarks_to_feature_vector(hand_landmarks)
        elif face_landmarks and len(face_landmarks) > 0:
            fv = landmarks_to_feature_vector(face_landmarks)
        else:
            fv = np.zeros(TARGET_POINTS*2, dtype=np.float32)

        seq_buffer.append(fv)
        if len(seq_buffer) > SEQUENCE_LENGTH:
            seq_buffer.pop(0)

        # overlays
        if mask is not None:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            frame = cv2.addWeighted(frame, 0.85, mask_bgr, 0.35, 0)
        for (x,y) in hand_landmarks:
            cv2.circle(frame, (int(x), int(y)), 5, (0,255,0), -1)
        if face_box:
            x,y,w,h = face_box
            cv2.rectangle(frame, (x,y),(x+w,y+h),(255,0,0),2)

        predicted = None; conf = None
        if recognizing and len(seq_buffer) == SEQUENCE_LENGTH and len(dataset_seqs) > 0:
            qseq = np.stack(seq_buffer, axis=0)
            pred, dist = knn_dtw_predict(dataset_seqs, dataset_labels, qseq, k=3)
            if pred is not None:
                predicted = pred
                conf = max(0.0, 1.0 - dist / 2000.0)
                label_history.append(predicted)
                if len(label_history) > 10:
                    label_history.pop(0)
                counts = {l: label_history.count(l) for l in set(label_history)}
                smoothed_label = max(counts.items(), key=lambda x: x[1])[0]

        # text
        y0 = 30
        cv2.putText(frame, f"Label: {current_label}", (10,y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0),2)
        cv2.putText(frame, f"Recognition: {'ON' if recognizing else 'OFF'}", (10,y0+30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2)
        if predicted is not None:
            cv2.putText(frame, f"Pred: {predicted}  Conf:{conf:.2f}", (10,y0+60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)
            if smoothed_label is not None:
                cv2.putText(frame, f"Smoothed: {smoothed_label}", (10,y0+90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2)

        cv2.imshow('SignLang-Pure', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            recognizing = not recognizing
            print(f"[INFO] recognition set to {recognizing}")
        elif key == ord('u'):
            dataset_seqs, dataset_labels = load_dataset()
        elif key == ord('l'):
            # blocking input from console
            new_label = input("Type sign name (no spaces, use underscore) and press Enter: ").strip()
            if new_label:
                current_label = new_label
                print(f"[INFO] current label set to: {current_label}")
        elif key == ord('c'):
            # capture one sequence for current_label
            print(f"[CAPTURE] recording label='{current_label}' for {SEQUENCE_LENGTH} frames")
            recorded = []
            misses = 0
            for i in range(SEQUENCE_LENGTH):
                ret2, f2 = cap.read()
                if not ret2:
                    break
                f2 = cv2.resize(f2, (640,480))
                h_land2, mask2 = approximate_hand_landmarks(f2)
                f_land2, _ = approximate_face_landmarks(f2, face_cascade, eye_cascade)
                if h_land2 and len(h_land2) > 0:
                    fv2 = landmarks_to_feature_vector(h_land2)
                elif f_land2 and len(f_land2) > 0:
                    fv2 = landmarks_to_feature_vector(f_land2)
                else:
                    fv2 = np.zeros(TARGET_POINTS*2, dtype=np.float32)
                    misses += 1
                recorded.append(fv2)
                # visual feedback
                cv2.putText(f2, f"Recording {i+1}/{SEQUENCE_LENGTH}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)
                cv2.imshow('SignLang-Pure', f2)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            # simple quality check
            if misses > SEQUENCE_LENGTH * 0.6:
                print(f"[WARN] too many empty frames ({misses}/{SEQUENCE_LENGTH}). Try again with visible hand.")
            else:
                save_sequence(recorded, current_label)
                dataset_seqs, dataset_labels = load_dataset()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()