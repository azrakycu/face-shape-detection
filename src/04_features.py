import os
import math
import numpy as np
import pandas as pd

LABELS_PATH = "data/labels.csv"
LANDMARKS_DIR = "outputs/landmarks"
OUT_PATH = "outputs/features.csv"
FAIL_LOG = "outputs/feature_failures.csv"

# ---- FaceMesh landmark indices (MediaPipe) ----
IDX_LEFT_CHEEK = 234
IDX_RIGHT_CHEEK = 454

IDX_LEFT_JAW = 172
IDX_RIGHT_JAW = 397

IDX_CHIN = 152
IDX_UPPER = 10

IDX_LEFT_FOREHEAD = 71
IDX_RIGHT_FOREHEAD = 301

# Chin width points (near chin region)
# If you want to tune later: these two are easy to change.
IDX_LEFT_CHIN = 150
IDX_RIGHT_CHIN = 379


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def dist(p1, p2) -> float:
    return float(np.linalg.norm(p1 - p2))


def angle_deg(a, b, c) -> float:
    """
    Angle ABC in degrees where points are a-b-c
    """
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom == 0:
        return np.nan
    cosang = np.dot(ba, bc) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def soft_membership_scores(r_hw, r_jaw_face, r_forehead_face, r_forehead_jaw,
                           r_cheek_jaw, r_chin_jaw, jaw_ang_mean):
    """
    Simple heuristic scores in [0,1] (NOT a classifier; just interpretable signals).
    These are optional, but good for analysis plots and report discussion.
    """

    # Square: jaw ~ cheek, chin wide, jaw angles relatively "boxy"
    score_square = 0.0
    if not np.isnan(r_cheek_jaw):
        score_square += max(0.0, 1.0 - abs(r_cheek_jaw - 1.05) / 0.25)  # near 1
    if not np.isnan(r_chin_jaw):
        score_square += max(0.0, 1.0 - abs(r_chin_jaw - 0.55) / 0.25)
    if not np.isnan(jaw_ang_mean):
        score_square += max(0.0, 1.0 - abs(jaw_ang_mean - 115.0) / 35.0)

    # Oval: height/width higher, jaw narrower vs cheek, chin narrower, smoother angles
    score_oval = 0.0
    if not np.isnan(r_hw):
        score_oval += max(0.0, 1.0 - abs(r_hw - 1.25) / 0.35)
    if not np.isnan(r_cheek_jaw):
        score_oval += max(0.0, 1.0 - abs(r_cheek_jaw - 1.18) / 0.30)
    if not np.isnan(jaw_ang_mean):
        score_oval += max(0.0, 1.0 - abs(jaw_ang_mean - 130.0) / 40.0)

    # Heart: cheek wide, jaw narrow, chin narrow (pointy)
    score_heart = 0.0
    if not np.isnan(r_cheek_jaw):
        score_heart += max(0.0, 1.0 - abs(r_cheek_jaw - 1.25) / 0.35)
    if not np.isnan(r_chin_jaw):
        score_heart += max(0.0, 1.0 - abs(r_chin_jaw - 0.40) / 0.25)
    if not np.isnan(r_forehead_jaw):
        score_heart += max(0.0, 1.0 - abs(r_forehead_jaw - 1.20) / 0.30)

    # normalize to [0,1] roughly
    score_square = min(1.0, score_square / 3.0)
    score_oval   = min(1.0, score_oval / 3.0)
    score_heart  = min(1.0, score_heart / 3.0)

    return score_square, score_oval, score_heart


def main():
    ensure_dir("outputs")

    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(f"labels.csv bulunamadı: {LABELS_PATH}")

    df = pd.read_csv(LABELS_PATH)

    if "filename" not in df.columns:
        df.columns = ["filename", "label"] + list(df.columns[2:])

    df["label"] = df["label"].astype(str).str.strip()

    rows = []
    failures = []

    total = len(df)
    found = 0
    missing = 0

    for _, r in df.iterrows():
        filename = str(r["filename"])
        label = str(r["label"]).strip()

        base = os.path.basename(filename)      # heart (594).jpg
        stem = os.path.splitext(base)[0]       # heart (594)

        lm_path = os.path.join(LANDMARKS_DIR, label, stem + ".npy")

        if not os.path.exists(lm_path):
            missing += 1
            failures.append((filename, label, "missing_landmark", lm_path))
            continue

        try:
            pts = np.load(lm_path)
            if pts.ndim != 2 or pts.shape[0] < 455:
                raise ValueError(f"bad landmark shape {pts.shape}")

            face_width = dist(pts[IDX_LEFT_CHEEK], pts[IDX_RIGHT_CHEEK])
            jaw_width = dist(pts[IDX_LEFT_JAW], pts[IDX_RIGHT_JAW])
            forehead_width = dist(pts[IDX_LEFT_FOREHEAD], pts[IDX_RIGHT_FOREHEAD])
            face_height = dist(pts[IDX_UPPER], pts[IDX_CHIN])
            chin_width = dist(pts[IDX_LEFT_CHIN], pts[IDX_RIGHT_CHIN])

            ratio_h_w = face_height / face_width if face_width else np.nan
            ratio_jaw_face = jaw_width / face_width if face_width else np.nan
            ratio_forehead_face = forehead_width / face_width if face_width else np.nan
            ratio_forehead_jaw = forehead_width / jaw_width if jaw_width else np.nan
            ratio_cheek_jaw = face_width / jaw_width if jaw_width else np.nan
            ratio_chin_jaw = chin_width / jaw_width if jaw_width else np.nan

            jaw_angle_left = angle_deg(pts[IDX_LEFT_CHEEK], pts[IDX_LEFT_JAW], pts[IDX_CHIN])
            jaw_angle_right = angle_deg(pts[IDX_RIGHT_CHEEK], pts[IDX_RIGHT_JAW], pts[IDX_CHIN])
            jaw_angle_mean = np.nanmean([jaw_angle_left, jaw_angle_right])

            score_square, score_oval, score_heart = soft_membership_scores(
                ratio_h_w, ratio_jaw_face, ratio_forehead_face, ratio_forehead_jaw,
                ratio_cheek_jaw, ratio_chin_jaw, jaw_angle_mean
            )
            rule_pred = ["square", "oval", "heart"][np.argmax([score_square, score_oval, score_heart])]

            rows.append({
                "filename": filename,
                "label": label,
                "face_width": face_width,
                "face_height": face_height,
                "jaw_width": jaw_width,
                "forehead_width": forehead_width,
                "chin_width": chin_width,
                "ratio_h_w": ratio_h_w,
                "ratio_jaw_face": ratio_jaw_face,
                "ratio_forehead_face": ratio_forehead_face,
                "ratio_forehead_jaw": ratio_forehead_jaw,
                "ratio_cheek_jaw": ratio_cheek_jaw,
                "ratio_chin_jaw": ratio_chin_jaw,
                "jaw_angle_left": jaw_angle_left,
                "jaw_angle_right": jaw_angle_right,
                "jaw_angle_mean": jaw_angle_mean,
                "rule_pred": rule_pred,
                "score_square": score_square,
                "score_oval": score_oval,
                "score_heart": score_heart
            })

            found += 1

        except Exception as e:
            missing += 1
            failures.append((filename, label, str(e), lm_path))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_PATH, index=False)

    if failures:
        pd.DataFrame(
            failures,
            columns=["filename", "label", "reason", "expected_landmark_path"]
        ).to_csv(FAIL_LOG, index=False)

    print(f"\nBitti. features.csv yazıldı -> {OUT_PATH}")
    print(f"Toplam label: {total} | Landmark bulunan: {found} | Eksik/başarısız: {missing}")



if __name__ == "__main__":
    main()
