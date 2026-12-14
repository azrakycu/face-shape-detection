import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

FACES_DIR = "data/processed/faces"
LABELS_PATH = "data/labels.csv"

LANDMARK_OUT_DIR = "outputs/landmarks"
OVERLAY_OUT_DIR = "outputs/overlays"

mp_face_mesh = mp.solutions.face_mesh


def ensure_parent_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def draw_landmarks(image_bgr, landmarks_xy):
    out = image_bgr.copy()
    for (x, y) in landmarks_xy.astype(int):
        cv2.circle(out, (x, y), 1, (0, 255, 0), -1)
    return out


def main():
    df = pd.read_csv(LABELS_PATH)
    df["label"] = df["label"].astype(str).str.strip()

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:

        ok, fail = 0, 0
        failed = []

        for _, row in df.iterrows():
            rel_fname = row["filename"]         # örn: square/square (959).jpg
            img_path = os.path.join(FACES_DIR, rel_fname)

            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                fail += 1
                failed.append((rel_fname, "cannot read processed face image"))
                continue

            h, w = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            res = face_mesh.process(img_rgb)
            if not res.multi_face_landmarks:
                fail += 1
                failed.append((rel_fname, "no landmarks detected"))
                continue

            face_landmarks = res.multi_face_landmarks[0]

            pts = np.array([[lm.x * w, lm.y * h] for lm in face_landmarks.landmark], dtype=np.float32)

            # npy path: aynı klasör yapısı korunacak
            base, _ = os.path.splitext(rel_fname)  # uzantıyı güvenli kaldır
            npy_path = os.path.join(LANDMARK_OUT_DIR, base + ".npy")
            ensure_parent_dir(npy_path)
            np.save(npy_path, pts)

            # overlay path
            overlay_path = os.path.join(OVERLAY_OUT_DIR, rel_fname)
            ensure_parent_dir(overlay_path)
            overlay = draw_landmarks(img_bgr, pts)
            cv2.imwrite(overlay_path, overlay)

            ok += 1

        print(f"Bitti. Toplam: {len(df)} | Başarılı: {ok} | Başarısız: {fail}")
        if failed:
            os.makedirs("outputs", exist_ok=True)
            pd.DataFrame(failed, columns=["filename", "reason"]).to_csv("outputs/landmark_failures.csv", index=False)
            print("Hatalar outputs/landmark_failures.csv dosyasına yazıldı.")


if __name__ == "__main__":
    main()

