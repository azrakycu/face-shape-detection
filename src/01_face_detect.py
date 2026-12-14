import os
import cv2
import pandas as pd

RAW_DIR = "data/raw"
OUT_DIR = "data/processed/faces"   # kırpılmış yüzler buraya
LABELS_PATH = "data/labels.csv"

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

MARGIN_RATIO = 0.25
TARGET_SIZE = (256, 256)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def ensure_parent_dir(file_path: str):
    """Dosyanın yazılacağı klasörü oluştur (square/, heart/ gibi)."""
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def expand_box(x, y, w, h, img_w, img_h, margin_ratio):
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)

    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(img_w, x + w + mx)
    y2 = min(img_h, y + h + my)

    return x1, y1, x2, y2


def detect_largest_face(gray, face_cascade):
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )
    if len(faces) == 0:
        return None

    faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
    return faces[0]


def main():
    ensure_dir(OUT_DIR)

    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(f"labels.csv bulunamadı: {LABELS_PATH}")

    df = pd.read_csv(LABELS_PATH)
    df["label"] = df["label"].astype(str).str.strip()

    allowed = {"oval", "heart", "square"}
    bad = sorted(set(df["label"]) - allowed)
    if bad:
        print("UYARI: Beklenmeyen label(lar) bulundu:", bad)
        print("labels.csv içinde boşluk/typo olabilir.\n")

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError("Haar cascade yüklenemedi! OpenCV kurulumunu kontrol et.")

    total = len(df)
    ok, fail = 0, 0
    failed_files = []

    for _, row in df.iterrows():
        fname = str(row["filename"]) if "filename" in df.columns else str(row[0])
        img_path = os.path.join(RAW_DIR, fname)

        img = cv2.imread(img_path)
        if img is None:
            fail += 1
            failed_files.append((fname, "cv2.imread failed (raw image okunamadı)"))
            continue

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        face = detect_largest_face(gray, face_cascade)
        if face is None:
            fail += 1
            failed_files.append((fname, "no face detected"))
            continue

        x, y, fw, fh = face
        x1, y1, x2, y2 = expand_box(x, y, fw, fh, w, h, MARGIN_RATIO)
        face_roi = img[y1:y2, x1:x2]

        face_roi = cv2.resize(face_roi, TARGET_SIZE, interpolation=cv2.INTER_AREA)

        out_path = os.path.join(OUT_DIR, fname)

        # ✅ KRİTİK: square/, heart/, oval/ klasörlerini oluştur
        ensure_parent_dir(out_path)

        success = cv2.imwrite(out_path, face_roi)
        if not success:
            fail += 1
            failed_files.append((fname, "cv2.imwrite failed (processed face yazılamadı)"))
            continue

        ok += 1

    print(f"\nBitti. Toplam: {total} | Başarılı: {ok} | Başarısız: {fail}")

    if failed_files:
        print("\nBaşarısız dosyalar (ilk 20):")
        for f, reason in failed_files[:20]:
            print(f" - {f}: {reason}")

        ensure_dir("outputs")
        log_path = "outputs/face_detect_failures.csv"
        pd.DataFrame(failed_files, columns=["filename", "reason"]).to_csv(log_path, index=False)
        print(f"\nDetay log kaydedildi: {log_path}")


if __name__ == "__main__":
    main()

