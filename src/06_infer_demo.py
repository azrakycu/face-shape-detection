import argparse
import cv2
import joblib
import numpy as np
import mediapipe as mp

# -------- Paths --------
MODEL_PATH = "outputs/models/best_model_svm_tuned.pkl"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

TEST_IMAGE = "demo/demo_face3.jpg"

TARGET_SIZE = (256, 256)

# -------- Landmark indexler --------
IDX_LEFT_CHEEK  = 234
IDX_RIGHT_CHEEK = 454
IDX_LEFT_JAW  = 172
IDX_RIGHT_JAW = 397
IDX_CHIN  = 152
IDX_UPPER = 10
IDX_LEFT_FOREHEAD  = 71
IDX_RIGHT_FOREHEAD = 301


def dist(p1, p2):
    return float(np.linalg.norm(p1 - p2))


def parse_args():
    parser = argparse.ArgumentParser(description="Predict the face shape of a single image.")
    parser.add_argument("--image", default=TEST_IMAGE, help="Path to the input image")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to the trained model (.pkl)")
    parser.add_argument("--save", default=None, help="Optional path to save the annotated face crop")
    parser.add_argument("--no-show", action="store_true", help="Do not open an OpenCV window")
    return parser.parse_args()


def main():
    args = parse_args()

    # Model
    model = joblib.load(args.model)

    # Face detector
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    # Image
    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError("Demo image okunamadı")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    if len(faces) == 0:
        raise RuntimeError("Yüz bulunamadı")

    # En büyük yüz
    faces = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)
    x, y, w, h = faces[0]

    face_roi = img[y:y+h, x:x+w]
    face_roi = cv2.resize(face_roi, TARGET_SIZE)

    # -------- Landmarks --------
    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(static_image_mode=True) as fm:
        rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        res = fm.process(rgb)
        if not res.multi_face_landmarks:
            raise RuntimeError("Landmark bulunamadı")

        lm = res.multi_face_landmarks[0]
        h2, w2 = face_roi.shape[:2]
        pts = np.array([[p.x * w2, p.y * h2] for p in lm.landmark])

    # -------- Features --------
    face_width = dist(pts[IDX_LEFT_CHEEK], pts[IDX_RIGHT_CHEEK])
    jaw_width = dist(pts[IDX_LEFT_JAW], pts[IDX_RIGHT_JAW])
    forehead_width = dist(pts[IDX_LEFT_FOREHEAD], pts[IDX_RIGHT_FOREHEAD])
    face_height = dist(pts[IDX_UPPER], pts[IDX_CHIN])

    X = np.array([[
        face_height / face_width,
        jaw_width / face_width,
        forehead_width / face_width,
        forehead_width / jaw_width
    ]])

    pred = model.predict(X)[0]

    print("📌 Predicted face shape:", pred.upper())

    # Görsel
    cv2.putText(face_roi, f"Prediction: {pred}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    if args.save:
        cv2.imwrite(args.save, face_roi)
        print("Saved:", args.save)

    if not args.no_show:
        cv2.imshow("Face Shape Demo", face_roi)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
