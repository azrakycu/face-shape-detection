import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score

FEATURES_PATH = "outputs/features.csv"
MODELS_DIR = "outputs/models"
REPORTS_DIR = "outputs/reports"

FEATURE_COLS = ["ratio_h_w","ratio_jaw_face","ratio_forehead_face","ratio_forehead_jaw"]

def ensure_dirs():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

def save_cm(y_true, y_pred, labels, title, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, values_format="d")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    ensure_dirs()
    df = pd.read_csv(FEATURES_PATH)
    df["label"] = df["label"].astype(str).str.strip()

    allowed = {"oval","heart","square"}
    df = df[df["label"].isin(allowed)].dropna(subset=FEATURE_COLS + ["label"]).copy()

    X = df[FEATURE_COLS].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", class_weight="balanced"))
    ])

    # Küçük ama etkili grid
    param_grid = {
        "clf__C": [0.5, 1, 3, 10, 30, 100],
        "clf__gamma": ["scale", 0.01, 0.03, 0.1, 0.3, 1.0],
    }

    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="f1_macro", 
        cv=5,
        n_jobs=-1
    )

    gs.fit(X_train, y_train)
    best = gs.best_estimator_

    print("Best params:", gs.best_params_)
    print("Best CV f1_macro:", round(gs.best_score_, 4))

    y_pred = best.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")

    print("\nTest Accuracy:", round(acc, 4))
    print("Test Macro F1:", round(f1m, 4))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    save_cm(
        y_test, y_pred,
        labels=["heart","oval","square"],
        title=f"Tuned SVM (acc={acc:.3f}, f1_macro={f1m:.3f})",
        out_path=os.path.join(REPORTS_DIR, "confusion_svm_tuned.png")
    )

    out_model = os.path.join(MODELS_DIR, "best_model_svm_tuned.pkl")
    joblib.dump(best, out_model)
    print("\n✅ Saved:", out_model)
    print("✅ Confusion:", os.path.join(REPORTS_DIR, "confusion_svm_tuned.png"))

if __name__ == "__main__":
    main()
