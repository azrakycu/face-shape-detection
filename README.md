# Face Shape Detection with Geometric Landmark Ratios

An interpretable face shape classifier (**heart**, **oval**, **square**) built with classical
digital image processing and machine learning. Faces are detected with an OpenCV Haar cascade,
468 facial landmarks are extracted with MediaPipe Face Mesh, geometric ratios are computed from
selected landmarks, and an RBF-kernel SVM is trained on those ratios.

Developed as a term project for **SENG435 – Digital Image Processing**.

## Pipeline

![Pipeline](docs/images/pipeline.png)

| Step | Script | What it does |
|------|--------|--------------|
| 0 | `src/00_make_labels.py` | Scans `data/raw/{heart,oval,square}/` and writes `data/labels.csv` |
| 1 | `src/01_face_detect.py` | Haar cascade face detection (largest face), 25% margin crop, resize to 256×256 |
| 2 | `src/03_landmarks.py` | MediaPipe Face Mesh (`refine_landmarks=True`) on each crop; saves landmarks as `.npy` and overlay images |
| 3 | `src/04_features.py` | Computes distances, ratios and jaw angles; writes `outputs/features.csv` |
| 4 | `src/05_train_eval.py` | StandardScaler + SVM (RBF, `class_weight="balanced"`), GridSearchCV over `C` and `gamma` (5-fold, macro F1), stratified 80/20 split |
| 5 | `src/06_infer_demo.py` | Runs the full pipeline on a single image and prints the predicted shape |

## Features

Measured on MediaPipe Face Mesh landmarks (Euclidean distances):

- face width (cheekbones), face height (forehead to chin), jaw width, forehead width, chin width
- ratios: height/width, jaw/face, forehead/face, forehead/jaw, cheek/jaw, chin/jaw
- left/right jaw angles and their mean

`04_features.py` also writes simple rule-based heuristic scores (`score_*`, `rule_pred`) for
analysis only. The trained SVM uses these four ratios:
`ratio_h_w`, `ratio_jaw_face`, `ratio_forehead_face`, `ratio_forehead_jaw`.

## Results

Dataset: 2,992 images (1,000 heart, 1,000 oval, 992 square). 2,972 images passed face and
landmark detection. Test set: 595 images.

| Model | Best params | Test accuracy | Test macro F1 |
|-------|-------------|---------------|---------------|
| Tuned SVM (balanced dataset) | `C=30`, `gamma=0.3` | 0.597 | 0.594 |

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| heart | 0.54 | 0.52 | 0.53 |
| oval | 0.53 | 0.51 | 0.52 |
| square | 0.70 | 0.76 | 0.73 |

<p align="center">
  <img src="outputs/reports/confusion_svm_tuned.png" width="420" alt="Tuned SVM confusion matrix">
  <img src="outputs/reports/confusion_svm.png" width="420" alt="Baseline SVM confusion matrix">
</p>

The right-hand matrix is an earlier **baseline**, trained on a smaller,
imbalanced dataset. Its 73.7% accuracy came mostly from predicting `square`; the tuned
model has lower accuracy but is far more balanced across classes. Heart and oval remain
the hardest pair to separate.

## Project structure

```
face-shape-detection/
├── src/                 # pipeline scripts (run from the repository root)
├── data/                # labels.csv + dataset instructions (images not included)
├── demo/                # put your own test images here (git-ignored)
├── outputs/
│   ├── features.csv     # extracted geometric features
│   ├── *_failures.csv   # images that failed detection/landmarks
│   ├── models/          # trained SVM models (.pkl)
│   └── reports/         # confusion matrices
├── docs/
│   └── images/          # figures used in this README
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/azrakycu/face-shape-detection.git
cd face-shape-detection
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

All scripts use paths relative to the repository root.

**Predict on your own image** (uses the included trained model):

```bash
python src/06_infer_demo.py --image demo/your_photo.jpg
```

Options: `--model` (default `outputs/models/best_model_svm_tuned.pkl`),
`--save out.jpg` to save the annotated crop, `--no-show` to skip the OpenCV window.

**Retrain from the included features** (no images needed):

```bash
python src/05_train_eval.py
```

**Run the full pipeline** (requires the dataset, see [`data/README.md`](data/README.md)):

```bash
python src/00_make_labels.py
python src/01_face_detect.py
python src/03_landmarks.py
python src/04_features.py
python src/05_train_eval.py
```

## Limitations

- Three classes only; overall accuracy is about 60%.
- Haar cascade detection works best on frontal, unoccluded faces; 20 images were dropped.
- The demo crops the face without the 25% margin used in training.

## Dataset

The face images are not redistributed here because they are third-party photos whose
redistribution rights could not be confirmed. See [`data/README.md`](data/README.md) for the
expected folder layout.

## License

Code is released under the [MIT License](LICENSE). The license does not cover the dataset images.
