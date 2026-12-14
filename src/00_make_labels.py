import os
import csv

RAW_DIR = "data/raw"
OUT_CSV = "data/labels.csv"

ALLOWED = {"heart", "oval", "square"}

rows = []

for label in sorted(ALLOWED):
    class_dir = os.path.join(RAW_DIR, label)
    if not os.path.isdir(class_dir):
        continue

    for fname in os.listdir(class_dir):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            rel_path = os.path.join(label, fname)
            rows.append((rel_path, label))

print(f"Toplam {len(rows)} görsel bulundu.")

os.makedirs("data", exist_ok=True)
with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "label"])
    writer.writerows(rows)

print("labels.csv oluşturuldu ->", OUT_CSV)
