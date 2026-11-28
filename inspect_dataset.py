import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path("Processed_BraTS")

PATIENT_DIR = BASE_DIR / "patients"
SPLIT_FILE = BASE_DIR / "dataset_splits.csv"
REPORT_FILE = BASE_DIR / "preprocessing_report.csv"

print("=" * 60)
print("BRATS DATASET INSPECTION")
print("=" * 60)

# ==========================================
# 1. CHECK DIRECTORIES
# ==========================================

print("\n1. DIRECTORY CHECK")

print("Processed directory:", BASE_DIR.exists())
print("Patient directory:", PATIENT_DIR.exists())
print("Split CSV:", SPLIT_FILE.exists())
print("Report CSV:", REPORT_FILE.exists())

if not PATIENT_DIR.exists() or not SPLIT_FILE.exists():
    raise FileNotFoundError(
        "Processed dataset or split CSV not found. "
        "Check the project directory."
    )

# ==========================================
# 2. INSPECT SPLIT CSV
# ==========================================

print("\n2. DATASET SPLIT INFORMATION")

splits = pd.read_csv(SPLIT_FILE)

print("CSV columns:", splits.columns.tolist())
print("\nFirst five rows:")
print(splits.head().to_string(index=False))

print("\nSplit counts:")

for column in splits.columns:
    if "split" in column.lower() or "set" in column.lower():
        print(splits[column].value_counts())

# ==========================================
# 3. COUNT PATIENT FILES
# ==========================================

print("\n3. PATIENT FILES")

patient_files = sorted(PATIENT_DIR.glob("*.npz"))

print("Total NPZ files:", len(patient_files))

# ==========================================
# 4. INSPECT ONE PATIENT
# ==========================================

print("\n4. PATIENT FILE INSPECTION")

if not patient_files:
    raise FileNotFoundError("No NPZ patient files found.")

sample_file = patient_files[0]

with np.load(sample_file) as data:

    print("Sample patient:", sample_file.stem)
    print("NPZ keys:", data.files)

    image = data["image"]
    label = data["label"]

    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)

    print("Label shape:", label.shape)
    print("Label dtype:", label.dtype)

    print("Segmentation labels:", np.unique(label))

    print("Image minimum:", np.min(image))
    print("Image maximum:", np.max(image))

    print("Image contains NaN:", np.isnan(image).any())
    print("Image contains Inf:", np.isinf(image).any())

# ==========================================
# 5. VERIFY ALL PATIENT FILES
# ==========================================

print("\n5. PATIENT FILE VERIFICATION")

valid = 0
invalid = []

for file in patient_files:

    try:
        with np.load(file) as data:

            image = data["image"]
            label = data["label"]

            if image.shape != (4, 240, 240, 155):
                raise ValueError("Incorrect image dimensions")

            if label.shape != (240, 240, 155):
                raise ValueError("Incorrect label dimensions")

            if not np.isfinite(image).all():
                raise ValueError("Non-finite image values")

            if not set(np.unique(label)).issubset({0, 1, 2, 3}):
                raise ValueError("Unexpected segmentation labels")

            valid += 1

    except Exception as e:
        invalid.append((file.name, str(e)))

print("Valid patients:", valid)
print("Invalid patients:", len(invalid))

for item in invalid:
    print(item)

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)