import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

DATA_DIR = Path("Processed_BraTS/patients")

PATIENT_ID = "BraTS2021_01018"

MODALITIES = ["FLAIR", "T1", "T1ce", "T2"]

# =====================================================
# LOAD PATIENT
# =====================================================

file_path = DATA_DIR / f"{PATIENT_ID}.npz"

if not file_path.exists():
    raise FileNotFoundError(file_path)

data = np.load(file_path)

image = data["image"]
label = data["label"]

print("Patient:", PATIENT_ID)
print("Image shape:", image.shape)
print("Label shape:", label.shape)
print("Labels:", np.unique(label))

# =====================================================
# FIND SLICE WITH MAXIMUM TUMOUR AREA
# =====================================================

tumour_area = np.sum(label > 0, axis=(0, 1))

slice_idx = int(np.argmax(tumour_area))

print("Selected slice:", slice_idx)
print("Tumour voxels in slice:", tumour_area[slice_idx])

# =====================================================
# VISUALIZATION
# =====================================================

fig, axes = plt.subplots(1, 5, figsize=(22, 5))

for i in range(4):

    axes[i].imshow(
        image[i, :, :, slice_idx].T,
        cmap="gray",
        origin="lower"
    )

    axes[i].set_title(MODALITIES[i])
    axes[i].axis("off")

# =====================================================
# GROUND TRUTH OVERLAY
# =====================================================

flair = image[0, :, :, slice_idx].T
mask = label[:, :, slice_idx].T

axes[4].imshow(
    flair,
    cmap="gray",
    origin="lower"
)

# Show tumour boundaries
for class_id in [1, 2, 3]:

    if np.any(mask == class_id):

        axes[4].contour(
            mask == class_id,
            levels=[0.5],
            linewidths=1.2
        )

axes[4].set_title("FLAIR + Tumour Boundaries")
axes[4].axis("off")

plt.suptitle(
    f"BraTS MRI Visualization - {PATIENT_ID} - Slice {slice_idx}",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    f"{PATIENT_ID}_visualization.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()