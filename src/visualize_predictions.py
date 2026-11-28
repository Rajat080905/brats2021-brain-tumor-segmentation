import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = Path("Processed_BraTS/patients")
SPLIT_FILE = Path("Processed_BraTS/dataset_splits.csv")
MODEL_PATH = Path("Training_Results/checkpoints/best_model.pth")

OUTPUT_DIR = Path("Training_Results/visualizations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROI_SIZE = (96, 96, 96)
OVERLAP = 0.5

MODALITIES = ["FLAIR", "T1", "T1ce", "T2"]


# ============================================================
# 1. CREATE MODEL
# ============================================================

print("=" * 60)
print("LOADING TRAINED MODEL")
print("=" * 60)

model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2
).to(DEVICE)


# ============================================================
# 2. LOAD BEST CHECKPOINT
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

# Supports both raw state dictionaries and checkpoint dictionaries.
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)

model.eval()

print("Model loaded successfully.")
print("Device:", DEVICE)


# ============================================================
# 3. LOAD VALIDATION PATIENTS
# ============================================================

splits = pd.read_csv(SPLIT_FILE)

validation_patients = splits[
    splits["split"] == "validation"
]["patient_id"].tolist()

print("\nValidation patients:", len(validation_patients))

if not validation_patients:
    raise RuntimeError("No validation patients found.")


# ============================================================
# 4. DICE CALCULATION
# ============================================================

def calculate_dice(prediction, target, region):

    pred_mask = np.isin(prediction, region)
    target_mask = np.isin(target, region)

    intersection = np.logical_and(
        pred_mask, target_mask
    ).sum()

    denominator = pred_mask.sum() + target_mask.sum()

    if denominator == 0:
        return float("nan")

    return (2.0 * intersection) / denominator


# ============================================================
# 5. SELECT VALIDATION PATIENT
# ============================================================

# Automatically select the patient with the most ground-truth
# tumour voxels in the validation set.

selected_patient = None
maximum_tumour_voxels = -1

for patient_id in validation_patients:

    file_path = DATA_DIR / f"{patient_id}.npz"

    with np.load(file_path) as data:
        label = data["label"]

    tumour_voxels = np.count_nonzero(label)

    if tumour_voxels > maximum_tumour_voxels:
        maximum_tumour_voxels = tumour_voxels
        selected_patient = patient_id

print("\nSelected patient:", selected_patient)
print("Ground-truth tumour voxels:", maximum_tumour_voxels)


# ============================================================
# 6. LOAD MRI VOLUME
# ============================================================

file_path = DATA_DIR / f"{selected_patient}.npz"

with np.load(file_path) as data:
    image = data["image"].astype(np.float32)
    ground_truth = data["label"].astype(np.uint8)

print("\nMRI shape:", image.shape)
print("Label shape:", ground_truth.shape)


# Convert to PyTorch tensor.
input_tensor = torch.from_numpy(image).unsqueeze(0)


# ============================================================
# 7. FULL-VOLUME SLIDING WINDOW INFERENCE
# ============================================================

print("\nRunning full-volume inference...")

with torch.inference_mode():

    prediction_logits = sliding_window_inference(
        inputs=input_tensor,
        roi_size=ROI_SIZE,
        sw_batch_size=1,
        predictor=model,
        overlap=OVERLAP,
        sw_device=DEVICE,
        device="cpu"
    )

    prediction = torch.argmax(
        prediction_logits,
        dim=1
    ).squeeze(0).numpy().astype(np.uint8)

print("Prediction completed.")
print("Prediction shape:", prediction.shape)
print("Predicted labels:", np.unique(prediction))


# ============================================================
# 8. CALCULATE REGION-WISE DICE
# ============================================================

regions = {
    "WT": [1, 2, 3],
    "TC": [1, 3],
    "ET": [3]
}

print("\n" + "=" * 60)
print("PATIENT-LEVEL SEGMENTATION RESULTS")
print("=" * 60)

for name, labels in regions.items():

    dice = calculate_dice(
        prediction,
        ground_truth,
        labels
    )

    print(f"{name} Dice: {dice:.4f}")


# ============================================================
# 9. SELECT MOST INFORMATIVE AXIAL SLICE
# ============================================================

# Choose the slice containing the largest ground-truth tumour
# area along the last volume dimension.

tumour_per_slice = np.count_nonzero(
    ground_truth > 0,
    axis=(0, 1)
)

slice_index = int(np.argmax(tumour_per_slice))

print("\nSelected axial slice:", slice_index)


# Extract FLAIR, ground truth and prediction for this slice.

flair_slice = image[0, :, :, slice_index]

gt_slice = ground_truth[:, :, slice_index]

pred_slice = prediction[:, :, slice_index]


# ============================================================
# 10. VISUALIZE SEGMENTATION
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

fig.suptitle(
    f"Brain Tumour Segmentation - {selected_patient}\n"
    f"Axial Slice {slice_index}",
    fontsize=16
)

# Original FLAIR
axes[0, 0].imshow(flair_slice, cmap="gray")
axes[0, 0].set_title("Original FLAIR MRI")

# Ground truth
axes[0, 1].imshow(gt_slice, cmap="nipy_spectral", vmin=0, vmax=3)
axes[0, 1].set_title("Ground Truth Segmentation")

# Prediction
axes[0, 2].imshow(pred_slice, cmap="nipy_spectral", vmin=0, vmax=3)
axes[0, 2].set_title("Model Prediction")

# WT comparison
axes[1, 0].imshow(flair_slice, cmap="gray")
axes[1, 0].contour(
    np.isin(gt_slice, [1, 2, 3]),
    levels=[0.5],
    colors="lime",
    linewidths=1
)
axes[1, 0].contour(
    np.isin(pred_slice, [1, 2, 3]),
    levels=[0.5],
    colors="red",
    linewidths=1
)
axes[1, 0].set_title("WT: Ground Truth (Green) / Prediction (Red)")

# TC comparison
axes[1, 1].imshow(flair_slice, cmap="gray")
axes[1, 1].contour(
    np.isin(gt_slice, [1, 3]),
    levels=[0.5],
    colors="lime",
    linewidths=1
)
axes[1, 1].contour(
    np.isin(pred_slice, [1, 3]),
    levels=[0.5],
    colors="red",
    linewidths=1
)
axes[1, 1].set_title("TC: Ground Truth (Green) / Prediction (Red)")

# ET comparison
axes[1, 2].imshow(flair_slice, cmap="gray")
axes[1, 2].contour(
    gt_slice == 3,
    levels=[0.5],
    colors="lime",
    linewidths=1
)
axes[1, 2].contour(
    pred_slice == 3,
    levels=[0.5],
    colors="red",
    linewidths=1
)
axes[1, 2].set_title("ET: Ground Truth (Green) / Prediction (Red)")


for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output_path = OUTPUT_DIR / f"{selected_patient}_segmentation.png"

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nVisualization saved to:", output_path)
print("\nVISUAL VALIDATION COMPLETED.")