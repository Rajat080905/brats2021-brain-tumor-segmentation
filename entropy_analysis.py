import torch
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

OUTPUT_DIR = Path("Training_Results/uncertainty")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROI_SIZE = (96, 96, 96)
OVERLAP = 0.5

EPSILON = 1e-8

# Select the patient used in our previous visualisation.

PATIENT_ID = "BraTS2021_01035"


# ============================================================
# 1. LOAD MODEL
# ============================================================

print("=" * 60)
print("SOFTMAX PREDICTIVE ENTROPY ANALYSIS")
print("=" * 60)

model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2
).to(DEVICE)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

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
# 2. VERIFY VALIDATION PATIENT
# ============================================================

splits = pd.read_csv(SPLIT_FILE)

validation_patients = splits[
    splits["split"] == "validation"
]["patient_id"].tolist()

if PATIENT_ID not in validation_patients:
    raise ValueError(
        f"{PATIENT_ID} is not in the validation split."
    )

print("Selected patient:", PATIENT_ID)


# ============================================================
# 3. LOAD MRI AND GROUND TRUTH
# ============================================================

patient_path = DATA_DIR / f"{PATIENT_ID}.npz"

with np.load(patient_path) as data:

    image = data["image"].astype(np.float32)
    ground_truth = data["label"].astype(np.uint8)

print("MRI shape:", image.shape)
print("Ground truth shape:", ground_truth.shape)


# ============================================================
# 4. FULL VOLUME INFERENCE
# ============================================================

input_tensor = torch.from_numpy(image).unsqueeze(0)

print("\nRunning sliding-window inference...")

with torch.inference_mode():

    logits = sliding_window_inference(
        inputs=input_tensor,
        roi_size=ROI_SIZE,
        sw_batch_size=1,
        predictor=model,
        overlap=OVERLAP,
        sw_device=DEVICE,
        device="cpu"
    )

print("Inference completed.")


# ============================================================
# 5. SOFTMAX PROBABILITIES
# ============================================================

probabilities = torch.softmax(logits, dim=1)

# Remove batch dimension.
probabilities = probabilities.squeeze(0).numpy()

print("Probability shape:", probabilities.shape)


# ============================================================
# 6. PREDICTIVE ENTROPY
# ============================================================

# H(x) = - sum(p * log(p))

entropy = -np.sum(
    probabilities * np.log(probabilities + EPSILON),
    axis=0
)

# Maximum entropy for four classes is log(4).
maximum_entropy = np.log(4)

# Normalize entropy to [0, 1].
normalized_entropy = entropy / maximum_entropy

print("\nEntropy calculated.")

print("Minimum entropy:", normalized_entropy.min())
print("Maximum entropy:", normalized_entropy.max())
print("Mean entropy:", normalized_entropy.mean())


# ============================================================
# 7. PREDICTED SEGMENTATION
# ============================================================

prediction = np.argmax(
    probabilities,
    axis=0
).astype(np.uint8)

print("Prediction shape:", prediction.shape)
print("Predicted labels:", np.unique(prediction))


# ============================================================
# 8. SEGMENTATION ERROR MAP
# ============================================================

error_map = (prediction != ground_truth).astype(np.uint8)

total_voxels = error_map.size
incorrect_voxels = np.count_nonzero(error_map)

error_percentage = (
    incorrect_voxels / total_voxels
) * 100

print("\nSegmentation error analysis")

print("Total voxels:", total_voxels)
print("Incorrect voxels:", incorrect_voxels)
print("Voxel error percentage:", round(error_percentage, 4), "%")


# ============================================================
# 9. REGION-WISE DICE
# ============================================================

regions = {
    "WT": [1, 2, 3],
    "TC": [1, 3],
    "ET": [3]
}


def calculate_dice(pred, target, labels):

    pred_mask = np.isin(pred, labels)
    target_mask = np.isin(target, labels)

    intersection = np.logical_and(
        pred_mask, target_mask
    ).sum()

    denominator = pred_mask.sum() + target_mask.sum()

    if denominator == 0:
        return float("nan")

    return (2.0 * intersection) / denominator


print("\nREGION-WISE DICE")

for name, labels in regions.items():

    dice = calculate_dice(
        prediction,
        ground_truth,
        labels
    )

    print(f"{name}: {dice:.4f}")


# ============================================================
# 10. ENTROPY STATISTICS
# ============================================================

# Calculate uncertainty separately for correct and incorrect
# voxels, excluding background ground-truth voxels from this
# particular tumour-focused comparison.

tumour_mask = ground_truth > 0

correct_tumour = tumour_mask & (error_map == 0)
incorrect_tumour = tumour_mask & (error_map == 1)

print("\nTUMOUR VOXEL UNCERTAINTY")

if np.any(correct_tumour):
    print(
        "Mean entropy - Correct tumour voxels:",
        normalized_entropy[correct_tumour].mean()
    )

if np.any(incorrect_tumour):
    print(
        "Mean entropy - Incorrect tumour voxels:",
        normalized_entropy[incorrect_tumour].mean()
    )


# ============================================================
# 11. SELECT MOST INFORMATIVE AXIAL SLICE
# ============================================================

tumour_per_slice = np.count_nonzero(
    ground_truth > 0,
    axis=(0, 1)
)

slice_index = int(np.argmax(tumour_per_slice))

print("\nSelected axial slice:", slice_index)


flair_slice = image[0, :, :, slice_index]

gt_slice = ground_truth[:, :, slice_index]

pred_slice = prediction[:, :, slice_index]

entropy_slice = normalized_entropy[:, :, slice_index]

error_slice = error_map[:, :, slice_index]


# ============================================================
# 12. GENERATE VISUALIZATIONS
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

fig.suptitle(
    f"Predictive Entropy Analysis - {PATIENT_ID}\n"
    f"Axial Slice {slice_index}",
    fontsize=16
)

axes[0, 0].imshow(flair_slice, cmap="gray")
axes[0, 0].set_title("Original FLAIR MRI")

axes[0, 1].imshow(
    gt_slice,
    cmap="nipy_spectral",
    vmin=0,
    vmax=3
)
axes[0, 1].set_title("Ground Truth")

axes[0, 2].imshow(
    pred_slice,
    cmap="nipy_spectral",
    vmin=0,
    vmax=3
)
axes[0, 2].set_title("Predicted Segmentation")

im = axes[1, 0].imshow(
    entropy_slice,
    cmap="hot",
    vmin=0,
    vmax=1
)
axes[1, 0].set_title("Normalized Predictive Entropy")
plt.colorbar(im, ax=axes[1, 0], fraction=0.046)

axes[1, 1].imshow(flair_slice, cmap="gray")
im2 = axes[1, 1].imshow(
    entropy_slice,
    cmap="hot",
    alpha=0.65,
    vmin=0,
    vmax=1
)
axes[1, 1].set_title("Uncertainty Overlay")
plt.colorbar(im2, ax=axes[1, 1], fraction=0.046)

axes[1, 2].imshow(
    error_slice,
    cmap="Reds",
    vmin=0,
    vmax=1
)
axes[1, 2].set_title("Segmentation Error Map")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = OUTPUT_DIR / f"{PATIENT_ID}_entropy.png"

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. SAVE NUMERICAL RESULTS
# ============================================================

results_path = OUTPUT_DIR / f"{PATIENT_ID}_entropy_data.npz"

np.savez_compressed(
    results_path,
    entropy=normalized_entropy.astype(np.float32),
    prediction=prediction,
    ground_truth=ground_truth,
    error_map=error_map,
    slice_index=slice_index
)

print("\n" + "=" * 60)
print("UNCERTAINTY ANALYSIS COMPLETED")
print("=" * 60)

print("Figure:", figure_path)
print("Numerical results:", results_path)