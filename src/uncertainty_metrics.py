import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference
from sklearn.metrics import roc_auc_score


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(BASE_DIR, "Processed_BraTS", "patients")
SPLIT_FILE = os.path.join(
    BASE_DIR, "Processed_BraTS", "dataset_splits.csv"
)

CHECKPOINT = os.path.join(
    BASE_DIR, "Training_Results", "checkpoints", "best_model.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "Training_Results", "uncertainty_metrics"
)

ROI_SIZE = (96, 96, 96)
OVERLAP = 0.5
TOP_PERCENT = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 60)
print("UNCERTAINTY ERROR-DETECTION EVALUATION")
print("=" * 60)
print("Device:", DEVICE)
print("Seed:", SEED)


# ============================================================
# MODEL
# ============================================================

def create_model():

    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2
    )

    return model


model = create_model().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.eval()

print("Best checkpoint loaded successfully.")


# ============================================================
# LOAD VALIDATION PATIENTS
# ============================================================

df = pd.read_csv(SPLIT_FILE)

print("\nSplit file columns:", list(df.columns))

if "patient_id" not in df.columns:
    raise ValueError(
        "Could not find 'patient_id' column in dataset_splits.csv"
    )

if "split" not in df.columns:
    raise ValueError(
        "Could not find 'split' column in dataset_splits.csv"
    )

validation_df = df[
    df["split"].astype(str).str.lower().isin(
        ["val", "valid", "validation"]
    )
]

patient_ids = validation_df["patient_id"].astype(str).tolist()

if len(patient_ids) == 0:
    raise ValueError("No validation patients found.")

print("\nValidation patients:", len(patient_ids))
print(patient_ids)


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calculate_metrics(entropy, error_mask, region_mask):

    scores = entropy[region_mask].flatten()
    errors = error_mask[region_mask].flatten().astype(np.uint8)

    total_voxels = len(errors)
    total_errors = int(errors.sum())

    if total_voxels == 0:
        return np.nan, np.nan, 0, 0

    if len(np.unique(errors)) < 2:
        auroc = np.nan
    else:
        auroc = roc_auc_score(errors, scores)

    # Select highest-entropy 10% of voxels
    k = max(1, int(np.ceil(total_voxels * TOP_PERCENT / 100)))

    top_indices = np.argpartition(scores, -k)[-k:]

    captured_errors = int(errors[top_indices].sum())

    if total_errors == 0:
        capture = np.nan
    else:
        capture = captured_errors / total_errors

    return auroc, capture, total_voxels, total_errors


# ============================================================
# INFERENCE AND EVALUATION
# ============================================================

results = []

for index, patient_id in enumerate(patient_ids, start=1):

    print("\n" + "=" * 60)
    print(f"Patient {index}/{len(patient_ids)}: {patient_id}")
    print("=" * 60)

    patient_file = os.path.join(
        DATA_DIR, patient_id + ".npz"
    )

    if not os.path.exists(patient_file):
        print("WARNING: Patient file missing. Skipping.")
        continue

    data = np.load(patient_file)

    image = data["image"].astype(np.float32)
    ground_truth = data["label"].astype(np.uint8)

    # Shape: (1, 4, 240, 240, 155)
    image_tensor = torch.from_numpy(image).unsqueeze(0).to(DEVICE)

    # --------------------------------------------------------
    # Sliding-window inference
    # --------------------------------------------------------

    with torch.inference_mode():

        logits = sliding_window_inference(
            inputs=image_tensor,
            roi_size=ROI_SIZE,
            sw_batch_size=1,
            predictor=model,
            overlap=OVERLAP,
            sw_device=DEVICE,
            device="cpu"
        )

        probabilities = torch.softmax(logits, dim=1)

    probabilities = probabilities[0].numpy()

    # --------------------------------------------------------
    # Predictive entropy
    # --------------------------------------------------------

    epsilon = 1e-8

    entropy = -np.sum(
        probabilities * np.log(probabilities + epsilon),
        axis=0
    )

    # Normalize entropy to [0, 1]
    entropy = entropy / np.log(4)

    prediction = np.argmax(probabilities, axis=0).astype(np.uint8)

    # --------------------------------------------------------
    # Error mask
    # --------------------------------------------------------

    error_mask = prediction != ground_truth

    # --------------------------------------------------------
    # Evaluation regions
    # --------------------------------------------------------

    # Region 1: Entire MRI volume
    full_volume_mask = np.ones_like(ground_truth, dtype=bool)

    # Region 2: Ground-truth tumour OR predicted tumour
    tumour_roi_mask = (
        (ground_truth > 0) | (prediction > 0)
    )

    # --------------------------------------------------------
    # Full-volume metrics
    # --------------------------------------------------------

    full_auc, full_capture, full_voxels, full_errors = (
        calculate_metrics(
            entropy,
            error_mask,
            full_volume_mask
        )
    )

    # --------------------------------------------------------
    # Tumour ROI metrics
    # --------------------------------------------------------

    roi_auc, roi_capture, roi_voxels, roi_errors = (
        calculate_metrics(
            entropy,
            error_mask,
            tumour_roi_mask
        )
    )

    # --------------------------------------------------------
    # Print patient results
    # --------------------------------------------------------

    print(f"Full-volume voxels: {full_voxels:,}")
    print(f"Full-volume errors: {full_errors:,}")
    print(f"Full-volume AUROC: {full_auc:.4f}")
    print(f"Full-volume Top-10% capture: {full_capture:.4f}")

    print(f"\nTumour ROI voxels: {roi_voxels:,}")
    print(f"Tumour ROI errors: {roi_errors:,}")
    print(f"Tumour ROI AUROC: {roi_auc:.4f}")
    print(f"Tumour ROI Top-10% capture: {roi_capture:.4f}")

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results.append({

        "patient_id": patient_id,

        "full_volume_voxels": full_voxels,
        "full_volume_errors": full_errors,
        "full_volume_AUROC": full_auc,
        "full_volume_top10_capture": full_capture,

        "tumour_roi_voxels": roi_voxels,
        "tumour_roi_errors": roi_errors,
        "tumour_roi_AUROC": roi_auc,
        "tumour_roi_top10_capture": roi_capture

    })

    del image_tensor, logits, probabilities

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# SAVE PER-PATIENT RESULTS
# ============================================================

results_df = pd.DataFrame(results)

csv_path = os.path.join(
    OUTPUT_DIR, "per_patient_uncertainty_metrics.csv"
)

results_df.to_csv(csv_path, index=False)

print("\nPer-patient results saved:", csv_path)


# ============================================================
# AGGREGATE RESULTS
# ============================================================

metric_columns = [
    "full_volume_AUROC",
    "full_volume_top10_capture",
    "tumour_roi_AUROC",
    "tumour_roi_top10_capture"
]

summary = []

for metric in metric_columns:

    values = results_df[metric].dropna()

    summary.append({

        "metric": metric,
        "mean": values.mean(),
        "std": values.std(ddof=1) if len(values) > 1 else np.nan,
        "patients_evaluated": len(values)

    })

summary_df = pd.DataFrame(summary)

summary_path = os.path.join(
    OUTPUT_DIR, "aggregate_uncertainty_metrics.csv"
)

summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 60)
print("AGGREGATE RESULTS")
print("=" * 60)

print(summary_df.to_string(index=False))


# ============================================================
# COMPARISON PLOT
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# AUROC comparison
axes[0].boxplot(
    [
        results_df["full_volume_AUROC"].dropna(),
        results_df["tumour_roi_AUROC"].dropna()
    ],
    tick_labels=["Full Volume", "Tumour ROI"]
)

axes[0].set_title("Error Detection AUROC")
axes[0].set_ylabel("AUROC")
axes[0].set_ylim(0, 1)
axes[0].grid(axis="y", alpha=0.3)


# Top-10% capture comparison
axes[1].boxplot(
    [
        results_df["full_volume_top10_capture"].dropna(),
        results_df["tumour_roi_top10_capture"].dropna()
    ],
    tick_labels=["Full Volume", "Tumour ROI"]
)

axes[1].set_title("Top-10% Error Capture")
axes[1].set_ylabel("Error Capture")
axes[1].set_ylim(0, 1)
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR, "uncertainty_metrics_comparison.png"
)

plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nComparison plot saved:", plot_path)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print("Output directory:", OUTPUT_DIR)
print("1. Per-patient CSV")
print("2. Aggregate metrics CSV")
print("3. Comparison plot")