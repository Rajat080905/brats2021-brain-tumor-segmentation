import os
import random
import numpy as np
import pandas as pd
import torch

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
    BASE_DIR, "Training_Results",
    "checkpoints", "best_model.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "Training_Results", "final_test_results"
)

ROI_SIZE = (96, 96, 96)
OVERLAP = 0.5
TOP_PERCENT = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 65)
print("FINAL HELD-OUT TEST EVALUATION")
print("=" * 65)

print("Device:", DEVICE)
print("Seed:", SEED)


# ============================================================
# MODEL
# ============================================================

model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2
).to(DEVICE)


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

print("\nBest checkpoint loaded successfully.")


# ============================================================
# TEST PATIENTS
# ============================================================

split_df = pd.read_csv(SPLIT_FILE)

test_df = split_df[
    split_df["split"].astype(str).str.lower() == "test"
]

test_patients = test_df["patient_id"].astype(str).tolist()

if len(test_patients) == 0:
    raise ValueError("No test patients found.")

if len(test_patients) != 7:
    raise ValueError(
        f"Expected 7 test patients, found {len(test_patients)}"
    )

print("\nTest patients:", test_patients)
print("Number of test patients:", len(test_patients))


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calculate_dice(gt, pred, region):

    gt_mask = np.isin(gt, region)
    pred_mask = np.isin(pred, region)

    intersection = np.logical_and(
        gt_mask, pred_mask
    ).sum()

    denominator = gt_mask.sum() + pred_mask.sum()

    if denominator == 0:
        return 1.0

    return (2.0 * intersection) / denominator


def calculate_uncertainty_metrics(
    entropy, error_mask, region_mask
):

    scores = entropy[region_mask].flatten()

    errors = error_mask[region_mask].flatten().astype(
        np.uint8
    )

    total_voxels = len(errors)
    total_errors = int(errors.sum())

    if total_voxels == 0:
        return np.nan, np.nan, 0, 0

    # AUROC
    if len(np.unique(errors)) < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(errors, scores)

    # Top-10% capture
    k = max(
        1,
        int(np.ceil(total_voxels * TOP_PERCENT / 100))
    )

    top_indices = np.argpartition(scores, -k)[-k:]

    captured_errors = int(errors[top_indices].sum())

    if total_errors == 0:
        capture = np.nan
    else:
        capture = captured_errors / total_errors

    return auc, capture, total_voxels, total_errors


# ============================================================
# FINAL TEST INFERENCE
# ============================================================

results = []

for index, patient_id in enumerate(
    test_patients, start=1
):

    print("\n" + "=" * 65)
    print(f"TEST PATIENT {index}/{len(test_patients)}")
    print(patient_id)
    print("=" * 65)

    patient_path = os.path.join(
        DATA_DIR, patient_id + ".npz"
    )

    if not os.path.exists(patient_path):
        raise FileNotFoundError(patient_path)

    data = np.load(patient_path)

    image = data["image"].astype(np.float32)
    gt = data["label"].astype(np.uint8)

    image_tensor = torch.from_numpy(
        image
    ).unsqueeze(0).to(DEVICE)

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

        probabilities = torch.softmax(
            logits, dim=1
        )[0].numpy()

    del image_tensor, logits

    # --------------------------------------------------------
    # Prediction and entropy
    # --------------------------------------------------------

    prediction = np.argmax(
        probabilities, axis=0
    ).astype(np.uint8)

    entropy = -np.sum(
        probabilities * np.log(probabilities + 1e-8),
        axis=0
    )

    entropy = entropy / np.log(4)

    error_mask = prediction != gt

    del probabilities

    # --------------------------------------------------------
    # Segmentation metrics
    # --------------------------------------------------------

    wt_dice = calculate_dice(
        gt, prediction, [1, 2, 3]
    )

    tc_dice = calculate_dice(
        gt, prediction, [1, 3]
    )

    et_dice = calculate_dice(
        gt, prediction, [3]
    )

    mean_dice = np.mean([
        wt_dice, tc_dice, et_dice
    ])

    # --------------------------------------------------------
    # Uncertainty metrics
    # --------------------------------------------------------

    full_mask = np.ones_like(
        gt, dtype=bool
    )

    tumour_roi = (
        (gt > 0) | (prediction > 0)
    )

    full_auc, full_capture, full_n, full_errors = (
        calculate_uncertainty_metrics(
            entropy, error_mask, full_mask
        )
    )

    roi_auc, roi_capture, roi_n, roi_errors = (
        calculate_uncertainty_metrics(
            entropy, error_mask, tumour_roi
        )
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(f"\nWT Dice: {wt_dice:.4f}")
    print(f"TC Dice: {tc_dice:.4f}")
    print(f"ET Dice: {et_dice:.4f}")
    print(f"Mean Dice: {mean_dice:.4f}")

    print(f"\nTotal voxel errors: {int(error_mask.sum()):,}")

    print(f"Full-volume AUROC: {full_auc:.4f}")
    print(f"Full-volume Top-10% capture: {full_capture:.4f}")

    print(f"Tumour ROI AUROC: {roi_auc:.4f}")
    print(f"Tumour ROI Top-10% capture: {roi_capture:.4f}")

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results.append({

        "patient_id": patient_id,

        "WT_Dice": wt_dice,
        "TC_Dice": tc_dice,
        "ET_Dice": et_dice,
        "Mean_Dice": mean_dice,

        "total_voxels": gt.size,
        "total_errors": int(error_mask.sum()),

        "full_volume_AUROC": full_auc,
        "full_volume_top10_capture": full_capture,

        "tumour_roi_voxels": roi_n,
        "tumour_roi_errors": roi_errors,
        "tumour_roi_AUROC": roi_auc,
        "tumour_roi_top10_capture": roi_capture

    })

    del entropy, prediction, error_mask, gt, image

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# SAVE PER-PATIENT RESULTS
# ============================================================

results_df = pd.DataFrame(results)

per_patient_path = os.path.join(
    OUTPUT_DIR, "test_per_patient_results.csv"
)

results_df.to_csv(
    per_patient_path, index=False
)


# ============================================================
# AGGREGATE RESULTS
# ============================================================

metrics = [
    "WT_Dice",
    "TC_Dice",
    "ET_Dice",
    "Mean_Dice",
    "full_volume_AUROC",
    "full_volume_top10_capture",
    "tumour_roi_AUROC",
    "tumour_roi_top10_capture"
]

summary = []

for metric in metrics:

    values = results_df[metric].dropna()

    summary.append({

        "metric": metric,
        "mean": values.mean(),
        "std": (
            values.std(ddof=1)
            if len(values) > 1 else np.nan
        ),
        "patients_evaluated": len(values)

    })

summary_df = pd.DataFrame(summary)

summary_path = os.path.join(
    OUTPUT_DIR, "test_aggregate_results.csv"
)

summary_df.to_csv(
    summary_path, index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

print("\nPER-PATIENT RESULTS")
print(results_df.to_string(index=False))

print("\nAGGREGATE RESULTS")
print(summary_df.to_string(index=False))

print("\nSaved files:")
print(per_patient_path)
print(summary_path)

print("\n" + "=" * 65)
print("FINAL TEST EVALUATION COMPLETED")
print("=" * 65)