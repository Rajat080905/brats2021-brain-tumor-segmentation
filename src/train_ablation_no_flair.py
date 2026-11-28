import os
import sys
import csv
import time
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference

# ============================================================
# PATHS
# ============================================================

REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent

os.chdir(PROJECT_DIR)

sys.path.insert(0, str(REPO_DIR / "src"))

from brats_dataset import BraTSDataset

DATA_DIR = PROJECT_DIR / "Processed_BraTS" / "patients"
SPLIT_FILE = PROJECT_DIR / "Processed_BraTS" / "dataset_splits.csv"

EXPERIMENT = "No_FLAIR"

OUTPUT_DIR = PROJECT_DIR / "Training_Results_Ablation_No_FLAIR"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

# 0 = FLAIR, 1 = T1, 2 = T1ce, 3 = T2
MODALITY_INDICES = (1, 2, 3)

PATCH_SIZE = 96
BATCH_SIZE = 1
PATCHES_PER_PATIENT = 8

EPOCHS = 30
LEARNING_RATE = 0.0001
PATIENCE = 8

NUM_WORKERS = 0
SW_BATCH_SIZE = 1
SW_OVERLAP = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("BRATS MODALITY ABLATION:", EXPERIMENT)
print("Selected modalities: T1, T1ce, T2")
print("Removed modality: FLAIR")
print("=" * 65)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")

# ============================================================
# DATASET
# ============================================================

if not DATA_DIR.exists():
    raise FileNotFoundError(DATA_DIR)

if not SPLIT_FILE.exists():
    raise FileNotFoundError(SPLIT_FILE)

train_dataset = BraTSDataset(
    split="train",
    patches_per_patient=PATCHES_PER_PATIENT,
    patch_size=PATCH_SIZE,
    modality_indices=MODALITY_INDICES
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

split_df = pd.read_csv(SPLIT_FILE)

validation_ids = split_df.loc[
    split_df["split"] == "validation",
    "patient_id"
].tolist()

print("Training patients:", len(train_dataset.patient_ids))
print("Validation patients:", len(validation_ids))
print("Training patches per epoch:", len(train_dataset))

# ============================================================
# MODEL
# ============================================================

model = UNet(
    spatial_dims=3,
    in_channels=3,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2
).to(DEVICE)

parameters = sum(p.numel() for p in model.parameters())
print("Model parameters:", f"{parameters:,}")

criterion = DiceCELoss(
    to_onehot_y=True,
    softmax=True
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scaler = torch.cuda.amp.GradScaler(
    enabled=(DEVICE.type == "cuda")
)

# ============================================================
# DICE METRICS
# ============================================================

def calculate_dice(prediction, target):
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)

    intersection = np.logical_and(prediction, target).sum()

    denominator = prediction.sum() + target.sum()

    return float(
        (2.0 * intersection + 1e-5)
        / (denominator + 1e-5)
    )


def calculate_region_metrics(prediction, target):
    wt = calculate_dice(prediction > 0, target > 0)

    pred_tc = (prediction == 1) | (prediction == 3)
    gt_tc = (target == 1) | (target == 3)

    tc = calculate_dice(pred_tc, gt_tc)

    et = calculate_dice(prediction == 3, target == 3)

    return wt, tc, et

# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate_model():
    model.eval()

    patient_wt = []
    patient_tc = []
    patient_et = []

    for patient_id in validation_ids:
        file_path = DATA_DIR / f"{patient_id}.npz"

        with np.load(file_path) as data:
            image = data["image"].astype(np.float32)
            label = data["label"].astype(np.uint8)

        image = image[list(MODALITY_INDICES), ...]

        image_tensor = torch.from_numpy(image).unsqueeze(0)

        prediction = sliding_window_inference(
            inputs=image_tensor,
            roi_size=(PATCH_SIZE, PATCH_SIZE, PATCH_SIZE),
            sw_batch_size=SW_BATCH_SIZE,
            predictor=model,
            overlap=SW_OVERLAP,
            sw_device=DEVICE,
            device=torch.device("cpu")
        )

        prediction = torch.argmax(
            prediction,
            dim=1
        ).squeeze(0).numpy()

        wt, tc, et = calculate_region_metrics(prediction, label)

        patient_wt.append(wt)
        patient_tc.append(tc)
        patient_et.append(et)

        print(
            f"  {patient_id}: "
            f"WT={wt:.4f} TC={tc:.4f} ET={et:.4f}"
        )

    mean_wt = float(np.mean(patient_wt))
    mean_tc = float(np.mean(patient_tc))
    mean_et = float(np.mean(patient_et))

    mean_dice = float(np.mean([mean_wt, mean_tc, mean_et]))

    return mean_dice, mean_wt, mean_tc, mean_et

# ============================================================
# TRAINING HISTORY
# ============================================================

history_file = OUTPUT_DIR / "training_history.csv"

fieldnames = [
    "epoch",
    "training_loss",
    "validation_dice",
    "WT_dice",
    "TC_dice",
    "ET_dice",
    "epoch_time_seconds"
]

with open(history_file, "w", newline="") as f:
    csv.DictWriter(f, fieldnames=fieldnames).writeheader()

best_validation_dice = -1.0
best_epoch = 0
epochs_without_improvement = 0

# ============================================================
# TRAINING LOOP
# ============================================================

print("\nStarting training...")
print("=" * 65)

for epoch in range(EPOCHS):
    epoch_start = time.time()

    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.unsqueeze(1).to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print("Training loss:", f"{average_loss:.6f}")
    print("\nValidation:")

    validation_dice, wt_dice, tc_dice, et_dice = validate_model()

    epoch_time = time.time() - epoch_start

    print("\nValidation summary:")
    print("WT Dice:", f"{wt_dice:.6f}")
    print("TC Dice:", f"{tc_dice:.6f}")
    print("ET Dice:", f"{et_dice:.6f}")
    print("Mean Dice:", f"{validation_dice:.6f}")
    print("Epoch time:", f"{epoch_time:.2f}", "seconds")

    with open(history_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow({
            "epoch": epoch + 1,
            "training_loss": average_loss,
            "validation_dice": validation_dice,
            "WT_dice": wt_dice,
            "TC_dice": tc_dice,
            "ET_dice": et_dice,
            "epoch_time_seconds": epoch_time
        })

    torch.save(
        model.state_dict(),
        CHECKPOINT_DIR / "latest_model.pth"
    )

    if validation_dice > best_validation_dice:
        best_validation_dice = validation_dice
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "best_model.pth"
        )

        print("\nNew best model saved!")

    else:
        epochs_without_improvement += 1
        print(
            "No improvement:",
            epochs_without_improvement,
            "/",
            PATIENCE
        )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

    print("=" * 65)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("ABLATION TRAINING COMPLETED")
print("=" * 65)
print("Experiment:", EXPERIMENT)
print("Removed modality: FLAIR")
print("Best epoch:", best_epoch)
print("Best validation Dice:", f"{best_validation_dice:.6f}")
print("Best checkpoint:", CHECKPOINT_DIR / "best_model.pth")
print("Training history:", history_file)
print("=" * 65)
