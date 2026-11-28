import os
import csv
import time
import sys
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference

# --------------------------------------------------
# PATHS
# --------------------------------------------------


REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent

os.chdir(PROJECT_DIR)

sys.path.insert(0, str(REPO_DIR / "src"))

from brats_dataset import BraTSDataset

DATA_DIR = PROJECT_DIR / "Processed_BraTS" / "patients"
SPLIT_FILE = PROJECT_DIR / "Processed_BraTS" / "dataset_splits.csv"

OUTPUT_DIR = PROJECT_DIR / "Training_Results_Ablation_No_T1"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

EXPERIMENT = "No_T1"
MODALITY_INDICES = (0, 2, 3)  # FLAIR, T1ce, T2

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
print("Selected modalities: FLAIR, T1ce, T2")
print("Removed modality: T1")
print("=" * 65)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# DATASET
# --------------------------------------------------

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

# --------------------------------------------------
# MODEL: THREE INPUT CHANNELS
# --------------------------------------------------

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
    include_background=False,
    to_onehot_y=True,
    softmax=True,
    lambda_dice=1.0,
    lambda_ce=1.0
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)

# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_dice(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(prediction, target).sum()
    pred_sum = prediction.sum()
    target_sum = target.sum()

    if pred_sum == 0 and target_sum == 0:
        return np.nan

    return float(
        (2.0 * intersection + 1e-5) /
        (pred_sum + target_sum + 1e-5)
    )


def calculate_brats_metrics(prediction, target):
    return {
        "WT": calculate_dice(prediction > 0, target > 0),
        "TC": calculate_dice(
            np.isin(prediction, [1, 3]),
            np.isin(target, [1, 3])
        ),
        "ET": calculate_dice(prediction == 3, target == 3)
    }


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_model():
    model.eval()
    patient_metrics = []

    print("\nRunning full-volume validation...")

    with torch.no_grad():
        for patient_id in validation_ids:

            file_path = DATA_DIR / f"{patient_id}.npz"

            with np.load(file_path) as data:
                image = data["image"].astype(np.float32)
                image = image[list(MODALITY_INDICES), ...]
                label = data["label"].astype(np.uint8)

            image_tensor = torch.from_numpy(
                np.ascontiguousarray(image)
            ).unsqueeze(0)

            def predictor(patch):
                with torch.amp.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=(DEVICE.type == "cuda")
                ):
                    return model(patch)

            prediction_logits = sliding_window_inference(
                inputs=image_tensor,
                roi_size=(PATCH_SIZE, PATCH_SIZE, PATCH_SIZE),
                sw_batch_size=SW_BATCH_SIZE,
                predictor=predictor,
                overlap=SW_OVERLAP,
                sw_device=DEVICE,
                device="cpu"
            )

            prediction = torch.argmax(
                prediction_logits,
                dim=1
            )[0].numpy().astype(np.uint8)

            metrics = calculate_brats_metrics(prediction, label)
            patient_metrics.append(metrics)

            print(
                f"{patient_id} | "
                f"WT: {metrics['WT']:.4f} | "
                f"TC: {metrics['TC']:.4f} | "
                f"ET: {metrics['ET']:.4f}"
            )

            del image_tensor, prediction_logits

    mean_wt = np.nanmean([m["WT"] for m in patient_metrics])
    mean_tc = np.nanmean([m["TC"] for m in patient_metrics])
    mean_et = np.nanmean([m["ET"] for m in patient_metrics])
    mean_dice = np.nanmean([mean_wt, mean_tc, mean_et])

    print("\nVALIDATION RESULTS")
    print(f"Mean WT Dice: {mean_wt:.4f}")
    print(f"Mean TC Dice: {mean_tc:.4f}")
    print(f"Mean ET Dice: {mean_et:.4f}")
    print(f"Mean Dice:    {mean_dice:.4f}")

    return mean_dice, mean_wt, mean_tc, mean_et


# --------------------------------------------------
# TRAINING HISTORY
# --------------------------------------------------

history_file = OUTPUT_DIR / "training_history.csv"

with open(history_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "epoch", "training_loss", "validation_dice",
        "WT_dice", "TC_dice", "ET_dice",
        "epoch_time_seconds"
    ])

# --------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------

best_dice = -1.0
epochs_without_improvement = 0

print("\nStarting ablation training...")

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

        if (batch_idx + 1) % 25 == 0:
            print(
                f"Epoch [{epoch+1}/{EPOCHS}] "
                f"Batch [{batch_idx+1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / len(train_loader)

    val_dice, wt, tc, et = validate_model()
    epoch_time = time.time() - epoch_start

    print("\n" + "=" * 65)
    print(f"Epoch: {epoch+1}/{EPOCHS}")
    print(f"Training Loss: {epoch_loss:.4f}")
    print(f"Validation Dice: {val_dice:.4f}")
    print(f"Epoch Time: {epoch_time:.2f} seconds")
    print("=" * 65)

    with open(history_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1, epoch_loss, val_dice,
            wt, tc, et, epoch_time
        ])

    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_dice": val_dice,
            "experiment": EXPERIMENT,
            "modalities": ["FLAIR", "T1ce", "T2"]
        },
        CHECKPOINT_DIR / "latest_model.pth"
    )

    if np.isfinite(val_dice) and val_dice > best_dice:
        best_dice = val_dice
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "best_model.pth"
        )

        print("\nNew best ablation model saved!")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

print("\n" + "=" * 65)
print("ABLATION TRAINING COMPLETED")
print("Best validation Dice:", best_dice)
print("Training history:", history_file)
print("Best checkpoint:", CHECKPOINT_DIR / "best_model.pth")
print("=" * 65)
