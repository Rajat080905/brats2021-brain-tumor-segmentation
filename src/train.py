import os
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


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_DIR = Path("Processed_BraTS/patients")
SPLIT_FILE = Path("Processed_BraTS/dataset_splits.csv")

OUTPUT_DIR = Path("Training_Results")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)

PATCH_SIZE = 96
BATCH_SIZE = 1

PATCHES_PER_PATIENT = 8

EPOCHS = 30
LEARNING_RATE = 0.0001

NUM_WORKERS = 0

PATIENCE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Validation configuration
SW_BATCH_SIZE = 1
SW_OVERLAP = 0.5


# =====================================================
# 2. GPU INFORMATION
# =====================================================

print("=" * 65)
print("BRATS 3D U-NET TRAINING")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE.type == "cuda":

    print("GPU:", torch.cuda.get_device_name(0))

    total_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    )

    print(f"Total VRAM: {total_memory:.2f} GB")


# =====================================================
# 3. LOAD DATASET
# =====================================================

from brats_dataset import BraTSDataset


print("\nLoading training dataset...")

train_dataset = BraTSDataset(
    split="train",
    patches_per_patient=PATCHES_PER_PATIENT,
    patch_size=PATCH_SIZE
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

# Read validation patient IDs
split_df = pd.read_csv(SPLIT_FILE)

validation_ids = split_df.loc[
    split_df["split"] == "validation",
    "patient_id"
].tolist()

print("\nTraining patients:", len(train_dataset.patient_ids))
print("Validation patients:", len(validation_ids))

print("Training patches per epoch:", len(train_dataset))


# =====================================================
# 4. CREATE ORIGINAL MONAI 3D U-NET
# =====================================================

print("\nCreating MONAI 3D U-Net...")

model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2
).to(DEVICE)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("Model parameters:", f"{parameters:,}")


# =====================================================
# 5. LOSS AND OPTIMIZER
# =====================================================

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


# =====================================================
# 6. DICE METRIC FUNCTION
# =====================================================

def calculate_dice(prediction, target):

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(
        prediction,
        target
    ).sum()

    pred_sum = prediction.sum()
    target_sum = target.sum()

    # Both empty: exclude this case from the mean
    if pred_sum == 0 and target_sum == 0:
        return np.nan

    dice = (
        2.0 * intersection + 1e-5
    ) / (
        pred_sum + target_sum + 1e-5
    )

    return float(dice)


def calculate_brats_metrics(prediction, target):

    # Whole Tumour: labels 1, 2, 3
    wt_pred = prediction > 0
    wt_target = target > 0

    # Tumour Core: labels 1, 3
    tc_pred = np.isin(prediction, [1, 3])
    tc_target = np.isin(target, [1, 3])

    # Enhancing Tumour: label 3
    et_pred = prediction == 3
    et_target = target == 3

    return {
        "WT": calculate_dice(wt_pred, wt_target),
        "TC": calculate_dice(tc_pred, tc_target),
        "ET": calculate_dice(et_pred, et_target)
    }


# =====================================================
# 7. FULL-VOLUME VALIDATION
# =====================================================

def validate_model():

    model.eval()

    patient_metrics = []

    print("\nRunning full-volume validation...")

    with torch.no_grad():

        for patient_id in validation_ids:

            file_path = DATA_DIR / f"{patient_id}.npz"

            with np.load(file_path) as data:

                image = data["image"].astype(np.float32)
                label = data["label"].astype(np.uint8)

            # Shape: (1, 4, 240, 240, 155)
            image_tensor = torch.from_numpy(
                np.ascontiguousarray(image)
            ).unsqueeze(0)

            # Sliding-window inference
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

            metrics = calculate_brats_metrics(
                prediction,
                label
            )

            patient_metrics.append(metrics)

            print(
                f"{patient_id} | "
                f"WT: {metrics['WT']:.4f} | "
                f"TC: {metrics['TC']:.4f} | "
                f"ET: {metrics['ET']:.4f}"
            )

            del image_tensor, prediction_logits

    mean_wt = np.nanmean([
        m["WT"] for m in patient_metrics
    ])

    mean_tc = np.nanmean([
        m["TC"] for m in patient_metrics
    ])

    mean_et = np.nanmean([
        m["ET"] for m in patient_metrics
    ])

    mean_dice = np.nanmean([
        mean_wt,
        mean_tc,
        mean_et
    ])

    print("\nVALIDATION RESULTS")

    print(f"Mean WT Dice: {mean_wt:.4f}")
    print(f"Mean TC Dice: {mean_tc:.4f}")
    print(f"Mean ET Dice: {mean_et:.4f}")
    print(f"Mean Dice:    {mean_dice:.4f}")

    return mean_dice, mean_wt, mean_tc, mean_et


# =====================================================
# 8. TRAINING HISTORY
# =====================================================

history_file = OUTPUT_DIR / "training_history.csv"

with open(history_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "training_loss",
        "validation_dice",
        "WT_dice",
        "TC_dice",
        "ET_dice",
        "epoch_time_seconds"
    ])


# =====================================================
# 9. TRAINING LOOP
# =====================================================

best_dice = -1.0
epochs_without_improvement = 0

print("\nStarting training...")

for epoch in range(EPOCHS):

    epoch_start = time.time()

    model.train()

    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.unsqueeze(1).to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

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

    # =================================================
    # VALIDATION
    # =================================================

    val_dice, wt, tc, et = validate_model()

    epoch_time = time.time() - epoch_start

    print("\n" + "=" * 65)

    print(f"Epoch: {epoch+1}/{EPOCHS}")
    print(f"Training Loss: {epoch_loss:.4f}")
    print(f"Validation Dice: {val_dice:.4f}")
    print(f"Epoch Time: {epoch_time:.2f} seconds")

    if DEVICE.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**3
        )

        print(f"Peak GPU Memory: {peak_memory:.2f} GB")

        torch.cuda.reset_peak_memory_stats()

    print("=" * 65)

    # =================================================
    # SAVE HISTORY
    # =================================================

    with open(history_file, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            epoch + 1,
            epoch_loss,
            val_dice,
            wt,
            tc,
            et,
            epoch_time
        ])

    # =================================================
    # SAVE LATEST CHECKPOINT
    # =================================================

    latest_checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "validation_dice": val_dice,
        "best_dice": best_dice
    }

    torch.save(
        latest_checkpoint,
        CHECKPOINT_DIR / "latest_model.pth"
    )

    # =================================================
    # SAVE BEST MODEL
    # =================================================

    if np.isfinite(val_dice) and val_dice > best_dice:

        best_dice = val_dice

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "best_model.pth"
        )

        print("\nNew best model saved!")

    else:

        epochs_without_improvement += 1

    # =================================================
    # EARLY STOPPING
    # =================================================

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


# =====================================================
# 10. TRAINING COMPLETE
# =====================================================

print("\n" + "=" * 65)

print("TRAINING COMPLETED")

print("Best validation Dice:", best_dice)

print("Training history:", history_file)

print(
    "Best model:",
    CHECKPOINT_DIR / "best_model.pth"
)

print(
    "Latest model:",
    CHECKPOINT_DIR / "latest_model.pth"
)

print("=" * 65)