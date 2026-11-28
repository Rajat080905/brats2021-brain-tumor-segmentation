
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = Path("Processed_BraTS/patients")
SPLIT_FILE = Path("Processed_BraTS/dataset_splits.csv")

PATCH_SIZE = 96

# Probability of sampling a patch containing tumour
TUMOUR_PROBABILITY = 0.75


# ==========================================
# PATIENT DATASET
# ==========================================

class BraTSDataset(Dataset):

    def __init__(
        self,
        split="train",
        patches_per_patient=10,
        patch_size=96,
        modality_indices=(0, 1, 2, 3)
    ):

        self.split = split
        self.patch_size = patch_size
        self.patches_per_patient = patches_per_patient
        self.modality_indices = list(modality_indices)

        if not self.modality_indices:
            raise ValueError("At least one MRI modality must be selected")

        if any(i not in [0, 1, 2, 3] for i in self.modality_indices):
            raise ValueError("Invalid MRI modality index")

        # Read patient split information
        split_df = pd.read_csv(SPLIT_FILE)

        self.patient_ids = split_df.loc[
            split_df["split"] == split,
            "patient_id"
        ].tolist()

        if len(self.patient_ids) == 0:
            raise ValueError(
                f"No patients found for split: {split}"
            )

        self.patient_files = [
            DATA_DIR / f"{patient_id}.npz"
            for patient_id in self.patient_ids
        ]

        # Verify files exist
        for file in self.patient_files:
            if not file.exists():
                raise FileNotFoundError(file)

        print(f"\nLoaded {split} dataset")
        print("Patients:", len(self.patient_ids))
        print("Patches per patient:", patches_per_patient)
        print(
            "Total patches per epoch:",
            len(self.patient_ids) * patches_per_patient
        )

    def __len__(self):

        return len(self.patient_files) * self.patches_per_patient

    def __getitem__(self, index):

        patient_index = index // self.patches_per_patient

        file_path = self.patient_files[patient_index]

        # Load patient data
        with np.load(file_path) as data:

            image = data["image"].astype(np.float32)
            image = image[self.modality_indices, ...]
            label = data["label"].astype(np.uint8)

        # ==================================
        # SELECT PATCH LOCATION
        # ==================================

        ps = self.patch_size

        max_x = image.shape[1] - ps
        max_y = image.shape[2] - ps
        max_z = image.shape[3] - ps

        if max_x < 0 or max_y < 0 or max_z < 0:
            raise ValueError("Patch exceeds volume dimensions")

        # Try to select tumour-containing patch
        tumour_voxels = np.argwhere(label > 0)

        use_tumour = (
            len(tumour_voxels) > 0
            and np.random.random() < TUMOUR_PROBABILITY
        )

        if use_tumour:

            # Pick a random tumour voxel
            voxel = tumour_voxels[
                np.random.randint(len(tumour_voxels))
            ]

            cx, cy, cz = voxel

            x = np.clip(
                cx - ps // 2,
                0,
                max_x
            )

            y = np.clip(
                cy - ps // 2,
                0,
                max_y
            )

            z = np.clip(
                cz - ps // 2,
                0,
                max_z
            )

        else:

            # Random background/general patch
            x = np.random.randint(0, max_x + 1)
            y = np.random.randint(0, max_y + 1)
            z = np.random.randint(0, max_z + 1)

        # ==================================
        # EXTRACT PATCH
        # ==================================

        image_patch = image[
            :,
            x:x + ps,
            y:y + ps,
            z:z + ps
        ]

        label_patch = label[
            x:x + ps,
            y:y + ps,
            z:z + ps
        ]

        # ==================================
        # CONVERT TO TENSORS
        # ==================================

        image_patch = torch.from_numpy(
            np.ascontiguousarray(image_patch)
        ).float()

        label_patch = torch.from_numpy(
            np.ascontiguousarray(label_patch)
        ).long()

        return image_patch, label_patch


# ==========================================
# QUICK TEST
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("BRATS DATA LOADER TEST")
    print("=" * 55)

    train_dataset = BraTSDataset(
        split="train",
        patches_per_patient=2,
        patch_size=PATCH_SIZE
    )

    validation_dataset = BraTSDataset(
        split="validation",
        patches_per_patient=2,
        patch_size=PATCH_SIZE
    )

    print("\nTesting training patch...")

    image, label = train_dataset[0]

    print("Image shape:", tuple(image.shape))
    print("Label shape:", tuple(label.shape))

    print("Image dtype:", image.dtype)
    print("Label dtype:", label.dtype)

    print("Segmentation classes:", torch.unique(label).tolist())

    print(
        "Tumour voxels:",
        int((label > 0).sum())
    )

    print("\nTesting validation patch...")

    val_image, val_label = validation_dataset[0]

    print("Validation image shape:", tuple(val_image.shape))
    print("Validation label shape:", tuple(val_label.shape))

    print("\nDATA LOADER TEST COMPLETED")
