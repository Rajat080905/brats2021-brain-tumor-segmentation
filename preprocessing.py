
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\rajat\OneDrive\Desktop\Computer Vision Project\BraTS-2021-main\Dataset\BraTS2021_Training_Data"
)

OUTPUT_DIR = Path("Processed_BraTS")

EXCLUDED_PATIENTS = {"BraTS2021_01017"}

RANDOM_SEED = 42

EXPECTED_PATIENTS = 49

# Consistent input-channel order
MODALITIES = ["flair", "t1", "t1ce", "t2"]

# Original BraTS labels
VALID_LABELS = {0, 1, 2, 4}

# Original label 4 becomes label 3
LABEL_MAPPING = {
    0: 0,
    1: 1,
    2: 2,
    4: 3
}

AFFINE_TOLERANCE = 1e-5


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_file(patient_dir, patient_id, suffix):

    pattern = f"{patient_id}_{suffix}.nii.gz"

    matches = list(patient_dir.glob(pattern))

    if len(matches) != 1:

        raise FileNotFoundError(
            f"Expected exactly one file: {pattern}\n"
            f"Found: {len(matches)} in {patient_dir}"
        )

    return matches[0]


def load_nifti(filepath):

    image = nib.load(str(filepath))

    if len(image.shape) != 3:

        raise ValueError(
            f"Expected 3D volume, got shape {image.shape}: {filepath}"
        )

    data = np.asarray(
        image.dataobj,
        dtype=np.float32
    )

    return data, image.affine


def normalize_volume(volume):

    """
    Z-score normalization using non-zero voxels.

    Background voxels remain zero.
    """

    volume = volume.astype(np.float32)

    mask = volume != 0

    if not np.any(mask):

        raise ValueError("MRI volume contains only zero voxels.")

    brain_voxels = volume[mask]

    mean = np.mean(brain_voxels)

    std = np.std(brain_voxels)

    if std < 1e-8:

        raise ValueError(
            "MRI volume has nearly zero intensity variance."
        )

    normalized = np.zeros_like(
        volume,
        dtype=np.float32
    )

    normalized[mask] = (
        volume[mask] - mean
    ) / std

    return normalized


def remap_segmentation(segmentation):

    """
    Convert original BraTS labels:

    0 -> 0 Background
    1 -> 1 Necrotic/non-enhancing tumour
    2 -> 2 Oedema
    4 -> 3 Enhancing tumour
    """

    unique_values = set(
        np.unique(segmentation).tolist()
    )

    invalid_values = unique_values - VALID_LABELS

    if invalid_values:

        raise ValueError(
            f"Unexpected segmentation labels: {invalid_values}"
        )

    mapped = np.zeros(
        segmentation.shape,
        dtype=np.uint8
    )

    for original, new in LABEL_MAPPING.items():

        mapped[segmentation == original] = new

    return mapped


# ============================================================
# PROCESS ONE PATIENT
# ============================================================

def process_patient(patient_dir, output_dir):

    patient_id = patient_dir.name

    print(f"\nProcessing: {patient_id}")

    modality_volumes = []

    reference_shape = None

    reference_affine = None

    # --------------------------------------------------------
    # Load and normalize four MRI modalities
    # --------------------------------------------------------

    for modality in MODALITIES:

        filepath = find_file(
            patient_dir,
            patient_id,
            modality
        )

        volume, affine = load_nifti(filepath)

        if reference_shape is None:

            reference_shape = volume.shape

            reference_affine = affine

        else:

            if volume.shape != reference_shape:

                raise ValueError(
                    f"Shape mismatch in {patient_id}: "
                    f"{modality} has shape {volume.shape}, "
                    f"expected {reference_shape}"
                )

            if not np.allclose(
                reference_affine,
                affine,
                atol=AFFINE_TOLERANCE,
                rtol=0
            ):

                raise ValueError(
                    f"Affine mismatch in {patient_id}: {modality}"
                )

        normalized = normalize_volume(volume)

        modality_volumes.append(normalized)

        print(
            f"  {modality}: loaded and normalized "
            f"{volume.shape}"
        )

    # --------------------------------------------------------
    # Stack modalities into four-channel image
    # --------------------------------------------------------

    image = np.stack(
        modality_volumes,
        axis=0
    ).astype(np.float32)

    # Shape: (4, 240, 240, 155)

    # --------------------------------------------------------
    # Load segmentation
    # --------------------------------------------------------

    seg_path = find_file(
        patient_dir,
        patient_id,
        "seg"
    )

    segmentation, seg_affine = load_nifti(seg_path)

    if segmentation.shape != reference_shape:

        raise ValueError(
            f"Segmentation shape mismatch in {patient_id}"
        )

    if not np.allclose(
        reference_affine,
        seg_affine,
        atol=AFFINE_TOLERANCE,
        rtol=0
    ):

        raise ValueError(
            f"Segmentation affine mismatch in {patient_id}"
        )

    # --------------------------------------------------------
    # Remap labels
    # --------------------------------------------------------

    segmentation = remap_segmentation(
        segmentation
    )

    print(
        "  Segmentation labels:",
        np.unique(segmentation).tolist()
    )

    # --------------------------------------------------------
    # Save processed patient
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = output_dir / f"{patient_id}.npz"

    np.savez_compressed(
        output_file,
        image=image,
        label=segmentation,
        affine=reference_affine
    )

    print(f"  Saved: {output_file}")

    return {
        "patient_id": patient_id,
        "status": "PASS",
        "shape": str(reference_shape),
        "image_shape": str(image.shape),
        "labels": str(np.unique(segmentation).tolist()),
        "output_file": str(output_file)
    }


# ============================================================
# MAIN PREPROCESSING PIPELINE
# ============================================================

def main():

    if not DATASET_DIR.exists():

        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR.resolve()}"
        )

    patient_dirs = sorted([
        directory
        for directory in DATASET_DIR.iterdir()
        if directory.is_dir()
        and directory.name not in EXCLUDED_PATIENTS
    ])

    print("=" * 65)
    print("BRATS 2021 PREPROCESSING")
    print("=" * 65)

    print(f"Patients found: {len(patient_dirs)}")

    if len(patient_dirs) != EXPECTED_PATIENTS:

        raise ValueError(
            f"Expected {EXPECTED_PATIENTS} patients, "
            f"but found {len(patient_dirs)}."
        )

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    patient_output_dir = OUTPUT_DIR / "patients"

    patient_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    successful_patients = []

    failed_patients = []

    # --------------------------------------------------------
    # Process every patient
    # --------------------------------------------------------

    for patient_dir in patient_dirs:

        try:

            result = process_patient(
                patient_dir,
                patient_output_dir
            )

            successful_patients.append(result)

        except Exception as error:

            print(
                f"\nERROR processing {patient_dir.name}: {error}"
            )

            failed_patients.append({
                "patient_id": patient_dir.name,
                "error": str(error)
            })

    # --------------------------------------------------------
    # Stop if any patient failed
    # --------------------------------------------------------

    if failed_patients:

        print("\nSome patients failed preprocessing.")

        with open(
            OUTPUT_DIR / "preprocessing_errors.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                failed_patients,
                file,
                indent=4
            )

        raise RuntimeError(
            "Preprocessing incomplete. Review preprocessing_errors.json."
        )

    # --------------------------------------------------------
    # Generate fixed 35 / 7 / 7 split
    # --------------------------------------------------------

    patient_ids = [
        result["patient_id"]
        for result in successful_patients
    ]

    train_ids, remaining_ids = train_test_split(
        patient_ids,
        test_size=14,
        random_state=RANDOM_SEED
    )

    val_ids, test_ids = train_test_split(
        remaining_ids,
        test_size=7,
        random_state=RANDOM_SEED
    )

    split_map = {}

    for patient_id in train_ids:

        split_map[patient_id] = "train"

    for patient_id in val_ids:

        split_map[patient_id] = "validation"

    for patient_id in test_ids:

        split_map[patient_id] = "test"

    # --------------------------------------------------------
    # Save split CSV
    # --------------------------------------------------------

    split_csv = OUTPUT_DIR / "dataset_splits.csv"

    with open(
        split_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "patient_id",
            "split"
        ])

        for patient_id in sorted(split_map):

            writer.writerow([
                patient_id,
                split_map[patient_id]
            ])

    # --------------------------------------------------------
    # Save processing report
    # --------------------------------------------------------

    report_csv = OUTPUT_DIR / "preprocessing_report.csv"

    with open(
        report_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "patient_id",
            "status",
            "shape",
            "image_shape",
            "labels",
            "output_file"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(successful_patients)

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {

        "dataset": "BraTS 2021",

        "total_patients": len(patient_ids),

        "excluded_patients": list(EXCLUDED_PATIENTS),

        "modalities": MODALITIES,

        "input_channels": 4,

        "classes": {
            "0": "Background",
            "1": "Necrotic/non-enhancing tumour",
            "2": "Peritumoral oedema",
            "3": "Enhancing tumour"
        },

        "original_to_new_labels": LABEL_MAPPING,

        "random_seed": RANDOM_SEED,

        "split": {
            "train": len(train_ids),
            "validation": len(val_ids),
            "test": len(test_ids)
        },

        "normalization": "Per-volume Z-score over non-zero voxels",

        "data_format": "Compressed NPZ",

        "image_array_shape": "(4, H, W, D)"

    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED")
    print("=" * 65)

    print(f"Successfully processed: {len(successful_patients)}")

    print(f"Training patients:   {len(train_ids)}")

    print(f"Validation patients: {len(val_ids)}")

    print(f"Testing patients:    {len(test_ids)}")

    print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")

    print("\nGenerated files:")

    print("  patients/")

    print("  dataset_splits.csv")

    print("  preprocessing_report.csv")

    print("  metadata.json")

    print("=" * 65)


if __name__ == "__main__":

    main()
