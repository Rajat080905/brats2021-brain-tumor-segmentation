
import csv
from pathlib import Path

import nibabel as nib
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\rajat\OneDrive\Desktop\Computer Vision Project\BraTS-2021-main\Dataset\BraTS2021_Training_Data"
)

OUTPUT_CSV = Path("./brats_audit_report.csv")

EXPECTED_PATIENT_COUNT = 50

# Original BraTS 2021 segmentation labels
VALID_SEG_LABELS = {0, 1, 2, 4}

# Four MRI modalities + segmentation
REQUIRED_SUFFIXES = [
    "_t1.nii.gz",
    "_t1ce.nii.gz",
    "_t2.nii.gz",
    "_flair.nii.gz",
    "_seg.nii.gz",
]

AFFINE_TOLERANCE = 1e-5


# ============================================================
# DATASET AUDIT FUNCTION
# ============================================================

def audit_dataset(dataset_dir: Path, output_csv: Path):

    # --------------------------------------------------------
    # 1. Check dataset directory
    # --------------------------------------------------------

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found:\n{dataset_dir.resolve()}"
        )

    patient_dirs = sorted(
        [d for d in dataset_dir.iterdir() if d.is_dir()]
    )

    total_folders = len(patient_dirs)

    print("=" * 65)
    print("BRATS 2021 DATASET AUDIT")
    print("=" * 65)

    print(f"Dataset path: {dataset_dir.resolve()}")
    print(
        f"Patient folders found: {total_folders} "
        f"(Expected: {EXPECTED_PATIENT_COUNT})"
    )

    report_rows = []

    # --------------------------------------------------------
    # 2. Process each patient
    # --------------------------------------------------------

    for index, patient_dir in enumerate(patient_dirs, start=1):

        patient_id = patient_dir.name

        print(
            f"\n[{index}/{total_folders}] Auditing {patient_id}..."
        )

        issues = []

        file_map = {}
        missing_files = []

        # ----------------------------------------------------
        # 3. Check all five required files
        # ----------------------------------------------------

        for suffix in REQUIRED_SUFFIXES:

            matches = list(
                patient_dir.glob(f"*{suffix}")
            )

            if len(matches) == 0:

                missing_files.append(suffix)

            elif len(matches) > 1:

                issues.append(
                    f"Multiple files found for {suffix}: "
                    f"{[p.name for p in matches]}"
                )

            else:

                file_map[suffix] = matches[0]

        has_all_files = (
            len(missing_files) == 0
            and len(file_map) == len(REQUIRED_SUFFIXES)
            and not any(
                "Multiple files found" in issue
                for issue in issues
            )
        )

        if missing_files:

            issues.append(
                f"Missing files: {', '.join(missing_files)}"
            )

        # ----------------------------------------------------
        # 4. Load NIfTI files and inspect dimensions/affines
        # ----------------------------------------------------

        shapes = {}
        affines = {}

        load_error = False

        for suffix, filepath in file_map.items():

            try:

                img = nib.load(str(filepath))

                # Ensure the volume is 3D
                if len(img.shape) != 3:

                    issues.append(
                        f"{suffix} is not 3D. Shape: {img.shape}"
                    )

                    load_error = True
                    continue

                shapes[suffix] = tuple(img.shape)

                affines[suffix] = np.asarray(img.affine)

            except Exception as e:

                load_error = True

                issues.append(
                    f"Corrupt/unreadable file {filepath.name}: {e}"
                )

        # ----------------------------------------------------
        # 5. Check matching dimensions
        # ----------------------------------------------------

        unique_shapes = set(shapes.values())

        shapes_match = (
            len(unique_shapes) == 1
            and has_all_files
            and not load_error
        )

        if len(unique_shapes) > 1:

            issues.append(
                f"Shape mismatch: {shapes}"
            )

        # ----------------------------------------------------
        # 6. Check matching spatial affines
        # ----------------------------------------------------

        affines_match = False

        if (
            len(affines) == len(REQUIRED_SUFFIXES)
            and has_all_files
            and not load_error
        ):

            affine_list = list(affines.values())

            reference_affine = affine_list[0]

            affines_match = all(
                np.allclose(
                    reference_affine,
                    affine,
                    atol=AFFINE_TOLERANCE,
                    rtol=0
                )
                for affine in affine_list[1:]
            )

            if not affines_match:

                issues.append(
                    "Affine mismatch across MRI modalities "
                    "and segmentation."
                )

        # ----------------------------------------------------
        # 7. Validate segmentation labels
        # ----------------------------------------------------

        labels_valid = False
        found_labels = []

        seg_suffix = "_seg.nii.gz"

        if (
            seg_suffix in file_map
            and seg_suffix in shapes
        ):

            try:

                seg_img = nib.load(
                    str(file_map[seg_suffix])
                )

                seg_data = np.asarray(
                    seg_img.dataobj
                )

                # Check segmentation values without
                # converting fractional values to integers.
                unique_vals = np.unique(seg_data)

                found_labels = sorted(
                    unique_vals.tolist()
                )

                invalid_labels = (
                    set(found_labels) - VALID_SEG_LABELS
                )

                if not invalid_labels:

                    labels_valid = True

                else:

                    issues.append(
                        "Invalid segmentation labels found: "
                        f"{sorted(invalid_labels)}"
                    )

            except Exception as e:

                issues.append(
                    f"Error reading segmentation array: {e}"
                )

        else:

            issues.append(
                "Segmentation file missing or unreadable."
            )

        # ----------------------------------------------------
        # 8. Determine patient status
        # ----------------------------------------------------

        status = (
            "PASS"
            if (
                has_all_files
                and shapes_match
                and affines_match
                and labels_valid
                and not load_error
            )
            else "FAIL"
        )

        if status == "PASS":

            print("    Status: PASS")

        else:

            print("    Status: FAIL")

            for issue in issues:

                print(f"    - {issue}")

        # ----------------------------------------------------
        # 9. Save patient results
        # ----------------------------------------------------

        volume_shape = (
            str(next(iter(unique_shapes)))
            if len(unique_shapes) == 1
            else "MISMATCH"
        )

        report_rows.append({

            "patient_id": patient_id,

            "status": status,

            "all_5_files_present": has_all_files,

            "dimensions_match": shapes_match,

            "volume_shape": volume_shape,

            "affines_match": affines_match,

            "seg_labels_valid": labels_valid,

            "found_seg_labels": str(found_labels),

            "issues": (
                "; ".join(issues)
                if issues
                else "None"
            ),
        })

    # ========================================================
    # 10. GENERATE CSV REPORT
    # ========================================================

    fieldnames = [
        "patient_id",
        "status",
        "all_5_files_present",
        "dimensions_match",
        "volume_shape",
        "affines_match",
        "seg_labels_valid",
        "found_seg_labels",
        "issues",
    ]

    with open(
        output_csv,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(report_rows)

    # ========================================================
    # 11. FINAL SUMMARY
    # ========================================================

    passed = sum(
        1 for row in report_rows
        if row["status"] == "PASS"
    )

    failed = total_folders - passed

    print("\n" + "=" * 65)
    print("FINAL AUDIT SUMMARY")
    print("=" * 65)

    print(f"Total patient folders : {total_folders}")
    print(f"Expected patients     : {EXPECTED_PATIENT_COUNT}")
    print(f"Passed                : {passed}")
    print(f"Failed                : {failed}")

    if total_folders != EXPECTED_PATIENT_COUNT:

        print(
            "\nWARNING: Patient folder count does not "
            "match the expected count."
        )

    print(
        f"\nCSV report saved at:\n{output_csv.resolve()}"
    )

    print("=" * 65)

    if failed == 0 and total_folders == EXPECTED_PATIENT_COUNT:

        print(
            "\nSUCCESS: All 50 patient folders passed "
            "the basic dataset audit."
        )

    else:

        print(
            "\nATTENTION: Review the CSV report before "
            "proceeding to preprocessing."
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    audit_dataset(
        DATASET_DIR,
        OUTPUT_CSV
    )
