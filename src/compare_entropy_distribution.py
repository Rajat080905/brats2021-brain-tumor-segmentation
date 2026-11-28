
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(
    BASE_DIR, "Training_Results", "uncertainty"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "Training_Results", "uncertainty_comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

PATIENTS = [
    "BraTS2021_01026",
    "BraTS2021_01035"
]


def load_patient(patient_id):

    path = os.path.join(
        DATA_DIR, f"{patient_id}_entropy_data.npz"
    )

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    data = np.load(path)

    entropy = data["entropy"]
    prediction = data["prediction"]
    ground_truth = data["ground_truth"]

    return entropy, prediction, ground_truth


results = []
distributions = {}

for patient_id in PATIENTS:

    print("\n" + "=" * 55)
    print(patient_id)
    print("=" * 55)

    entropy, prediction, gt = load_patient(patient_id)

    error = prediction != gt

    # Ground-truth tumour voxels only.
    # Compare correctly and incorrectly classified
    # actual tumour voxels.
    tumour_mask = gt > 0

    correct_entropy = entropy[
        tumour_mask & (~error)
    ]

    incorrect_entropy = entropy[
        tumour_mask & error
    ]

    # Additional analysis: union of actual and predicted tumour.
    roi_mask = (gt > 0) | (prediction > 0)

    roi_correct_entropy = entropy[
        roi_mask & (~error)
    ]

    roi_incorrect_entropy = entropy[
        roi_mask & error
    ]

    distributions[patient_id] = {
        "correct": correct_entropy,
        "incorrect": incorrect_entropy
    }

    print("Ground-truth tumour voxels:", int(tumour_mask.sum()))
    print("Correct tumour voxels:", len(correct_entropy))
    print("Incorrect tumour voxels:", len(incorrect_entropy))

    print("\nGround-truth tumour voxel entropy:")

    for name, values in [
        ("Correct", correct_entropy),
        ("Incorrect", incorrect_entropy)
    ]:

        print(f"\n{name}:")
        print(f"Mean:   {np.mean(values):.6f}")
        print(f"Median: {np.median(values):.6f}")
        print(f"Std:    {np.std(values):.6f}")

    print("\nTumour ROI (GT OR prediction):")

    print(
        "Correct mean:",
        np.mean(roi_correct_entropy)
    )

    print(
        "Incorrect mean:",
        np.mean(roi_incorrect_entropy)
    )

    results.append({
        "patient_id": patient_id,

        "correct_tumour_voxels": len(correct_entropy),
        "incorrect_tumour_voxels": len(incorrect_entropy),

        "correct_mean_entropy": np.mean(correct_entropy),
        "incorrect_mean_entropy": np.mean(incorrect_entropy),

        "correct_median_entropy": np.median(correct_entropy),
        "incorrect_median_entropy": np.median(incorrect_entropy),

        "correct_std_entropy": np.std(correct_entropy),
        "incorrect_std_entropy": np.std(incorrect_entropy),

        "roi_correct_mean_entropy": np.mean(roi_correct_entropy),
        "roi_incorrect_mean_entropy": np.mean(roi_incorrect_entropy)
    })


# Save numerical results
results_df = pd.DataFrame(results)

csv_path = os.path.join(
    OUTPUT_DIR, "entropy_distribution_statistics.csv"
)

results_df.to_csv(csv_path, index=False)


# --------------------------------------------------
# HISTOGRAM COMPARISON
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, patient_id in zip(axes, PATIENTS):

    correct = distributions[patient_id]["correct"]
    incorrect = distributions[patient_id]["incorrect"]

    ax.hist(
        correct,
        bins=50,
        density=True,
        alpha=0.6,
        label="Correct tumour voxels"
    )

    ax.hist(
        incorrect,
        bins=50,
        density=True,
        alpha=0.6,
        label="Incorrect tumour voxels"
    )

    ax.set_title(patient_id)
    ax.set_xlabel("Normalized Predictive Entropy")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.2)

plt.suptitle(
    "Predictive Entropy Distribution: Correct vs Incorrect Tumour Voxels"
)

plt.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR, "entropy_distribution_comparison.png"
)

plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()


print("\n" + "=" * 55)
print("COMPARISON COMPLETED")
print("=" * 55)

print("\n", results_df.to_string(index=False))

print("\nSaved:")
print(csv_path)
print(plot_path)
