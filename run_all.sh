#!/usr/bin/env bash

set -Eeuo pipefail
# Resolve project and data directories
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$REPO_DIR")"
cd "$REPO_DIR"
# ============================================================
# CS-UCS532 P29 — Reproducibility and Evaluation Pipeline
# ============================================================

SEED=42

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$ROOT_DIR"

export PYTHONHASHSEED="$SEED"

echo "============================================================"
echo "CS-UCS532 P29 - Reproducibility & Evaluation Pipeline"
echo "============================================================"

echo "Project directory: $ROOT_DIR"
echo "Fixed evaluation seed: $SEED"

# ============================================================
# 1. FIND PYTHON
# ============================================================

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "ERROR: Python is not installed or not in PATH."
    exit 1
fi

echo ""
echo "Python version:"
"$PYTHON_BIN" --version

# ============================================================
# 2. CHECK DEPENDENCIES
# ============================================================

echo ""
echo "Checking required Python packages..."

"$PYTHON_BIN" - <<'PYTHON'
import torch
import monai
import numpy
import pandas
import nibabel
import matplotlib
import sklearn

print("PyTorch:", torch.__version__)
print("MONAI:", monai.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: CUDA is unavailable. Evaluation will use CPU.")
PYTHON

# ============================================================
# 3. CHECK REQUIRED FILES
# ============================================================

echo ""
echo "Checking project files..."

REQUIRED_FILES=(
    "Processed_BraTS/dataset_splits.csv"
    "Training_Results/checkpoints/best_model.pth"
    "src/evaluate.py"
    "src/uncertainty_metrics.py"
    "analyse_training.py"
    "Training_Results/training_history.csv"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo "ERROR: Required file missing: $file"
        echo ""
        echo "Obtain the required dataset/checkpoint files"
        echo "and place them in the documented locations."
        exit 1
    fi
    echo "FOUND: $file"
done

if [ ! -d "$PROJECT_DIR/Processed_BraTS/patients" ] || [ ! -f "$PROJECT_DIR/Processed_BraTS/dataset_splits.csv" ]; then
    echo "ERROR: Processed_BraTS/patients directory is missing."
    exit 1
fi

# ============================================================
# 4. CHECK DATASET
# ============================================================

echo ""
echo "============================================================"
echo "DATASET INSPECTION"
echo "============================================================"

if [ -f "inspect_dataset.py" ]; then
    "$PYTHON_BIN" inspect_dataset.py
else
    echo "WARNING: inspect_dataset.py not found. Skipping inspection."
fi

# ============================================================
# 5. TRAINING HISTORY ANALYSIS
# ============================================================

echo ""
echo "============================================================"
echo "TRAINING HISTORY ANALYSIS"
echo "============================================================"

"$PYTHON_BIN" analyse_training.py

mkdir -p results/figures

cp Training_Results/training_history.csv results/

if [ ! -f "$PROJECT_DIR/Training_Results/checkpoints/best_model.pth" ]; then
    cp Training_Results/training_loss.png results/figures/
fi

if [ -f "Training_Results/validation_dice.png" ]; then
    cp Training_Results/validation_dice.png results/figures/
fi

# ============================================================
# 6. FINAL HELD-OUT TEST EVALUATION
# ============================================================

echo ""
echo "============================================================"
echo "FINAL TEST EVALUATION"
echo "============================================================"

"$PYTHON_BIN" src/evaluate.py

# ============================================================
# 7. VALIDATION UNCERTAINTY ANALYSIS
# ============================================================

echo ""
echo "============================================================"
echo "VALIDATION UNCERTAINTY ANALYSIS"
echo "============================================================"

"$PYTHON_BIN" src/uncertainty_metrics.py

# ============================================================
# 8. COPY GENERATED RESULTS
# ============================================================

echo ""
echo "============================================================"
echo "COLLECTING RESULTS"
echo "============================================================"

mkdir -p results/figures

# Test evaluation tables
cp Training_Results/final_test_results/test_aggregate_results.csv results/

cp Training_Results/final_test_results/test_per_patient_results.csv results/

# Uncertainty tables
cp Training_Results/uncertainty_metrics/aggregate_uncertainty_metrics.csv results/

cp Training_Results/uncertainty_metrics/per_patient_uncertainty_metrics.csv results/

# Uncertainty figure
cp Training_Results/uncertainty_metrics/uncertainty_metrics_comparison.png results/figures/

# Additional existing analysis outputs, if available
if [ -f "brats_audit_report.csv" ]; then
    cp brats_audit_report.csv results/
fi

if [ -f "Training_Results/uncertainty_comparison/entropy_distribution_statistics.csv" ]; then
    cp Training_Results/uncertainty_comparison/entropy_distribution_statistics.csv results/
fi

if [ -f "Training_Results/uncertainty_comparison/entropy_distribution_comparison.png" ]; then
    cp Training_Results/uncertainty_comparison/entropy_distribution_comparison.png results/figures/
fi

# ============================================================
# 9. COMPLETION
# ============================================================

echo ""
echo "============================================================"
echo "PIPELINE COMPLETED SUCCESSFULLY"
echo "============================================================"

echo "Results directory: $ROOT_DIR/results"

echo ""
echo "Generated/copied files:"
find results -maxdepth 2 -type f -print

echo ""
echo "All evaluation steps completed."
echo "============================================================"
