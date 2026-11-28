#!/usr/bin/env bash
set -euo pipefail

SEED=42
export PYTHONHASHSEED="$SEED"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$REPO_DIR")"

cd "$REPO_DIR"

DATA_DIR="$PROJECT_DIR/Processed_BraTS"
TRAIN_DIR="$PROJECT_DIR/Training_Results"
CHECKPOINT="$TRAIN_DIR/checkpoints/best_model.pth"

echo "============================================================"
echo "CS-UCS532 P29 - Reproducibility & Evaluation Pipeline"
echo "Fixed Seed: $SEED"
echo "============================================================"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "ERROR: Python not found."
    exit 1
fi

echo "Using Python: $("$PYTHON_BIN" --version)"

"$PYTHON_BIN" - <<'PY'
import torch
import monai
import numpy
import pandas
import nibabel
import matplotlib
import sklearn

print("PyTorch:", torch.__version__)
print("MONAI:", monai.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

echo ""
echo "Checking dataset and checkpoint..."

for FILE in \
    "$DATA_DIR/dataset_splits.csv" \
    "$CHECKPOINT" \
    "$TRAIN_DIR/training_history.csv" \
    "src/evaluate.py" \
    "src/uncertainty_metrics.py" \
    "analyse_training.py"
do
    if [ ! -f "$FILE" ]; then
        echo "ERROR: Required file missing: $FILE"
        exit 1
    fi
done

if [ ! -d "$DATA_DIR/patients" ]; then
    echo "ERROR: Dataset patients directory missing."
    exit 1
fi

echo "All required files found."

mkdir -p results/figures

echo ""
echo "STEP 1: TRAINING HISTORY ANALYSIS"

"$PYTHON_BIN" analyse_training.py

cp "$TRAIN_DIR/training_history.csv" results/
cp "$TRAIN_DIR/training_loss.png" results/figures/
cp "$TRAIN_DIR/validation_dice.png" results/figures/

echo ""
echo "STEP 2: TEST SET EVALUATION"

"$PYTHON_BIN" src/evaluate.py

echo ""
echo "STEP 3: VALIDATION UNCERTAINTY ANALYSIS"

"$PYTHON_BIN" src/uncertainty_metrics.py

echo ""
echo "STEP 4: COLLECTING RESULTS"

for FILE in \
    "$TRAIN_DIR/final_test_results/test_aggregate_results.csv" \
    "$TRAIN_DIR/final_test_results/test_per_patient_results.csv" \
    "$TRAIN_DIR/uncertainty_metrics/aggregate_uncertainty_metrics.csv" \
    "$TRAIN_DIR/uncertainty_metrics/per_patient_uncertainty_metrics.csv"
do
    if [ -f "$FILE" ]; then
        cp "$FILE" results/
    else
        echo "ERROR: Expected output not generated: $FILE"
        exit 1
    fi
done

for FILE in \
    "$TRAIN_DIR/uncertainty_metrics/uncertainty_metrics_comparison.png" \
    "$TRAIN_DIR/uncertainty_comparison/entropy_distribution_comparison.png"
do
    if [ -f "$FILE" ]; then
        cp "$FILE" results/figures/
    fi
done

if [ -f "$TRAIN_DIR/uncertainty_comparison/entropy_distribution_statistics.csv" ]; then
    cp "$TRAIN_DIR/uncertainty_comparison/entropy_distribution_statistics.csv" results/
fi

echo ""
echo "============================================================"
echo "PIPELINE COMPLETED"
echo "Check results/ before committing."
echo "============================================================"

find results -maxdepth 2 -type f -print
