#!/usr/bin/env bash
set -euo pipefail

SEED=42
export PYTHONHASHSEED="${SEED}"

echo "============================================================"
echo "CS-UCS532 P29 - Reproducibility & Evaluation Pipeline"
echo "Fixed Seed: ${SEED}"
echo "============================================================"

PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "ERROR: Python is not installed or not in PATH."
    exit 1
fi

echo "Using Python: $(${PYTHON_BIN} --version)"
"${PYTHON_BIN}" - <<'EOF'
required = ["torch", "monai", "numpy", "pandas", "nibabel", "matplotlib", "sklearn"]
missing = []
for pkg in required:
    try:
        __import__(pkg)
    except ImportError:
        missing.append(pkg)
if missing:
    raise SystemExit(f"Missing required packages: {', '.join(missing)}. Install via: pip install -r requirements.txt")
import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU device:", torch.cuda.get_device_name(0))
EOF

mkdir -p results/figures

DATA_READY=1
if [ ! -d "Processed_BraTS/patients" ] || [ ! -f "Processed_BraTS/dataset_splits.csv" ]; then
    echo "WARNING: Processed_BraTS/patients or Processed_BraTS/dataset_splits.csv not found locally."
    DATA_READY=0
fi

CKPT_READY=1
if [ ! -f "Training_Results/checkpoints/best_model.pth" ]; then
    echo "WARNING: Training_Results/checkpoints/best_model.pth not found locally."
    CKPT_READY=0
fi

if [ "${DATA_READY}" -eq 1 ] && [ -f "src/inspect_dataset.py" ]; then
    "${PYTHON_BIN}" src/inspect_dataset.py
fi

if [ -f "Training_Results/training_history.csv" ] && [ -f "src/analyse_training.py" ]; then
    "${PYTHON_BIN}" src/analyse_training.py
    cp -f Training_Results/training_history.csv results/
    [ -f "Training_Results/training_loss.png" ] && cp -f Training_Results/training_loss.png results/figures/
    [ -f "Training_Results/validation_dice.png" ] && cp -f Training_Results/validation_dice.png results/figures/
fi

if [ "${DATA_READY}" -eq 1 ] && [ "${CKPT_READY}" -eq 1 ]; then
    [ -f "src/evaluate.py" ] && "${PYTHON_BIN}" src/evaluate.py
    [ -f "src/uncertainty_metrics.py" ] && "${PYTHON_BIN}" src/uncertainty_metrics.py

    [ -f "Training_Results/final_test_results/test_aggregate_results.csv" ] && cp -f Training_Results/final_test_results/test_aggregate_results.csv results/
    [ -f "Training_Results/final_test_results/test_per_patient_results.csv" ] && cp -f Training_Results/final_test_results/test_per_patient_results.csv results/
    [ -f "Training_Results/uncertainty_metrics/aggregate_uncertainty_metrics.csv" ] && cp -f Training_Results/uncertainty_metrics/aggregate_uncertainty_metrics.csv results/
    [ -f "Training_Results/uncertainty_metrics/per_patient_uncertainty_metrics.csv" ] && cp -f Training_Results/uncertainty_metrics/per_patient_uncertainty_metrics.csv results/
    [ -f "Training_Results/uncertainty_metrics/uncertainty_metrics_comparison.png" ] && cp -f Training_Results/uncertainty_metrics/uncertainty_metrics_comparison.png results/figures/
else
    echo "Skipping fresh inference because Processed_BraTS or best_model.pth is not present locally."
    echo "Existing CSV tables in results/ reflect the completed runs on the local machine."
fi

[ -f "brats_audit_report.csv" ] && cp -f brats_audit_report.csv results/
[ -f "Training_Results/uncertainty_comparison/entropy_distribution_statistics.csv" ] && cp -f Training_Results/uncertainty_comparison/entropy_distribution_statistics.csv results/
[ -f "Training_Results/uncertainty_comparison/entropy_distribution_comparison.png" ] && cp -f Training_Results/uncertainty_comparison/entropy_distribution_comparison.png results/figures/

echo "Done. Check results/ for CSV tables and figures."