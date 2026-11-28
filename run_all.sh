```bash
#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# CS-UCS532 P29 - Reproducibility & Evaluation Pipeline
# ============================================================

SEED=42
export PYTHONHASHSEED="${SEED}"

# Resolve repository and parent project directories
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$REPO_DIR")"

cd "$REPO_DIR"

DATA_DIR="$PROJECT_DIR/Processed_BraTS"
TRAIN_DIR="$PROJECT_DIR/Training_Results"
CHECKPOINT="$TRAIN_DIR/checkpoints/best_model.pth"

echo "============================================================"
echo "CS-UCS532 P29 - Reproducibility & Evaluation Pipeline"
echo "Fixed Seed: ${SEED}"
echo "============================================================"

# ------------------------------------------------------------
# 1. Detect Python
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# 2. Check dependencies
# ------------------------------------------------------------

"${PYTHON_BIN}" - <<'EOF'
required = [
    "torch",
    "monai",
    "numpy",
    "pandas",
    "nibabel",
    "matplotlib",
    "sklearn"
]

missing = []

for pkg in required:
    try:
        __import__(pkg)
    except ImportError:
        missing.append(pkg)

if missing:
    raise SystemExit(
        "Missing required packages: "
        + ", ".join(missing)
        + ". Install using: pip install -r requirements.txt"
    )

import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU device:", torch.cuda.get_device_name(0))
EOF

# ------------------------------------------------------------
# 3. Verify required files
# ------------------------------------------------------------

echo ""
echo "Checking dataset and checkpoint..."

if [ ! -d "$DATA_DIR/patients" ]; then
    echo "ERROR: Dataset folder not found: $DATA_DIR/patients"
    exit 1
fi

if [ ! -f "$DATA_DIR/dataset_splits.csv" ]; then
    echo "ERROR: Dataset split file not found: $DATA_DIR/dataset_splits.csv"
    exit 1
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo "ERROR: Model checkpoint not found: $CHECKPOINT"
    exit 1
fi

if [ ! -f "$TRAIN_DIR/training_history.csv" ]; then
    echo "ERROR: Training history not found: $TRAIN_DIR/training_history.csv"
    exit 1
fi

if [ ! -f "src/evaluate.py" ]; then
    echo "ERROR: src/evaluate.py not found."
    exit 1
fi

if [ ! -f "src/uncertainty_metrics.py" ]; then
    echo "ERROR: src/uncertainty_metrics.py not found."
    exit 1
fi

if [ ! -f "analyse_training.py" ]; then
    echo "ERROR: analyse_training.py not found in repository root."
    exit 1
fi

echo "Dataset found."
echo "Checkpoint found."
echo "Training history found."
echo "Required scripts found."

# ------------------------------------------------------------
# 4. Create results directories
# ------------------------------------------------------------

mkdir -p results/figures

# ------------------------------------------------------------
# 5. Inspect dataset
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "STEP 1: DATASET INSPECTION"
echo "============================================================"

if [ -f "inspect_dataset.py" ]; then
    "${PYTHON_BIN}" inspect_dataset.py
elif [ -f "src/inspect_dataset.py" ]; then
    "${PYTHON_BIN}" src/inspect_dataset.py
else
    echo "WARNING: Dataset inspection script not found. Skipping."
fi

# ------------------------------------------------------------
# 6. Analyse training history
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "STEP 2: TRAINING HISTORY ANALYSIS"
echo "============================================================"

"${PYTHON_BIN}" analyse_training.py

cp -f "$TRAIN_DIR/training_history.csv" results/

[ -f "$TRAIN_DIR/training_loss.png" ] && \
    cp -f "$TRAIN_DIR/training_loss.png" results/figures/

[ -f "$TRAIN_DIR/validation_dice.png" ] && \
    cp -f "$TRAIN_DIR/validation_dice.png" results/figures/

# ------------------------------------------------------------
# 7. Evaluate held-out test set
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "STEP 3: TEST SET EVALUATION"
echo "============================================================"

"${PYTHON_BIN}" src/evaluate.py

# ------------------------------------------------------------
# 8. Validation uncertainty analysis
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "STEP 4: VALIDATION UNCERTAINTY ANALYSIS"
echo "============================================================"

"${PYTHON_BIN}" src/uncertainty_metrics.py

# ------------------------------------------------------------
# 9. Copy generated results into repository
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "STEP 5: COLLECTING RESULTS"
echo "============================================================"

[ -f "brats_audit_report.csv" ] && \
    cp -f "brats_audit_report.csv" results/

[ -f "$TRAIN_DIR/final_test_results/test_aggregate_results.csv" ] && \
    cp -f "$TRAIN_DIR/final_test_results/test_aggregate_results.csv" results/

[ -f "$TRAIN_DIR/final_test_results/test_per_patient_results.csv" ] && \
    cp -f "$TRAIN_DIR/final_test_results/test_per_patient_results.csv" results/

[ -f "$TRAIN_DIR/uncertainty_metrics/aggregate_uncertainty_metrics.csv" ] && \
    cp -f "$TRAIN_DIR/uncertainty_metrics/aggregate_uncertainty_metrics.csv" results/

[ -f "$TRAIN_DIR/uncertainty_metrics/per_patient_uncertainty_metrics.csv" ] && \
    cp -f "$TRAIN_DIR/uncertainty_metrics/per_patient_uncertainty_metrics.csv" results/

[ -f "$TRAIN_DIR/uncertainty_metrics/uncertainty_metrics_comparison.png" ] && \
    cp -f "$TRAIN_DIR/uncertainty_metrics/uncertainty_metrics_comparison.png" results/figures/

[ -f "$TRAIN_DIR/uncertainty_comparison/entropy_distribution_statistics.csv" ] && \
    cp -f "$TRAIN_DIR/uncertainty_comparison/entropy_distribution_statistics.csv" results/

[ -f "$TRAIN_DIR/uncertainty_comparison/entropy_distribution_comparison.png" ] && \
    cp -f "$TRAIN_DIR/uncertainty_comparison/entropy_distribution_comparison.png" results/figures/

# ------------------------------------------------------------
# 10. Final status
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "PIPELINE COMPLETED"
echo "============================================================"

echo "Generated results:"
find results -maxdepth 2 -type f -print

echo ""
echo "Check the results/ directory before committing."
```
