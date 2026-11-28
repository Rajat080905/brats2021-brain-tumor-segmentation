# P29 — Brain Tumour Segmentation on Multi-Modal MRI with Predictive Entropy Analysis

**Course:** CS-UCS532 (Computer Vision) | **Category:** E — Medical Imaging  
**Student:** Rajat Virdi (`1024170143`)

## 1. Problem Statement
Manual 3D delineation of brain tumour sub-regions from multi-modal MRI scans is time-consuming and subject to inter-observer variability. This project trains a MONAI 3D U-Net on multi-modal BraTS 2021 MRI to segment Whole Tumour (WT), Tumour Core (TC), and Enhancing Tumour (ET), and evaluates how effectively voxel-wise normalized softmax predictive entropy ranks segmentation errors within the full volume and Tumour ROI.

## 2. Dataset Source & Subset Used
- **Zenodo Dataset Record:** [https://zenodo.org/records/19541844](https://zenodo.org/records/19541844)
- **Reference BraTS-2021 Repository:** [https://github.com/anirudhnbharadwaj/BraTS-2021](https://github.com/anirudhnbharadwaj/BraTS-2021) (RSNA-ASNR-MICCAI BraTS 2021 benchmark)
- **Subset Used:** 50 patient folders were audited; `BraTS2021_01017` was excluded due to a missing `_flair.nii.gz` file, leaving **49 patients** (all 49 passed `(240, 240, 155)` volume shape, spatial affine, and label checks).
- **Fixed Data Split (`SEED=42`):** **35** training, **7** validation, and **7** held-out test patients.
- **Repository Hygiene:** Raw MRI files, processed `.npz` volumes, and large checkpoints are excluded from GitHub (no files > 100 MB in the repository).

## 3. Preprocessing, Architecture & Training Summary
- **Preprocessing:** Four MRI modalities stacked in channel order `[FLAIR, T1, T1ce, T2]` as `float32` arrays of shape `(4, 240, 240, 155)`, Z-score normalized independently per modality over non-zero voxels (preserving zero background), with labels `{0, 1, 2, 4}` remapped to `{0, 1, 2, 3}` (`uint8`).
- **Architecture:** MONAI 3D `UNet` (`spatial_dims=3`, `in_channels=4`, `out_channels=4`, `channels=(16, 32, 64, 128, 256)`, `strides=(2, 2, 2, 2)`, `num_res_units=2`), **4,811,129** trainable parameters.
- **Training:** `96 x 96 x 96` patches (0.75 probability centered on a tumour voxel), 8 patches/patient/epoch (280 patches/epoch), batch size `1`, Adam (`lr=1e-4`), `DiceCELoss`, mixed precision (`float16`), max 30 epochs, early stopping patience `8`.
- **Checkpoint Selection:** Early stopping halted training at epoch 22; **Epoch 14** achieved the highest validation macro-average Dice (`0.724514`) and was frozen for held-out test evaluation.
- **Inference & Uncertainty:** Full-volume sliding-window inference (`roi_size=(96, 96, 96)`, `sw_batch_size=1`, `overlap=0.5`) with normalized 4-class softmax predictive entropy (`pred != gt` error mask; Tumour ROI `(gt > 0) | (pred > 0)`).

## 4. Installation & `requirements.txt`
```bash
git clone https://github.com/rajat080/P29-Brain-Tumour-Segmentation.git
cd P29-Brain-Tumour-Segmentation
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt`:
```text
torch>=2.1.0
monai>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
nibabel>=5.0.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
```

## 5. One-Command Reproduction (`bash run_all.sh`)
```bash
bash run_all.sh
```
- **Seeds Fixed & Printed in Logs:** Fixes `SEED=42` (`PYTHONHASHSEED=42`, Python `random`, NumPy, and PyTorch seeds) and prints the fixed seed (`42`), Python/PyTorch versions, and GPU/CUDA status in the console logs.
- **Reproducing the Main Table:** When `Processed_BraTS/` and `Training_Results/checkpoints/best_model.pth` are present locally, `run_all.sh` runs evaluation and uncertainty scripts and refreshes `results/test_aggregate_results.csv` and `results/test_per_patient_results.csv`; when raw/processed data and checkpoints are omitted from GitHub, it preserves and outputs the verified main results tables in `results/` without retraining from scratch.

## 6. Hardware and Runtime
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM), Intel Core i5-12450HX CPU, Windows OS.
- **Runtime:** 22 epochs completed in **1,999.65 s** (~33.33 min total; ~90.89 s/epoch mean) per `results/training_history.csv`.

## 7. Results Table
### Validation Results (Best Checkpoint — Epoch 14, 7 patients)
| Metric | Value |
|---|---:|
| Validation WT Dice | 0.715593 |
| Validation TC Dice | 0.760944 |
| Validation ET Dice | 0.697007 |
| Validation Macro-Average Dice | 0.724514 |
| Validation Full-Volume AUROC (mean ± std) | 0.976678 ± 0.014768 |
| Validation Full-Volume Top-10% Capture (mean ± std) | 0.966100 ± 0.022293 |
| Validation Tumour ROI AUROC (mean ± std) | 0.719992 ± 0.249848 |
| Validation Tumour ROI Top-10% Capture (mean ± std) | 0.228919 ± 0.151170 |

### Held-Out Test Set — Main Results Table (Frozen Epoch-14 Checkpoint, 7 patients)
| Metric | Mean | Std Dev |
|---|---:|---:|
| WT Dice | 0.919464 | 0.017798 |
| TC Dice | 0.855233 | 0.128235 |
| ET Dice | 0.786929 | 0.127735 |
| Mean Dice | 0.853875 | 0.086797 |
| Full-volume AUROC | 0.979125 | 0.018899 |
| Full-volume top-10% error capture | 0.968827 | 0.032841 |
| Tumour ROI AUROC | 0.822535 | 0.098369 |
| Tumour ROI top-10% error capture | 0.297198 | 0.113947 |

### Per-Patient Held-Out Test Dice (7 patients)
| Patient | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---:|---:|---:|---:|
| 01022 | 0.945657 | 0.922565 | 0.895760 | 0.921327 |
| 01037 | 0.918147 | 0.876158 | 0.768278 | 0.854194 |
| 01043 | 0.929289 | 0.953069 | 0.870261 | 0.917540 |
| 01051 | 0.919373 | 0.579050 | 0.522505 | 0.673643 |
| 01055 | 0.928516 | 0.943742 | 0.873764 | 0.915340 |
| 01058 | 0.903999 | 0.858278 | 0.814384 | 0.858887 |
| 01071 | 0.891265 | 0.853767 | 0.763550 | 0.836194 |

## 8. Failure Analysis & Proposal Deviations
- **Validation Case `BraTS2021_01026`:** Strong overlap (`WT 0.9469`, `TC 0.9191`, `ET 0.8014`); incorrect ground-truth tumour voxels exhibit higher mean entropy (`0.356781` vs. `0.098342`), highlighting boundary ambiguity.
- **Validation Case `BraTS2021_01035`:** Poor overlap (`WT 0.0172`, `TC 0.4752`, `ET 0.4733`); incorrect ground-truth tumour voxels show lower mean entropy (`0.184582` vs. `0.499743`), demonstrating confident errors on misclassified voxels.
- **Held-Out Test Case `01051`:** High whole-tumour overlap (`WT 0.919373`) alongside weaker sub-region delineation (`TC 0.579050`, `ET 0.522505`, `Mean 0.673643`).
- **Proposal Deviations & Limitations:** 49 patients instead of 60 (`01017` excluded), fixed `35/7/7` split instead of 5-fold CV, MONAI 3D U-Net instead of SegResNet, added ET Dice, single-pass entropy metrics (AUROC and top-10% capture) instead of MC Dropout/Deep Ensembles/HD95/ECE, 6 GB GPU patch cap, and no clinical validation.

## 9. Credits (Dataset, Reference Repository, Libraries & Checkpoints)
- **Dataset:** BraTS 2021 MRI dataset accessed via Zenodo record [https://zenodo.org/records/19541844](https://zenodo.org/records/19541844) (RSNA-ASNR-MICCAI BraTS 2021 benchmark).
- **Reused Reference Repository:** Project structure and baseline reference code adapted from [https://github.com/anirudhnbharadwaj/BraTS-2021](https://github.com/anirudhnbharadwaj/BraTS-2021).
- **Libraries & Frameworks:** PyTorch, MONAI, NumPy, Pandas, NiBabel, Matplotlib, and scikit-learn.
- **Checkpoints:** No external third-party pre-trained checkpoint was reused; `best_model.pth` (Epoch 14) was trained from scratch locally for CS-UCS532 P29.

## 10. AI Declaration
AI assistance was used for code structuring, debugging, plotting scripts, and formatting documentation, report, and presentation materials under student supervision. All scripts, runs, metrics, tables, failure cases, and conclusions were verified against actual project outputs.