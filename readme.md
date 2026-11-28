# Brain Tumour Segmentation on Multi-Modal MRI with Predictive Entropy Analysis

**Course:** CS-UCS532 — Computer Vision  
**Problem:** P29 — Brain Tumour Segmentation on Multi-Modal MRI with Predictive Entropy Analysis  
**Student:** Rajat
**Roll Number:** 1024170143

---

## 1. Problem Statement

Brain tumour segmentation from multi-modal Magnetic Resonance Imaging (MRI) is an important medical image analysis task. Different MRI modalities provide complementary information about tumour regions, making their combined use valuable for automated segmentation.

This project investigates the performance of a 3D deep learning model for brain tumour segmentation using four MRI modalities:

- FLAIR
- T1
- T1ce
- T2

The project also investigates whether voxel-wise predictive entropy can help identify regions associated with segmentation errors.

The main objectives are:

1. Train a 3D deep learning model to segment brain tumour regions from multi-modal MRI.
2. Evaluate segmentation performance using Dice scores.
3. Calculate voxel-wise predictive entropy from the model's predictions.
4. Investigate whether higher predictive entropy is associated with incorrect segmentation predictions.

---

## 2. Dataset Source and Subset Used

### Dataset

The project uses the BraTS 2021 brain tumour MRI dataset.

- **Dataset reference:** https://zenodo.org/records/19541844
- **Reference repository:** https://github.com/anirudhnbharadwaj/BraTS-2021

### Dataset subset

The initially collected dataset contained 50 patient folders.

During data validation, one patient folder (`BraTS2021_01017`) was excluded because its FLAIR modality file was missing.

The final dataset therefore contains **49 patients**.

### Dataset validation

The remaining 49 patients passed the preprocessing audit:

- All four MRI modalities were present.
- MRI volume dimensions matched.
- Image affines matched.
- Segmentation labels were valid.
- The original segmentation labels were `{0, 1, 2, 4}`.

### Data split

The dataset was divided into three subsets using random seed 42.

| Subset | Number of patients |
|---|---:|
| Training | 35 |
| Validation | 7 |
| Testing | 7 |
| **Total** | **49** |

The test set was kept separate from model training and validation.

---

## 3. Preprocessing, Architecture and Training

### Preprocessing

Each patient has four MRI modalities:

`[FLAIR, T1, T1ce, T2]`

The following preprocessing steps were performed:

1. Loaded the four MRI modalities and corresponding segmentation mask.
2. Applied z-score normalization using non-zero voxels for each modality.
3. Preserved background voxels as zero.
4. Remapped the original segmentation label `4` to `3`.
5. Saved the preprocessed data in compressed NumPy format (`.npz`).

The resulting image array has the shape:

`(4, 240, 240, 155)`

The segmentation mask has the shape:

`(240, 240, 155)`

### Model architecture

A 3D U-Net was implemented using MONAI.

```python
UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2
)
```

| Model property | Value |
|---|---|
| Architecture | 3D U-Net |
| Input channels | 4 |
| Output channels | 4 |
| Trainable parameters | 4,811,129 |
| Framework | PyTorch and MONAI |

### Training configuration

| Parameter | Configuration |
|---|---|
| Input patch size | 96 × 96 × 96 |
| Batch size | 1 |
| Patches per patient per epoch | 8 |
| Training patches per epoch | 280 |
| Tumour-centred sampling | 75% |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | DiceCELoss |
| Mixed precision | Automatic Mixed Precision (FP16) |
| Maximum epochs | 30 |
| Early stopping patience | 8 epochs |
| Validation | Sliding-window inference |
| Best epoch | 14 |
| Total epochs completed | 22 |

### Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 6 GB |
| CPU | Intel Core i5-12450HX |
| Operating system | Windows |

The recorded training time was approximately **1,999.65 seconds (33.33 minutes)**, averaging approximately **90.89 seconds per epoch**.

---

## 4. Installation and Requirements

### Clone the repository

```bash
git clone https://github.com/Rajat080905/brats2021-brain-tumor-segmentation.git

cd brats2021-brain-tumor-segmentation
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Requirements

The project uses the following Python libraries:

```text
torch>=2.1.0
monai>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
nibabel>=5.0.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
```

---

## 5. Reproduction

The repository includes a script named `run_all.sh` intended to run the project evaluation workflow.

Run:

```bash
bash run_all.sh
```

### Required files

The evaluation workflow requires:

- The preprocessed BraTS patient data.
- The trained model checkpoint.
- The project configuration and evaluation scripts.

**Important reproduction note:** The dataset and trained checkpoint are not committed to this repository. The current workflow depends on these files being obtained separately and placed in the expected locations. If they are unavailable, the existing result CSV files may be used for inspecting the reported results, but that does not constitute a fresh reproduction of the experiment.

The dataset and checkpoint are excluded from GitHub because of their size and the repository submission restrictions.

The final reproduction instructions and download locations must be updated alongside `run_all.sh`.

---

## 6. Results

### Validation results

The best validation performance was obtained at epoch 14.

| Metric | Validation score |
|---|---:|
| Whole Tumour (WT) Dice | 0.7156 |
| Tumour Core (TC) Dice | 0.7609 |
| Enhancing Tumour (ET) Dice | 0.6970 |
| Mean Dice | 0.7245 |

The predeclared validation gates were:

- WT Dice ≥ 0.85
- TC Dice ≥ 0.75

The TC gate was passed, while the WT gate was not achieved.

### Test results

The final model was evaluated on the seven held-out test patients.

| Metric | Mean | Standard deviation |
|---|---:|---:|
| WT Dice | 0.9195 | 0.0178 |
| TC Dice | 0.8552 | 0.1282 |
| ET Dice | 0.7869 | 0.1277 |
| Mean Dice | 0.8539 | 0.0868 |
| Full-volume entropy AUROC | 0.9791 | 0.0189 |
| Full-volume top-10% error capture | 0.9688 | 0.0328 |
| Tumour-ROI entropy AUROC | 0.8225 | 0.0984 |
| Tumour-ROI top-10% error capture | 0.2972 | 0.1139 |

**Interpretation:** Full-volume uncertainty metrics are influenced by the large background region. Tumour-region evaluation provides a more informative assessment of uncertainty around tumour segmentation errors.

The AUROC measures how well entropy ranks incorrect predictions relative to correct predictions. It should not be interpreted as a measure of probability calibration.

### Per-patient test results

| Patient | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---:|---:|---:|---:|
| BraTS2021_01022 | 0.9457 | 0.9226 | 0.8958 | 0.9213 |
| BraTS2021_01037 | 0.9181 | 0.8762 | 0.7683 | 0.8542 |
| BraTS2021_01043 | 0.9293 | 0.9531 | 0.8703 | 0.9175 |
| BraTS2021_01051 | 0.9194 | 0.5791 | 0.5225 | 0.6736 |
| BraTS2021_01055 | 0.9285 | 0.9437 | 0.8738 | 0.9153 |
| BraTS2021_01058 | 0.9040 | 0.8583 | 0.8144 | 0.8589 |
| BraTS2021_01071 | 0.8913 | 0.8538 | 0.7636 | 0.8362 |

---

## 7. Predictive Entropy and Failure Analysis

Predictive entropy was calculated from the model's voxel-wise class probabilities.

For a voxel with class probabilities \(p_1, p_2, \ldots, p_C\), entropy is:

\[
H(p) = -\sum_{c=1}^{C} p_c \log(p_c)
\]

Higher entropy indicates greater uncertainty in the model's predicted class distribution.

Segmentation errors were identified by comparing predicted labels with ground-truth labels.

### Entropy-based error analysis

Two validation patients demonstrated contrasting uncertainty patterns.

| Metric | BraTS2021_01026 | BraTS2021_01035 |
|---|---:|---:|
| Ground-truth tumour voxels | 186,129 | 3,745 |
| Correct tumour voxels | 161,855 | 668 |
| Incorrect tumour voxels | 24,274 | 3,077 |
| Mean entropy of correct voxels | 0.0983 | 0.4997 |
| Mean entropy of incorrect voxels | 0.3568 | 0.1846 |

### Case 1: BraTS2021_01026

Incorrectly segmented ground-truth tumour voxels had substantially higher mean entropy than correctly segmented tumour voxels.

This indicates that, for this patient, predictive entropy was associated with segmentation errors.

### Case 2: BraTS2021_01035

The opposite pattern was observed.

Incorrectly segmented tumour voxels had lower mean entropy than correctly segmented voxels. This suggests that the model made confident but incorrect predictions.

### Test-set failure case: BraTS2021_01051

This patient had a relatively high WT Dice score of 0.9194 but substantially lower TC and ET Dice scores of 0.5791 and 0.5225, respectively.

This illustrates that good whole-tumour segmentation does not necessarily imply accurate segmentation of smaller tumour subregions.

### Key observation

Predictive entropy can help identify uncertain segmentation regions, but it does not consistently identify every segmentation error. Some incorrect predictions can have low entropy, indicating confident model failures.

---

## 8. Changes from the Original Proposal

The original proposal planned:

- 60 patients.
- Five-fold cross-validation.
- MONAI SegResNet.
- Whole-tumour and tumour-core segmentation.
- Softmax confidence analysis.
- Monte Carlo Dropout with eight stochastic passes.
- Deep ensembles with three models.
- Dice, HD95, error-detection AUROC, top-10% error capture, filtered Dice and ECE.

The final implementation differed from the proposal:

| Original proposal | Final implementation |
|---|---|
| 60 patients | 49 valid patients |
| Five-fold cross-validation | Fixed 35/7/7 train-validation-test split |
| SegResNet | MONAI 3D U-Net |
| WT and TC focus | WT, TC and ET evaluation |
| MC Dropout | Single-pass predictive entropy |
| Deep ensemble | Single trained model |
| Multiple uncertainty methods | Predictive entropy analysis |

The changes were made to complete a working segmentation and uncertainty-analysis pipeline within the available dataset and computational constraints.

The predeclared validation gates were not both achieved: the WT gate failed, while the TC gate passed.

The final test results are reported separately and do not change the validation-gate outcome.

---

## 9. Limitations

The project has several limitations:

1. The final dataset contains 49 patients rather than the originally planned 60.
2. The model uses a fixed train-validation-test split instead of five-fold cross-validation.
3. Only a single model was used for predictive entropy analysis.
4. Monte Carlo Dropout and deep ensemble uncertainty estimates were not implemented.
5. Predictive entropy does not consistently identify confident segmentation errors.
6. The validation results show that whole-tumour performance did not meet the predeclared target.
7. The small test set limits the generalisability of the reported performance.
8. The current reproduction workflow requires separately obtained dataset and checkpoint files.

---

## 10. Credits and Acknowledgements

### Dataset

BraTS 2021 dataset:

https://zenodo.org/records/19541844

### Reference repository

https://github.com/anirudhnbharadwaj/BraTS-2021

The reference repository was used as a dataset reference. The model checkpoint used in this project was trained locally.

### Libraries and frameworks

- PyTorch
- MONAI
- NumPy
- Pandas
- NiBabel
- Matplotlib
- Scikit-learn

No third-party pretrained model checkpoint was used for the reported experiment.

---

## 11. AI Declaration

AI tools were used during the development of this project for assistance with code structuring, debugging, plotting scripts, documentation, and report/presentation preparation.

All implementation decisions, experimental outputs, reported results, and project conclusions were reviewed and verified by the project author.

AI assistance is declared in accordance with the course submission requirements.

---

## 12. Repository

GitHub repository:

https://github.com/Rajat080905/brats2021-brain-tumor-segmentation

---

## 13. Modality Ablation Study

Two additional 3D U-Net models were independently trained to investigate the contribution of individual MRI modalities.

Unlike inference-time modality masking, these experiments retrained the models from scratch with reduced input channels.

### Configurations

| Configuration | Input modalities | Input channels |
|---|---|---:|
| Baseline | FLAIR, T1, T1ce, T2 | 4 |
| No-T1 | FLAIR, T1ce, T2 | 3 |
| No-FLAIR | T1, T1ce, T2 | 3 |

Both ablation models used the same training and validation patient split and the same general training configuration as the baseline.

### Validation results

| Configuration | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---:|---:|---:|---:|
| Baseline | 0.715593 | 0.760944 | 0.697007 | 0.724514 |
| No-T1 | 0.751728 | 0.723486 | 0.701086 | 0.725433 |
| No-FLAIR | 0.681569 | 0.723413 | 0.680995 | 0.695326 |

The No-T1 configuration achieved a marginally higher mean Dice than the baseline, while the No-FLAIR configuration achieved a lower mean Dice. The results suggest that modality contributions may vary across tumour regions.

These findings are preliminary. Each configuration represents one training run evaluated on seven validation patients; therefore, the results should not be interpreted as statistically conclusive evidence of modality importance.

### Reproducing the ablation experiments

The scripts are:

- `src/train_ablation.py` — trains the No-T1 configuration.
- `src/train_ablation_no_flair.py` — trains the No-FLAIR configuration.

From the repository directory, run:

```bash
python src/train_ablation.py
python src/train_ablation_no_flair.py

**After running it, don't proceed yet.** Just send me the output of:

```bash
tail -75 readme.md
The scripts expect the prepared dataset in the parent project directory:

Parent project directory/
├── Processed_BraTS/
│   ├── patients/
│   └── dataset_splits.csv
└── brats2021-brain-tumor-segmentation/

Training histories and checkpoints are saved in separate experiment directories in the parent project directory.

### Ablation result files

- results/ablation/modality_ablation_results.csv
- results/ablation/no_t1_training_history.csv
- results/ablation/no_flair_training_history.csv

Large checkpoints and MRI dataset files are excluded from GitHub and must be obtained or generated separately.
