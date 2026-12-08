# CURVAS-PDACVI — Uncertainty-Aware Multi-Rater 3D PDAC Segmentation

Complete implementation for the **CURVAS-PDACVI** (*Pancreatic Adenocarcinoma Vascular Invasion*) Grand Challenge ([curvas-pdacvi.grand-challenge.org](https://curvas-pdacvi.grand-challenge.org/)).

## Challenge Problem & Solution Architecture

- **Clinical Problem**: Pancreatic Ductal Adenocarcinoma (PDAC) boundary delineation exhibits high inter-rater variability across radiologists, directly impacting **Vascular Invasion (VI)** assessment for **PORTA**, **SMV**, **AORTA**, **CELIAC TRUNK**, and **SMA**.
- **Dataset Layout** ([Zenodo Record 15720085](https://zenodo.org/records/15720085)):
  - `image.nii.gz` (contrast-enhanced abdominal CT)
  - `annotation_1.nii.gz` .. `annotation_5.nii.gz` (5 independent expert PDAC labels)
  - `annotation_staple.nii.gz` (STAPLE consensus label)
  - `annotation_vascular.nii.gz` (`1=Porta`, `2=SMV`, `3=Aorta`, `4=Celiac Trunk`, `5=SMA`)
- **Model & Training Strategy**:
  1. **Abdominal CT Windowing (`curvas/preprocessing.py`)**: Soft-tissue HU clipping `[-125, 275]`, z-score normalization, and PDAC/vessel-biased 3D patch sampling.
  2. **3D Residual UNet with Deep Supervision & Gradient Checkpointing (`curvas/model.py`)**: Auto-scales patch dimensions (`64x96x96` on 4 GB VRAM GTX 1650 up to `96x128x128` on 16+ GB GPUs) with FP16 AMP.
  3. **Multi-Rater Calibration & Volume Loss (`curvas/losses.py`)**: Optimizes soft 5-rater consensus BCE (vessel-boundary weighted), differentiable multi-threshold Dice (`0.15..0.7`), and volume consistency loss.
  4. **Post-Hoc Temperature Scaling (`curvas/calibration.py`)**: Fits scalar $T^*$ on validation probabilities to minimize 5-rater **Expected Calibration Error (ECE)**.
  5. **Official Evaluation Suite (`curvas/metrics.py`)**: Implements **Classic DSC**, **Thresholding DSC** (6 levels `0.1..0.8`), **5-Rater ECE**, **Gaussian Volume CRPS**, and **5-Vessel VI Wasserstein Distance** across `cor`, `sag`, and `ax` planes.
  6. **Grand Challenge Container (`Dockerfile`, `inference.py`)**: Reads `/input/images/thoracic-abdominal-ct/*.mha` and writes `/output/images/pdac-segmentation/*.mha` + `/output/images/pdac-confidence/*.mha` via `SimpleITK`.

---

## Step-by-Step Instructions to Run

### 1. Setup Environment
```powershell
cd C:\Users\ASUS\curvas-pdacvi
.\setup.ps1
```

### 2. Run the Instant End-to-End Smoke Test (Synthetic 3D Data)
Verifies data loading, 3D AMP training, temperature calibration, all 4 official challenge metrics, and Grand Challenge `.mha` inference in under a minute:
```powershell
.\run_demo.ps1
```

### 3. Train on the Official CURVAS-PDACVI Dataset (40 CT Scans, ~5.2 GB)
```powershell
# Download and extract Zenodo training_set.zip into .\data\raw
.\.venv\Scripts\python.exe -m curvas download --out-dir .\data\raw

# Train full 3D model (auto-tuned for your GPU VRAM + CPU cores)
.\.venv\Scripts\python.exe -m curvas train --data-dir .\data\raw --out-dir .\checkpoints --epochs 80

# Calibrate probabilities against the 5 raters
.\.venv\Scripts\python.exe -m curvas calibrate --data-dir .\data\raw --checkpoint-dir .\checkpoints

# Evaluate Classic DSC, Thresh-DSC, 5-Rater ECE, Volume CRPS, and 5-Vessel VI Wasserstein
.\.venv\Scripts\python.exe -m curvas evaluate --data-dir .\data\raw --checkpoint-dir .\checkpoints
```

### 4. Launch the End-to-End Web Interface
```powershell
.\run_ui.ps1
```
Open **http://127.0.0.1:8002** in your browser to upload `.nii.gz`/`.mha` CT scans or run inference on dataset cases, explore axial/coronal/sagittal slices with probability heatmaps and 5-vessel overlays, launch training/calibration/evaluation jobs, and view official metrics.

### 5. Build Grand Challenge Submission Container (Linux/Docker)
```bash
docker build -t curvas-pdacvi-submission .
```
