# NeuroDyads: Brain-to-Brain Affective Decoding Using Hyperscanning EEG

**GSoC 2026 Pre-Task Submission | ML4SCI**

This repository contains my completed pre-task work for the NeuroDyads project. I built a CEBRA-based decoder that classifies emotional valence (positive vs. negative affect) from dual-brain EEG hyperscanning recordings, validated it through five complementary strategies, and optimized it across 16 hyperparameter configurations.

## Results Summary

| Metric | Value |
|--------|-------|
| Time-Series CV R² | 0.7877 |
| Classification Accuracy | 100% |
| Permutation Test p-value | < 0.001 |
| Bootstrap 95% CI | [0.9999, 1.0000] |

All 16 hyperparameter configurations converge to R² ~ 0.79, confirming the system is data-limited (not model-limited) and motivating multi-dyad scaling as the GSoC project goal.

## Repository Structure

```
.
├── notebooks/                          # Core analysis notebooks (run in order)
│   ├── 07_gs2026_neurodyads_task.ipynb     # Baseline CEBRA decoder
│   ├── 08_statistical_validation.ipynb     # Permutation tests, bootstrap CI, metrics
│   ├── 09_enhanced_preprocessing.ipynb     # ICA, filtering, bad channel detection
│   └── 10_cebra_optimization.ipynb         # 16-config hyperparameter grid search
│
├── brain-to-brain-dataset/             # Raw EEG data + source modules
│   ├── Speaker.edf                         # Speaker EEG (65ch, 250Hz, ~303s)
│   ├── Listener.edf                        # Listener EEG (65ch, 250Hz, ~303s)
│   ├── src/                                # Reusable Python modules
│   │   ├── data_loader.py
│   │   ├── preprocessing.py
│   │   └── cebra_pipeline.py
│   └── README.md
│
├── brain-to-brain-pretrained/          # Pre-trained models + outputs
│   ├── models/                             # Saved CEBRA checkpoints
│   │   ├── cebra_gs2026_model.pt
│   │   └── cebra_gs2026_model_control.pt
│   ├── embeddings/                         # Generated embeddings + labels
│   │   ├── cebra_gs2026_embeddings.npy
│   │   └── cebra_gs2026_labels.npy
│   ├── results/                            # Visualization outputs
│   └── README.md
│
└── README.md                           # This file
```

## How to Run

All notebooks were developed and executed on **Kaggle** (free GPU/TPU runtime). You can run them locally or upload to Kaggle and attach the dataset as input.

### Setup (Local)

```bash
git clone https://github.com/nishantraghuvanshi/neurodyads-CEBRA.git
cd neurodyads-CEBRA
pip install -r requirements.txt
```

### Setup (Kaggle)

1. Upload `brain-to-brain-dataset/` and `brain-to-brain-pretrained/` as Kaggle datasets
2. Add them as input to your notebook
3. Update file paths in the notebook cells to point to `/kaggle/input/`
4. For Notebook 07 (CEBRA training), set the accelerator to **GPU T4 x2** in the notebook settings sidebar

### Running the Notebooks

**Notebook 07 is the main pre-task submission.** Notebooks 08-10 are additional work I did to strengthen the results with statistical validation, better preprocessing, and hyperparameter optimization.

Run in order. Each notebook builds on the outputs of the previous one.

1. **Notebook 07** (Main Task): Loads raw EEG, applies DIN1 segmentation with positional indexing, removes VREF, concatenates speaker + listener (128 channels), trains CEBRA with time_delta conditioning, decodes with Ridge regression. Saves the trained model and embeddings to `brain-to-brain-pretrained/`.

2. **Notebook 08** (Validation): Loads saved model and embeddings. Runs permutation testing (1000 iterations), computes bootstrap confidence intervals, generates classification metrics (accuracy, precision, recall, F1, AUC-ROC).

3. **Notebook 09** (Preprocessing): Adds band-pass filtering (0.1-45 Hz), baseline correction, automatic bad channel detection (Z-score > 3.0), enhanced ICA artifact removal. Retrains and compares.

4. **Notebook 10** (Optimization): Grid search over 16 configurations testing embedding dimensions (2, 3, 8, 16), temperatures, learning rates, and batch sizes. Discovers 2D = 3D performance.

### Using Pre-trained Outputs Directly

If you want to skip training and go straight to analysis:

```python
import numpy as np
import cebra

# Load pre-trained model
model = cebra.CEBRA.load('brain-to-brain-pretrained/models/cebra_gs2026_model.pt')

# Load embeddings and labels
embeddings = np.load('brain-to-brain-pretrained/embeddings/cebra_gs2026_embeddings.npy')
labels = np.load('brain-to-brain-pretrained/embeddings/cebra_gs2026_labels.npy')
```

## Pipeline Overview

```
Raw EEG (.edf, 65ch, 250Hz)
  → DIN1 Segmentation (positional indexing)
  → VREF Removal (65 → 64 channels)
  → ICA Artifact Removal
  → Z-Normalization (per channel)
  → Concatenation (Speaker 64 + Listener 64 = 128ch)
  → CEBRA Training (2D embeddings, time_delta conditioning)
  → Ridge Regression Decoding
  → 5-Strategy Validation
```

## Key Technical Decisions

- **DIN1 Positional Indexing**: Speaker has 5 events (skip Vbeg/Vend, use middle 3); Listener has 3 events (use all). Code-based detection fails because Vbeg/Vend get misclassified.
- **Temporal Conditioning**: `conditional='time_delta'` is essential. Without it, R² drops from 0.79 to 0.60.
- **2D Embeddings**: Match 3D performance exactly (R² = 0.7877 for both), enabling interpretable visualization.

## Requirements

- Python >= 3.9
- MNE >= 1.5.1
- CEBRA >= 0.4.0
- PyTorch >= 2.0.1
- scikit-learn >= 1.3.0
- NumPy, SciPy, Matplotlib

## Author

Nishant Raghuvanshi | BITS Pilani, K.K. Birla Goa Campus
