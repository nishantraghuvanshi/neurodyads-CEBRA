# Pre-trained Models and Outputs

Saved outputs from the CEBRA decoder pipeline. These allow you to reproduce results or run downstream analysis without retraining from scratch.

## Contents

### `models/`

| File | Description |
|------|-------------|
| `cebra_gs2026_model.pt` | Trained CEBRA model (offset10-model, 3D embeddings, time_delta conditioning, 5000 iterations) |
| `cebra_gs2026_model_control.pt` | Control model trained on shuffled labels (for permutation testing baseline) |

**Loading a model:**
```python
import cebra
model = cebra.CEBRA.load('models/cebra_gs2026_model.pt')
embeddings = model.transform(neural_data)  # neural_data shape: (n_timepoints, 128)
```

### `embeddings/`

| File | Shape | Description |
|------|-------|-------------|
| `cebra_gs2026_embeddings.npy` | (n_timepoints, 3) | 3D CEBRA embeddings from the trained model |
| `cebra_gs2026_labels.npy` | (n_timepoints,) | Binary affect labels (0 = negative, 1 = positive) |

**Loading embeddings:**
```python
import numpy as np
embeddings = np.load('embeddings/cebra_gs2026_embeddings.npy')
labels = np.load('embeddings/cebra_gs2026_labels.npy')
```

### `results/`

Visualization outputs from the baseline analysis:

| File | Description |
|------|-------------|
| `embedding_3d_geometry.png` | 3D scatter plot of CEBRA embeddings colored by affect condition |
| `psd_Speaker_positive.png` | Power spectral density for Speaker during positive affect |
| `psd_Speaker_negative.png` | Power spectral density for Speaker during negative affect |
| `psd_Listener_positive.png` | Power spectral density for Listener during positive affect |
| `psd_Listener_negative.png` | Power spectral density for Listener during negative affect |

## When to Use These

- **Skip training, go straight to validation**: Load `embeddings/` and `labels` directly in Notebook 08
- **Compare your retrained model**: Train a new model in Notebook 09 or 10, then compare against these saved embeddings
- **Reproduce PSD analysis**: The result PNGs show frequency-domain characteristics of the raw data per condition

## Model Configuration

The saved model was trained with:
```python
cebra.CEBRA(
    model_architecture='offset10-model',
    output_dimension=3,
    temperature=1.12,
    learning_rate=3e-4,
    conditional='time_delta',
    time_offsets=10,
    batch_size=512,
    max_iterations=5000
)
```

The optimized configuration (found in Notebook 10) uses `output_dimension=2, temperature=0.8, learning_rate=1e-4, batch_size=256` and achieves the same R² = 0.7877.
