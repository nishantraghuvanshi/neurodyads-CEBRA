# Brain-to-Brain EEG Dataset

Raw hyperscanning EEG recordings for the NeuroDyads pre-task.

## Files

| File | Description | Size |
|------|-------------|------|
| `Speaker.edf` | Speaker EEG recording during emotionally valenced conversation | 9.9 MB |
| `Listener.edf` | Listener EEG recording (simultaneous with Speaker) | 9.9 MB |

## Recording Specifications

- **Channels**: 65 per participant (64 EEG + 1 VREF reference)
- **Sampling Rate**: 250 Hz
- **Duration**: ~303 seconds per participant
- **Format**: European Data Format (.edf)
- **Task**: Emotionally valenced conversation
- **Conditions**: 2 (positive affect, negative affect)
- **Segments**: 4 total (2 positive, 2 negative), ~148 seconds each

## DIN1 Event Markers

The two files have different event marker structures:

- **Speaker.edf** has 5 events: Vbeg (0.71s), START+ (0.79s), END+ (148.56s), START- (148.84s), Vend (302.43s)
- **Listener.edf** has 3 events: START+ (0.79s), END+ (148.56s), START- (148.84s)

The Speaker file includes technical markers (Vbeg, Vend) absent from the Listener file. Use **positional indexing** to handle this asymmetry (see notebooks for implementation).

## Source Modules (`src/`)

| Module | Purpose |
|--------|---------|
| `data_loader.py` | Load EEG data from EDF/FIF/BDF formats |
| `preprocessing.py` | Filtering, DIN1 segmentation, VREF removal, ICA, z-normalization |
| `cebra_pipeline.py` | CEBRA model training and embedding generation |

## Usage

```python
import mne

raw_speaker = mne.io.read_raw_edf('Speaker.edf', preload=True)
raw_listener = mne.io.read_raw_edf('Listener.edf', preload=True)

print(f"Speaker: {raw_speaker.info['nchan']} channels, {raw_speaker.n_times} samples")
print(f"Listener: {raw_listener.info['nchan']} channels, {raw_listener.n_times} samples")
```

Notebooks 07-10 in `../notebooks/` handle the full preprocessing pipeline starting from these raw files.
