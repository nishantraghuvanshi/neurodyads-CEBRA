"""
Preprocessing Module for Brain-to-Brain Project

This module handles signal filtering, epoching, and normalization of EEG data.
"""

import numpy as np
import mne
from typing import Tuple, Optional, List


def preprocess_eeg(raw: mne.io.Raw,
                   l_freq: float = 1.0,
                   h_freq: float = 50.0,
                   notch_freq: Optional[float] = 60.0,
                   normalize: bool = True) -> mne.io.Raw:
    """
    Preprocess raw EEG data with filtering and normalization.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data
    l_freq : float
        Low cutoff frequency for high-pass filter (Hz). Default: 1.0
    h_freq : float
        High cutoff frequency for low-pass filter (Hz). Default: 50.0
    notch_freq : float or None
        Notch filter frequency to remove line noise (Hz). Default: 60.0
    normalize : bool
        Whether to z-score normalize the data. Default: True

    Returns
    -------
    mne.io.Raw
        Preprocessed raw EEG data
    """
    # Make a copy to avoid modifying original
    raw_filtered = raw.copy()

    # Apply bandpass filter
    print(f"Applying bandpass filter: {l_freq}-{h_freq} Hz")
    raw_filtered.filter(l_freq=l_freq, h_freq=h_freq,
                        picks='eeg', method='fir', phase='zero')

    # Apply notch filter to remove line noise
    if notch_freq is not None:
        print(f"Applying notch filter at {notch_freq} Hz")
        raw_filtered.notch_filter(freqs=notch_freq,
                                  picks='eeg',
                                  method='fir')

    # Z-score normalization
    if normalize:
        print("Applying z-score normalization")
        data = raw_filtered.get_data()
        mean = data.mean(axis=1, keepdims=True)
        std = data.std(axis=1, keepdims=True)
        data_normalized = (data - mean) / (std + 1e-8)  # Add epsilon for numerical stability

        # Create new Raw object with normalized data
        raw_filtered = mne.io.RawArray(data_normalized,
                                       raw_filtered.info)

    print("✓ Preprocessing complete")
    return raw_filtered


def epoch_data(raw: mne.io.Raw,
               events: np.ndarray,
               event_id: dict,
               tmin: float = -0.5,
               tmax: float = 1.5,
               baseline: Optional[Tuple[float, float]] = None) -> mne.Epochs:
    """
    Epoch continuous EEG data around events.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed raw EEG data
    events : np.ndarray
        Event array from mne.find_events()
    event_id : dict
        Dictionary mapping event names to IDs
    tmin : float
        Start time before event (seconds). Default: -0.5
    tmax : float
        End time after event (seconds). Default: 1.5
    baseline : tuple or None
        Baseline correction period (min, max). Default: None

    Returns
    -------
    mne.Epochs
        Epochized data
    """
    print(f"Creating epochs: {tmin} to {tmax} seconds around events")

    epochs = mne.Epochs(raw,
                       events,
                       event_id=event_id,
                       tmin=tmin,
                       tmax=tmax,
                       baseline=baseline,
                       picks='eeg',
                       preload=True,
                       verbose=False)

    print(f"✓ Created {len(epochs)} epochs")
    return epochs


def create_epochs_from_annotations(raw: mne.io.Raw,
                                   event_names: List[str],
                                   tmin: float = -0.5,
                                   tmax: float = 1.5) -> mne.Epochs:
    """
    Create epochs from annotations in the raw file.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data with annotations
    event_names : list of str
        List of event annotation names to epoch
    tmin : float
        Start time before event (seconds). Default: -0.5
    tmax : float
        End time after event (seconds). Default: 1.5

    Returns
    -------
    mne.Epochs
        Epochized data
    """
    # Filter annotations by event names
    annotations = raw.annotations
    selected_events = [ann for ann in annotations
                      if ann['description'] in event_names]

    if len(selected_events) == 0:
        print("Warning: No matching annotations found")
        return None

    print(f"Found {len(selected_events)} events")

    # Create event array
    events, event_id = mne.events_from_annotations(raw,
                                                   event_id=event_names,
                                                   verbose=False)

    # Create epochs
    epochs = epoch_data(raw, events, event_id, tmin=tmin, tmax=tmax)

    return epochs


def compute_psd(epochs: mne.Epochs,
                fmin: float = 1.0,
                fmax: float = 50.0) -> mne.time_frequency.EpochsSpectrum:
    """
    Compute power spectral density for epochs.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochized data
    fmin : float
        Minimum frequency. Default: 1.0
    fmax : float
        Maximum frequency. Default: 50.0

    Returns
    -------
    mne.time_frequency.EpochsSpectrum
        PSD computed for epochs
    """
    print(f"Computing PSD: {fmin}-{fmax} Hz")
    spectrum = epochs.compute_psd(fmin=fmin, fmax=fmax, verbose=False)
    print("✓ PSD computation complete")
    return spectrum


def extract_frequency_bands(raw: mne.io.Raw) -> dict:
    """
    Extract power in standard EEG frequency bands.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data

    Returns
    -------
    dict
        Dictionary with band names as keys and average power as values
    """
    # Define frequency bands
    bands = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 50)
    }

    band_powers = {}

    for band_name, (fmin, fmax) in bands.items():
        # Filter in band
        raw_band = raw.copy().filter(fmin, fmax, picks='eeg', verbose=False)

        # Compute power
        data = raw_band.get_data()
        power = np.mean(data ** 2)

        band_powers[band_name] = power

    return band_powers


def apply_artifact_rejection(epochs: mne.Epochs,
                             reject_params: Optional[dict] = None) -> mne.Epochs:
    """
    Apply artifact rejection to epochs.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochized data
    reject_params : dict or None
        Rejection parameters. Default: {'eeg': 150e-6} (150 µV)

    Returns
    -------
    mne.Epochs
        Cleaned epochs
    """
    if reject_params is None:
        reject_params = {'eeg': 150e-6}  # 150 microvolts

    print(f"Applying artifact rejection: {reject_params}")

    # Drop bad epochs
    epochs_clean = epochs.copy().drop_bad(reject=reject_params)

    print(f"✓ Kept {len(epochs_clean)}/{len(epochs)} epochs")

    return epochs_clean


def create_sliding_windows(raw: mne.io.Raw,
                          window_size: float = 2.0,
                          overlap: float = 0.5) -> List[mne.io.Raw]:
    """
    Create overlapping sliding windows from continuous data.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data
    window_size : float
        Window size in seconds. Default: 2.0
    overlap : float
        Overlap between windows (0-1). Default: 0.5

    Returns
    -------
    list of mne.io.Raw
        List of windowed data segments
    """
    sfreq = raw.info['sfreq']
    window_samples = int(window_size * sfreq)
    step_samples = int(window_samples * (1 - overlap))

    n_samples = raw.n_times
    windows = []

    start_idx = 0
    window_num = 0

    while start_idx + window_samples <= n_samples:
        stop_idx = start_idx + window_samples

        # Extract window
        window_data = raw.get_data(start=start_idx, stop=stop_idx)
        window_raw = mne.io.RawArray(window_data, raw.info)

        windows.append(window_raw)
        window_num += 1

        start_idx += step_samples

    print(f"✓ Created {len(windows)} windows (size: {window_size}s, overlap: {overlap*100}%)")

    return windows


if __name__ == '__main__':
    # Test preprocessing with sample data
    from data_loader import create_sample_data

    print("Creating sample EEG data...")
    raw = create_sample_data()

    print("\nTesting preprocessing pipeline...")
    raw_preprocessed = preprocess_eeg(raw,
                                      l_freq=1.0,
                                      h_freq=50.0,
                                      notch_freq=60.0,
                                      normalize=True)

    print("\nComputing frequency band powers...")
    band_powers = extract_frequency_bands(raw_preprocessed)
    print("Frequency band powers:")
    for band, power in band_powers.items():
        print(f"  {band:8s}: {power:.2e}")

    print("\n✓ Preprocessing module working correctly!")
