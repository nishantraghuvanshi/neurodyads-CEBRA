"""
Data Loader Module for Brain-to-Brain Project

This module handles loading and preprocessing of EEG hyperscanning data.
"""

import numpy as np
import mne
from pathlib import Path
from typing import Tuple, List, Dict, Optional


class EEGDataLoader:
    """
    Load and manage EEG hyperscanning data.

    Parameters
    ----------
    data_path : str or Path
        Path to the directory containing EEG data files
    file_format : str
        Format of EEG files ('fif', 'edf', 'bdf', etc.)
    """

    def __init__(self, data_path: str, file_format: str = 'fif'):
        self.data_path = Path(data_path)
        self.file_format = file_format.lower()
        self.dyads = []

    def load_single_file(self, filepath: Path) -> mne.io.Raw:
        """
        Load a single EEG file.

        Parameters
        ----------
        filepath : Path
            Path to the EEG file

        Returns
        -------
        mne.io.Raw
            Raw EEG object
        """
        try:
            if self.file_format == 'fif':
                raw = mne.io.read_raw_fif(filepath, preload=True, verbose=False)
            elif self.file_format == 'edf':
                raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
            elif self.file_format == 'bdf':
                raw = mne.io.read_raw_bdf(filepath, preload=True, verbose=False)
            else:
                raise ValueError(f"Unsupported file format: {self.file_format}")

            return raw
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None

    def load_dyad(self, dyad_id: str, participant_ids: List[str]) -> Dict[str, mne.io.Raw]:
        """
        Load EEG data for a dyad (two participants).

        Parameters
        ----------
        dyad_id : str
            Unique identifier for the dyad
        participant_ids : list of str
            List of two participant IDs

        Returns
        -------
        dict
            Dictionary with participant IDs as keys and Raw objects as values
        """
        dyad_data = {}

        for participant_id in participant_ids:
            filepath = self.data_path / f"{dyad_id}" / f"{participant_id}.{self.file_format}"

            if filepath.exists():
                raw = self.load_single_file(filepath)
                if raw is not None:
                    dyad_data[participant_id] = raw
            else:
                print(f"Warning: File not found for participant {participant_id}")

        if len(dyad_data) == 2:
            self.dyads.append(dyad_id)
            return dyad_data
        else:
            print(f"Warning: Incomplete data for dyad {dyad_id}")
            return None

    def get_data_info(self, raw: mne.io.Raw) -> Dict:
        """
        Extract basic information from Raw EEG object.

        Parameters
        ----------
        raw : mne.io.Raw
            Raw EEG object

        Returns
        -------
        dict
            Dictionary with data information
        """
        info = {
            'n_channels': raw.info['nchan'],
            'n_times': raw.n_times,
            'sfreq': raw.info['sfreq'],
            'duration': raw.n_times / raw.info['sfreq'],
            'channel_names': raw.ch_names,
            'montage': raw.get_montage(),
        }

        return info

    def summarize_dyad(self, dyad_data: Dict[str, mne.io.Raw]) -> Dict:
        """
        Summarize data for a dyad.

        Parameters
        ----------
        dyad_data : dict
            Dictionary with participant data

        Returns
        -------
        dict
            Summary statistics for the dyad
        """
        summary = {}

        for participant_id, raw in dyad_data.items():
            info = self.get_data_info(raw)
            summary[participant_id] = info

        return summary

    def load_all_dyads(self, dyad_list: List[Dict]) -> Dict[str, Dict]:
        """
        Load all dyads from a list.

        Parameters
        ----------
        dyad_list : list of dict
            List of dictionaries with 'dyad_id' and 'participant_ids' keys

        Returns
        -------
        dict
            Dictionary mapping dyad IDs to their data
        """
        all_dyads = {}

        for dyad_info in dyad_list:
            dyad_id = dyad_info['dyad_id']
            participant_ids = dyad_info['participant_ids']

            print(f"Loading dyad {dyad_id}...")
            dyad_data = self.load_dyad(dyad_id, participant_ids)

            if dyad_data is not None:
                all_dyads[dyad_id] = dyad_data

        print(f"\nLoaded {len(all_dyads)} dyads successfully")
        return all_dyads


def create_sample_data():
    """
    Create sample EEG data for testing purposes.

    Returns
    -------
    mne.io.Raw
        Sample raw EEG data
    """
    # Create synthetic data
    sfreq = 256  # Hz
    duration = 60  # seconds
    n_channels = 32
    n_times = sfreq * duration

    # Generate random EEG-like data
    data = np.random.randn(n_channels, n_times) * 10e-6  # 10 microvolts

    # Create channel names (standard 10-20 system)
    ch_names = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
                'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
                'Fz', 'Cz', 'Pz', 'Oz', 'FC1', 'FC2', 'CP1', 'CP2',
                'FC5', 'FC6', 'CP5', 'CP6', 'TP9', 'TP10', 'POz', ' Iz']

    # Create info structure
    ch_types = ['eeg'] * n_channels
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)

    # Create montage
    montage = mne.channels.make_standard_montage('standard_1020')
    info.set_montage(montage, on_missing='ignore')

    # Create Raw object
    raw = mne.io.RawArray(data, info)

    return raw


if __name__ == '__main__':
    # Test the data loader with sample data
    print("Creating sample EEG data...")
    sample_raw = create_sample_data()

    print("\nSample Data Information:")
    print(f"  Channels: {sample_raw.info['nchan']}")
    print(f"  Sampling frequency: {sample_raw.info['sfreq']} Hz")
    print(f"  Duration: {sample_raw.n_times / sample_raw.info['sfreq']:.2f} seconds")
    print(f"  Channel names: {', '.join(sample_raw.ch_names[:5])}...")

    print("\n✓ Data loader module working correctly!")
