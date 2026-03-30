"""
CEBRA Pipeline Module for Brain-to-Brain Project

This module handles CEBRA (Contrastive Embedding of Neural Data) model training
and embedding generation.
"""

import numpy as np
import cebra
from cebra import CEBRA
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Tuple, Dict, Union
import mne


def train_cebra_model(neural_data: np.ndarray,
                     behavioral_labels: Optional[np.ndarray] = None,
                     embedding_dimension: int = 64,
                     model_architecture: str = 'offset10-model',
                     batch_size: int = 512,
                     learning_rate: float = 3e-4,
                     max_iterations: int = 10000,
                     verbose: bool = True) -> CEBRA:
    """
    Train a CEBRA model on neural data.

    Parameters
    ----------
    neural_data : np.ndarray
        Neural data of shape (n_samples, n_features) or (n_samples, time, n_features)
    behavioral_labels : np.ndarray or None
        Behavioral labels for supervised learning. If None, uses self-supervised
    embedding_dimension : int
        Dimension of the embedding space. Default: 64
    model_architecture : str
        CEBRA model architecture. Default: 'offset10-model'
    batch_size : int
        Training batch size. Default: 512
    learning_rate : float
        Learning rate for optimizer. Default: 3e-4
    max_iterations : int
        Maximum number of training iterations. Default: 10000
    verbose : bool
        Whether to print training progress. Default: True

    Returns
    -------
    CEBRA
        Trained CEBRA model
    """
    print(f"Training CEBRA model...")
    print(f"  Neural data shape: {neural_data.shape}")
    print(f"  Embedding dimension: {embedding_dimension}")
    print(f"  Architecture: {model_architecture}")
    print(f"  Max iterations: {max_iterations}")

    # Ensure data is in correct format for CEBRA
    # CEBRA expects 2D or 3D data, but NOT 3D for supervised learning
    if neural_data.ndim == 3:
        # Reshape 3D to 2D for supervised: (n_samples, time, features) -> (n_samples, features)
        # For time series, keep the temporal dimension
        neural_data = neural_data.reshape(neural_data.shape[0], -1)

    # Create CEBRA model
    model = CEBRA(model_architecture=model_architecture,
                  batch_size=batch_size,
                  learning_rate=learning_rate,
                  temperature=1.0,
                  output_dimension=embedding_dimension,
                  max_iterations=max_iterations,
                  verbose=verbose,
                  device='cuda' if torch.cuda.is_available() else 'cpu')

    # Fit model
    if behavioral_labels is not None:
        print("Using supervised learning with behavioral labels")
        # Ensure labels are 1D
        behavioral_labels = behavioral_labels.flatten()
        model.fit(neural_data, behavioral_labels)
    else:
        print("Using self-supervised learning")
        model.fit(neural_data)

    print("✓ Model training complete")
    return model


def generate_embeddings(model: CEBRA,
                       neural_data: np.ndarray) -> np.ndarray:
    """
    Generate embeddings using trained CEBRA model.

    Parameters
    ----------
    model : CEBRA
        Trained CEBRA model
    neural_data : np.ndarray
        Neural data to embed

    Returns
    -------
    np.ndarray
        Embeddings of shape (n_samples, embedding_dimension)
    """
    print(f"Generating embeddings for data shape: {neural_data.shape}")

    # Ensure data is in correct format (2D for transform)
    if neural_data.ndim == 3:
        neural_data = neural_data.reshape(neural_data.shape[0], -1)

    # Generate embeddings
    embeddings = model.transform(neural_data)

    print(f"✓ Generated embeddings: {embeddings.shape}")
    return embeddings


def save_embeddings(embeddings: np.ndarray,
                   metadata: dict,
                   filepath: Path) -> None:
    """
    Save embeddings and metadata to disk.

    Parameters
    ----------
    embeddings : np.ndarray
        Embedding array
    metadata : dict
        Metadata dictionary (participant_id, dyad_id, etc.)
    filepath : Path
        Output filepath (will be .npz format)
    """
    filepath = Path(filepath).with_suffix('.npz')

    print(f"Saving embeddings to: {filepath}")

    np.savez(filepath,
             embeddings=embeddings,
             **metadata)

    print("✓ Embeddings saved")


def load_embeddings(filepath: Path) -> Tuple[np.ndarray, dict]:
    """
    Load embeddings from disk.

    Parameters
    ----------
    filepath : Path
        Path to .npz file

    Returns
    -------
    embeddings : np.ndarray
        Embedding array
    metadata : dict
        Metadata dictionary
    """
    filepath = Path(filepath)

    print(f"Loading embeddings from: {filepath}")

    data = np.load(filepath)
    embeddings = data['embeddings']
    metadata = {key: data[key] for key in data.files if key != 'embeddings'}

    print(f"✓ Loaded embeddings: {embeddings.shape}")
    return embeddings, metadata


def prepare_data_for_cebra(raw: mne.io.Raw,
                            labels: Optional[np.ndarray] = None,
                            downsample: Optional[int] = 4) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Prepare MNE Raw object for CEBRA.

    🔥 FIXED 2026-03-06: Now properly supports downsample=None for full resolution!

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed raw EEG data
    labels : np.ndarray or None
        Behavioral labels (optional)
    downsample : int or None
        Downsampling factor. Use None for full resolution (250 Hz). Default: 4

    Returns
    -------
    neural_data : np.ndarray
        Neural data ready for CEBRA (shape: n_timepoints × n_channels)
    labels : np.ndarray or None
        Labels (downsampled if provided, aligned with neural_data)

    Examples
    --------
    >>> # Full resolution (250 Hz)
    >>> neural, labels = prepare_data_for_cebra(raw, downsample=None)
    >>> print(neural.shape)
    (75700, 65)  # Full 303 seconds @ 250 Hz

    >>> # Downsampled (62.5 Hz)
    >>> neural, labels = prepare_data_for_cebra(raw, downsample=4)
    >>> print(neural.shape)
    (18925, 65)  # 303 seconds @ 62.5 Hz
    """
    print("Preparing data for CEBRA...")

    # Get data
    data = raw.get_data()  # Shape: (n_channels, n_timepoints)

    # Transpose to (n_timepoints, n_channels)
    data = data.T

    # 🔥 FIX: Properly handle downsample=None for full resolution
    if downsample is not None and downsample > 1:
        print(f"Downsampling by factor of {downsample}")
        data = data[::downsample, :]
        if labels is not None:
            labels = labels[::downsample]
    elif downsample is None:
        print("🔥 Using FULL RESOLUTION (no downsampling)")
        print(f"  Original sampling rate: {raw.info['sfreq']} Hz")
        print(f"  Data shape: {data.shape}")
        print(f"  Duration: {data.shape[0] / raw.info['sfreq']:.1f} seconds")

    print(f"Data shape after preparation: {data.shape}")

    # Show comparison
    if downsample is None:
        expected_samples = int(raw.n_times)
        actual_samples = data.shape[0]
        print(f"  ✅ Full resolution: {actual_samples} samples @ {raw.info['sfreq']} Hz")
        print(f"  (vs downsampled: {expected_samples // 4} samples @ {raw.info['sfreq'] / 4:.1f} Hz)")

    return data, labels

def create_cebra_input_from_epochs(epochs: mne.Epochs,
                                  labels: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Create CEBRA input from MNE Epochs.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochized data
    labels : np.ndarray or None
        Per-epoch labels

    Returns
    -------
    neural_data : np.ndarray
        Neural data ready for CEBRA
    """
    print("Creating CEBRA input from epochs...")

    # Get data as array (n_epochs, n_channels, n_times)
    data = epochs.get_data()

    # Reshape to combine epochs and timepoints
    # For CEBRA: (n_epochs * n_times, n_channels)
    n_epochs, n_channels, n_times = data.shape
    data_reshaped = data.reshape(n_epochs * n_times, n_channels)

    print(f"Input shape: {data_reshaped.shape}")

    return data_reshaped


def compute_embedding_similarity(embeddings1: np.ndarray,
                                embeddings2: np.ndarray,
                                method: str = 'correlation') -> np.ndarray:
    """
    Compute similarity between two sets of embeddings.

    Parameters
    ----------
    embeddings1 : np.ndarray
        First set of embeddings (n_samples1, embedding_dim)
    embeddings2 : np.ndarray
        Second set of embeddings (n_samples2, embedding_dim)
    method : str
        Similarity metric ('correlation' or 'cosine'). Default: 'correlation'

    Returns
    -------
    similarity_matrix : np.ndarray
        Similarity matrix (n_samples1, n_samples2)
    """
    from scipy.spatial.distance import cdist

    print(f"Computing {method} similarity...")

    if method == 'correlation':
        # Use 1 - correlation distance
        similarity = 1 - cdist(embeddings1, embeddings2, metric='correlation')
    elif method == 'cosine':
        # Use 1 - cosine distance
        similarity = 1 - cdist(embeddings1, embeddings2, metric='cosine')
    else:
        raise ValueError(f"Unknown similarity method: {method}")

    print(f"✓ Similarity matrix: {similarity.shape}")
    return similarity


def visualize_embeddings(embeddings: np.ndarray,
                        labels: Optional[np.ndarray] = None,
                        method: str = 'umap',
                        n_components: int = 2) -> np.ndarray:
    """
    Visualize embeddings using dimensionality reduction.

    Parameters
    ----------
    embeddings : np.ndarray
        Embeddings to visualize (n_samples, embedding_dim)
    labels : np.ndarray or None
        Labels for coloring
    method : str
        Reduction method ('umap', 'tsne', or 'pca'). Default: 'umap'
    n_components : int
        Number of components for visualization. Default: 2

    Returns
    -------
    reduced_embeddings : np.ndarray
        Dimensionally-reduced embeddings
    """
    print(f"Visualizing embeddings using {method.upper()}...")

    if method == 'umap':
        try:
            import umap
            reducer = umap.UMAP(n_components=n_components, random_state=42)
        except ImportError:
            print("UMAP not installed, using PCA instead")
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=n_components, random_state=42)
            method = 'pca'

    elif method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=n_components, random_state=42)

    elif method == 'pca':
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=n_components, random_state=42)

    else:
        raise ValueError(f"Unknown method: {method}")

    reduced = reducer.fit_transform(embeddings)

    print(f"✓ Reduced embeddings: {reduced.shape}")
    return reduced


if __name__ == '__main__':
    # Test CEBRA pipeline with sample data
    from data_loader import create_sample_data

    print("Creating sample EEG data...")
    raw = create_sample_data()

    # Prepare data for CEBRA
    print("\nPreparing data for CEBRA...")
    neural_data, _ = prepare_data_for_cebra(raw, downsample=4)

    # Create simple labels (just for testing)
    labels = np.random.randint(0, 2, size=neural_data.shape[0])

    # Train CEBRA model (small iterations for testing)
    print("\nTraining CEBRA model...")
    model = train_cebra_model(neural_data,
                             behavioral_labels=labels,
                             embedding_dimension=32,
                             max_iterations=100,
                             verbose=False)

    # Generate embeddings
    print("\nGenerating embeddings...")
    embeddings = generate_embeddings(model, neural_data[:100])

    print(f"\nEmbedding shape: {embeddings.shape}")
    print(f"Embedding range: [{embeddings.min():.3f}, {embeddings.max():.3f}]")

    print("\n✓ CEBRA pipeline module working correctly!")
