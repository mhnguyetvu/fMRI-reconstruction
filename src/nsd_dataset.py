"""
nsd_dataset.py — PyTorch Dataset for NSD fMRI beta maps.

This module provides a PyTorch Dataset that pairs:
  - Image features (from a pretrained encoder or mock embeddings)
  - fMRI beta vectors (from the NIfTI beta file)

Two modes:
  1. MOCK MODE: Uses random image embeddings for testing the pipeline
     without real image metadata. This is the default for getting started.

  2. REAL MODE: Uses precomputed image feature vectors and a metadata CSV
     that maps trial indices to image IDs.

Memory considerations:
  The beta file is ~2.6 GB. We load it once and select only the needed
  voxels (using top-K variance or a mask), resulting in a manageable
  (n_trials, n_selected_voxels) matrix.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import set_seed


# =============================================================================
# Voxel Selection
# =============================================================================

def select_top_k_voxels(
    data_4d: np.ndarray,
    k: int,
    trial_axis: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select the K voxels with the highest variance across trials.

    Why select voxels?
    - A full brain has ~700K voxels, but most are outside the brain or
      show little variation across stimuli.
    - Selecting the most variable voxels focuses on voxels that actually
      respond differently to different images.
    - This dramatically reduces the dimensionality of the target vector.

    Args:
        data_4d:    4D array (X, Y, Z, N_trials).
        k:          Number of voxels to select.
        trial_axis: Which axis is trials (default: 3).

    Returns:
        selected_data: 2D array (N_trials, K) — the selected voxel values.
        voxel_indices:  1D array of flat indices of the selected voxels.
    """
    print(f"[dataset] Selecting top-{k} variance voxels...")

    # Reshape to (n_voxels, n_trials) for easy variance computation
    # Move trial axis to last position if not already
    data_moved = np.moveaxis(data_4d, trial_axis, -1)  # (X, Y, Z, N_trials)
    spatial_shape = data_moved.shape[:-1]
    n_trials = data_moved.shape[-1]
    n_voxels = np.prod(spatial_shape)

    # Flatten spatial dimensions: (n_voxels, n_trials)
    flat_data = data_moved.reshape(n_voxels, n_trials)

    # Compute variance of each voxel across trials
    variances = np.var(flat_data, axis=1)

    # Get indices of top-K voxels
    top_k_indices = np.argsort(variances)[-k:]  # ascending order, take last K
    top_k_indices = np.sort(top_k_indices)       # sort for reproducibility

    # Extract selected voxels: (n_trials, K)
    selected_data = flat_data[top_k_indices, :].T  # transpose to (n_trials, K)

    print(f"  Original voxels: {n_voxels:,}")
    print(f"  Selected voxels: {k:,}")
    print(f"  Variance range of selected: "
          f"[{variances[top_k_indices[0]]:.4f}, {variances[top_k_indices[-1]]:.4f}]")

    return selected_data, top_k_indices


def select_all_voxels(
    data_4d: np.ndarray,
    trial_axis: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Use all voxels (flatten the entire brain volume per trial).

    Warning: This produces very high-dimensional targets (~700K features).
    Only use with a small number of trials or strong regularization.

    Args:
        data_4d:    4D array (X, Y, Z, N_trials).
        trial_axis: Which axis is trials.

    Returns:
        flat_data:     2D array (N_trials, N_voxels).
        voxel_indices: Array of all flat indices.
    """
    data_moved = np.moveaxis(data_4d, trial_axis, -1)
    spatial_shape = data_moved.shape[:-1]
    n_trials = data_moved.shape[-1]
    n_voxels = int(np.prod(spatial_shape))

    flat_data = data_moved.reshape(n_voxels, n_trials).T  # (n_trials, n_voxels)
    voxel_indices = np.arange(n_voxels)

    print(f"[dataset] Using all {n_voxels:,} voxels.")
    return flat_data, voxel_indices


def select_masked_voxels(
    data_4d: np.ndarray,
    mask_path: str,
    trial_axis: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select voxels within a binary brain mask.

    A mask is a 3D NIfTI file of the same spatial dimensions as the beta file,
    where 1 = brain voxel and 0 = non-brain.

    Args:
        data_4d:    4D array (X, Y, Z, N_trials).
        mask_path:  Path to a brain mask NIfTI file.
        trial_axis: Which axis is trials.

    Returns:
        masked_data:   2D array (N_trials, N_masked_voxels).
        voxel_indices: Flat indices of masked voxels.
    """
    mask_img = nib.load(mask_path)
    mask = np.asarray(mask_img.dataobj).astype(bool)

    data_moved = np.moveaxis(data_4d, trial_axis, -1)
    n_trials = data_moved.shape[-1]

    # Apply mask to flatten only brain voxels
    flat_mask = mask.flatten()
    voxel_indices = np.where(flat_mask)[0]

    spatial_shape = data_moved.shape[:-1]
    n_voxels = int(np.prod(spatial_shape))
    flat_data = data_moved.reshape(n_voxels, n_trials).T  # (n_trials, n_voxels)
    masked_data = flat_data[:, voxel_indices]  # (n_trials, n_masked)

    print(f"[dataset] Mask selected {len(voxel_indices):,} out of {n_voxels:,} voxels.")
    return masked_data, voxel_indices


def select_roi_voxels(
    data_4d: np.ndarray,
    roi_path: str,
    roi_ids: List[int] = [1, 2, 3, 4],
    trial_axis: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select voxels belonging to specific Functional ROIs (e.g., V1-V4).

    In NSD prf-visualrois.nii.gz:
        1=V1, 2=V2, 3=V3, 4=V4

    Args:
        data_4d:    4D array (X, Y, Z, N_trials).
        roi_path:   Path to the ROI NIfTI file (e.g. prf-visualrois.nii.gz).
        roi_ids:    List of integers representing the ROIs to keep.
        trial_axis: Which axis is trials.

    Returns:
        roi_data:      2D array (N_trials, N_roi_voxels).
        voxel_indices: Flat indices of the selected ROI voxels.
    """
    print(f"[dataset] Selecting ROIs: {roi_ids} from {roi_path}")
    roi_img = nib.load(roi_path)
    roi_map = np.asarray(roi_img.dataobj)

    # Create a boolean mask: True if the voxel label is in our requested roi_ids
    mask = np.isin(roi_map, roi_ids)

    data_moved = np.moveaxis(data_4d, trial_axis, -1)
    n_trials = data_moved.shape[-1]
    spatial_shape = data_moved.shape[:-1]
    n_voxels = int(np.prod(spatial_shape))

    # Flatten and find indices where mask is True
    flat_mask = mask.flatten()
    voxel_indices = np.where(flat_mask)[0]

    flat_data = data_moved.reshape(n_voxels, n_trials).T  # (n_trials, n_voxels)
    roi_data = flat_data[:, voxel_indices]

    print(f"  Selected {len(voxel_indices):,} ROI voxels.")
    return roi_data, voxel_indices


# =============================================================================
# Beta Data Loader (handles the large NIfTI file)
# =============================================================================

def load_beta_data(
    beta_path: str,
    voxel_selection: str = "top_k",
    top_k: int = 5000,
    mask_path: Optional[str] = None,
    roi_ids: List[int] = [1, 2, 3, 4],
    trial_axis: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load beta data from NIfTI and apply voxel selection.

    This is a convenience function that combines loading + selection.

    Args:
        beta_path:       Path to the beta NIfTI file.
        voxel_selection: "full", "top_k", or "mask".
        top_k:           Number of voxels for top_k selection.
        mask_path:       Path to mask file (for "mask" selection).
        trial_axis:      Which axis is trials.

    Returns:
        fmri_data:     2D array (n_trials, n_selected_voxels), float32.
        voxel_indices: 1D array of selected voxel flat indices.
    """
    print(f"\n[dataset] Loading beta file: {beta_path}")
    img = nib.load(beta_path)
    print(f"[dataset] Shape: {img.shape}, dtype: {img.header.get_data_dtype()}")

    # Load data — for .nii.gz, nibabel needs to decompress into memory
    # We request float32 to save some memory vs. float64
    print(f"[dataset] Reading data into memory (this may take a moment for large files)...")
    data = img.get_fdata(dtype=np.float32)
    print(f"[dataset] Data loaded. Shape: {data.shape}")

    # Apply voxel selection
    if voxel_selection == "top_k":
        fmri_data, voxel_indices = select_top_k_voxels(data, k=top_k, trial_axis=trial_axis)
    elif voxel_selection == "mask":
        if mask_path is None:
            raise ValueError("mask_path must be provided when voxel_selection='mask'")
        fmri_data, voxel_indices = select_masked_voxels(data, mask_path, trial_axis=trial_axis)
    elif voxel_selection == "roi":
        if mask_path is None:
            raise ValueError("mask_path (used here as roi_path) must be provided when voxel_selection='roi'")
        fmri_data, voxel_indices = select_roi_voxels(data, mask_path, roi_ids=roi_ids, trial_axis=trial_axis)
    elif voxel_selection == "full":
        fmri_data, voxel_indices = select_all_voxels(data, trial_axis=trial_axis)
    else:
        raise ValueError(f"Unknown voxel_selection: '{voxel_selection}'")

    # Free the large 4D array from memory
    del data

    print(f"[dataset] Final fMRI matrix: {fmri_data.shape}")
    return fmri_data, voxel_indices


# =============================================================================
# PyTorch Dataset
# =============================================================================

class NSDDataset(Dataset):
    """
    PyTorch Dataset for the NSD image-to-fMRI task.

    Each sample is a pair:
        (image_embedding, fmri_vector)

    Where:
        - image_embedding: a 1D tensor of shape (embedding_dim,)
          This comes from a pretrained image encoder (ResNet, CLIP)
          or from mock random embeddings (for testing).

        - fmri_vector: a 1D tensor of shape (n_voxels,)
          This is the beta values for the selected voxels for one trial.

    Args:
        fmri_data:       2D array (n_trials, n_voxels) from load_beta_data().
        image_features:  Optional 2D array (n_trials, embedding_dim) of
                         precomputed image features. If None, mock features
                         are generated.
        embedding_dim:   Dimensionality of mock embeddings (default: 512).
        mock:            If True and image_features is None, generate random
                         mock embeddings for pipeline testing.
        normalize_fmri:  If True, z-score normalize the fMRI data.
    """

    def __init__(
        self,
        fmri_data: np.ndarray,
        image_features: Optional[np.ndarray] = None,
        embedding_dim: int = 512,
        mock: bool = True,
        normalize_fmri: bool = True,
    ):
        super().__init__()

        self.n_trials = fmri_data.shape[0]
        self.n_voxels = fmri_data.shape[1]

        # --- fMRI targets ---
        if normalize_fmri:
            # Z-score normalization: subtract mean, divide by std
            # This helps training converge faster
            self.fmri_mean = fmri_data.mean(axis=0, keepdims=True)
            self.fmri_std = fmri_data.std(axis=0, keepdims=True)
            # Avoid division by zero for constant voxels
            self.fmri_std[self.fmri_std < 1e-8] = 1.0
            fmri_data = (fmri_data - self.fmri_mean) / self.fmri_std
        else:
            self.fmri_mean = None
            self.fmri_std = None

        self.fmri_data = torch.tensor(fmri_data, dtype=torch.float32)

        # --- Image features ---
        if image_features is not None:
            assert image_features.shape[0] == self.n_trials, (
                f"Feature count ({image_features.shape[0]}) != trial count ({self.n_trials})"
            )
            self.image_features = torch.tensor(image_features, dtype=torch.float32)
            self.embedding_dim = image_features.shape[1]
            print(f"[dataset] Using provided image features: {self.image_features.shape}")
        elif mock:
            # Generate random mock embeddings for pipeline testing
            # These are meaningless but let you test the full pipeline
            print(f"[dataset] Generating mock image embeddings "
                  f"({self.n_trials}, {embedding_dim}) for pipeline testing.")
            self.image_features = torch.randn(self.n_trials, embedding_dim)
            self.embedding_dim = embedding_dim
        else:
            raise ValueError(
                "Either provide image_features or set mock=True. "
                "Without image features, we can't train the model."
            )

        print(f"[dataset] Dataset ready: {self.n_trials} trials, "
              f"{self.n_voxels} voxels, {self.embedding_dim}-dim embeddings")

    def __len__(self) -> int:
        return self.n_trials

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get one training sample.

        Args:
            idx: Trial index.

        Returns:
            Tuple of (image_embedding, fmri_vector).
        """
        return self.image_features[idx], self.fmri_data[idx]


def create_dataloaders(
    dataset: NSDDataset,
    val_fraction: float = 0.15,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[int], List[int]]:
    """
    Split the dataset into train and validation sets and create DataLoaders.

    Args:
        dataset:       The NSDDataset to split.
        val_fraction:  Fraction of data to use for validation.
        batch_size:    Samples per batch.
        seed:          Random seed for the split.

    Returns:
        train_loader: DataLoader for training.
        val_loader:   DataLoader for validation.
        train_indices: List of training trial indices.
        val_indices:   List of validation trial indices.
    """
    set_seed(seed)
    n = len(dataset)
    n_val = int(n * val_fraction)
    n_train = n - n_val

    # Create a random permutation of indices
    indices = np.random.permutation(n).tolist()
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Keep it simple; increase if you have many CPU cores
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"[dataset] Split: {n_train} train, {n_val} val "
          f"(val_fraction={val_fraction})")

    return train_loader, val_loader, train_indices, val_indices
