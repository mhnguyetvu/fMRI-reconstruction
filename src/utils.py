"""
utils.py — Shared utilities for the NSD fMRI project.

This module contains helper functions used across multiple scripts:
- Configuration loading
- Device selection
- Reproducibility setup
- Plotting helpers
- Metric computation
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import pearsonr


# =============================================================================
# Configuration
# =============================================================================

def load_config(config_path: str) -> dict:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to the YAML file (e.g., 'configs/baseline.yaml').

    Returns:
        A dictionary containing all configuration values.

    Example:
        >>> cfg = load_config('configs/baseline.yaml')
        >>> print(cfg['training']['epochs'])
        50
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.

    Why do we need this?
    Machine learning involves many random operations (weight initialization,
    data shuffling, dropout). Setting a seed ensures that running the same
    code twice produces identical results.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # These settings trade a tiny bit of speed for determinism
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Device Selection
# =============================================================================

def get_device(preference: str = "auto") -> torch.device:
    """
    Select the computation device (CPU or GPU).

    Args:
        preference: One of "auto", "cuda", "cpu".
                    "auto" will use GPU if available, else CPU.

    Returns:
        A torch.device object.
    """
    if preference == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(preference)
    print(f"[utils] Using device: {device}")
    return device


# =============================================================================
# Output Directory
# =============================================================================

def ensure_output_dir(output_dir: str) -> Path:
    """
    Create the output directory if it doesn't exist.

    Args:
        output_dir: Path to the output directory.

    Returns:
        A Path object pointing to the output directory.
    """
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# Metrics
# =============================================================================

def compute_mse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute Mean Squared Error between predictions and targets.

    MSE = (1/N) * Σ (pred_i - target_i)²

    Lower is better. Zero means perfect predictions.

    Args:
        predictions: Array of predicted values, shape (n_samples, n_voxels).
        targets:     Array of true values, same shape.

    Returns:
        The MSE as a float.
    """
    return float(np.mean((predictions - targets) ** 2))


def compute_pearson_per_voxel(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Compute Pearson correlation for each voxel across samples.

    For each voxel, we compute the correlation between predicted and true
    values across all samples. A high correlation means the model captures
    the *pattern* of activation across trials, even if the scale is off.

    Args:
        predictions: Shape (n_samples, n_voxels).
        targets:     Shape (n_samples, n_voxels).

    Returns:
        per_voxel_r: Array of Pearson r values, shape (n_voxels,).
        mean_r:      Mean correlation across all voxels.
    """
    n_voxels = predictions.shape[1]
    per_voxel_r = np.zeros(n_voxels)

    for v in range(n_voxels):
        pred_v = predictions[:, v]
        true_v = targets[:, v]

        # If a voxel has zero variance, correlation is undefined
        if np.std(pred_v) < 1e-8 or np.std(true_v) < 1e-8:
            per_voxel_r[v] = 0.0
        else:
            r, _ = pearsonr(pred_v, true_v)
            per_voxel_r[v] = r

    mean_r = float(np.mean(per_voxel_r))
    return per_voxel_r, mean_r


# =============================================================================
# Plotting
# =============================================================================

def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    output_path: str,
    title: str = "Training & Validation Loss",
) -> None:
    """
    Plot and save training/validation loss curves.

    Args:
        train_losses: List of training losses per epoch.
        val_losses:   List of validation losses per epoch.
        output_path:  Where to save the plot (e.g., 'outputs/loss_curve.png').
        title:        Plot title.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, "b-o", markersize=3, label="Train Loss")
    ax.plot(epochs, val_losses, "r-o", markersize=3, label="Val Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[utils] Saved training curve to {output_path}")


def plot_voxel_correlation_scatter(
    predictions: np.ndarray,
    targets: np.ndarray,
    voxel_indices: List[int],
    output_path: str,
) -> None:
    """
    Create scatter plots of predicted vs. actual values for selected voxels.

    This helps visualize how well the model predicts individual voxel responses.

    Args:
        predictions:   Shape (n_samples, n_voxels).
        targets:       Shape (n_samples, n_voxels).
        voxel_indices: Which voxels to plot.
        output_path:   Where to save the figure.
    """
    n_plots = len(voxel_indices)
    cols = min(n_plots, 5)
    rows = (n_plots + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, voxel_idx in enumerate(voxel_indices):
        ax = axes[idx]
        pred = predictions[:, voxel_idx]
        true = targets[:, voxel_idx]

        ax.scatter(true, pred, alpha=0.4, s=10)
        ax.set_xlabel("True response")
        ax.set_ylabel("Predicted response")

        # Compute correlation for the title
        if np.std(pred) > 1e-8 and np.std(true) > 1e-8:
            r, _ = pearsonr(pred, true)
            ax.set_title(f"Voxel {voxel_idx}\nr = {r:.3f}")
        else:
            ax.set_title(f"Voxel {voxel_idx}\nr = N/A")

        # Draw identity line
        lims = [
            min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1]),
        ]
        ax.plot(lims, lims, "k--", alpha=0.3, linewidth=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)

    # Hide unused axes
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Predicted vs. Actual Voxel Responses", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[utils] Saved voxel scatter to {output_path}")


def plot_brain_slice(
    volume_3d: np.ndarray,
    slice_idx: Optional[int] = None,
    axis: int = 2,
    output_path: Optional[str] = None,
    title: str = "Brain Slice",
    cmap: str = "gray",
) -> None:
    """
    Plot a single 2D slice from a 3D brain volume.

    Args:
        volume_3d:   3D numpy array (X, Y, Z).
        slice_idx:   Which slice to show. If None, picks the middle slice.
        axis:        Which axis to slice along (0=sagittal, 1=coronal, 2=axial).
        output_path: If provided, save the figure here.
        title:       Plot title.
        cmap:        Matplotlib colormap name.
    """
    if slice_idx is None:
        slice_idx = volume_3d.shape[axis] // 2

    # Extract the 2D slice
    slicing = [slice(None)] * 3
    slicing[axis] = slice_idx
    slice_2d = volume_3d[tuple(slicing)]

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    im = ax.imshow(slice_2d.T, origin="lower", cmap=cmap)
    ax.set_title(f"{title} (axis={axis}, slice={slice_idx})")
    ax.set_xlabel("Dim 0")
    ax.set_ylabel("Dim 1")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        print(f"[utils] Saved brain slice to {output_path}")
    else:
        plt.show()

    plt.close(fig)
