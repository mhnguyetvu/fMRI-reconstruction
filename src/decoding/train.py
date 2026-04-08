"""
train.py — Train Brain2CLIP: map fMRI voxels → CLIP image embeddings.

Pipeline overview:
    fMRI (n_voxels) → [Brain2CLIP MLP] → CLIP embedding (512-dim)
                                               ↑ minimise distance to
                                         Ground-truth CLIP embedding
                                         (extracted from the image the
                                          subject was viewing)

Loss: MSE + Cosine Similarity (combined)
Metric tracked: Cosine Similarity (higher = better, max=1.0)

Usage (from project root):
    python src/decoding/train.py --config configs/brain2clip.yaml

    # Override specific settings:
    python src/decoding/train.py --config configs/brain2clip.yaml \\
        --epochs 300 --batch_size 128 --top_k 5000
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# -- Project root on path --
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.nsd_dataset import load_beta_data
from src.utils import set_seed, load_config
from src.decoding.model import Brain2CLIP


# =============================================================================
# Combined Loss: MSE + Cosine Distance
# =============================================================================

class Brain2CLIPLoss(nn.Module):
    """
    Combined loss for CLIP embedding regression.

    Why combine MSE + Cosine?
    - MSE: makes predicted vector numerically close to target
    - Cosine: ensures direction is aligned (crucial for Stable Diffusion conditioning)
    """
    def __init__(self, mse_weight: float = 0.5, cos_weight: float = 0.5):
        super().__init__()
        self.mse = nn.MSELoss()
        self.cos_weight = cos_weight
        self.mse_weight = mse_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse_loss = self.mse(pred, target)
        # Cosine distance = 1 - cosine_similarity (minimise → maximise alignment)
        cos_sim = nn.functional.cosine_similarity(pred, target, dim=-1).mean()
        cos_loss = 1.0 - cos_sim
        return self.mse_weight * mse_loss + self.cos_weight * cos_loss, cos_sim.item()


# =============================================================================
# Main Training Function
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Brain2CLIP: fMRI → CLIP embedding")
    parser.add_argument("--config", type=str, default="configs/brain2clip.yaml")
    parser.add_argument("--epochs",     type=int,   default=None)
    parser.add_argument("--batch_size", type=int,   default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--top_k",      type=int,   default=None,
                        help="Override top_k_voxels from config.")
    parser.add_argument("--output_dir", type=str,   default=None)
    parser.add_argument("--seed",       type=int,   default=None)
    args = parser.parse_args()

    # --- Load config (CLI args override YAML) ---
    cfg = load_config(args.config)
    epochs     = args.epochs     or cfg["training"]["epochs"]
    batch_size = args.batch_size or cfg["training"]["batch_size"]
    lr         = args.lr         or float(cfg["training"]["learning_rate"])
    top_k      = args.top_k      or cfg["data"]["top_k_voxels"]
    output_dir = Path(args.output_dir or cfg["training"]["output_dir"])
    seed       = args.seed       or cfg["data"]["seed"]

    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("Brain2CLIP Training")
    print("=" * 60)
    print(f"  Device:     {device}")
    if device == "cuda":
        print(f"  GPU:        {torch.cuda.get_device_name(0)}")
        print(f"  VRAM:       {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  Epochs:     {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  LR:         {lr}")
    print(f"  Top-K vox:  {top_k}")

    # =========================================================================
    # 1. Load fMRI data  (X)
    # =========================================================================
    print("\n[1/5] Loading fMRI beta data...")
    beta_files = cfg["data"]["beta_files"]
    all_fmri = []
    shared_voxel_indices = None

    for i, beta_path in enumerate(beta_files):
        if i == 0:
            # First session: select voxels normally (top_k by variance, ROI, etc.)
            fmri_data, voxel_indices = load_beta_data(
                beta_path=beta_path,
                voxel_selection=cfg["data"]["voxel_selection"],
                top_k=top_k,
                mask_path=cfg["data"].get("mask_file"),
                roi_ids=cfg["data"].get("roi_ids", [1, 2, 3, 4]),
                trial_axis=3,
            )
            shared_voxel_indices = voxel_indices
        else:
            # Subsequent sessions: use session 1's voxel indices for alignment
            import nibabel as nib
            print(f"\n[dataset] Loading beta file: {beta_path}")
            img = nib.load(beta_path)
            data = img.get_fdata(dtype=np.float32)
            print(f"[dataset] Data loaded. Shape: {data.shape}")
            # Flatten spatial dims and select same voxels as session 1
            n_trials = data.shape[3]
            flat = data.reshape(-1, n_trials)  # (n_voxels_total, n_trials)
            fmri_data = flat[shared_voxel_indices, :].T  # (n_trials, n_selected)
            del data, flat
            print(f"[dataset] Final fMRI matrix: {fmri_data.shape}")

        all_fmri.append(fmri_data)
        print(f"  Session {i+1}: {fmri_data.shape}")

    X = np.vstack(all_fmri)  # (total_trials, n_voxels)
    print(f"  Total: {X.shape}")
    np.save(str(output_dir / "voxel_indices.npy"), shared_voxel_indices)

    # =========================================================================
    # 2. Load CLIP embeddings + Build trial→image mapping
    # =========================================================================
    print("\n[2/5] Loading CLIP embeddings & building trial→image mapping...")
    clip_path = cfg["data"]["clip_features"]
    clip_data = torch.load(clip_path, map_location="cpu", weights_only=False)
    clip_features = clip_data["features"].numpy()  # (N_images, 768)
    nsd_to_idx = clip_data["nsd_to_idx"]           # dict: nsd_id → row index

    # Build trial→NSD_ID mapping using NSD experiment design
    import scipy.io
    expdesign_path = cfg["data"].get("expdesign", "data/nsd_expdesign.mat")
    ed = scipy.io.loadmat(expdesign_path)
    masterordering = ed["masterordering"].flatten()  # (30000,) 1-indexed subj IDs
    subjectim = ed["subjectim"]                      # (8, 10000) subj→NSD ID

    n_sessions = len(beta_files)
    n_trials_per_session = 750
    total_trials = n_sessions * n_trials_per_session

    # For each trial, get its NSD ID
    trial_nsd_ids = []
    for t in range(total_trials):
        subj_img_id = masterordering[t]          # 1-indexed subject-specific ID
        nsd_id = int(subjectim[0, subj_img_id - 1])  # subject 1, 0-indexed
        trial_nsd_ids.append(nsd_id)
    trial_nsd_ids = np.array(trial_nsd_ids)

    unique_nsd_ids = sorted(set(trial_nsd_ids))
    print(f"  CLIP features: {clip_features.shape}  (dim={clip_features.shape[1]})")
    print(f"  Sessions: {n_sessions}, Total trials: {total_trials}")
    print(f"  Unique images across sessions: {len(unique_nsd_ids)}")

    # =========================================================================
    # 2b. Group by image: average fMRI across repeated presentations
    # =========================================================================
    # Different sessions may show different images. Group all trials for
    # the same image and average their fMRI to reduce noise.
    n_voxels_total = X.shape[1]
    X_by_image = []  # (n_unique_images, n_voxels)
    Y_by_image = []  # (n_unique_images, clip_dim)
    per_session_data = {}  # nsd_id → list of individual trial fMRI vectors

    for nsd_id in unique_nsd_ids:
        mask = trial_nsd_ids == nsd_id
        trials_fmri = X[mask]  # (n_repeats, n_voxels)
        X_by_image.append(trials_fmri.mean(axis=0))

        # Look up CLIP feature
        clip_idx = nsd_to_idx[nsd_id]
        Y_by_image.append(clip_features[clip_idx])

        # Save per-trial data for augmentation
        per_session_data[nsd_id] = trials_fmri

    X_avg = np.array(X_by_image, dtype=np.float32)  # (n_unique, n_voxels)
    Y = np.array(Y_by_image, dtype=np.float32)       # (n_unique, 768)
    n_unique = len(unique_nsd_ids)

    # Count how many images have repeated measurements
    n_repeated = sum(1 for nid in unique_nsd_ids if len(per_session_data[nid]) > 1)
    print(f"  Averaged fMRI: {X_avg.shape} ({n_repeated} images with repeats, "
          f"{n_unique - n_repeated} single-presentation)")

    # Optionally filter to only images with repeated measurements (much cleaner fMRI)
    min_repeats = cfg["data"].get("min_repeats", 1)
    if min_repeats > 1:
        keep_mask = np.array([len(per_session_data[nid]) >= min_repeats for nid in unique_nsd_ids])
        X_avg = X_avg[keep_mask]
        Y = Y[keep_mask]
        kept_nsd_ids = [nid for nid, k in zip(unique_nsd_ids, keep_mask) if k]
        per_session_data = {nid: per_session_data[nid] for nid in kept_nsd_ids}
        unique_nsd_ids = kept_nsd_ids
        n_unique = len(unique_nsd_ids)
        print(f"  After filtering (min_repeats={min_repeats}): {X_avg.shape}")

    assert X_avg.shape[0] == Y.shape[0], \
        f"fMRI images ({X_avg.shape[0]}) ≠ CLIP features ({Y.shape[0]})"

    # =========================================================================
    # 3. Train / Val split + Normalise
    # =========================================================================
    # Split by IMAGE (not by trial) to prevent data leakage.
    # Previously: session-1-trial-0 in train, session-2-trial-0 in val
    # = same image in both splits → artificially inflated val score.
    print("\n[3/5] Splitting and normalising data...")
    n = X_avg.shape[0]  # unique images
    n_val = int(n * cfg["data"]["val_fraction"])
    idx = np.random.permutation(n)
    train_idx, val_idx = idx[n_val:], idx[:n_val]

    # Normalise brain data (zero mean, unit variance per voxel)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_avg[train_idx]).astype(np.float32)
    X_val   = scaler.transform(X_avg[val_idx]).astype(np.float32)
    Y_train = Y[train_idx].astype(np.float32)
    Y_val   = Y[val_idx].astype(np.float32)

    # Data augmentation: include per-trial (non-averaged) fMRI as noisy variants.
    # Only for images with multiple presentations (repeated across sessions).
    aug_X_list = [X_train]
    aug_Y_list = [Y_train]
    for i_img in train_idx:
        nsd_id = unique_nsd_ids[i_img]
        trials = per_session_data[nsd_id]
        if len(trials) > 1:
            # Add each individual trial as augmentation
            for trial_fmri in trials:
                aug_X_list.append(scaler.transform(trial_fmri.reshape(1, -1)).astype(np.float32))
                aug_Y_list.append(Y[i_img:i_img+1].astype(np.float32))

    X_train_aug = np.vstack(aug_X_list)
    Y_train_aug = np.vstack(aug_Y_list)
    n_aug = X_train_aug.shape[0] - len(train_idx)
    print(f"  Train: {X_train_aug.shape[0]} samples "
          f"({len(train_idx)} averaged + {n_aug} per-trial augmented)")
    print(f"  Val:   {X_val.shape[0]} samples (averaged fMRI, no leakage)")
    print(f"  Voxels: {X_train.shape[1]}")

    # Save scaler params & split indices for inference
    np.save(str(output_dir / "scaler_mean.npy"), scaler.mean_)
    np.save(str(output_dir / "scaler_scale.npy"), scaler.scale_)
    np.save(str(output_dir / "val_indices.npy"), val_idx)
    np.save(str(output_dir / "train_indices.npy"), train_idx)
    np.save(str(output_dir / "unique_nsd_ids.npy"), np.array(unique_nsd_ids))

    # DataLoaders
    def make_loader(X, Y, shuffle):
        ds = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(Y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=4 if device == "cuda" else 0,
                          pin_memory=(device == "cuda"))

    train_loader = make_loader(X_train_aug, Y_train_aug, shuffle=True)
    val_loader   = make_loader(X_val,   Y_val,   shuffle=False)

    # =========================================================================
    # 4. Model, Optimizer, Scheduler
    # =========================================================================
    print("\n[4/5] Building Brain2CLIP model...")
    n_voxels = X_train.shape[1]
    clip_dim  = cfg["model"]["clip_dim"]

    model = Brain2CLIP(
        in_dim=n_voxels,
        out_dim=clip_dim,
        hidden_dims=cfg["model"]["hidden_dims"],
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params: {n_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr,
                             weight_decay=float(cfg["training"]["weight_decay"]))

    if cfg["training"]["scheduler"] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr/100)
    else:
        scheduler = None

    criterion = Brain2CLIPLoss(mse_weight=0.5, cos_weight=0.5)

    # =========================================================================
    # 5. Training Loop
    # =========================================================================
    print(f"\n[5/5] Training for {epochs} epochs...")
    print("-" * 60)

    best_val_cos = -1.0
    train_log = []
    patience = cfg["training"].get("early_stopping_patience", 30)
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        t_loss, t_cos = 0.0, 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss, cos_sim = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            t_loss += loss.item()
            t_cos  += cos_sim

        if scheduler:
            scheduler.step()

        # --- Validate ---
        model.eval()
        v_loss, v_cos = 0.0, 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                loss, cos_sim = criterion(pred, by)
                v_loss += loss.item()
                v_cos  += cos_sim

        t_loss /= len(train_loader); t_cos /= len(train_loader)
        v_loss /= len(val_loader);   v_cos /= len(val_loader)
        cur_lr = optimizer.param_groups[0]["lr"]

        log = dict(epoch=epoch, train_loss=t_loss, val_loss=v_loss,
                   train_cos=t_cos, val_cos=v_cos, lr=cur_lr)
        train_log.append(log)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{epochs} | "
                  f"loss {t_loss:.4f}/{v_loss:.4f} | "
                  f"cos {t_cos:.4f}/{v_cos:.4f} | "
                  f"lr {cur_lr:.2e}")

        # Save best checkpoint
        if v_cos > best_val_cos:
            best_val_cos = v_cos
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_cos": v_cos,
                "n_voxels": n_voxels,
                "clip_dim": clip_dim,
                "hidden_dims": cfg["model"]["hidden_dims"],
                "dropout": cfg["model"]["dropout"],
            }, str(output_dir / "best_brain2clip.pt"))
        else:
            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"\n  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

        # Periodic checkpoint
        save_every = cfg["training"]["save_every"]
        if epoch % save_every == 0:
            torch.save(model.state_dict(),
                       str(output_dir / f"checkpoint_epoch{epoch:04d}.pt"))

    # Save training log
    with open(str(output_dir / "train_log.json"), "w") as f:
        json.dump(train_log, f, indent=2)

    # Save loss curve
    _save_loss_curve(train_log, output_dir)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"  Best val cosine similarity: {best_val_cos:.4f}")
    print(f"  Checkpoint saved:           {output_dir / 'best_brain2clip.pt'}")
    print(f"\nNext step:")
    print(f"  python src/decoding/reconstruct.py \\")
    print(f"      --checkpoint {output_dir / 'best_brain2clip.pt'} \\")
    print(f"      --config configs/brain2clip.yaml")


def _save_loss_curve(log, output_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs   = [r["epoch"] for r in log]
        t_cos    = [r["train_cos"] for r in log]
        v_cos    = [r["val_cos"] for r in log]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(epochs, t_cos, label="Train cosine sim", color="#4A90D9")
        ax.plot(epochs, v_cos, label="Val cosine sim",   color="#E85C5C")
        ax.axhline(0, color="gray", linestyle=":", alpha=0.4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cosine Similarity")
        ax.set_title("Brain2CLIP Training")
        ax.legend()
        plt.tight_layout()
        fig.savefig(str(output_dir / "train_curve.png"), dpi=150)
        plt.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
