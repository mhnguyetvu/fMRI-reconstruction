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
        fmri_data, voxel_indices = load_beta_data(
            beta_path=beta_path,
            voxel_selection=cfg["data"]["voxel_selection"],
            top_k=top_k,
            mask_path=cfg["data"].get("mask_file"),
            roi_ids=cfg["data"].get("roi_ids", [1, 2, 3, 4]),
            trial_axis=3,
        )
        if shared_voxel_indices is None:
            # Use indices from first session as the common voxel set
            shared_voxel_indices = voxel_indices
        else:
            # Apply same voxel mask for consistency across sessions
            fmri_data = fmri_data[:, :top_k]
        all_fmri.append(fmri_data)
        print(f"  Session {i+1}: {fmri_data.shape}")

    X = np.vstack(all_fmri)  # (total_trials, n_voxels)
    print(f"  Total: {X.shape}")
    np.save(str(output_dir / "voxel_indices.npy"), shared_voxel_indices)

    # =========================================================================
    # 2. Load CLIP embeddings  (Y)
    # =========================================================================
    print("\n[2/5] Loading CLIP ground-truth embeddings...")
    clip_path = cfg["data"]["clip_features"]
    clip_data = torch.load(clip_path, map_location="cpu", weights_only=False)
    Y_all = clip_data["features"].numpy()  # (750, 512) per session

    # If multiple sessions, repeat CLIP features (same images, different trials per session)
    n_sessions = len(beta_files)
    if n_sessions > 1:
        # NSD session 01-05 show the same 750 images in the same order
        # So we tile the CLIP features for each session
        Y = np.tile(Y_all, (n_sessions, 1))
    else:
        Y = Y_all

    print(f"  CLIP features: {Y.shape}  (dim={Y.shape[1]})")
    assert X.shape[0] == Y.shape[0], \
        f"fMRI trials ({X.shape[0]}) ≠ CLIP features ({Y.shape[0]})"

    # =========================================================================
    # 3. Train / Val split + Normalise
    # =========================================================================
    print("\n[3/5] Splitting and normalising data...")
    n = X.shape[0]
    n_val = int(n * cfg["data"]["val_fraction"])
    idx = np.random.permutation(n)
    train_idx, val_idx = idx[n_val:], idx[:n_val]

    # Normalise brain data (zero mean, unit variance per voxel)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx]).astype(np.float32)
    X_val   = scaler.transform(X[val_idx]).astype(np.float32)
    Y_train = Y[train_idx].astype(np.float32)
    Y_val   = Y[val_idx].astype(np.float32)

    # Save scaler params for inference
    np.save(str(output_dir / "scaler_mean.npy"), scaler.mean_)
    np.save(str(output_dir / "scaler_scale.npy"), scaler.scale_)
    np.save(str(output_dir / "val_indices.npy"), val_idx)
    np.save(str(output_dir / "train_indices.npy"), train_idx)

    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val:   {X_val.shape[0]} samples")
    print(f"  Voxels: {X_train.shape[1]}")

    # DataLoaders
    def make_loader(X, Y, shuffle):
        ds = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(Y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=4 if device == "cuda" else 0,
                          pin_memory=(device == "cuda"))

    train_loader = make_loader(X_train, Y_train, shuffle=True)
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
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_cos": v_cos,
                "n_voxels": n_voxels,
                "clip_dim": clip_dim,
                "hidden_dims": cfg["model"]["hidden_dims"],
                "dropout": cfg["model"]["dropout"],
            }, str(output_dir / "best_brain2clip.pt"))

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
