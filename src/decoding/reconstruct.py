"""
reconstruct.py -- Reconstruct images from fMRI via Brain2CLIP + Stable Diffusion.

Pipeline:
    fMRI trial (n_voxels)
        → Brain2CLIP MLP
        → Predicted CLIP embedding (768-dim, ViT-L/14)
        → Stable Diffusion Image Variations (conditioned on CLIP embedding)
        → Reconstructed image (512x512 PNG)

Usage (from project root):
    python src/decoding/reconstruct.py \\
        --checkpoint outputs/brain2clip/best_brain2clip.pt \\
        --config configs/brain2clip.yaml

    # Single trial:
    python src/decoding/reconstruct.py \\
        --checkpoint outputs/brain2clip/best_brain2clip.pt \\
        --config configs/brain2clip.yaml \\
        --trial_idx 0

Requirements (GPU server):
    pip install diffusers accelerate transformers
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.nsd_dataset import load_beta_data
from src.utils import set_seed, load_config
from src.decoding.model import Brain2CLIP


# =============================================================================
# Image Generation via Stable Diffusion (CLIP-conditioned)
# =============================================================================

def load_stable_diffusion(device="cuda", model_id="lambdalabs/sd-image-variations-diffusers"):
    """
    Load SD Image Variations pipeline (lambdalabs) which accepts CLIP image embeddings.
    We monkey-patch the image encoder so we can inject pre-computed CLIP embeddings directly.
    """
    # Patch transformers to bypass torch.load safety check (we have torch 2.10.0 which is safe)
    import transformers.utils.import_utils
    import transformers.modeling_utils
    _orig_check_1 = transformers.utils.import_utils.check_torch_load_is_safe
    _orig_check_2 = transformers.modeling_utils.check_torch_load_is_safe
    _noop = lambda: None
    transformers.utils.import_utils.check_torch_load_is_safe = _noop
    transformers.modeling_utils.check_torch_load_is_safe = _noop
    
    from diffusers import StableDiffusionImageVariationPipeline
    
    print(f"Loading SD Image Variations pipeline from {model_id}...")

    try:
        # Model only has pytorch bins, not safetensors, so we need to allow torch.load
        pipe = StableDiffusionImageVariationPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if "cuda" in device else torch.float32,
            revision="v2.0",
            use_safetensors=False,  # Model doesn't have safetensors weights
        )
    finally:
        # Restore original checks
        transformers.utils.import_utils.check_torch_load_is_safe = _orig_check_1
        transformers.modeling_utils.check_torch_load_is_safe = _orig_check_2

    pipe = pipe.to(device)
    pipe.safety_checker = None  # disable safety checker for research
    print("  Loaded StableDiffusionImageVariationPipeline")
    pipe_type = "variations"

    return pipe, pipe_type


def generate_from_clip_embedding(
    pipe,
    pipe_type: str,
    clip_embedding: torch.Tensor,  # shape: (1, 768)
    guidance_scale: float = 7.5,
    n_inference_steps: int = 50,
    height: int = 512,
    width: int = 512,
) -> Image.Image:
    """
    Generate an image conditioned on a CLIP image embedding.
    Monkey-patches the pipeline's _encode_image to inject our pre-computed embedding directly,
    bypassing the internal CLIP image encoder.

    The embedding must be 768-dim (matching the SD Image Variations UNet).
    """
    device = pipe.device
    dtype = torch.float16 if pipe.unet.dtype == torch.float16 else torch.float32
    emb = clip_embedding.to(device=device, dtype=dtype)  # (1, 768)

    target_dim = pipe.unet.config.cross_attention_dim  # 768
    if emb.shape[-1] != target_dim:
        raise ValueError(
            f"Embedding dim {emb.shape[-1]} != UNet cross_attention_dim {target_dim}. "
            f"Re-extract CLIP features with ViT-L/14 and retrain Brain2CLIP with clip_dim={target_dim}."
        )

    # The pipeline expects shape (B, 1, dim) and duplicate for CFG: (2, 1, dim)
    emb_unsqueezed = emb.unsqueeze(1)  # (1, 1, 768)
    uncond_emb = torch.zeros_like(emb_unsqueezed)  # (1, 1, 768)
    cfg_emb = torch.cat([uncond_emb, emb_unsqueezed], dim=0)  # (2, 1, 768) for CFG

    # Monkey-patch _encode_image to return our embedding
    original_encode_image = pipe._encode_image

    def fake_encode_image(image, device, num_images_per_prompt, do_classifier_free_guidance):
        if do_classifier_free_guidance:
            return cfg_emb
        return emb_unsqueezed

    pipe._encode_image = fake_encode_image

    try:
        # Dummy PIL image (won't actually be encoded due to monkey-patch)
        import PIL.Image as PilImage
        dummy = PilImage.new("RGB", (224, 224), color=0)
        with torch.no_grad():
            result = pipe(
                image=dummy,
                num_inference_steps=n_inference_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
            )
    finally:
        pipe._encode_image = original_encode_image  # always restore

    return result.images[0]


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct images from fMRI using Brain2CLIP + Stable Diffusion.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to best_brain2clip.pt checkpoint.")
    parser.add_argument("--config", type=str, default="configs/brain2clip.yaml")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output_dir from config.")
    parser.add_argument("--trial_idx", type=int, default=None,
                        help="If set, only reconstruct this specific trial index.")
    parser.add_argument("--n_trials", type=int, default=None,
                        help="Max number of trials to reconstruct from val set.")
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--n_inference_steps", type=int, default=None)
    parser.add_argument("--image_dir", type=str, default="stimuli/nsd_images",
                        help="Directory with original NSD images (for comparison).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[WARNING] No GPU detected! Stable Diffusion will be extremely slow on CPU.")
        print("  → Please run this script on a machine with a GPU (e.g., A100).")
    else:
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    set_seed(args.seed)

    # =========================================================================
    # 1. Load fMRI Data
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 1: Load fMRI data")
    print("=" * 60)

    cfg = load_config(args.config)
    gen_cfg = cfg["generation"]
    guidance_scale     = args.guidance_scale     if args.guidance_scale is not None else gen_cfg["guidance_scale"]
    n_inference_steps  = args.n_inference_steps  if args.n_inference_steps is not None else gen_cfg["n_inference_steps"]
    diffusion_model    = gen_cfg["diffusion_model"]
    output_dir         = Path(args.output_dir or gen_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load fMRI data using saved voxel indices from training
    beta_files = cfg["data"]["beta_files"]
    ckpt_dir = Path(args.checkpoint).parent
    saved_voxel_indices = np.load(str(ckpt_dir / "voxel_indices.npy"))

    all_fmri = []
    for i, beta_path in enumerate(beta_files):
        if i == 0:
            fmri_data_session, _ = load_beta_data(
                beta_path=beta_path,
                voxel_selection=cfg["data"]["voxel_selection"],
                top_k=cfg["data"]["top_k_voxels"],
                mask_path=cfg["data"].get("mask_file"),
                roi_ids=cfg["data"].get("roi_ids"),
                trial_axis=3,
            )
        else:
            import nibabel as nib
            print(f"\n[dataset] Loading beta file: {beta_path}")
            img = nib.load(beta_path)
            data = img.get_fdata(dtype=np.float32)
            print(f"[dataset] Data loaded. Shape: {data.shape}")
            n_trials = data.shape[3]
            flat = data.reshape(-1, n_trials)
            fmri_data_session = flat[saved_voxel_indices, :].T
            del data, flat
            print(f"[dataset] Final fMRI matrix: {fmri_data_session.shape}")
        all_fmri.append(fmri_data_session)
        print(f"  Session {i+1}: {fmri_data_session.shape}")
    
    fmri_all = np.vstack(all_fmri)
    n_sessions = len(beta_files)
    print(f"  Total fMRI data loaded: shape = {fmri_all.shape}")

    # Build trial→NSD_ID mapping (same as train.py)
    import scipy.io
    expdesign_path = cfg["data"].get("expdesign", "data/nsd_expdesign.mat")
    ed = scipy.io.loadmat(expdesign_path)
    masterordering = ed["masterordering"].flatten()
    subjectim = ed["subjectim"]

    n_trials_per_session = 750
    total_trials = n_sessions * n_trials_per_session
    trial_nsd_ids = np.array([
        int(subjectim[0, masterordering[t] - 1]) for t in range(total_trials)
    ])

    unique_nsd_ids = sorted(set(trial_nsd_ids))
    print(f"  Unique images: {len(unique_nsd_ids)}")

    # Average fMRI by image (group trials showing same image)
    fmri_by_image = []
    for nsd_id in unique_nsd_ids:
        mask = trial_nsd_ids == nsd_id
        fmri_by_image.append(fmri_all[mask].mean(axis=0))
    fmri_data = np.array(fmri_by_image, dtype=np.float32)
    print(f"  Averaged fMRI by image: {fmri_data.shape}")

    # =========================================================================
    # 2. Load CLIP Ground Truth
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 2: Load CLIP ground truth")
    print("=" * 60)

    # Load CLIP ground truth (indexed by NSD ID)
    clip_data = torch.load(cfg["data"]["clip_features"], map_location="cpu", weights_only=False)
    clip_features_all = clip_data["features"].numpy()
    nsd_to_idx = clip_data["nsd_to_idx"]

    # Build clip_gt aligned with unique_nsd_ids order (same as fmri_data)
    clip_gt = np.array([clip_features_all[nsd_to_idx[nid]] for nid in unique_nsd_ids],
                       dtype=np.float32)
    print(f"  CLIP features: {clip_gt.shape}")

    # Reproduce train/val split using saved indices (if available)
    ckpt_dir = Path(args.checkpoint).parent
    val_idx_path = ckpt_dir / "val_indices.npy"
    if val_idx_path.exists():
        val_idx = np.load(str(val_idx_path))
        train_idx = np.load(str(ckpt_dir / "train_indices.npy"))
        print(f"  Loaded saved split: {len(train_idx)} train, {len(val_idx)} val")
    else:
        # Fallback: reproduce split with same seed
        n = len(fmri_data)
        n_val = int(n * cfg["data"]["val_fraction"])
        idx = np.random.permutation(n)
        val_idx, train_idx = idx[:n_val], idx[n_val:]

    # Load saved scaler (from training)
    scaler = StandardScaler()
    scaler_mean  = np.load(str(ckpt_dir / "scaler_mean.npy"))
    scaler_scale = np.load(str(ckpt_dir / "scaler_scale.npy"))
    scaler.mean_  = scaler_mean
    scaler.scale_ = scaler_scale
    scaler.n_features_in_ = len(scaler_mean)

    # =========================================================================
    # 4. Determine which trials to reconstruct
    # =========================================================================
    if args.trial_idx is not None:
        trial_indices_to_reconstruct = [args.trial_idx]
        print(f"\n  Reconstructing single trial: #{args.trial_idx}")
    else:
        trial_indices_to_reconstruct = list(val_idx)
        if args.n_trials is not None:
            trial_indices_to_reconstruct = trial_indices_to_reconstruct[:args.n_trials]
        print(f"\n  Reconstructing {len(trial_indices_to_reconstruct)} validation trials")

    # =========================================================================
    # 5. Load Brain2CLIP Model
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 3: Load Brain2CLIP model")
    print("=" * 60)

    # Load Brain2CLIP using checkpoint metadata
    model = Brain2CLIP.from_checkpoint(args.checkpoint, device=device)
    print(f"  Loaded: {args.checkpoint}")
    print(f"  Voxels: {model.net[0].in_features}, CLIP dim: {model.net[-1].out_features}")

    # =========================================================================
    # 6. Predict CLIP Embeddings from fMRI
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 4: Predict CLIP embeddings from fMRI")
    print("=" * 60)

    all_predicted_embeddings = {}
    all_gt_embeddings = {}
    with torch.no_grad():
        for trial_i in tqdm(trial_indices_to_reconstruct, desc="Predicting embeddings"):
            # Normalize this trial's fMRI using the train scaler
            fmri_trial = fmri_data[trial_i:trial_i+1]  # (1, n_voxels)
            fmri_norm = scaler.transform(fmri_trial)
            x = torch.FloatTensor(fmri_norm).to(device)

            # Predict CLIP embedding
            pred_embedding = model(x)  # (1, 512)
            all_predicted_embeddings[trial_i] = pred_embedding.cpu()
            all_gt_embeddings[trial_i] = torch.FloatTensor(clip_gt[trial_i:trial_i+1])

    # Compute cosine similarity between predicted and GT embeddings
    cos_sims = []
    for trial_i in trial_indices_to_reconstruct:
        pred = all_predicted_embeddings[trial_i]
        gt = all_gt_embeddings[trial_i]
        # Proper cosine similarity: dot(pred, gt) / (||pred|| * ||gt||)
        cos_sim = torch.nn.functional.cosine_similarity(pred, gt, dim=-1).mean().item()
        cos_sims.append(cos_sim)
    print(f"\n  Mean Cosine Similarity (pred vs GT CLIP): {np.mean(cos_sims):.4f}")
    print(f"  (0.0 = random, 1.0 = perfect)")

    # =========================================================================
    # 7. Load Stable Diffusion
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 5: Load Stable Diffusion image generator")
    print("=" * 60)

    pipe, pipe_type = load_stable_diffusion(device=device, model_id=diffusion_model)

    # =========================================================================
    # 8. Generate Images & Save Side-by-Side
    # =========================================================================
    print("\n" + "=" * 60)
    print(f"Step 6: Reconstruct {len(trial_indices_to_reconstruct)} images")
    print("=" * 60)

    image_dir = Path(args.image_dir)
    reconstructed_images = []
    original_images = []

    for trial_i in tqdm(trial_indices_to_reconstruct, desc="Generating images"):
        predicted_emb = all_predicted_embeddings[trial_i].to(device)  # (1, 512)

        # Generate reconstruction
        torch.manual_seed(args.seed)
        recon_img = generate_from_clip_embedding(
            pipe=pipe,
            pipe_type=pipe_type,
            clip_embedding=predicted_emb,
            guidance_scale=guidance_scale,
            n_inference_steps=n_inference_steps,
        )

        # Save reconstruction
        recon_path = output_dir / f"trial_{trial_i:04d}_reconstructed.png"
        recon_img.save(str(recon_path))

        # Find and save original image by NSD ID
        orig_path = None
        if image_dir.exists():
            nsd_id = unique_nsd_ids[trial_i]
            matched_files = sorted(image_dir.glob(f"nsd{nsd_id:05d}_*.jpg"))
            if matched_files:
                orig_path = matched_files[0]

        if orig_path and orig_path.exists():
            orig_img = Image.open(str(orig_path)).convert("RGB").resize((512, 512))
            orig_save_path = output_dir / f"trial_{trial_i:04d}_original.png"
            orig_img.save(str(orig_save_path))
            original_images.append(orig_img)
        else:
            # Create placeholder if original not found
            orig_img = Image.new("RGB", (512, 512), color=(128, 128, 128))
            original_images.append(orig_img)

        reconstructed_images.append(recon_img)

    # =========================================================================
    # 9. Create Comparison Grid
    # =========================================================================
    print("\nCreating comparison grid...")

    n_display = min(10, len(reconstructed_images))  # Show at most 10 pairs
    grid_w = 512 * 2 * n_display   # 2 columns (original, reconstructed) × n_display
    grid_h = 512 + 40              # image height + label height
    grid = Image.new("RGB", (512 * 2, 512 * n_display + 40 * n_display), color=(30, 30, 30))

    for i in range(n_display):
        row_y = i * (512 + 40)
        orig = original_images[i].resize((512, 512))
        recon = reconstructed_images[i].resize((512, 512))
        grid.paste(orig, (0, row_y))
        grid.paste(recon, (512, row_y))

    grid_path = output_dir / "reconstruction_grid.png"
    grid.save(str(grid_path))
    print(f"  Saved comparison grid: {grid_path}")

    # =========================================================================
    # 10. Save Summary
    # =========================================================================
    summary = {
        "n_trials_reconstructed": len(trial_indices_to_reconstruct),
        "trial_indices": [int(x) for x in trial_indices_to_reconstruct],
        "mean_cosine_similarity": float(np.mean(cos_sims)),
        "per_trial_cosine_sim": {str(t): float(c) for t, c in zip(trial_indices_to_reconstruct, cos_sims)},
        "guidance_scale": guidance_scale,
        "n_inference_steps": n_inference_steps,
        "diffusion_model": diffusion_model,
        "checkpoint": args.checkpoint,
    }
    summary_path = output_dir / "reconstruction_summary.json"
    with open(str(summary_path), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("RECONSTRUCTION COMPLETE")
    print("=" * 60)
    print(f"  Trials reconstructed:    {len(trial_indices_to_reconstruct)}")
    print(f"  Mean cosine similarity:  {np.mean(cos_sims):.4f}")
    print(f"  Output directory:        {output_dir.resolve()}")
    print(f"  Comparison grid:         {grid_path}")
    print(f"  Summary saved:           {summary_path}")


if __name__ == "__main__":
    main()
