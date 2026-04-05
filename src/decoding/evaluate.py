"""
evaluate_decoding.py -- Evaluate quality of fMRI-to-Image reconstructions.

Metrics computed:
    1. Pixel Correlation  -- How similar are the pixels?
    2. SSIM               -- Structural Similarity Index
    3. CLIP Cosine Sim    -- Are they semantically similar in CLIP space?
    4. Top-K Retrieval    -- Can we retrieve the original from a pool using the reconstruction?

Usage:
    python src/evaluate_decoding.py \\
        --reconstruction_dir outputs_decoding/reconstructions \\
        --output_dir outputs_decoding/eval
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def compute_pixel_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
    """Pearson correlation between flattened pixel arrays."""
    x = img1.flatten().astype(float)
    y = img2.flatten().astype(float)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Simplified SSIM computation (requires scikit-image)."""
    try:
        from skimage.metrics import structural_similarity as ssim
        # Convert to grayscale for SSIM
        gray1 = np.mean(img1, axis=2)
        gray2 = np.mean(img2, axis=2)
        return float(ssim(gray1, gray2, data_range=255.0))
    except ImportError:
        print("  [WARN] scikit-image not installed. Skipping SSIM. pip install scikit-image")
        return None


def compute_clip_similarity(imgs1: list, imgs2: list, device: str = "cpu") -> list:
    """
    Compute pairwise CLIP cosine similarity between two lists of PIL images.

    Args:
        imgs1: List of PIL images (e.g., originals)
        imgs2: List of PIL images (e.g., reconstructions)

    Returns:
        List of cosine similarity scores (one per pair)
    """
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        print("  Loading CLIP for semantic evaluation...")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        model.eval()

        sims = []
        with torch.no_grad():
            for img1, img2 in tqdm(zip(imgs1, imgs2), total=len(imgs1), desc="  CLIP eval"):
                inputs1 = processor(images=img1, return_tensors="pt").to(device)
                inputs2 = processor(images=img2, return_tensors="pt").to(device)
                feat1 = model.get_image_features(**inputs1)
                feat2 = model.get_image_features(**inputs2)
                feat1 = feat1 / feat1.norm(dim=-1, keepdim=True)
                feat2 = feat2 / feat2.norm(dim=-1, keepdim=True)
                sim = (feat1 * feat2).sum().item()
                sims.append(sim)
        return sims

    except ImportError:
        print("  [WARN] transformers not installed. Skipping CLIP eval. pip install transformers")
        return None


def compute_retrieval_accuracy(clip_sims_matrix: np.ndarray, top_k: list = [1, 5]) -> dict:
    """
    N-way retrieval accuracy.
    For each reconstruction, check if the original image ranks in top-K
    when comparing against all N images in the pool.

    Args:
        clip_sims_matrix: (N, N) matrix where [i, j] = cos_sim(reconstruction_i, original_j)

    Returns:
        Dict with top-1 and top-5 accuracy.
    """
    n = clip_sims_matrix.shape[0]
    results = {}
    for k in top_k:
        correct = 0
        for i in range(n):
            ranked = np.argsort(clip_sims_matrix[i])[::-1]  # descending
            if i in ranked[:k]:
                correct += 1
        results[f"top{k}_retrieval"] = correct / n
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate fMRI-to-Image reconstruction quality.")
    parser.add_argument("--reconstruction_dir", type=str, required=True,
                        help="Directory containing original and reconstructed images.")
    parser.add_argument("--output_dir", type=str, default="outputs_decoding/eval")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    recon_dir = Path(args.reconstruction_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. Load image pairs
    # =========================================================================
    print("=" * 60)
    print("Step 1: Load image pairs")
    print("=" * 60)

    originals = sorted(recon_dir.glob("trial_*_original.png"))
    reconstructions = sorted(recon_dir.glob("trial_*_reconstructed.png"))

    # Match by trial index
    orig_map = {p.name.split("_")[1]: p for p in originals}       # trial_idx -> path
    recon_map = {p.name.split("_")[1]: p for p in reconstructions}

    common_trials = sorted(set(orig_map.keys()) & set(recon_map.keys()))
    print(f"  Found {len(common_trials)} matched pairs (original + reconstruction)")

    if len(common_trials) == 0:
        print("  ERROR: No matching pairs found. Check --reconstruction_dir.")
        return

    orig_imgs = [Image.open(orig_map[t]).convert("RGB").resize((512, 512)) for t in common_trials]
    recon_imgs = [Image.open(recon_map[t]).convert("RGB").resize((512, 512)) for t in common_trials]

    orig_arrays = [np.array(img) for img in orig_imgs]
    recon_arrays = [np.array(img) for img in recon_imgs]

    # =========================================================================
    # 2. Pixel-level Metrics
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 2: Pixel-level metrics")
    print("=" * 60)

    pixel_corrs = [compute_pixel_correlation(o, r) for o, r in zip(orig_arrays, recon_arrays)]
    ssim_scores = [compute_ssim(o, r) for o, r in zip(orig_arrays, recon_arrays)]
    ssim_scores = [s for s in ssim_scores if s is not None]

    print(f"  Pixel Correlation: mean={np.mean(pixel_corrs):.4f}, std={np.std(pixel_corrs):.4f}")
    if ssim_scores:
        print(f"  SSIM:              mean={np.mean(ssim_scores):.4f}, std={np.std(ssim_scores):.4f}")

    # =========================================================================
    # 3. CLIP Semantic Metrics
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 3: CLIP semantic metrics")
    print("=" * 60)

    clip_diag_sims = compute_clip_similarity(orig_imgs, recon_imgs, device=args.device)

    retrieval_results = {}
    if clip_diag_sims is not None:
        print(f"  CLIP Cosine Sim:   mean={np.mean(clip_diag_sims):.4f}, std={np.std(clip_diag_sims):.4f}")

        # Build full similarity matrix for retrieval
        print("  Computing retrieval accuracy...")
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(args.device)
            model.eval()
            n = len(orig_imgs)
            sim_matrix = np.zeros((n, n))
            with torch.no_grad():
                orig_feats = []
                recon_feats = []
                for img in orig_imgs:
                    inp = processor(images=img, return_tensors="pt").to(args.device)
                    f = model.get_image_features(**inp)
                    orig_feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
                for img in recon_imgs:
                    inp = processor(images=img, return_tensors="pt").to(args.device)
                    f = model.get_image_features(**inp)
                    recon_feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
            orig_feats = np.vstack(orig_feats)    # (N, 512)
            recon_feats = np.vstack(recon_feats)  # (N, 512)
            sim_matrix = recon_feats @ orig_feats.T  # (N, N)
            retrieval_results = compute_retrieval_accuracy(sim_matrix, top_k=[1, 2, 5])
            for k, acc in retrieval_results.items():
                print(f"  {k} Retrieval Accuracy: {acc:.4f} ({acc*100:.1f}%)")
        except Exception as e:
            print(f"  [WARN] Could not compute retrieval: {e}")

    # =========================================================================
    # 4. Save plots
    # =========================================================================
    print("\n" + "=" * 60)
    print("Step 4: Save evaluation plots")
    print("=" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(pixel_corrs, bins=20, color="#4A90D9", edgecolor="white", alpha=0.85)
    axes[0].axvline(np.mean(pixel_corrs), color="red", linestyle="--",
                    label=f"Mean = {np.mean(pixel_corrs):.3f}")
    axes[0].set_xlabel("Pixel Correlation (Pearson r)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Pixel Correlation: Original vs Reconstructed")
    axes[0].legend()

    if clip_diag_sims:
        axes[1].hist(clip_diag_sims, bins=20, color="#50C878", edgecolor="white", alpha=0.85)
        axes[1].axvline(np.mean(clip_diag_sims), color="red", linestyle="--",
                        label=f"Mean = {np.mean(clip_diag_sims):.3f}")
        axes[1].set_xlabel("CLIP Cosine Similarity")
        axes[1].set_ylabel("Count")
        axes[1].set_title("CLIP Semantic Similarity")
        axes[1].legend()

    plt.tight_layout()
    plot_path = output_dir / "metric_plots.png"
    fig.savefig(str(plot_path), dpi=150)
    plt.close()
    print(f"  Saved plot: {plot_path}")

    # =========================================================================
    # 5. Save JSON results
    # =========================================================================
    results = {
        "n_pairs": len(common_trials),
        "pixel_correlation": {
            "mean": float(np.mean(pixel_corrs)),
            "std": float(np.std(pixel_corrs)),
            "values": [float(v) for v in pixel_corrs],
        },
        "ssim": {
            "mean": float(np.mean(ssim_scores)) if ssim_scores else None,
            "std": float(np.std(ssim_scores)) if ssim_scores else None,
        },
        "clip_cosine_sim": {
            "mean": float(np.mean(clip_diag_sims)) if clip_diag_sims else None,
            "std": float(np.std(clip_diag_sims)) if clip_diag_sims else None,
        },
        **retrieval_results,
    }
    json_path = output_dir / "metrics.json"
    with open(str(json_path), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Pairs evaluated:       {len(common_trials)}")
    print(f"  Pixel Correlation:     {results['pixel_correlation']['mean']:.4f}")
    if results["ssim"]["mean"]:
        print(f"  SSIM:                  {results['ssim']['mean']:.4f}")
    if results["clip_cosine_sim"]["mean"]:
        print(f"  CLIP Cosine Sim:       {results['clip_cosine_sim']['mean']:.4f}")
    for k, acc in retrieval_results.items():
        print(f"  {k}:                {acc:.4f} ({acc*100:.1f}%)")
    print(f"\n  Results saved to:      {output_dir.resolve()}")


if __name__ == "__main__":
    main()
