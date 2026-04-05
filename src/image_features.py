"""
image_features.py — Extract image embeddings using pretrained models.

This module provides functions to extract feature vectors from images using:
  1. ResNet18 (from torchvision) — default, always available
  2. CLIP (from HuggingFace transformers) — optional, better quality features

How it works:
  - Load a pretrained image encoder
  - Remove the final classification layer (we want features, not class labels)
  - Pass each image through the encoder
  - Save the resulting feature vectors to a .pt file

The saved features can then be used as input X to the image → fMRI model.

Usage:
    # Extract ResNet18 features from a folder of images
    python src/image_features.py --image_dir /path/to/images --output features.pt

    # Extract CLIP features
    python src/image_features.py --image_dir /path/to/images --output features.pt --encoder clip
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm

# Try to import CLIP dependencies (optional)
try:
    from transformers import CLIPModel, CLIPProcessor
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False


# =============================================================================
# ResNet18 Feature Extractor
# =============================================================================

class ResNet18Extractor(nn.Module):
    """
    Extract features from images using a pretrained ResNet18.

    ResNet18 is a convolutional neural network pretrained on ImageNet (1.3M images,
    1000 classes). Even though it was trained for classification, its intermediate
    representations capture rich visual features (edges, textures, objects, scenes).

    We remove the final classification layer (fc) and use the 512-dimensional
    feature vector from the second-to-last layer (avgpool) as our image embedding.

    Architecture summary:
        Image (3, 224, 224)
           → Conv layers (feature extraction)
           → AdaptiveAvgPool2d (spatial pooling)
           → 512-dim feature vector  ← WE EXTRACT THIS
           → [removed: Linear(512, 1000) for classification]
    """

    def __init__(self, freeze: bool = True):
        """
        Args:
            freeze: If True, freeze all weights (no gradient computation).
                    This is faster and prevents overfitting when we have
                    limited data.
        """
        super().__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Remove the final fully-connected classification layer
        # Replace it with Identity (pass-through)
        self.model.fc = nn.Identity()

        # Freeze all parameters if requested
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()

        self.embedding_dim = 512

        # Standard ImageNet preprocessing:
        #   - Resize to 256, center crop to 224
        #   - Normalize with ImageNet mean/std
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from a batch of images."""
        return self.model(x)


# =============================================================================
# CLIP Feature Extractor
# =============================================================================

class CLIPExtractor(nn.Module):
    """
    Extract features from images using CLIP (Contrastive Language-Image Pretraining).

    CLIP was trained by OpenAI on 400M image-text pairs. It learns visual
    representations that are aligned with natural language descriptions.

    Why is CLIP useful for brain decoding?
    Research has shown that CLIP features are more similar to how the brain
    represents visual information compared to purely classification-trained models.

    Requires: pip install transformers

    Default model: ViT-L/14 (768-dim) — matches the SD Image Variations pipeline.
    """

    def __init__(self, model_name: str = "openai/clip-vit-large-patch14"):
        super().__init__()

        if not CLIP_AVAILABLE:
            raise ImportError(
                "CLIP requires the 'transformers' package. "
                "Install it with: pip install transformers"
            )

        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.embedding_dim = self.model.config.projection_dim  # typically 512

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    def forward(self, images: list) -> torch.Tensor:
        """
        Extract CLIP features from a list of PIL images.

        Args:
            images: List of PIL.Image objects.

        Returns:
            Tensor of shape (batch_size, embedding_dim).
        """
        inputs = self.processor(images=images, return_tensors="pt")
        # Move inputs to same device as model
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)
        # L2 normalize (standard for CLIP)
        features = features / features.norm(dim=-1, keepdim=True)
        return features


# =============================================================================
# Feature Extraction Pipeline
# =============================================================================

def get_encoder(
    encoder_name: str = "resnet18",
    freeze: bool = True,
) -> nn.Module:
    """
    Factory function to create an image encoder.

    Args:
        encoder_name: "resnet18" or "clip".
        freeze:       Whether to freeze encoder weights.

    Returns:
        An nn.Module with an `embedding_dim` attribute.
    """
    if encoder_name == "resnet18":
        return ResNet18Extractor(freeze=freeze)
    elif encoder_name == "clip":
        return CLIPExtractor()
    else:
        raise ValueError(f"Unknown encoder: {encoder_name}. Use 'resnet18' or 'clip'.")


def extract_features_from_directory(
    image_dir: str,
    encoder_name: str = "resnet18",
    device: str = "cpu",
    batch_size: int = 32,
) -> Tuple[torch.Tensor, List[str]]:
    """
    Extract features from all images in a directory.

    Args:
        image_dir:    Path to directory containing images (jpg, png).
        encoder_name: Which encoder to use ("resnet18" or "clip").
        device:       "cuda" or "cpu".
        batch_size:   Number of images to process at once.

    Returns:
        features:    Tensor of shape (n_images, embedding_dim).
        file_names:  List of image filenames in the same order.
    """
    from PIL import Image

    image_dir = Path(image_dir)
    image_files = sorted(
        [f for f in image_dir.iterdir()
         if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}]
    )
    print(f"[features] Found {len(image_files)} images in {image_dir}")

    if len(image_files) == 0:
        raise ValueError(f"No images found in {image_dir}")

    encoder = get_encoder(encoder_name, freeze=True)
    encoder = encoder.to(device)
    encoder.eval()

    all_features = []
    file_names = []

    # Process in batches
    for i in tqdm(range(0, len(image_files), batch_size), desc="Extracting features"):
        batch_files = image_files[i : i + batch_size]

        if encoder_name == "resnet18":
            # Load and preprocess images
            batch_tensors = []
            for f in batch_files:
                img = Image.open(f).convert("RGB")
                tensor = encoder.preprocess(img)
                batch_tensors.append(tensor)
                file_names.append(f.name)

            batch = torch.stack(batch_tensors).to(device)

            with torch.no_grad():
                feats = encoder(batch)

        elif encoder_name == "clip":
            imgs = [Image.open(f).convert("RGB") for f in batch_files]
            file_names.extend([f.name for f in batch_files])
            feats = encoder(imgs).to(device)

        all_features.append(feats.cpu())

    features = torch.cat(all_features, dim=0)
    print(f"[features] Extracted features: {features.shape}")
    return features, file_names


def generate_mock_features(
    n_samples: int,
    embedding_dim: int = 512,
    seed: int = 42,
) -> torch.Tensor:
    """
    Generate random mock image features for pipeline testing.

    These random features won't produce meaningful predictions, but they
    let you test the entire training pipeline without needing real images.

    Args:
        n_samples:     Number of feature vectors to generate.
        embedding_dim: Dimensionality of each vector.
        seed:          Random seed.

    Returns:
        Tensor of shape (n_samples, embedding_dim).
    """
    torch.manual_seed(seed)
    features = torch.randn(n_samples, embedding_dim)
    print(f"[features] Generated {n_samples} mock features of dim {embedding_dim}")
    return features


# =============================================================================
# Main — Command-Line Feature Extraction
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract image features using a pretrained encoder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # ResNet18 features
    python src/image_features.py --image_dir stimuli/ --output features_resnet.pt

    # CLIP features
    python src/image_features.py --image_dir stimuli/ --output features_clip.pt --encoder clip

    # Generate mock features (for testing)
    python src/image_features.py --mock --n_samples 750 --output features_mock.pt
        """,
    )
    parser.add_argument("--image_dir", type=str, help="Directory of images.")
    parser.add_argument("--output", type=str, default="features.pt", help="Output .pt file.")
    parser.add_argument("--encoder", type=str, default="resnet18", choices=["resnet18", "clip"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--mock", action="store_true", help="Generate mock features instead.")
    parser.add_argument("--n_samples", type=int, default=750, help="Number of mock samples.")
    args = parser.parse_args()

    if args.mock:
        features = generate_mock_features(args.n_samples)
        torch.save({"features": features, "file_names": None, "mock": True}, args.output)
        print(f"[features] Saved mock features to {args.output}")
    else:
        if args.image_dir is None:
            parser.error("--image_dir is required unless --mock is set.")
        features, file_names = extract_features_from_directory(
            args.image_dir, args.encoder, args.device, args.batch_size
        )
        torch.save({"features": features, "file_names": file_names, "mock": False}, args.output)
        print(f"[features] Saved features to {args.output}")


if __name__ == "__main__":
    main()
