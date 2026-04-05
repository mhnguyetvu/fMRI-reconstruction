"""
model.py — Brain2CLIP model definition.

Tách ra file riêng để cả train.py lẫn reconstruct.py đều dùng chung
cùng 1 kiến trúc — tránh phải copy-paste code.
"""

from typing import List
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Residual (skip connection) block.

    Tại sao dùng skip connection?
    Với nhiều lớp ẩn, gradient dễ biến mất (vanishing gradient).
    Skip connection cho gradient một con đường tắt để truyền ngược,
    giúp train ổn định hơn với mạng sâu.
    """
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))  # x + F(x) là skip connection


class Brain2CLIP(nn.Module):
    """
    MLP với skip connections để ánh xạ:
        fMRI voxels (n_voxels,) → CLIP image embedding (clip_dim,)

    Kiến trúc:
        Input (n_voxels)
           → Linear projection → hidden_dims[0]
           → ResBlock × n_layers
           → Linear → clip_dim
           → L2 normalize (để đầu ra nằm trên unit sphere, giống CLIP)

    Args:
        in_dim:      Số voxels đầu vào (vd: 5000 hoặc 15360).
        out_dim:     Chiều CLIP embedding (512 với ViT-B/32).
        hidden_dims: Danh sách kích thước các lớp ẩn.
        dropout:     Tỉ lệ dropout.
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int = 512,
        hidden_dims: List[int] = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [4096, 2048, 1024]

        layers = []

        # Input projection: n_voxels → first hidden dim
        layers.append(nn.Linear(in_dim, hidden_dims[0]))
        layers.append(nn.LayerNorm(hidden_dims[0]))
        layers.append(nn.GELU())
        layers.append(nn.Dropout(dropout))

        # Intermediate projections with residual blocks
        for i in range(len(hidden_dims) - 1):
            in_h, out_h = hidden_dims[i], hidden_dims[i + 1]
            if in_h == out_h:
                # Same dim → use ResidualBlock
                layers.append(ResidualBlock(in_h, dropout=dropout))
            else:
                # Different dim → plain projection
                layers.append(nn.Linear(in_h, out_h))
                layers.append(nn.LayerNorm(out_h))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

        # Output projection: last hidden → clip_dim
        layers.append(nn.Linear(hidden_dims[-1], out_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: fMRI voxel tensor, shape (batch, n_voxels).
        Returns:
            CLIP embedding, shape (batch, out_dim), L2-normalised.
        """
        out = self.net(x)
        # L2 normalise: đưa về unit sphere — tiêu chuẩn của CLIP space
        return out / (out.norm(dim=-1, keepdim=True) + 1e-8)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str = "cpu") -> "Brain2CLIP":
        """
        Load model từ checkpoint (dùng trong reconstruct.py).

        Usage:
            model = Brain2CLIP.from_checkpoint("outputs/brain2clip/best_brain2clip.pt")
        """
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = cls(
            in_dim=ckpt["n_voxels"],
            out_dim=ckpt["clip_dim"],
            hidden_dims=ckpt["hidden_dims"],
            dropout=ckpt.get("dropout", 0.3),
        )
        model.load_state_dict(ckpt["model_state"])
        model.to(device)  # Move model to device
        model.eval()
        return model
