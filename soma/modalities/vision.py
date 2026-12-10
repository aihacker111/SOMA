"""Ultra-lightweight Patch Vision Encoder (~38K params for 32x32x3 -> 16 visual tokens)."""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyVisionEncoder(nn.Module):
    """Encodes 32x32x3 scientific visualizations into 16 compact visual tokens."""

    def __init__(self, in_channels: int = 3, d_model: int = 128, image_size: int = 32) -> None:
        super().__init__()
        if image_size % 8 != 0:
            raise ValueError("image_size must be divisible by 8.")
        self.image_size = image_size
        self.grid_size = image_size // 8
        self.num_tokens = self.grid_size * self.grid_size

        # 32x32 -> 8x8 -> 4x4 (16 tokens): ~36K parameters
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=4, padding=0),
            nn.GELU(),
            nn.Conv2d(64, d_model, kernel_size=2, stride=2, padding=0),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: Tensor of shape (B, C, H, W) in [0, 1].
        Returns:
            Visual tokens of shape (B, num_tokens, d_model).
        """
        feat = self.conv(images)  # (B, d_model, H/8, W/8)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, num_tokens, d_model)
        return self.norm(tokens + self.pos_emb)
