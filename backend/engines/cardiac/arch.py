"""Cardiac M&Ms V1 model architectures (verbatim parity with SAFE-MedSAM-MnMs V1).

- ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=64, num_groups=8) -> 70,208 params
- CoarseCardiacUNet(in_channels=1, base_ch=16, out_channels=3) -> 482,483 params (LV, MYO, RV)
- SafeMedSAMAdapterModel wrapping shared frozen MedSAM ViT-B
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBottleneckAdapter(nn.Module):
    """Lightweight residual bottleneck adapter on (B, 256, 64, 64) MedSAM embeddings."""

    def __init__(self, in_channels: int = 256, bottleneck_dim: int = 64, num_groups: int = 8) -> None:
        super().__init__()
        groups = min(num_groups, bottleneck_dim)
        while bottleneck_dim % groups != 0 and groups > 1:
            groups -= 1
        self.in_channels = int(in_channels)
        self.bottleneck_dim = int(bottleneck_dim)
        self.down = nn.Conv2d(in_channels, bottleneck_dim, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, bottleneck_dim)
        self.act1 = nn.GELU()
        self.spatial = nn.Conv2d(bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1, bias=True)
        self.norm2 = nn.GroupNorm(groups, bottleneck_dim)
        self.act2 = nn.GELU()
        self.up = nn.Conv2d(bottleneck_dim, in_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(self.down(x)))
        h = self.act2(self.norm2(self.spatial(h)))
        return x + self.up(h)


class SafeMedSAMAdapterModel(nn.Module):
    """Frozen MedSAM ViT-B paired with a single cardiac structure adapter."""

    def __init__(self, medsam_model: nn.Module, adapter: ResidualBottleneckAdapter) -> None:
        super().__init__()
        self.medsam = medsam_model
        for p in self.medsam.parameters():
            p.requires_grad_(False)
        self.medsam.eval()
        device = next(self.medsam.parameters()).device
        self.adapter = adapter.to(device)

    def train(self, mode: bool = True) -> "SafeMedSAMAdapterModel":
        super().train(mode)
        self.medsam.eval()
        self.adapter.train(mode)
        return self

    def forward_from_embeddings(
        self,
        image_embeddings: torch.Tensor,
        box_1024: torch.Tensor,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        box_torch = box_1024[:, None, :].float() if box_1024.ndim == 2 else box_1024.float()
        adapted = self.adapter(image_embeddings.float())
        with torch.no_grad():
            sparse_emb, dense_emb = self.medsam.prompt_encoder(points=None, boxes=box_torch, masks=None)
            image_pe = self.medsam.prompt_encoder.get_dense_pe()
        low_res_masks, _ = self.medsam.mask_decoder(
            image_embeddings=adapted,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False,
        )
        if output_size is not None and tuple(low_res_masks.shape[-2:]) != tuple(output_size):
            return F.interpolate(low_res_masks, size=output_size, mode="bilinear", align_corners=False)
        return low_res_masks


class CoarseCardiacUNet(nn.Module):
    """Compact 2D U-Net at 128x128 for joint LV/MYO/RV localization (482,483 params)."""

    def __init__(self, in_channels: int = 1, base_ch: int = 16, out_channels: int = 3) -> None:
        super().__init__()
        self.enc1 = self._block(in_channels, base_ch)
        self.enc2 = self._block(base_ch, base_ch * 2)
        self.enc3 = self._block(base_ch * 2, base_ch * 4)
        self.bottleneck = self._block(base_ch * 4, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = self._block(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = self._block(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)
