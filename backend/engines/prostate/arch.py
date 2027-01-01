"""Prostate V1/V2 model architectures (verbatim parity with SAFE-MedSAM V1/V2).

- ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=64, num_groups=8) -> 70,208 params
- CoarseProstateUNet(in_channels=1, base_ch=16, out_channels=1) -> 482,449 params
"""

from __future__ import annotations

from typing import Dict, Tuple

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


class CoarseProstateUNet(nn.Module):
    """Compact 2D U-Net at 128x128 for coarse prostate ROI detection (482,449 params)."""

    def __init__(self, in_channels: int = 1, base_ch: int = 16, out_channels: int = 1) -> None:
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


def decode_prostate_with_adapter(
    medsam: nn.Module,
    adapter: nn.Module,
    image_embeddings: torch.Tensor,
    box_1024: torch.Tensor,
    output_size: Tuple[int, int],
) -> Dict[str, torch.Tensor]:
    box_torch = box_1024[:, None, :] if box_1024.ndim == 2 else box_1024
    adapted = adapter(image_embeddings)
    with torch.no_grad():
        sparse_e, dense_e = medsam.prompt_encoder(points=None, boxes=box_torch.float(), masks=None)
        image_pe = medsam.prompt_encoder.get_dense_pe()
    low_res, iou_preds = medsam.mask_decoder(
        image_embeddings=adapted,
        image_pe=image_pe,
        sparse_prompt_embeddings=sparse_e,
        dense_prompt_embeddings=dense_e,
        multimask_output=False,
    )
    logits = F.interpolate(low_res, size=output_size, mode="bilinear", align_corners=False)
    return {"logits": logits, "low_res_logits": low_res, "iou_preds": iou_preds}
