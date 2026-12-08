"""3D Residual UNet with Deep Supervision and Gradient Checkpointing for 4GB+ VRAM."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ResConvBlock3D(nn.Module):
    """Residual 3D convolution block with InstanceNorm and LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.skip = (
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class CurvasResUNet3D(nn.Module):
    """Multi-scale 3D Residual UNet producing calibrated PDAC logits + deep supervision heads."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 24,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.use_grad_checkpoint = use_grad_checkpoint
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6

        self.enc1 = ResConvBlock3D(in_channels, c1)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ResConvBlock3D(c1, c2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = ResConvBlock3D(c2, c3, dropout=0.1)
        self.pool3 = nn.MaxPool3d(2)

        self.bottleneck = ResConvBlock3D(c3, c4, dropout=0.15)

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResConvBlock3D(c3 * 2, c3, dropout=0.1)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResConvBlock3D(c2 * 2, c2)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResConvBlock3D(c1 * 2, c1)

        self.head_main = nn.Conv3d(c1, 1, kernel_size=1)
        self.head_ds2 = nn.Conv3d(c2, 1, kernel_size=1)
        self.head_ds3 = nn.Conv3d(c3, 1, kernel_size=1)

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_grad_checkpoint and self.training and x.requires_grad:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        e1 = self.enc1(x)
        e2 = self._run_block(self.enc2, self.pool1(e1))
        e3 = self._run_block(self.enc3, self.pool2(e2))
        b = self._run_block(self.bottleneck, self.pool3(e3))

        d3 = self._run_block(self.dec3, torch.cat([self.up3(b), e3], dim=1))
        d2 = self._run_block(self.dec2, torch.cat([self.up2(d3), e2], dim=1))
        d1 = self._run_block(self.dec1, torch.cat([self.up1(d2), e1], dim=1))

        main_logits = self.head_main(d1)
        if self.training:
            ds2 = F.interpolate(self.head_ds2(d2), size=main_logits.shape[2:], mode="trilinear", align_corners=False)
            ds3 = F.interpolate(self.head_ds3(d3), size=main_logits.shape[2:], mode="trilinear", align_corners=False)
            return main_logits, [ds2, ds3]
        return main_logits, []
