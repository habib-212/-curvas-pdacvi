"""Hardware-aware configuration for CURVAS-PDACVI 3D training and inference."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class CurvasConfig:
    """Training, model, preprocessing, and inference hyperparameters."""

    # Abdominal pancreas/PDAC soft-tissue CT HU window
    hu_min: float = -125.0
    hu_max: float = 275.0
    target_spacing: Tuple[float, float, float] = (1.5, 1.5, 2.0)

    # 3D patch & model sizing (auto-adjusted by VRAM budget)
    patch_size: Tuple[int, int, int] = (64, 96, 96)
    base_channels: int = 24
    batch_size: int = 1
    grad_accum_steps: int = 4
    use_amp: bool = True
    use_grad_checkpoint: bool = True

    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 80
    patches_per_volume: int = 8
    num_workers: int = 2

    # Multi-rater probabilistic training weights
    w_soft_bce: float = 1.0
    w_multi_dice: float = 1.0
    w_volume_crps: float = 0.25
    w_deep_sup: float = 0.4
    vessel_boundary_boost: float = 2.0

    # Inference
    sw_overlap: float = 0.5
    use_tta: bool = True
    binarize_threshold: float = 0.5


def build_hardware_config(
    data_dir: Path | None = None,
    epochs_override: int | None = None,
    fast_mode: bool = False,
) -> CurvasConfig:
    """Adapt 3D patch dimensions, channels, and batch size to detected GPU VRAM."""
    vram_mb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    except Exception:
        pass

    if fast_mode:
        return CurvasConfig(
            patch_size=(48, 64, 64),
            base_channels=16,
            batch_size=1,
            grad_accum_steps=2,
            epochs=epochs_override or 6,
            patches_per_volume=4,
            use_tta=False,
        )

    if vram_mb >= 16000:
        return CurvasConfig(
            patch_size=(96, 128, 128),
            base_channels=32,
            batch_size=2,
            grad_accum_steps=2,
            use_grad_checkpoint=False,
            epochs=epochs_override or 120,
            patches_per_volume=12,
        )

    if vram_mb >= 8000:
        return CurvasConfig(
            patch_size=(80, 112, 112),
            base_channels=32,
            batch_size=1,
            grad_accum_steps=4,
            use_grad_checkpoint=True,
            epochs=epochs_override or 100,
            patches_per_volume=10,
        )

    # Tuned for 4 GB VRAM (e.g., NVIDIA GTX 1650) or CPU fallback
    return CurvasConfig(
        patch_size=(64, 96, 96),
        base_channels=24,
        batch_size=1,
        grad_accum_steps=4,
        use_amp=(vram_mb > 0),
        use_grad_checkpoint=True,
        epochs=epochs_override or 80,
        patches_per_volume=8,
    )
