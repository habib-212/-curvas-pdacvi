"""CT windowing, intensity normalization, resampling, and foreground-biased 3D patch extraction."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, zoom


def window_and_normalize_ct(
    volume: np.ndarray,
    hu_min: float = -125.0,
    hu_max: float = 275.0,
) -> np.ndarray:
    """Apply abdominal soft-tissue CT windowing and zero-mean unit-variance scaling."""
    clipped = np.clip(volume.astype(np.float32, copy=False), hu_min, hu_max)
    scaled = (clipped - hu_min) / max(1e-6, (hu_max - hu_min))
    mean = float(scaled.mean())
    std = float(scaled.std())
    if std > 1e-5:
        scaled = (scaled - mean) / std
    return scaled.astype(np.float32)


def sanitize_spacing(spacing: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Clamp voxel spacing values to realistic millimeter bounds."""
    return tuple(max(0.2, min(12.0, float(z))) for z in spacing)  # type: ignore[return-value]


def resample_volume(
    array: np.ndarray,
    current_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float],
    order: int = 1,
    max_dim: int = 384,
) -> np.ndarray:
    """Resample 3D array from current_spacing to target_spacing with safe upper dimension cap."""
    cur = sanitize_spacing(current_spacing)
    factors = [c / t for c, t in zip(cur, target_spacing)]
    for i, (dim, f) in enumerate(zip(array.shape, factors)):
        if dim * f > max_dim:
            factors[i] = max_dim / max(1, dim)

    if all(abs(f - 1.0) < 0.04 for f in factors):
        return array
    return zoom(array, zoom=tuple(factors), order=order)


def pad_to_min_shape(array: np.ndarray, min_shape: Tuple[int, int, int], mode: str = "constant") -> np.ndarray:
    """Symmetrically pad a 3D volume so every axis is at least min_shape."""
    pad_widths = []
    for dim, target in zip(array.shape, min_shape):
        if dim < target:
            total = target - dim
            before = total // 2
            after = total - before
            pad_widths.append((before, after))
        else:
            pad_widths.append((0, 0))
    if all(p == (0, 0) for p in pad_widths):
        return array
    return np.pad(array, pad_widths, mode=mode)


def crop_or_pad_patch(
    arrays: Dict[str, np.ndarray],
    center: Tuple[int, int, int],
    patch_size: Tuple[int, int, int],
) -> Dict[str, np.ndarray]:
    """Extract aligned 3D patches centered around `center`, padding boundaries safely."""
    first = next(iter(arrays.values()))
    vol_shape = first.shape
    starts = []
    ends = []
    for c, p, s in zip(center, patch_size, vol_shape):
        st = max(0, min(s - p, c - p // 2)) if s >= p else 0
        en = min(s, st + p)
        starts.append(st)
        ends.append(en)

    out: Dict[str, np.ndarray] = {}
    for key, arr in arrays.items():
        cropped = np.asarray(arr[starts[0]:ends[0], starts[1]:ends[1], starts[2]:ends[2]])
        out[key] = pad_to_min_shape(cropped, patch_size)
    return out


def sample_3d_patch_center_from_coords(
    vol_shape: Tuple[int, int, int],
    fg_coords: Optional[np.ndarray],
    rng: np.random.Generator,
    fg_prob: float = 0.80,
) -> Tuple[int, int, int]:
    """O(1) patch center sampling using precomputed foreground coordinates."""
    if fg_coords is not None and len(fg_coords) > 0 and rng.random() < fg_prob:
        chosen = fg_coords[int(rng.integers(0, len(fg_coords)))]
        jitter = rng.integers(-12, 13, size=3)
        return tuple(
            int(np.clip(int(chosen[i]) + int(jitter[i]), 0, vol_shape[i] - 1))
            for i in range(3)
        )
    return tuple(int(rng.integers(0, vol_shape[i])) for i in range(3))


def sample_3d_patch_center(
    consensus_mask: np.ndarray,
    vessel_mask: Optional[np.ndarray],
    rng: np.random.Generator,
    fg_prob: float = 0.75,
) -> Tuple[int, int, int]:
    """Sample a patch center biased toward PDAC lesions and adjacent vascular boundaries."""
    shape = consensus_mask.shape
    if rng.random() < fg_prob:
        fg_coords = np.argwhere(consensus_mask > 0.05)
        if len(fg_coords) > 0:
            chosen = fg_coords[int(rng.integers(0, len(fg_coords)))]
            jitter = rng.integers(-12, 13, size=3)
            return tuple(
                int(np.clip(chosen[i] + jitter[i], 0, shape[i] - 1))
                for i in range(3)
            )
        if vessel_mask is not None:
            v_coords = np.argwhere(vessel_mask > 0)
            if len(v_coords) > 0:
                chosen = v_coords[int(rng.integers(0, len(v_coords)))]
                return (int(chosen[0]), int(chosen[1]), int(chosen[2]))

    return tuple(int(rng.integers(0, shape[i])) for i in range(3))


def compute_vessel_boundary_weights(
    vessel_mask: Optional[np.ndarray],
    boost: float = 2.0,
) -> np.ndarray:
    """Create voxel loss weight map emphasizing tumor-vessel interface zones."""
    if vessel_mask is None:
        raise ValueError("vessel_mask required when computing boundary weights")
    binary_v = vessel_mask > 0
    if not np.any(binary_v):
        return np.ones(vessel_mask.shape, dtype=np.float32)
    near_vessel = binary_dilation(binary_v, iterations=3)
    weights = np.ones(vessel_mask.shape, dtype=np.float32)
    weights[near_vessel] = float(boost)
    return weights
