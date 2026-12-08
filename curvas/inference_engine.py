"""3D sliding-window Gaussian-blended inference, TTA, temperature scaling, and SimpleITK I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from curvas.calibration import apply_temperature, load_temperature, probs_to_logits
from curvas.config import CurvasConfig
from curvas.model import CurvasResUNet3D
from curvas.preprocessing import pad_to_min_shape, window_and_normalize_ct


def _make_gaussian_weight_map(patch_size: Tuple[int, int, int]) -> np.ndarray:
    """Create smooth 3D Hann/Gaussian window to eliminate patch boundary seams."""
    axes = [np.hanning(s + 2)[1:-1].astype(np.float32) for s in patch_size]
    w = np.outer(axes[0], axes[1]).reshape(patch_size[0], patch_size[1], 1) * axes[2].reshape(1, 1, patch_size[2])
    return np.clip(w, 0.05, 1.0).astype(np.float32)


def _compute_starts(dim: int, patch: int, step: int) -> list[int]:
    if dim <= patch:
        return [0]
    starts = list(range(0, dim - patch + 1, max(1, step)))
    if starts[-1] != dim - patch:
        starts.append(dim - patch)
    return starts


@torch.no_grad()
def sliding_window_predict_volume(
    model: CurvasResUNet3D,
    volume: np.ndarray,
    patch_size: Tuple[int, int, int],
    overlap: float = 0.5,
    device: torch.device | None = None,
    use_tta: bool = True,
    use_amp: bool = True,
    temperature: float = 1.0,
) -> np.ndarray:
    """Run sliding-window 3D inference over a normalized CT volume and return calibrated probabilities."""
    model.eval()
    dev = device or next(model.parameters()).device
    orig_shape = volume.shape
    padded = pad_to_min_shape(volume, patch_size)
    p_shape = padded.shape

    steps = tuple(max(8, int(p * (1.0 - overlap))) for p in patch_size)
    z_starts = _compute_starts(p_shape[0], patch_size[0], steps[0])
    y_starts = _compute_starts(p_shape[1], patch_size[1], steps[1])
    x_starts = _compute_starts(p_shape[2], patch_size[2], steps[2])

    weight_patch = _make_gaussian_weight_map(patch_size)
    logit_acc = np.zeros(p_shape, dtype=np.float32)
    weight_acc = np.zeros(p_shape, dtype=np.float32)

    flip_axes_list: list[tuple[int, ...]] = [()]
    if use_tta:
        flip_axes_list.extend([(2,), (3,), (4,)])

    for zs in z_starts:
        for ys in y_starts:
            for xs in x_starts:
                patch = padded[zs : zs + patch_size[0], ys : ys + patch_size[1], xs : xs + patch_size[2]]
                tensor = torch.from_numpy(patch[None, None, ...]).to(dev, dtype=torch.float32)

                tta_logits = None
                for flips in flip_axes_list:
                    inp = torch.flip(tensor, dims=flips) if flips else tensor
                    with torch.amp.autocast("cuda", enabled=(use_amp and dev.type == "cuda")):
                        logits, _ = model(inp)
                    if flips:
                        logits = torch.flip(logits, dims=flips)
                    tta_logits = logits if tta_logits is None else (tta_logits + logits)

                avg_logits = (tta_logits / len(flip_axes_list))[0, 0].detach().cpu().numpy().astype(np.float32)
                logit_acc[zs : zs + patch_size[0], ys : ys + patch_size[1], xs : xs + patch_size[2]] += avg_logits * weight_patch
                weight_acc[zs : zs + patch_size[0], ys : ys + patch_size[1], xs : xs + patch_size[2]] += weight_patch

    merged_logits = logit_acc / np.maximum(weight_acc, 1e-6)
    merged_logits = merged_logits[: orig_shape[0], : orig_shape[1], : orig_shape[2]]
    return apply_temperature(merged_logits, temperature=temperature)


def load_checkpoint_model(
    checkpoint_dir: Path,
    device: torch.device | None = None,
) -> tuple[CurvasResUNet3D, CurvasConfig, float]:
    """Load trained CurvasResUNet3D weights, config, and calibrated temperature."""
    ckpt_path = checkpoint_dir / "best_model.pt"
    if not ckpt_path.exists():
        ckpt_path = checkpoint_dir / "last_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No model checkpoint found in {checkpoint_dir}")

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    saved_cfg = payload.get("config", {})
    cfg = CurvasConfig(**{k: v for k, v in saved_cfg.items() if k in CurvasConfig.__dataclass_fields__})
    model = CurvasResUNet3D(
        in_channels=1,
        base_channels=cfg.base_channels,
        use_grad_checkpoint=False,
    ).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    temp = load_temperature(checkpoint_dir)
    return model, cfg, temp


def predict_ct_array(
    ct_array: np.ndarray,
    checkpoint_dir: Path,
    use_tta: bool = True,
    spacing: Tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run windowing -> spacing resampling -> sliding-window prediction -> back to native shape."""
    from scipy.ndimage import zoom

    from curvas.preprocessing import resample_volume

    model, cfg, temp = load_checkpoint_model(checkpoint_dir)
    dev = next(model.parameters()).device
    orig_shape = ct_array.shape
    norm_ct = window_and_normalize_ct(ct_array, cfg.hu_min, cfg.hu_max)

    if spacing is not None:
        work_ct = resample_volume(norm_ct, spacing, cfg.target_spacing, order=1)
    else:
        work_ct = norm_ct

    probs_work = sliding_window_predict_volume(
        model=model,
        volume=work_ct,
        patch_size=cfg.patch_size,
        overlap=cfg.sw_overlap,
        device=dev,
        use_tta=use_tta,
        use_amp=cfg.use_amp,
        temperature=temp,
    )

    if probs_work.shape != orig_shape:
        inv_factors = tuple(o / w for o, w in zip(orig_shape, probs_work.shape))
        probs = np.clip(zoom(probs_work, zoom=inv_factors, order=1), 0.0, 1.0).astype(np.float32)
    else:
        probs = probs_work.astype(np.float32)

    binary = (probs >= cfg.binarize_threshold).astype(np.uint8)
    return binary, probs


def load_sitk_image(path: Path):
    import SimpleITK as sitk

    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    return img, arr


def save_sitk_like(array: np.ndarray, reference_img, output_path: Path) -> Path:
    import SimpleITK as sitk

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = sitk.GetImageFromArray(array)
    out_img.CopyInformation(reference_img)
    sitk.WriteImage(out_img, str(output_path), useCompression=True)
    return output_path
