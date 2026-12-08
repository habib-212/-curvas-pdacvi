"""Grand Challenge container entrypoint for CURVAS-PDACVI submission."""

from __future__ import annotations

import gc
import os
from glob import glob
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import zoom

from curvas.inference_engine import load_sitk_image, predict_ct_array, save_sitk_like

INPUT_PATH = Path(os.getenv("CURVAS_INPUT_DIR", "/input"))
OUTPUT_PATH = Path(os.getenv("CURVAS_OUTPUT_DIR", "/output"))
CHECKPOINT_PATH = Path(os.getenv("CURVAS_CHECKPOINT_DIR", "/opt/app/checkpoints"))


def _find_input_image() -> Path:
    img_dir = INPUT_PATH / "images" / "thoracic-abdominal-ct"
    candidates = sorted(
        list(img_dir.glob("*.mha"))
        + list(img_dir.glob("*.nii.gz"))
        + list(img_dir.glob("*.nii"))
    )
    if not candidates:
        raise FileNotFoundError(f"No input CT volume found in {img_dir}")
    return candidates[0]


def run() -> int:
    in_path = _find_input_image()
    ref_img, ct_zyx = load_sitk_image(in_path)
    sitk_spacing = tuple(float(s) for s in ref_img.GetSpacing()[:3])  # (X, Y, Z)
    ct_xyz = np.transpose(ct_zyx, (2, 1, 0)).copy()

    seg_xyz, prob_xyz = predict_ct_array(ct_xyz, CHECKPOINT_PATH, use_tta=True, spacing=sitk_spacing)
    seg_bin = np.transpose(seg_xyz, (2, 1, 0)).astype(np.uint8)
    prob_map = np.transpose(prob_xyz, (2, 1, 0)).astype(np.float32)

    out_name = in_path.name if in_path.suffix == ".mha" else f"{in_path.stem.split('.')[0]}.mha"
    save_sitk_like(seg_bin, ref_img, OUTPUT_PATH / "images" / "pdac-segmentation" / out_name)
    save_sitk_like(prob_map, ref_img, OUTPUT_PATH / "images" / "pdac-confidence" / out_name)

    del ct_zyx, ct_xyz, seg_xyz, prob_xyz, seg_bin, prob_map
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
