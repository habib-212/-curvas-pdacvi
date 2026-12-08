"""Memory-safe multi-rater 3D dataset with sequential disk-cached memmap preprocessing."""

from __future__ import annotations

import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from curvas.config import CurvasConfig
from curvas.preprocessing import (
    compute_vessel_boundary_weights,
    crop_or_pad_patch,
    resample_volume,
    sample_3d_patch_center_from_coords,
    window_and_normalize_ct,
)

logger = logging.getLogger(__name__)


@dataclass
class CurvasCasePaths:
    case_id: str
    image: Path
    annotations: List[Path]
    staple: Optional[Path] = None
    vascular: Optional[Path] = None


def discover_curvas_cases(data_root: Path) -> List[CurvasCasePaths]:
    """Scan a directory tree for CURVAS-PDACVI case folders containing image.nii.gz."""
    root = data_root.resolve()
    if not root.exists():
        return []

    cases: List[CurvasCasePaths] = []
    for img_path in sorted(root.rglob("image.nii.gz")):
        case_dir = img_path.parent
        anns = [case_dir / f"annotation_{i}.nii.gz" for i in range(1, 6)]
        present_anns = [p for p in anns if p.exists()]
        if not present_anns:
            continue
        staple_p = case_dir / "annotation_staple.nii.gz"
        vasc_p = case_dir / "annotation_vascular.nii.gz"
        cases.append(
            CurvasCasePaths(
                case_id=case_dir.name,
                image=img_path,
                annotations=present_anns,
                staple=staple_p if staple_p.exists() else None,
                vascular=vasc_p if vasc_p.exists() else None,
            )
        )
    return cases


def load_nifti_canonical(path: Path, dtype=np.float32) -> tuple[np.ndarray, Tuple[float, float, float]]:
    """Load NIfTI volume into the requested dtype and release file proxies immediately."""
    nii = nib.load(str(path))
    zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
    arr = np.asarray(nii.dataobj, dtype=dtype)
    del nii
    return arr, zooms  # type: ignore[return-value]


def default_cache_dir(data_dir: Path) -> Path:
    return (data_dir.resolve().parent / f"{data_dir.resolve().name}_preprocessed").resolve()


def prepare_preprocessed_cache(
    cases: List[CurvasCasePaths],
    cache_dir: Path,
    cfg: CurvasConfig,
) -> Path:
    """Convert raw .nii.gz volumes sequentially into compact float16/uint8 memmap .npy files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pending = [c for c in cases if not (cache_dir / c.case_id / "meta.json").exists()]
    if not pending:
        return cache_dir

    print(f"[CURVAS Preprocess] Caching {len(pending)} volume(s) into {cache_dir} (1 case at a time for RAM safety)...")
    for case in tqdm(pending, desc="Preprocessing CT volumes"):
        c_dir = cache_dir / case.case_id
        c_dir.mkdir(parents=True, exist_ok=True)

        ct_raw, spacing = load_nifti_canonical(case.image, dtype=np.float32)
        orig_shape = ct_raw.shape
        ct_norm = window_and_normalize_ct(ct_raw, cfg.hu_min, cfg.hu_max)
        del ct_raw
        gc.collect()

        ct_res = resample_volume(ct_norm, spacing, cfg.target_spacing, order=1)
        del ct_norm
        gc.collect()

        target_shape = ct_res.shape
        np.save(c_dir / "ct.npy", ct_res.astype(np.float16))
        del ct_res
        gc.collect()

        raters_packed = np.zeros(target_shape, dtype=np.uint8)
        for r_idx, ann_p in enumerate(case.annotations[:8]):
            ann_raw, ann_sp = load_nifti_canonical(ann_p, dtype=np.uint8)
            ann_bin = (ann_raw > 0).astype(np.uint8)
            del ann_raw
            ann_res = resample_volume(ann_bin, ann_sp, cfg.target_spacing, order=0)
            del ann_bin
            ann_res = _match_shape(ann_res, target_shape)
            raters_packed |= ((ann_res > 0).astype(np.uint8) << r_idx)
            del ann_res
            gc.collect()

        np.save(c_dir / "raters_packed.npy", raters_packed)

        if case.staple is not None:
            st_raw, st_sp = load_nifti_canonical(case.staple, dtype=np.uint8)
            st_res = _match_shape(
                resample_volume((st_raw > 0).astype(np.uint8), st_sp, cfg.target_spacing, order=0),
                target_shape,
            )
            del st_raw
        else:
            st_res = (unpack_rater_mean(raters_packed, len(case.annotations)) >= 0.5).astype(np.uint8)
        np.save(c_dir / "staple.npy", st_res.astype(np.uint8))
        del st_res
        gc.collect()

        if case.vascular is not None:
            v_raw, v_sp = load_nifti_canonical(case.vascular, dtype=np.uint8)
            v_res = _match_shape(resample_volume(v_raw, v_sp, cfg.target_spacing, order=0), target_shape)
            del v_raw
        else:
            v_res = np.zeros(target_shape, dtype=np.uint8)
        np.save(c_dir / "vascular.npy", v_res.astype(np.uint8))

        fg_coords = np.argwhere(raters_packed > 0)
        if len(fg_coords) == 0 and np.any(v_res > 0):
            fg_coords = np.argwhere(v_res > 0)
        if len(fg_coords) > 25000:
            step = max(1, len(fg_coords) // 25000)
            fg_coords = fg_coords[::step]
        np.save(c_dir / "fg_coords.npy", fg_coords.astype(np.int16))

        del raters_packed, v_res, fg_coords
        gc.collect()

        (c_dir / "meta.json").write_text(
            json.dumps(
                {
                    "case_id": case.case_id,
                    "orig_shape": list(orig_shape),
                    "shape": list(target_shape),
                    "orig_spacing": list(spacing),
                    "target_spacing": list(cfg.target_spacing),
                    "num_raters": len(case.annotations),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return cache_dir


def _match_shape(arr: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    """Pad or crop trailing edges by 1-2 voxels if zoom rounding differs from CT shape."""
    if arr.shape == target_shape:
        return arr
    out = np.zeros(target_shape, dtype=arr.dtype)
    slices = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, target_shape))
    out[slices] = arr[slices]
    return out


def unpack_raters(packed: np.ndarray, num_raters: int) -> np.ndarray:
    """Unpack bit-packed uint8 array into [R, ...] float32 binary masks."""
    return np.stack([((packed >> i) & 1).astype(np.float32) for i in range(num_raters)], axis=0)


def unpack_rater_mean(packed: np.ndarray, num_raters: int) -> np.ndarray:
    """Compute soft multi-rater mean probability directly from bit-packed uint8."""
    acc = np.zeros(packed.shape, dtype=np.float32)
    for i in range(num_raters):
        acc += ((packed >> i) & 1).astype(np.float32)
    return acc / max(1, num_raters)


class CurvasMultiRaterDataset(Dataset):
    """Memory-mapped 3D patch dataset using < 100 MB RAM per DataLoader worker."""

    def __init__(
        self,
        cases: List[CurvasCasePaths],
        cfg: CurvasConfig,
        cache_dir: Path,
        is_train: bool = True,
        seed: int = 42,
    ) -> None:
        self.cases = cases
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        mult = self.cfg.patches_per_volume if self.is_train else 2
        return max(1, len(self.cases) * mult) if self.cases else 0

    def _augment_3d(self, patch_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        for axis in (0, 1, 2):
            if self.rng.random() < 0.5:
                for k in patch_dict:
                    patch_dict[k] = np.flip(patch_dict[k], axis=axis).copy()
        if self.rng.random() < 0.5:
            scale = float(self.rng.uniform(0.92, 1.08))
            shift = float(self.rng.uniform(-0.08, 0.08))
            patch_dict["ct"] = patch_dict["ct"] * scale + shift
        return patch_dict

    def __getitem__(self, idx: int) -> dict:
        case = self.cases[idx % len(self.cases)]
        c_dir = self.cache_dir / case.case_id
        meta = json.loads((c_dir / "meta.json").read_text(encoding="utf-8"))
        vol_shape = tuple(meta["shape"])
        num_raters = int(meta["num_raters"])

        ct_mm = np.load(c_dir / "ct.npy", mmap_mode="r")
        raters_mm = np.load(c_dir / "raters_packed.npy", mmap_mode="r")
        staple_mm = np.load(c_dir / "staple.npy", mmap_mode="r")
        vasc_mm = np.load(c_dir / "vascular.npy", mmap_mode="r")
        fg_path = c_dir / "fg_coords.npy"
        fg_coords = np.load(fg_path, mmap_mode="r") if fg_path.exists() else None

        center = sample_3d_patch_center_from_coords(
            vol_shape=vol_shape,  # type: ignore[arg-type]
            fg_coords=fg_coords,
            rng=self.rng,
            fg_prob=0.80 if self.is_train else 0.95,
        )

        raw_patches = crop_or_pad_patch(
            {
                "ct": ct_mm,
                "raters_packed": raters_mm,
                "staple": staple_mm,
                "vascular": vasc_mm,
            },
            center=center,
            patch_size=self.cfg.patch_size,
        )

        ct_patch = raw_patches["ct"].astype(np.float32)
        packed_patch = raw_patches["raters_packed"]
        soft_consensus = unpack_rater_mean(packed_patch, num_raters)
        rater_idx = int(self.rng.integers(0, max(1, num_raters)))
        sampled_rater = ((packed_patch >> rater_idx) & 1).astype(np.float32)
        staple_patch = (raw_patches["staple"] > 0).astype(np.float32)
        vessel_weights = compute_vessel_boundary_weights(
            raw_patches["vascular"], boost=self.cfg.vessel_boundary_boost
        )

        aug = {
            "ct": ct_patch,
            "soft_consensus": soft_consensus,
            "sampled_rater": sampled_rater,
            "staple": staple_patch,
            "vessel_weights": vessel_weights,
        }
        if self.is_train:
            aug = self._augment_3d(aug)

        target_prob = (
            0.85 * aug["soft_consensus"] + 0.15 * aug["sampled_rater"]
            if self.is_train
            else aug["soft_consensus"]
        )

        return {
            "image": torch.from_numpy(aug["ct"][None, ...].astype(np.float32)),
            "target_prob": torch.from_numpy(target_prob[None, ...].astype(np.float32)),
            "staple": torch.from_numpy(aug["staple"][None, ...].astype(np.float32)),
            "vessel_weights": torch.from_numpy(aug["vessel_weights"][None, ...].astype(np.float32)),
        }
