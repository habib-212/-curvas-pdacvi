"""Generate synthetic 3D multi-rater PDAC + 5-vessel NIfTI & Grand Challenge MHA cases for rapid testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def _ellipsoid_mask(shape: tuple[int, int, int], center: tuple[float, float, float], radii: tuple[float, float, float]) -> np.ndarray:
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    dist = (
        ((zz - center[0]) / max(1.0, radii[0])) ** 2
        + ((yy - center[1]) / max(1.0, radii[1])) ** 2
        + ((xx - center[2]) / max(1.0, radii[2])) ** 2
    )
    return dist <= 1.0


def generate_synthetic_dataset(
    out_dir: Path,
    num_cases: int = 4,
    shape: tuple[int, int, int] = (64, 96, 96),
    gc_input_dir: Path | None = None,
) -> list[Path]:
    """Create realistic synthetic CT + 5 rater annotations + STAPLE + 5-vessel masks."""
    rng = np.random.default_rng(123)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    affine = np.diag([1.5, 1.5, 2.0, 1.0])

    for i in range(1, num_cases + 1):
        case_dir = out_dir / f"case_{i:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        # Background CT tissue + pancreas + hyperdense vessels + hypodense PDAC lesion
        ct = rng.normal(loc=35.0, scale=18.0, size=shape).astype(np.float32)
        center = (
            float(shape[0] // 2 + rng.integers(-4, 5)),
            float(shape[1] // 2 + rng.integers(-5, 6)),
            float(shape[2] // 2 + rng.integers(-5, 6)),
        )
        base_radii = (8.5, 11.0, 11.0)
        tumor_core = _ellipsoid_mask(shape, center, base_radii)
        ct[tumor_core] -= 45.0  # hypodense PDAC appearance in contrast CT

        # 5 anatomical vessels adjacent to the PDAC tumor
        vascular = np.zeros(shape, dtype=np.uint8)
        vessel_offsets = [
            (1, (0.0, 10.5, 2.0), (14.0, 3.5, 3.5)),   # PORTA
            (2, (3.0, 9.5, -5.0), (14.0, 3.2, 3.2)),   # SMV
            (3, (0.0, -14.0, 0.0), (20.0, 5.0, 5.0)),  # AORTA
            (4, (-5.0, -9.0, 4.0), (4.0, 4.0, 9.0)),   # CELIAC TRUNK
            (5, (4.0, -9.0, -2.0), (14.0, 3.0, 3.0)),  # SMA
        ]
        for vid, off, rad in vessel_offsets:
            vm = _ellipsoid_mask(
                shape,
                (center[0] + off[0], center[1] + off[1], center[2] + off[2]),
                rad,
            )
            vascular[vm] = vid
            ct[vm] += 135.0  # contrast-enhanced vascular lumen

        nib.save(nib.Nifti1Image(ct, affine), str(case_dir / "image.nii.gz"))
        nib.save(nib.Nifti1Image(vascular, affine), str(case_dir / "annotation_vascular.nii.gz"))

        # 5 expert annotations with realistic inter-rater boundary variability
        raters = []
        for r in range(1, 6):
            r_center = tuple(center[k] + float(rng.uniform(-1.0, 1.0)) for k in range(3))
            r_radii = tuple(base_radii[k] + float(rng.uniform(-1.5, 1.8)) for k in range(3))
            rmask = _ellipsoid_mask(shape, r_center, r_radii).astype(np.uint8)
            raters.append(rmask)
            nib.save(nib.Nifti1Image(rmask, affine), str(case_dir / f"annotation_{r}.nii.gz"))

        staple = (np.mean(raters, axis=0) >= 0.5).astype(np.uint8)
        nib.save(nib.Nifti1Image(staple, affine), str(case_dir / "annotation_staple.nii.gz"))
        created.append(case_dir)

        # Also export one Grand Challenge .mha test input if requested
        if i == 1 and gc_input_dir is not None:
            import SimpleITK as sitk

            mha_dir = gc_input_dir / "images" / "thoracic-abdominal-ct"
            mha_dir.mkdir(parents=True, exist_ok=True)
            img_sitk = sitk.GetImageFromArray(ct)
            img_sitk.SetSpacing((1.5, 1.5, 2.0))
            sitk.WriteImage(img_sitk, str(mha_dir / "synthetic_case_001.mha"), useCompression=True)

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic multi-rater CURVAS cases")
    parser.add_argument("--out-dir", default="./data/synthetic")
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--gc-input", default="./data/gc_test/input")
    args = parser.parse_args()

    created = generate_synthetic_dataset(
        Path(args.out_dir),
        num_cases=args.cases,
        gc_input_dir=Path(args.gc_input) if args.gc_input else None,
    )
    print(f"Generated {len(created)} synthetic CURVAS cases in {args.out_dir}")


if __name__ == "__main__":
    main()
