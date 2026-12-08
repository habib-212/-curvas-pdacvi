"""Official CURVAS-PDACVI evaluation metrics: Classic DSC, thresh-DSC, 5-rater ECE, CRPS, and 5-vessel VI."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, convolve, find_objects, label
from scipy.stats import norm, wasserstein_distance

VASCULAR_STRUCTURES: Dict[str, int] = {
    "PORTA": 1,
    "SMV": 2,
    "AORTA": 3,
    "CELIAC TRUNK": 4,
    "SMA": 5,
}
THRESHOLDS_6 = tuple(float(x) for x in np.linspace(0.1, 0.8, 6))


def binary_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Standard Dice Similarity Coefficient with 1.0 empty-empty convention."""
    p = pred.astype(bool)
    t = target.astype(bool)
    p_sum = int(p.sum())
    t_sum = int(t.sum())
    if p_sum == 0 and t_sum == 0:
        return 1.0
    if p_sum == 0 or t_sum == 0:
        return 0.0
    inter = int(np.logical_and(p, t).sum())
    return float((2.0 * inter) / (p_sum + t_sum))


def compute_classic_dsc(pred_binary: np.ndarray, staple_gt: np.ndarray) -> float:
    """Classic DSC between binarized prediction and STAPLE consensus (>=0.5)."""
    return binary_dice(pred_binary > 0, staple_gt >= 0.5)


def compute_thresh_dsc(
    pred_prob: np.ndarray,
    rater_annotations: Sequence[np.ndarray],
    thresholds: Sequence[float] = THRESHOLDS_6,
) -> float:
    """Mean soft Dice across 6 probability thresholds [0.1..0.8] against averaged rater GT."""
    avg_gt = np.mean(np.stack([(a > 0.5).astype(np.float32) for a in rater_annotations], axis=0), axis=0)
    scores = [binary_dice(pred_prob >= thr, avg_gt >= thr) for thr in thresholds]
    return float(np.mean(scores))


def expected_calibration_error(pred_prob: np.ndarray, target_binary: np.ndarray, n_bins: int = 10) -> float:
    """Compute binned Expected Calibration Error (ECE) between probabilities and binary GT."""
    probs = np.clip(pred_prob.ravel().astype(np.float64), 0.0, 1.0)
    targets = (target_binary.ravel() > 0.5).astype(np.float64)
    total = len(probs)
    if total == 0:
        return 0.0

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(targets[mask].mean())
            conf = float(probs[mask].mean())
            ece += (cnt / total) * abs(acc - conf)
    return float(ece)


def compute_multi_rater_ece(
    pred_prob: np.ndarray,
    rater_annotations: Sequence[np.ndarray],
    n_bins: int = 10,
) -> float:
    """Compute ECE against each of the 5 expert annotations and average equally."""
    eces = [expected_calibration_error(pred_prob, ann, n_bins=n_bins) for ann in rater_annotations]
    return float(np.mean(eces))


def compute_volume_crps(
    pred_prob: np.ndarray,
    rater_annotations: Sequence[np.ndarray],
    voxel_volume_ml: float = 1.0,
) -> float:
    """Closed-form Continuous Ranked Probability Score (CRPS) against Gaussian rater volume PDF."""
    gt_vols = np.array(
        [float((ann > 0.5).sum()) * voxel_volume_ml for ann in rater_annotations],
        dtype=np.float64,
    )
    pred_vol = float(np.clip(pred_prob, 0.0, 1.0).sum()) * voxel_volume_ml

    mu = float(gt_vols.mean())
    sigma = float(gt_vols.std(ddof=0))
    if sigma < 1e-8:
        return float(abs(pred_vol - mu))

    z = (pred_vol - mu) / sigma
    crps = sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - (1.0 / np.sqrt(np.pi)))
    return float(max(0.0, crps))


def _slice_2d(volume: np.ndarray, plane: str, idx: int) -> np.ndarray:
    if plane == "cor":
        return volume[idx, :, :]
    if plane == "sag":
        return volume[:, idx, :]
    return volume[:, :, idx]


def _slice_contact_degrees(tumor_slice: np.ndarray, vessel_slice: np.ndarray) -> float:
    """Compute circumferential contact angle in degrees [0, 360] on a single 2D slice."""
    v_bin = (vessel_slice > 0).astype(np.uint8)
    v_edge = v_bin - binary_erosion(v_bin).astype(np.uint8)
    edge_pixels = int(np.count_nonzero(v_edge))
    if edge_pixels == 0:
        return 0.0

    t_dil = (binary_dilation(tumor_slice > 0) > 0).astype(np.uint8)
    merged = t_dil + 2 * v_edge
    lesion_only = (merged == 1).astype(np.uint8)
    vessel_only = (merged == 2).astype(np.uint8)
    contact = int(np.count_nonzero(merged == 3))

    kernels = (
        np.array([[1, 1]], dtype=np.uint8),
        np.array([[1], [1]], dtype=np.uint8),
        np.array([[1, 0], [0, 1]], dtype=np.uint8),
        np.array([[0, 1], [1, 0]], dtype=np.uint8),
    )
    for k in kernels:
        dil = convolve(lesion_only, k, mode="constant", cval=0)
        contact += int(np.count_nonzero((dil > 0) & (vessel_only == 1)))

    return float(min(360.0, (contact / edge_pixels) * 360.0))


def _max_vi_degrees_per_plane(tumor_bin: np.ndarray, vascular_mask: np.ndarray, vessel_id: int) -> Dict[str, float]:
    """Find max circumferential involvement angle across cor/sag/ax slices for one vessel."""
    vessel_bin = vascular_mask == vessel_id
    out = {"cor": 0.0, "sag": 0.0, "ax": 0.0}
    if not np.any(vessel_bin) or not np.any(tumor_bin):
        return out

    plane_axes = {"cor": 0, "sag": 1, "ax": 2}
    active = np.logical_or(tumor_bin > 0, vessel_bin)
    for plane, axis in plane_axes.items():
        indices = np.unique(np.where(active)[axis])
        max_deg = 0.0
        for s_idx in indices:
            t_sl = _slice_2d(tumor_bin, plane, int(s_idx))
            if not np.any(t_sl):
                continue
            v_sl = _slice_2d(vessel_bin, plane, int(s_idx))
            if not np.any(v_sl):
                continue
            deg = _slice_contact_degrees(t_sl, v_sl)
            if deg > max_deg:
                max_deg = deg
        out[plane] = max_deg
    return out


def _distribution_wasserstein(vals_a: Sequence[float], vals_b: Sequence[float]) -> float:
    mu_a, std_a = float(np.mean(vals_a)), float(np.std(vals_a))
    mu_b, std_b = float(np.mean(vals_b)), float(np.std(vals_b))

    if std_a < 1e-6 and std_b < 1e-6:
        return float(abs(mu_a - mu_b))
    if std_a < 1e-6 or std_b < 1e-6:
        return float(abs(mu_a - mu_b) + abs(std_a - std_b))

    x = np.linspace(0.0, 360.0, 720)
    p = np.clip(norm.pdf(x, loc=mu_a, scale=std_a), 0.0, None)
    q = np.clip(norm.pdf(x, loc=mu_b, scale=std_b), 0.0, None)
    if p.sum() <= 0 or q.sum() <= 0:
        return float(abs(mu_a - mu_b))
    p /= p.sum()
    q /= q.sum()
    return float(wasserstein_distance(x, x, p, q))


def compute_vascular_invasion_wasserstein(
    pred_prob: np.ndarray,
    rater_annotations: Sequence[np.ndarray],
    vascular_mask: np.ndarray,
    thresholds: Sequence[float] = THRESHOLDS_6,
) -> Dict[str, float]:
    """Compute per-vessel Wasserstein distance between GT rater VI and 6-threshold pred VI."""
    results: Dict[str, float] = {}
    for vessel_name, vessel_id in VASCULAR_STRUCTURES.items():
        gt_by_plane: Dict[str, List[float]] = {"cor": [], "sag": [], "ax": []}
        for ann in rater_annotations:
            degs = _max_vi_degrees_per_plane((ann > 0.5).astype(np.uint8), vascular_mask, vessel_id)
            for pl in gt_by_plane:
                gt_by_plane[pl].append(degs[pl])

        pred_by_plane: Dict[str, List[float]] = {"cor": [], "sag": [], "ax": []}
        for thr in thresholds:
            degs = _max_vi_degrees_per_plane((pred_prob >= thr).astype(np.uint8), vascular_mask, vessel_id)
            for pl in pred_by_plane:
                pred_by_plane[pl].append(degs[pl])

        plane_dists = [
            _distribution_wasserstein(gt_by_plane[pl], pred_by_plane[pl])
            for pl in ("cor", "sag", "ax")
        ]
        results[vessel_name] = round(float(np.mean(plane_dists)), 4)

    results["MEAN_VI_WASSERSTEIN"] = round(
        float(np.mean([results[v] for v in VASCULAR_STRUCTURES])), 4
    )
    return results


def evaluate_case_all_metrics(
    pred_prob: np.ndarray,
    pred_binary: np.ndarray,
    rater_annotations: Sequence[np.ndarray],
    staple_gt: Optional[np.ndarray] = None,
    vascular_mask: Optional[np.ndarray] = None,
    voxel_volume_ml: float = 1.0,
) -> Dict[str, float]:
    """Run the complete CURVAS-PDACVI metric suite on a single 3D volume."""
    if staple_gt is None:
        avg = np.mean(np.stack([(a > 0.5).astype(np.float32) for a in rater_annotations], axis=0), axis=0)
        staple_gt = (avg >= 0.5).astype(np.float32)

    metrics: Dict[str, float] = {
        "classic_dsc": round(compute_classic_dsc(pred_binary, staple_gt), 4),
        "thresh_dsc": round(compute_thresh_dsc(pred_prob, rater_annotations), 4),
        "multi_rater_ece": round(compute_multi_rater_ece(pred_prob, rater_annotations), 5),
        "volume_crps": round(compute_volume_crps(pred_prob, rater_annotations, voxel_volume_ml), 4),
    }

    if vascular_mask is not None:
        vi = compute_vascular_invasion_wasserstein(pred_prob, rater_annotations, vascular_mask)
        for k, v in vi.items():
            metrics[f"vi_{k.lower().replace(' ', '_')}"] = v

    return metrics


def analyze_detected_lesions(
    seg_bin: np.ndarray,
    prob_map: np.ndarray,
    spacing: Tuple[float, float, float] = (1.5, 1.5, 2.0),
    ct_hu: Optional[np.ndarray] = None,
    min_volume_ml: float = 0.02,
) -> Dict[str, object]:
    """Count distinct 3D lesions/cysts via 26-connected components and measure per-region stats."""
    binary = (seg_bin > 0).astype(np.uint8)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    min_voxels = max(5, int(round(min_volume_ml / max(1e-6, voxel_ml))))

    structure = np.ones((3, 3, 3), dtype=np.uint8)
    labeled, num_raw = label(binary, structure=structure)
    if num_raw == 0:
        return {"lesion_count": 0, "lesions": []}

    slices = find_objects(labeled)
    raw_items: List[Dict[str, object]] = []
    for comp_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_mask = labeled[sl] == comp_id
        vox_count = int(np.count_nonzero(sub_mask))
        if vox_count < min_voxels:
            continue

        vol_ml = round(vox_count * voxel_ml, 3)
        sub_prob = prob_map[sl][sub_mask]
        mean_conf = round(float(np.mean(sub_prob)) * 100.0, 1)

        # Physical bounding span in mm
        spans_mm = [(sl[d].stop - sl[d].start) * float(spacing[d]) for d in range(3)]
        max_span_mm = round(float(max(spans_mm)), 1)

        coords = np.argwhere(sub_mask)
        centroid = [int(sl[d].start + round(float(coords[:, d].mean()))) for d in range(3)]

        mean_hu = None
        appearance = "Focal Pancreatic Lesion / Cystic Region"
        if ct_hu is not None:
            mean_hu = round(float(np.mean(ct_hu[sl][sub_mask])), 1)
            appearance = (
                "Fluid / Cyst-like (<25 HU)"
                if mean_hu < 25.0
                else "Soft-tissue / Solid PDAC (>=25 HU)"
            )

        raw_items.append(
            {
                "volume_ml": vol_ml,
                "voxel_count": vox_count,
                "max_span_mm": max_span_mm,
                "mean_confidence_pct": mean_conf,
                "mean_hu": mean_hu,
                "appearance": appearance,
                "centroid_slices": {"cor": centroid[0], "sag": centroid[1], "ax": centroid[2]},
            }
        )

    raw_items.sort(key=lambda item: float(item["volume_ml"]), reverse=True)
    for idx, item in enumerate(raw_items, start=1):
        item["id"] = idx

    return {"lesion_count": len(raw_items), "lesions": raw_items}
