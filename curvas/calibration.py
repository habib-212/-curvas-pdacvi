"""Post-hoc temperature scaling calibration minimizing 5-rater Expected Calibration Error."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from curvas.metrics import compute_multi_rater_ece


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(1e-4, float(temperature))
    return (1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))).astype(np.float32)


def fit_optimal_temperature(
    val_probs: Sequence[np.ndarray],
    val_raters_list: Sequence[Sequence[np.ndarray]],
) -> Tuple[float, float, float]:
    """Find temperature T* minimizing average 5-rater ECE across validation cases."""
    if not val_probs:
        return 1.0, 0.0, 0.0

    val_logits = [probs_to_logits(p) for p in val_probs]
    before_ece = float(
        np.mean([compute_multi_rater_ece(p, raters) for p, raters in zip(val_probs, val_raters_list)])
    )

    def _objective(temp: float) -> float:
        eces = [
            compute_multi_rater_ece(apply_temperature(lg, temp), raters)
            for lg, raters in zip(val_logits, val_raters_list)
        ]
        return float(np.mean(eces))

    res = minimize_scalar(_objective, bounds=(0.35, 3.0), method="bounded")
    best_temp = float(res.x)
    after_ece = float(res.fun)
    return round(best_temp, 4), round(before_ece, 5), round(after_ece, 5)


def save_temperature(checkpoint_dir: Path, temperature: float, before_ece: float, after_ece: float) -> Path:
    out_path = checkpoint_dir / "calibration.json"
    out_path.write_text(
        json.dumps(
            {
                "temperature": temperature,
                "val_ece_before": before_ece,
                "val_ece_after": after_ece,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def load_temperature(checkpoint_dir: Path) -> float:
    cal_path = checkpoint_dir / "calibration.json"
    if not cal_path.exists():
        return 1.0
    try:
        return float(json.loads(cal_path.read_text(encoding="utf-8")).get("temperature", 1.0))
    except Exception:
        return 1.0
