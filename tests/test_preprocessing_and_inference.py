import unittest
import numpy as np

from curvas.calibration import apply_temperature, fit_optimal_temperature, probs_to_logits
from curvas.preprocessing import crop_or_pad_patch, sample_3d_patch_center, window_and_normalize_ct


class TestPreprocessingAndCalibration(unittest.TestCase):
    def test_window_and_normalize_ct_clips_extremes(self):
        vol = np.array([[[-1000.0, 0.0, 1500.0]]], dtype=np.float32)
        normed = window_and_normalize_ct(vol, hu_min=-125.0, hu_max=275.0)
        self.assertTrue(np.isfinite(normed).all())
        self.assertLess(normed[0, 0, 0], normed[0, 0, 1])
        self.assertLess(normed[0, 0, 1], normed[0, 0, 2])

    def test_crop_or_pad_patch_exact_shape(self):
        arr = np.ones((30, 40, 40), dtype=np.float32)
        rng = np.random.default_rng(0)
        center = sample_3d_patch_center(arr, None, rng)
        patches = crop_or_pad_patch({"ct": arr}, center, (48, 64, 64))
        self.assertEqual(patches["ct"].shape, (48, 64, 64))

    def test_temperature_scaling_reduces_or_keeps_ece(self):
        rng = np.random.default_rng(7)
        true_p = rng.uniform(0.05, 0.95, size=(12, 12, 12)).astype(np.float32)
        raters = [(rng.random((12, 12, 12)) < true_p).astype(np.float32) for _ in range(5)]
        # Artificially overconfident logits
        overconf = apply_temperature(probs_to_logits(true_p), temperature=0.35)
        t_opt, before_ece, after_ece = fit_optimal_temperature([overconf], [raters])
        self.assertGreater(t_opt, 1.0)
        self.assertLessEqual(after_ece, before_ece)


if __name__ == "__main__":
    unittest.main()
