import unittest
import numpy as np

from curvas.metrics import (
    analyze_detected_lesions,
    binary_dice,
    compute_classic_dsc,
    compute_multi_rater_ece,
    compute_thresh_dsc,
    compute_vascular_invasion_wasserstein,
    compute_volume_crps,
    evaluate_case_all_metrics,
)


class TestCurvasMetrics(unittest.TestCase):
    def test_binary_dice_empty_empty_is_one(self):
        z = np.zeros((16, 16, 16), dtype=np.uint8)
        self.assertEqual(binary_dice(z, z), 1.0)

    def test_thresh_dsc_and_ece_perfect_consensus(self):
        shape = (24, 24, 24)
        raters = []
        for r in range(5):
            arr = np.zeros(shape, dtype=np.float32)
            arr[6:16 + (r % 2), 6:16, 6:16] = 1.0
            raters.append(arr)
        avg_prob = np.mean(raters, axis=0)
        tdsc = compute_thresh_dsc(avg_prob, raters)
        ece = compute_multi_rater_ece(avg_prob, raters)
        self.assertGreater(tdsc, 0.95)
        self.assertLess(ece, 0.05)

    def test_volume_crps_prefers_rater_mean(self):
        shape = (20, 20, 20)
        raters = []
        for size in (8, 9, 10, 11, 12):
            a = np.zeros(shape, dtype=np.float32)
            a[:size, :10, :10] = 1.0
            raters.append(a)

        good_pred = np.zeros(shape, dtype=np.float32)
        good_pred[:10, :10, :10] = 1.0
        bad_pred = np.zeros(shape, dtype=np.float32)
        bad_pred[:2, :10, :10] = 1.0

        self.assertLess(compute_volume_crps(good_pred, raters), compute_volume_crps(bad_pred, raters))

    def test_vascular_invasion_wasserstein_and_full_eval(self):
        shape = (24, 24, 24)
        vasc = np.zeros(shape, dtype=np.uint8)
        vasc[10:15, 10:14, 10:14] = 1  # PORTA
        vasc[10:15, 16:20, 10:14] = 2  # SMV

        raters = []
        for end in (12, 12, 13, 13, 14):
            m = np.zeros(shape, dtype=np.float32)
            m[10:15, 8:end, 10:14] = 1.0
            raters.append(m)

        prob = np.mean(raters, axis=0)
        res = evaluate_case_all_metrics(
            pred_prob=prob,
            pred_binary=(prob >= 0.5).astype(np.uint8),
            rater_annotations=raters,
            vascular_mask=vasc,
        )
        self.assertIn("classic_dsc", res)
        self.assertIn("vi_porta", res)
        self.assertIn("vi_mean_vi_wasserstein", res)
        self.assertLess(res["vi_mean_vi_wasserstein"], 25.0)

    def test_analyze_detected_lesions_counts_regions_and_filters_noise(self):
        seg = np.zeros((30, 30, 30), dtype=np.uint8)
        prob = np.zeros((30, 30, 30), dtype=np.float32)
        ct_hu = np.full((30, 30, 30), 40.0, dtype=np.float32)

        # Region 1: larger soft-tissue lesion (4x4x4 = 64 vox)
        seg[4:8, 4:8, 4:8] = 1
        prob[4:8, 4:8, 4:8] = 0.88
        ct_hu[4:8, 4:8, 4:8] = 52.0

        # Region 2: smaller fluid-attenuation cyst (3x3x3 = 27 vox)
        seg[18:21, 18:21, 18:21] = 1
        prob[18:21, 18:21, 18:21] = 0.76
        ct_hu[18:21, 18:21, 18:21] = 10.0

        # 2-voxel noise speckle that must be filtered out
        seg[28, 28, 27:29] = 1
        prob[28, 28, 27:29] = 0.6

        out = analyze_detected_lesions(seg, prob, spacing=(1.5, 1.5, 2.0), ct_hu=ct_hu)
        self.assertEqual(out["lesion_count"], 2)
        lesions = out["lesions"]
        self.assertEqual(lesions[0]["id"], 1)
        self.assertIn("Solid", lesions[0]["appearance"])
        self.assertEqual(lesions[1]["id"], 2)
        self.assertIn("Cyst-like", lesions[1]["appearance"])


if __name__ == "__main__":
    unittest.main()
