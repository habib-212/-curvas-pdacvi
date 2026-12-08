import unittest
import numpy as np
from fastapi.testclient import TestClient

from curvas.server import _store_viewer_session, _summarize_prediction, app


class TestCurvasWebServer(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_index_favicon_and_status(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("CURVAS-PDACVI", r_idx.text)

        r_fav = self.client.get("/favicon.ico")
        self.assertEqual(r_fav.status_code, 200)

        r_st = self.client.get("/api/status")
        self.assertEqual(r_st.status_code, 200)
        payload = r_st.json()
        self.assertIn("hardware", payload)
        self.assertIn("datasets", payload)
        self.assertIn("checkpoints", payload)

    def test_slice_renderer_returns_png(self):
        ct = np.random.rand(16, 20, 20).astype(np.float32)
        seg = np.zeros((16, 20, 20), dtype=np.uint8)
        seg[5:10, 6:12, 6:12] = 1
        prob = seg.astype(np.float32) * 0.85
        vasc = np.zeros((16, 20, 20), dtype=np.uint8)
        vasc[5:10, 12:15, 6:10] = 1
        _store_viewer_session(
            "test_sess",
            {"ct": ct, "seg": seg, "prob": prob, "vascular": vasc, "files": {}},
        )
        for plane in ("ax", "cor", "sag"):
            r = self.client.get(f"/api/viewer/test_sess/slice?plane={plane}&idx=7")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["content-type"], "image/png")
            self.assertTrue(r.content.startswith(b"\x89PNG"))

    def test_summarize_prediction_includes_cyst_lesion_count(self):
        ct_disp = np.full((20, 20, 20), 0.4, dtype=np.float32)
        seg = np.zeros((20, 20, 20), dtype=np.uint8)
        seg[3:7, 3:7, 3:7] = 1
        seg[13:16, 13:16, 13:16] = 1
        prob = seg.astype(np.float32) * 0.9
        res = _summarize_prediction(
            session_id="sum_sess",
            title="test",
            ct_disp=ct_disp,
            seg_bin=seg,
            prob_map=prob,
            spacing=(1.5, 1.5, 2.0),
            vascular=None,
            metrics={"inference_s": 0.1},
            files_out={},
        )
        self.assertEqual(res["lesion_count"], 2)
        self.assertEqual(len(res["lesions"]), 2)


if __name__ == "__main__":
    unittest.main()
