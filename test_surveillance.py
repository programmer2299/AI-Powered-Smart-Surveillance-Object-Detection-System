"""Unit tests for the Smart Surveillance package."""

import os
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd

from surveillance import (
    SmartSurveillance,
    SurveillanceConfig,
    adjust_gamma,
    detect_faces_roi,
    enhance_clahe_lab,
    generate_dashboard,
    kmeans_segment_cv,
    ocr_text,
    resize_aspect,
)


class TestSurveillance(unittest.TestCase):
    def setUp(self):
        self.img = np.full((180, 320, 3), 100, dtype=np.uint8)
        cv2.rectangle(self.img, (20, 20), (260, 80), (255, 255, 255), -1)
        cv2.putText(
            self.img, "TEST 123", (30, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2
        )

    def test_resize_and_enhancement(self):
        resized = resize_aspect(self.img, 160)
        self.assertEqual(resized.shape[:2], (90, 160))

        gamma = adjust_gamma(self.img, 1.8)
        self.assertEqual(gamma.shape, self.img.shape)

        clahe = enhance_clahe_lab(self.img)
        self.assertEqual(clahe.shape, self.img.shape)

    def test_kmeans_segment_cv(self):
        seg = kmeans_segment_cv(self.img, k=3, max_width=160)
        self.assertEqual(seg.shape[:2], (90, 160))

    def test_detect_faces_roi_no_crash(self):
        faces, eyes = detect_faces_roi(self.img, person_boxes=[(10, 10, 100, 150)])
        self.assertIsInstance(faces, list)
        self.assertIsInstance(eyes, list)

    def test_ocr_text_no_copy_when_draw_false(self):
        text, out = ocr_text(self.img, conf_thresh=20, draw=False)
        self.assertIsNone(out)
        self.assertIsInstance(text, str)

    def test_pipeline_missing_video_raises(self):
        system = SmartSurveillance(SurveillanceConfig(enable_yolo=False))
        with self.assertRaises(FileNotFoundError):
            system.run("/nonexistent/path/video.mp4")

    def test_pipeline_end_to_end_and_dashboard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "demo.mp4")
            out_vid = os.path.join(tmpdir, "out.mp4")
            dash_path = os.path.join(tmpdir, "dash.png")

            vw = cv2.VideoWriter(
                vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 180)
            )
            for i in range(15):
                f = self.img.copy()
                cv2.rectangle(f, (10 + i * 10, 110), (50 + i * 10, 150), (0, 0, 255), -1)
                vw.write(f)
            vw.release()

            cfg = SurveillanceConfig(
                enable_yolo=False, width=320, ocr_every=10, face_every=3, min_motion_area=100
            )
            system = SmartSurveillance(cfg)
            result_vid = system.run(vid_path, out_path=out_vid, max_frames=15, sample_every=5)
            self.assertTrue(os.path.exists(result_vid))
            self.assertEqual(len(system.log), 15)

            df = pd.DataFrame(system.log).fillna(0)
            result_dash = generate_dashboard(df, system, out_path=dash_path, show_plot=False)
            self.assertTrue(os.path.exists(result_dash))


if __name__ == "__main__":
    unittest.main()
