"""Tests for the document scanner (standard-library unittest).

Run from the project root:  python -m unittest discover -s tests -v
They pass with or without OpenCV installed: the demo page has known
ground-truth corners, and detection must land close to them either way.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scanner import (enhance_scan, find_document_corners,
                     four_point_transform, make_demo_document, order_points,
                     quad_area, scan_document)
import main as cli


class TestGeometry(unittest.TestCase):
    def test_order_points_any_input_order(self):
        shuffled = np.array([[700, 560], [170, 90], [120, 500], [760, 150]],
                            dtype=np.float32)
        ordered = order_points(shuffled)
        np.testing.assert_array_equal(
            ordered, [[170, 90], [760, 150], [700, 560], [120, 500]])

    def test_order_points_rejects_degenerate(self):
        with self.assertRaises(ValueError):
            order_points(np.zeros((4, 2), dtype=np.float32))

    def test_quad_area_square(self):
        square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
        self.assertAlmostEqual(quad_area(square), 100.0)


class TestScanning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.photo, cls.true_corners = make_demo_document()

    def test_demo_fixture_shape(self):
        self.assertEqual(self.photo.shape, (650, 900, 3))
        self.assertEqual(self.true_corners.shape, (4, 2))

    def test_detection_close_to_ground_truth(self):
        corners = find_document_corners(self.photo)
        error = np.abs(corners - self.true_corners).max()
        self.assertLess(error, 25, f"corner error {error:.1f}px too large")

    def test_scan_output_is_straightened_page(self):
        result, corners = scan_document(self.photo, mode="bw")
        self.assertEqual(result.ndim, 2)                 # bw -> grayscale
        self.assertGreater(result.shape[0], 300)         # page height
        self.assertGreater(result.shape[1], 400)         # page width
        # Binarised output contains only black and white.
        self.assertLessEqual(set(np.unique(result).tolist()), {0, 255})
        # Mostly white page with some black text.
        white_fraction = float((result == 255).mean())
        self.assertTrue(0.6 < white_fraction < 0.99, white_fraction)

    def test_manual_corners_bypass_detection(self):
        result, used = scan_document(self.photo, corners=self.true_corners,
                                     mode="color")
        self.assertEqual(result.ndim, 3)
        np.testing.assert_allclose(used, self.true_corners)

    def test_warp_identity_square_keeps_centre_colour(self):
        image = np.full((100, 100, 3), 200, np.uint8)
        image[45:55, 45:55] = (10, 20, 30)
        warped = four_point_transform(
            image, np.array([[0, 0], [99, 0], [99, 99], [0, 99]], float))
        self.assertEqual(warped.shape[:2], (99, 99))
        np.testing.assert_allclose(warped[49, 49], (10, 20, 30), atol=25)

    def test_enhance_modes(self):
        self.assertEqual(enhance_scan(self.photo, "color").ndim, 3)
        self.assertEqual(enhance_scan(self.photo, "gray").ndim, 2)
        with self.assertRaises(ValueError):
            enhance_scan(self.photo, "sepia")

    def test_blank_image_has_no_document(self):
        blank = np.full((200, 200, 3), 128, np.uint8)
        with self.assertRaises(ValueError):
            find_document_corners(blank)

    def test_invalid_image_rejected(self):
        with self.assertRaises(ValueError):
            scan_document(np.zeros((0, 0, 3), np.uint8))


class TestCli(unittest.TestCase):
    def test_parse_corners(self):
        pts = cli.parse_corners("1,2;3,4;5,6;7,8")
        self.assertEqual(pts.shape, (4, 2))
        with self.assertRaises(Exception):
            cli.parse_corners("1,2;3,4")

    def test_demo_cli_writes_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(cli.main(["--demo", "--demo-dir", tmp]), 0)
            for name in ("demo_before.png", "demo_after.png"):
                self.assertGreater(os.path.getsize(os.path.join(tmp, name)), 0)

    def test_missing_input_returns_2(self):
        self.assertEqual(cli.main(["does_not_exist.jpg"]), 2)


if __name__ == "__main__":
    unittest.main()
