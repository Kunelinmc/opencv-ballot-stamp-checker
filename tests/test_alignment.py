import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import alignment
from alignment import align_to_template
from layout import load_layout
from tests.helpers import LAYOUT, photograph


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_layout(LAYOUT)

    def test_registered_scan_keeps_original_pixels(self):
        page = self.layout.template.copy()
        result = align_to_template(page, self.layout.template)
        self.assertTrue(result.ok)
        self.assertTrue(np.array_equal(np.asarray(result.image), np.asarray(page)))

    def test_ecc_samples_odd_template_and_preserves_camera_coordinates(self):
        template = cv2.resize(np.asarray(self.layout.template.convert("L")), (435, 313))
        truth = np.float64([[1.04, .08, 11], [-.035, .99, 24], [.0001, -.00005, 1]])
        photo = cv2.warpPerspective(template, truth, (481, 351), borderValue=255)
        seed = truth.copy()
        seed[:2, 2] += 1
        with patch.object(cv2, "findTransformECC", wraps=cv2.findTransformECC) as solve:
            result = alignment._sampled_ecc(
                cv2.GaussianBlur(photo, (5, 5), 0).astype(np.float32),
                cv2.GaussianBlur(template, (5, 5), 0).astype(np.float32), seed,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5),
            )
        grids = [(c.args[0].shape, c.args[1].shape) for c in solve.call_args_list]
        self.assertEqual(grids[0], ((157, 218), photo.shape))
        self.assertIn((template.shape, photo.shape), grids)
        corners = np.float32([[(0, 0), (434, 0), (434, 312), (0, 312)]])
        error = cv2.perspectiveTransform(corners, result) - cv2.perspectiveTransform(corners, truth)
        self.assertLess(np.linalg.norm(error, axis=-1).max(), .5)

    def test_strong_ecc_seed_uses_original_dense_solve(self):
        template = cv2.resize(np.asarray(self.layout.template.convert("L")), (451, 321))
        seed = np.float64([[1, .03, 16], [-.02, 1, 14], [0, 0, 1]])
        photo = cv2.warpPerspective(template, seed, (500, 360), borderValue=255)
        with patch.object(cv2, "findTransformECC", wraps=cv2.findTransformECC) as solve:
            alignment._refine_ecc(photo, template, seed)
        self.assertEqual([c.args[0].shape for c in solve.call_args_list], [template.shape])

    def test_unstable_or_failed_sampled_ecc_restarts_from_original_seed(self):
        image = np.random.default_rng(17).integers(0, 256, (300, 400), dtype=np.uint8)
        seed = np.eye(3)
        for failure in ("drift", "error"):
            starts = []
            def solve(template, scene, warp, *args):
                starts.append(warp.copy())
                if len(starts) == 1 and failure == "error":
                    raise cv2.error("sampled solve failed")
                if len(starts) == 2 and failure == "drift":
                    warp[0, 2] += 4  # OpenCV updates the supplied warp in place.
                return 1.0, warp
            with self.subTest(failure=failure), patch.object(cv2, "findTransformECC", side_effect=solve):
                result = alignment._refine_ecc(image[::-1], image, seed)
                self.assertEqual(len(starts), 3 if failure == "drift" else 2)
                np.testing.assert_array_equal(starts[-1], seed)
                np.testing.assert_array_equal(result, seed)

    def test_template_preprocessing_is_reused_until_pixels_change(self):
        alignment._template_plane.cache_clear()
        self.addCleanup(alignment._template_plane.cache_clear)
        template = self.layout.template.copy()
        self.assertTrue(align_to_template(template.copy(), template).ok)
        with patch("alignment.flatten_paper", wraps=alignment.flatten_paper) as flatten:
            result = align_to_template(template.copy(), template)
            self.assertTrue(result.ok)
            self.assertEqual(flatten.call_count, 1)  # Only the incoming ballot.

            template.paste("black", (10, 10, 100, 100))
            result = align_to_template(template.copy(), template)
            self.assertEqual(result.score, 1.0)
            self.assertEqual(flatten.call_count, 3)  # Both the ballot and the new blank.

    def test_low_detail_form_recovers_from_printed_rule_corners(self):
        grid = np.full((280, 400, 3), 255, np.uint8)
        for start, end in [((30, 24), (217, 238)), ((236, 31), (368, 152)), ((236, 163), (368, 238))]:
            cv2.rectangle(grid, start, end, (70, 70, 70), 2)
        template = Image.fromarray(grid)
        corners = [(65, 32), (461, 61), (435, 327), (30, 290)]
        photo, matrix = photograph(template, corners, (510, 368))
        blurred = cv2.filter2D(np.asarray(photo), -1, np.ones((1, 7), np.float32) / 7)
        result = align_to_template(Image.fromarray(blurred), template)
        self.assertTrue(result.ok, result.message)
        points = np.float32([[[60, 50]], [[320, 230]]])
        error = cv2.perspectiveTransform(points, result.matrix) - cv2.perspectiveTransform(points, matrix)
        self.assertLess(np.abs(error).max(), 2)

    def test_unrelated_form_is_rejected(self):
        form = np.full((600, 850, 3), 255, np.uint8)
        for y in range(50, 500, 80):
            cv2.rectangle(form, (40, y), (810, y + 55), (60, 60, 60), 3)
        result = align_to_template(Image.fromarray(form), self.layout.template)
        self.assertFalse(result.ok)
        self.assertIsNone(result.image)
        self.assertTrue(result.message)

    def test_dense_unrelated_edges_cannot_validate_a_template(self):
        width, height = self.layout.size
        stripes = np.broadcast_to(np.uint8(np.arange(width) % 3 == 0) * 255, (height, width))
        result = align_to_template(Image.fromarray(stripes), self.layout.template, zones=self.layout.labels)
        self.assertFalse(result.ok)


if __name__ == "__main__":
    unittest.main()
