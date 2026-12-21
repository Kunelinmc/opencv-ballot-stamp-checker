import unittest
from unittest.mock import patch

import cv2
import numpy as np

import alignment
from alignment import normalize_lighting
from tests.benchmark_lighting import make_runner, reference_lighting


class LightingTests(unittest.TestCase):
    def test_benchmark_keeps_independent_warm_template_caches(self):
        def get_template(luminance, layout):
            return alignment._template_plane((5, 5), bytes(75), luminance=luminance)

        original = alignment._template_plane
        before = make_runner(lambda gray: np.full_like(gray, 10))
        after = make_runner(lambda gray: np.full_like(gray, 20))
        with patch("tests.benchmark_lighting.prepare_ballot", get_template):
            for luminance in (False, True):
                old, _ = before(luminance, None)
                new, _ = after(luminance, None)
                np.testing.assert_array_equal(old, 10)
                np.testing.assert_array_equal(new, 20)
                self.assertIs(after(luminance, None)[0], new)
                self.assertIs(before(luminance, None)[0], old)
        self.assertIs(alignment._template_plane, original)

    def test_large_photo_is_split_without_changing_pixels_at_seams(self):
        gray = np.random.default_rng(19).integers(0, 180, (1603, 1921), dtype=np.uint8)
        # Bright and dark features crossing the band boundaries and image edges.
        gray[::37, ::41] = 255
        gray[:, 500:540] = 0
        gray[::53, :] = 25
        # The 27-pixel disk just closes this gap at the first join (row 400).
        # Losing even the outermost input row leaves a dark line in the result.
        gray[374:402, :400] = 230
        gray[375:401, :400] = 40
        original = gray.copy()
        expected = reference_lighting(gray)
        with patch.object(cv2, "getNumThreads", return_value=4), patch.object(
            cv2, "morphologyEx", wraps=cv2.morphologyEx
        ) as close, patch.object(np, "divide", wraps=np.divide) as divide:
            result = normalize_lighting(gray)
        self.assertGreater(close.call_count, 1)
        self.assertTrue(all(c.args[0].size < gray.size for c in close.call_args_list))
        # The float32 conversion should also stay within a band.
        self.assertLess(max(c.args[0].size for c in divide.call_args_list), gray.size)
        np.testing.assert_array_equal(result, expected, strict=True)
        np.testing.assert_array_equal(gray, original)

    def test_small_and_single_thread_images_keep_full_frame_rounding(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8), (128, 1))
        rng = np.random.default_rng(25)
        photo = rng.integers(0, 256, (1101, 1553), dtype=np.uint8)
        for gray in (np.zeros((5, 3), np.uint8), ramp[:, ::-1], photo):
            with self.subTest(shape=gray.shape), patch.object(cv2, "getNumThreads", return_value=1):
                expected = reference_lighting(gray)
                with patch.object(cv2, "morphologyEx", wraps=cv2.morphologyEx) as close:
                    result = normalize_lighting(gray)
                self.assertEqual(close.call_count, 1)
                np.testing.assert_array_equal(result, expected, strict=True)
