import unittest
from unittest.mock import patch

import cv2
import numpy as np

import alignment
from alignment import normalize_lighting
from detect import _paper_gain
from tests.benchmark_lighting import make_runner, reference_lighting


class LightingTests(unittest.TestCase):
    def test_local_gain_matches_float_mask_including_sparse_neighbourhoods(self):
        rng = np.random.default_rng(101)
        smooth = rng.uniform(0, 255, (125, 163, 3)).astype(np.float32)
        window = (49, 49)
        for density in (0., .65, 1.):
            with self.subTest(density=density):
                paper = (rng.random(smooth.shape[:2]) < density).astype(np.float32)
                if density == .65:
                    paper[:, :65] = 0
                    paper[35:40, 20] = 1
                count = cv2.boxFilter(paper, -1, window, normalize=False)
                total = cv2.boxFilter(smooth * paper[..., None], -1, window, normalize=False)
                white = np.where(count[..., None] > 5, total / np.maximum(1, count[..., None]),
                                 cv2.dilate(smooth, np.ones(window, np.uint8)))
                expected = 255 / np.maximum(22, cv2.GaussianBlur(white, (0, 0), 4))
                gain, divisor = _paper_gain(smooth, paper.astype(np.uint8))
                np.testing.assert_array_equal(gain, expected, strict=True)
                np.testing.assert_array_equal(divisor, np.maximum(count, 1), strict=True)

    def test_red_ink_keeps_signed_excess_and_binary_mask(self):
        rgb = np.random.default_rng(14).integers(0, 256, (251, 217, 3), dtype=np.uint8)
        h, s, _ = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        expected = rgb[..., 0].astype(np.int16) - rgb[..., 1:].max(axis=2)
        red = ((h < 13) | (h >= 167)) & (s >= 22) & (expected >= 17)
        mask, excess = alignment.red_ink(rgb)
        np.testing.assert_array_equal(mask, red.astype(np.uint8), strict=True)
        np.testing.assert_array_equal(excess, expected, strict=True)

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

    def test_benchmark_keeps_warp_references_private_to_each_runner(self):
        def get_reference(path, layout):
            return alignment._warp_reference((64, 64), bytes(64 * 64 * 3))

        original = alignment._warp_reference
        before = make_runner(np.zeros_like)
        after = make_runner(lambda gray: np.full_like(gray, 255))
        with patch("tests.benchmark_lighting.prepare_ballot", get_reference):
            old, _ = before(None, None)
            new, _ = after(None, None)
            self.assertFalse(np.array_equal(old[1], new[1]))
            self.assertIs(before(None, None)[0], old)
            self.assertIs(after(None, None)[0], new)
        self.assertIs(alignment._warp_reference, original)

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
