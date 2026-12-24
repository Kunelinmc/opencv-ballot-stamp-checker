import unittest
from unittest.mock import patch

import cv2
import numpy as np

import alignment
from alignment import normalize_lighting
from recognition import _camera_ink, _paper_gain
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
                with patch.object(cv2, "dilate", wraps=cv2.dilate) as dilate:
                    gain, divisor = _paper_gain(smooth, paper.astype(np.uint8))
                np.testing.assert_array_equal(gain, expected, strict=True)
                np.testing.assert_array_equal(divisor, np.maximum(count, 1), strict=True)
                if density == .65:
                    self.assertLess(dilate.call_args.args[0].size, smooth.size)

    def test_sparse_fill_includes_last_neighbour_on_an_odd_width_image(self):
        # Only (0,25) and (1,25) need filling. The bright pixel at x=25
        # is the last sample of the second window, just beyond the first.
        paper = np.ones((80, 101), np.uint8)
        paper[1:50, :26] = 0
        smooth = np.full((80, 101, 3), 100, np.float32)
        smooth[25, 25] = 255
        expected = np.full_like(smooth, 100)
        expected[25, 1] = 255
        gain, _ = _paper_gain(smooth, paper)
        np.testing.assert_array_equal(gain, 255 / cv2.GaussianBlur(expected, (0, 0), 4))

    def test_camera_print_reuse_tracks_blank_edits_but_not_added_ink(self):
        ref = np.full((85, 125, 3), 255, np.uint8)
        rgb = np.full_like(ref, 205)
        paper = np.ones(ref.shape[:2], bool)
        with patch.object(cv2, "erode", wraps=cv2.erode) as erode:
            clean = _camera_ink(rgb, ref, paper)
            first = erode.call_count
            rgb[35:45, 45:75] = (160, 30, 40)
            marked = _camera_ink(rgb, ref.copy(), paper)
            self.assertFalse(clean[4].any())
            self.assertTrue(marked[4][40, 60])
            self.assertEqual(erode.call_count, first)

        ref[30:50, 40:80] = (200, 20, 20)
        printed = _camera_ink(rgb, ref, paper)
        self.assertGreater(marked[0][40, 60], 0)
        self.assertLess(printed[0][40, 60], 0)
        self.assertFalse(printed[4][40, 60])

    def test_red_print_loss_only_runs_when_the_photo_has_darker_ink(self):
        ref = np.full((100, 100, 3), 255, np.uint8)
        ref[35:65, 35:65] = (220, 65, 65)
        paper = np.ones(ref.shape[:2], bool)
        paper[30:70, 30:70] = False
        with patch.object(np, "hypot", wraps=np.hypot) as loss:
            _, dark, _, _, core, _ = _camera_ink(ref, ref, paper)
            self.assertAlmostEqual(dark[50, 50], 0, delta=.01)
            self.assertFalse(core[50, 50])
            loss.assert_not_called()
        photo = ref.copy()
        photo[40:61, 40:61] = (130, 45, 45)
        _, dark, _, _, core, _ = _camera_ink(photo, ref, paper)
        # Luminance loss alone is below 54. The red channel lost 90.
        self.assertAlmostEqual(dark[50, 50], np.hypot(.299 * 90 + .701 * 20, 90), delta=.01)
        self.assertTrue(core[50, 50])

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
