import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import detect
from detect import align_to_template, find_marks, load_layout, read_vote
from tests.helpers import CASES, FIXTURES, LAYOUT, NAMES, SAMPLES, example, photograph


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_layout(LAYOUT)

    def test_registered_scan_keeps_original_pixels(self):
        page = example(CASES[0])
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
            result = detect._sampled_ecc(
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
            detect._refine_ecc(photo, template, seed)
        self.assertEqual([c.args[0].shape for c in solve.call_args_list], [template.shape])

    def test_failed_sampled_registration_recovers_with_original_search(self):
        photo, truth = photograph(example(CASES[0]), [(40, 30), (560, 10), (580, 390), (20, 370)], (620, 420))
        bad = np.float64([[1, 0, 900], [0, 1, 800], [0, 0, 1]])
        with (
            patch("detect._seed_correlation", return_value=.5),
            patch("detect._sampled_ecc", return_value=bad) as sampled,
            patch("detect._refine_ecc", wraps=detect._refine_ecc) as refine,
            patch("detect._feature_homography", wraps=detect._feature_homography) as features,
        ):
            result = align_to_template(photo, self.layout.template, zones=self.layout.labels)
        sampled.assert_called()
        dense_seeds = [call.args[2] for call in refine.call_args_list if call.args[3] is None]
        self.assertTrue(dense_seeds, "A rejected sampled fit must trigger a dense search")
        np.testing.assert_array_equal(dense_seeds[0], sampled.call_args_list[0].args[2])
        # The dense search can revisit both image planes without matching either one twice.
        feature_inputs = [call.args[0].tobytes() for call in features.call_args_list]
        self.assertEqual(len(feature_inputs), len(set(feature_inputs)))
        self.assertTrue(result.ok, result.message)
        point = np.float32([[[700, 152]]])
        error = cv2.perspectiveTransform(point, result.matrix) - cv2.perspectiveTransform(point, truth)
        self.assertLess(np.linalg.norm(error), 1)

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
                result = detect._refine_ecc(image[::-1], image, seed)
                self.assertEqual(len(starts), 3 if failure == "drift" else 2)
                np.testing.assert_array_equal(starts[-1], seed)
                np.testing.assert_array_equal(result, seed)

    def test_template_preprocessing_is_reused_until_pixels_change(self):
        detect._template_plane.cache_clear()
        self.addCleanup(detect._template_plane.cache_clear)
        template = self.layout.template.copy()
        page = example(CASES[0])
        self.assertTrue(align_to_template(page, template).ok)
        with patch("detect.flatten_paper", wraps=detect.flatten_paper) as flatten:
            result = align_to_template(example(CASES[1]), template)
            self.assertTrue(result.ok)
            self.assertEqual(flatten.call_count, 1)  # Only the incoming ballot.

            template.paste("black", (10, 10, 100, 100))
            result = align_to_template(template.copy(), template)
            self.assertEqual(result.score, 1.0)
            self.assertEqual(flatten.call_count, 3)  # Both the ballot and the new blank.

    def test_cropped_photos_use_dense_ecc_directly(self):
        for name in ("holdout/24.jpg", "confirmation/10.jpg"):
            with (
                self.subTest(name=name),
                Image.open(SAMPLES / name) as photo,
                patch("detect._sampled_ecc", wraps=detect._sampled_ecc) as sampled,
            ):
                result = align_to_template(photo, self.layout.template, zones=self.layout.labels)
                self.assertTrue(result.incomplete, result.message)
                sampled.assert_not_called()

    def test_cropped_candidate_area_is_rejected(self):
        page = example(CASES[0])
        # Put a second stamp in candidate 1's cell, then crop it out of the scan.
        page.paste(page.crop((634, 116, 706, 188)), (500, 116))
        self.assertEqual(len(find_marks(page, self.layout.template)), 2)
        crop = (610, 0, *page.size)
        cropped = page.crop(crop)
        self.assertEqual(len(find_marks(cropped, self.layout.template.crop(crop))), 1)
        result = align_to_template(cropped, self.layout.template)
        self.assertFalse(result.ok)
        self.assertTrue(result.incomplete, result.message)

    def test_webcam_warm_light_motion_blur_and_oblique_focus(self):
        for number in (14, 17, 21):
            with self.subTest(number=number), Image.open(SAMPLES / "webcam" / f"{number}.jpg") as photo:
                result = align_to_template(photo, self.layout.template, zones=self.layout.labels)
                self.assertTrue(result.ok, result.message)
                self.assertGreaterEqual(result.score, .85)

    def test_high_noise_photo_centres_the_printed_rules(self):
        with Image.open(SAMPLES / "webcam" / "13.jpg") as photo:
            result = align_to_template(photo, self.layout.template, zones=self.layout.labels)
        self.assertTrue(result.ok, result.message)
        # Intersections measured at the ink centerlines of the large left-hand frame.
        template = np.float32([[54.8, 96.7], [453.2, 96.7], [453.2, 688.2], [54.8, 688.2]])
        measured = np.float32([[164.8, 150.7], [501, 133.8], [540.7, 616.9], [198.7, 637.1]])
        projected = cv2.perspectiveTransform(template[None], result.matrix)[0]
        self.assertLess(np.abs(projected - measured).max(), 1)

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

    def test_angled_photo(self):
        quads = (
            ([(160, 130), (1390, 205), (1340, 990), (95, 900)], (1500, 1050)),   # rotate, enlarge
            ([(40, 30), (560, 10), (580, 390), (20, 370)], (620, 420)),          # shrink, keystone
        )
        w, h = self.layout.size
        corners = np.float32([(0, 0), (w, 0), (w, h), (0, h)]).reshape(-1, 1, 2)
        for quad, size in quads:
            with self.subTest(size=size):
                photo, truth = photograph(example(CASES[2]), quad, size)
                result = align_to_template(photo, self.layout.template)
                self.assertTrue(result.ok, result.message)
                error = cv2.perspectiveTransform(corners, result.matrix) - cv2.perspectiveTransform(corners, truth)
                self.assertLess(np.abs(error).max(), 1.0)
                reading = read_vote(find_marks(result.image, self.layout.template), self.layout.fields(), zones=self.layout.labels)
                self.assertEqual((reading.status, reading.names), ("疑似無效", (NAMES[0], NAMES[2])))

    def test_unrelated_form_is_rejected(self):
        with Image.open(FIXTURES / "round-seal-form.png") as form:
            result = align_to_template(form.convert("RGB"), self.layout.template)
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
