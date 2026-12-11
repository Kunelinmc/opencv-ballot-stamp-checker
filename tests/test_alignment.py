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

    def test_registered_scan_preserves_a_printed_outer_frame(self):
        scan = np.full((260, 400, 3), 255, np.uint8)
        cv2.rectangle(scan, (3, 3), (396, 256), (0, 0, 0), 8)
        cv2.rectangle(scan, (45, 55), (215, 205), (0, 0, 0), 2)
        template = Image.fromarray(scan)
        for marked in (False, True):
            with self.subTest(marked=marked):
                page = scan.copy()
                if marked:
                    cv2.circle(page, (90, 95), 15, (180, 30, 30), 3)
                    cv2.line(page, (125, 3), (160, 19), (180, 30, 30), 3)
                result = align_to_template(Image.fromarray(page), template)
                self.assertTrue(result.ok, result.message)
                np.testing.assert_array_equal(result.image, page)

    def test_registered_print_cannot_hide_a_missing_strip_of_paper(self):
        template = self.layout.template.resize((608, 378))
        page = np.asarray(template).copy()
        page[:16] = (65, 65, 65)
        zones = cv2.resize(self.layout.labels, template.size, interpolation=cv2.INTER_NEAREST)
        zones[3:8, 100:120] = 1
        result = align_to_template(Image.fromarray(page), template, zones=zones)
        self.assertFalse(result.ok)
        self.assertTrue(result.incomplete, result.message)

    def test_paper_mask_excludes_desk_but_keeps_ink_and_checks_zone_coverage(self):
        template = self.layout.template.resize((608, 378))
        page = np.asarray(template).copy()
        cv2.circle(page, (102, 32), 10, (170, 25, 40), 3)
        # The template has a white margin above its printing. In the camera
        # this part of the template grid projects onto a strip of wood.
        y, x = np.indices((468, 708))
        grain = (12 * np.sin(x / 7 + np.sin(y / 19))).astype(np.int16)
        desk = np.uint8(np.array([108, 72, 48]) + grain[..., None])
        desk[62:428, 50:658] = page[12:]
        photo = Image.fromarray(desk)
        zones = cv2.resize(self.layout.labels, template.size, interpolation=cv2.INTER_NEAREST)
        result = align_to_template(photo, template, zones=zones)
        self.assertTrue(result.ok, result.message)
        aligned = np.asarray(result.image)
        self.assertGreater(aligned[:7].min(), 230)
        self.assertGreater(alignment.red_ink(aligned[18:47, 87:118])[0].sum(), 150)
        np.testing.assert_array_equal(np.asarray(photo), desk)
        # The added zone falls inside the photograph, but outside the sheet.
        zones[2:6, 80:100] = 1
        clipped = align_to_template(photo, template, zones=zones)
        self.assertFalse(clipped.ok)
        self.assertTrue(clipped.incomplete, clipped.message)

    def test_two_similar_sheets_do_not_select_a_background_mask(self):
        scene = np.full((240, 400, 3), (100, 70, 45), np.uint8)
        scene[20:220, 10:190] = 230
        scene[20:220, 210:390] = 235
        rgb, mask = alignment.isolate_paper(scene)
        self.assertIsNone(mask)
        self.assertIs(rgb, scene)

    def test_ecc_samples_both_odd_grids_and_preserves_camera_coordinates(self):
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
        self.assertEqual(grids[0], ((157, 218), (176, 241)))
        self.assertIn((template.shape, photo.shape), grids)
        corners = np.float32([[(0, 0), (434, 0), (434, 312), (0, 312)]])
        error = cv2.perspectiveTransform(corners, result) - cv2.perspectiveTransform(corners, truth)
        self.assertLess(np.linalg.norm(error, axis=-1).max(), .5)

    def test_curved_photo_maps_zone_boundaries_and_rejects_clipped_zone(self):
        template = self.layout.template.resize((608, 378))
        zones = cv2.resize(self.layout.labels, template.size, interpolation=cv2.INTER_NEAREST)

        def bend(y):
            return 7 * np.sin(2 * np.pi * y / (template.height - 1))

        y, x = np.indices(zones.shape, dtype=np.float32)
        curved = cv2.remap(np.asarray(template), x - bend(y), y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        photo, camera = photograph(Image.fromarray(curved),
                                   [(97, 85), (1115, 60), (1030, 730), (148, 711)], (1231, 803))
        fit = align_to_template(photo, template, zones=zones)
        self.assertTrue(fit.ok, fit.message)
        contours, _ = cv2.findContours(np.uint8(zones != 0), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        points = np.concatenate(contours).astype(np.float32)
        bent = points.copy()
        bent[..., 0] += bend(points[..., 1])
        observed = alignment.project_points(points, fit.matrix, fit.offsets)
        expected = cv2.perspectiveTransform(bent, camera)
        self.assertLess(np.linalg.norm(observed - expected, axis=-1).max(), 4)

        clipped = align_to_template(photo.crop((0, 0, 760, photo.height)), template, zones=zones)
        self.assertFalse(clipped.ok)
        self.assertTrue(clipped.incomplete, clipped.message)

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

    def test_dense_retry_reuses_only_a_completed_dense_solve(self):
        image = np.random.default_rng(17).integers(0, 256, (300, 400), dtype=np.uint8)
        seed = np.eye(3)
        dense = np.float32([[1, 0, 4], [0, 1, 2], [0, 0, 1]])
        for sampled in (None, seed + np.diag([.01, .01, 0])):
            plane = alignment._RegistrationPlane(image[::-1], image)
            with self.subTest(sampled=sampled is not None), patch.object(
                cv2, "findTransformECC", return_value=(1.0, dense)
            ) as solve:
                first = plane.refine(seed, lambda *args: sampled)
                np.testing.assert_array_equal(first, dense if sampled is None else sampled)
                self.assertEqual(solve.call_count, int(sampled is None))
                np.testing.assert_array_equal(plane.refine(seed.copy(), None), dense)
                self.assertEqual(solve.call_count, 1)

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

    def test_rule_seed_handles_quarter_turns_without_features(self):
        template = cv2.resize(np.asarray(self.layout.template.convert("L")), (608, 378))
        corners = np.float32([[[0, 0], [607, 0], [607, 377], [0, 377]]])
        image = template
        expected = corners.copy()
        for turns in range(4):
            with self.subTest(turns=turns):
                seed = alignment._rule_homography(image, template)
                self.assertIsNotNone(seed)
                refined = alignment._refine_ecc(image, template, seed)
                np.testing.assert_allclose(cv2.perspectiveTransform(corners, refined), expected, atol=.5)
            x, y = expected[0].T
            expected = np.stack((y, image.shape[1] - 1 - x), axis=-1)[None]
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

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
