import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image, ImageOps

import alignment
from alignment import align_to_template
from ballot_service import prepare_ballot
from layout import load_layout
from models import Alignment, Layout, MarkKind, RetakeCode, VoteStatus
from tests import benchmark_alignment
from tests.helpers import ASSETS, LAYOUT, mismatched_form, photograph


def stamp(page, x, y, radius=29, thickness=3):
    ink = (165, 30, 40)
    cv2.circle(page, (x, y), radius, ink, thickness)
    cv2.line(page, (x - radius, y), (x + radius, y), ink, thickness)
    cv2.line(page, (x, y), (x - round(.55 * radius), y - round(.83 * radius)), ink, thickness)


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_layout(LAYOUT)

    def test_local_photo_samples_align_with_complete_zones(self):
        samples = ASSETS / "samples"
        photos = sorted(p for p in samples.glob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg"))
        if not photos:
            self.skipTest("No local camera samples in assets/samples")
        for path in photos:
            with self.subTest(photo=path.name):
                ballot = prepare_ballot(path, self.layout)
                fit = ballot.alignment
                self.assertTrue(fit.ok, fit.message)
                self.assertIsNone(ballot.retake)
                self.assertGreaterEqual(fit.score, alignment.ALIGN_MIN_SCORE)
                self.assertEqual(fit.image.size, self.layout.size)
                if fit.visible is not None:
                    self.assertTrue(fit.visible[self.layout.labels != 0].all())

    def test_registered_scan_keeps_original_pixels(self):
        page = self.layout.template.copy()
        with patch.object(alignment, "_align_by_rules") as rules:
            result = align_to_template(page, self.layout.template)
        rules.assert_not_called()
        self.assertTrue(result.ok)
        self.assertTrue(np.array_equal(np.asarray(result.image), np.asarray(page)))

    def test_clipped_blank_margin_can_use_the_frame_solver(self):
        template = self.layout.template
        photo = template.crop((0, 20, template.width, template.height))
        with patch.object(alignment, "_feature_homography", side_effect=AssertionError("ORB")):
            fit = align_to_template(photo, template, zones=self.layout.labels)
        self.assertTrue(fit.ok, fit.message)
        self.assertFalse(fit.visible[0].any())
        self.assertTrue(fit.visible[self.layout.labels != 0].all())

    def test_global_match_does_not_hide_a_missing_zone_frame(self):
        page = np.array(self.layout.template)
        # A small extra zone has very little weight in the global edge score.
        cv2.rectangle(page, (200, 200), (240, 240), (0,) * 3, 2)
        labels = self.layout.labels.copy()
        labels[202:239, 202:239] = 4
        fit = align_to_template(self.layout.template, Image.fromarray(page), zones=labels)
        self.assertFalse(fit.ok)
        self.assertGreater(fit.score, .99)
        self.assertIn("第 4 欄", fit.message)

    def test_excluded_margin_cannot_turn_a_scan_into_an_exact_blank(self):
        page = np.array(self.layout.template)
        page[:20] = 65
        ballot = prepare_ballot(Image.fromarray(page), self.layout)
        self.assertIsNone(ballot.retake)
        self.assertFalse(ballot.matches_blank)
        self.assertEqual(ballot.summary.state, VoteStatus.REVIEW)

    def test_wide_red_edge_stroke_still_requires_review(self):
        page = np.array(self.layout.template)
        stamp(page, 900, 142)
        for thickness in (14, 15):
            with self.subTest(thickness=thickness):
                page[:thickness, 100:550] = (165, 30, 40)
                ballot = prepare_ballot(Image.fromarray(page), self.layout)
                self.assertIsNone(ballot.retake)
                self.assertCountEqual([m.kind for m in ballot.marks],
                                      [MarkKind.IMAGE_EDGE, MarkKind.OFFICIAL])
                self.assertEqual(ballot.summary.state, VoteStatus.REVIEW)

    def test_missing_bottom_margin_does_not_darken_paper_or_hide_red_ink(self):
        # The candidate areas are complete. Only the unprinted margin is clipped.
        page = (np.asarray(self.layout.template)[:-20] * .5).astype(np.uint8)
        for marked in (False, True):
            with self.subTest(marked=marked):
                if marked:
                    page[1089:1095, 240:300] = (95, 15, 15)
                ballot = prepare_ballot(Image.fromarray(page), self.layout)
                self.assertIsNone(ballot.retake)
                self.assertFalse(ballot.alignment.visible[-1, 270])
                self.assertTrue(ballot.alignment.visible[1092, 270])
                self.assertEqual(len(ballot.marks), int(marked))
                if marked:
                    x, y, r, b = ballot.marks[0].box
                    self.assertTrue(x <= 270 <= r and y <= 1092 <= b)
                    self.assertEqual(ballot.summary.state, VoteStatus.REVIEW)

    def test_dark_stroke_beside_bowed_rule_does_not_change_stamp_reading(self):
        page = np.array(self.layout.template)
        # Bend the first column's left rule six pixels into the voting area.
        for y in range(58, 230):
            shift = min(6, round((y - 58) / 4), round((229 - y) / 4))
            page[y, 726:730] = 255
            page[y, 726+shift:730+shift] = 0
        page = (page * np.linspace(.70, .82, page.shape[1])[None, :, None]).astype(np.uint8)
        stamp(page, 848, 150)
        for gap, width in ((0, 0), (1, 2), (1, 1), (0, 2)):
            with self.subTest(gap=gap, width=width):
                photo = page.copy()
                start = 736 + gap
                photo[90:200, start:start+width] = 5
                ballot = prepare_ballot(Image.fromarray(photo), self.layout)
                self.assertIsNone(ballot.retake)
                self.assertEqual([mark.kind for mark in ballot.marks], [MarkKind.OFFICIAL])
                self.assertEqual(ballot.summary.state, VoteStatus.VALID)
                self.assertEqual(ballot.summary.reading.names, (self.layout.names[0],))

    def test_mismatched_print_stops_before_dense_ecc_without_attribution(self):
        def stamped_photo(template):
            page = np.array(template)
            stamp(page, 848, 150)
            quad = [(112, 72), (1424, 67), (1440, 986), (128, 1064)]
            return photograph(Image.fromarray(page), quad, self.layout.size)[0]

        good = prepare_ballot(stamped_photo(self.layout.template), self.layout)
        self.assertEqual(good.summary.state, VoteStatus.VALID)
        self.assertEqual(good.summary.reading.names, (self.layout.names[0],))
        photo = stamped_photo(mismatched_form(self.layout.template))
        with patch.object(alignment, "_align_once", side_effect=AssertionError("dense retry")):
            rejected = prepare_ballot(photo, self.layout)
        self.assertEqual(rejected.retake.code, RetakeCode.ALIGN_FAILED)
        self.assertIsNone(rejected.alignment.image)
        self.assertIsNone(rejected.alignment.matrix)
        self.assertFalse(rejected.marks)
        self.assertEqual(rejected.summary.reading.status, VoteStatus.UNREAD)
        self.assertFalse(rejected.summary.reading.names)

    def test_benchmark_original_is_independent_of_early_layout_rejection(self):
        page = np.array(self.layout.template)
        stamp(page, 848, 150)
        photo = ImageOps.expand(Image.fromarray(page), 50, "white")
        # Simulate a false rejection after frame matching falls back to features.
        rejection = Alignment(None, None, .5, "layout mismatch")
        with (patch.object(alignment, "_align_by_rules", return_value=None),
              patch.object(alignment, "_layout_mismatch", return_value=rejection)):
            original, baseline_route, *_ = benchmark_alignment.measure(photo, self.layout, use_rules=False)
            current, route, *_ = benchmark_alignment.measure(photo, self.layout, use_rules=True)
        self.assertEqual(baseline_route, "original")
        self.assertEqual(route, "layout_mismatch")
        self.assertEqual(original.summary.state, VoteStatus.VALID)
        self.assertEqual(current.retake.code, RetakeCode.ALIGN_FAILED)
        self.assertNotEqual(benchmark_alignment.decisions(original), benchmark_alignment.decisions(current))

    def test_benchmark_records_fallback_when_layout_probe_is_inconclusive(self):
        photo = ImageOps.expand(self.layout.template, 50, "white")
        with (patch.object(alignment, "_align_by_rules", return_value=None),
              patch.object(alignment, "_layout_mismatch", return_value=None) as probe):
            ballot, route, *_ = benchmark_alignment.measure(photo, self.layout, use_rules=True)
        probe.assert_called_once()
        self.assertEqual(route, "fallback")
        self.assertTrue(ballot.alignment.ok)

    def test_small_warped_ballot_recovers_with_and_without_background(self):
        page = np.array(self.layout.template)
        stamp(page, 848, 150)
        h, w = page.shape[:2]
        y, x = np.indices((h, w), np.float32)
        # Slight changes in the ripples move thin rules across sampling boundaries.
        for frequency, margin in ((12.56, 0), (12.56, 200), (4 * np.pi, 0)):
            with self.subTest(frequency=frequency, margin=margin):
                warped = cv2.remap(page, x + 5 * np.sin(y * frequency / h), y + 5 * np.sin(x * frequency / w),
                                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                small = cv2.resize(warped, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
                photo = ImageOps.expand(Image.fromarray(small), margin, "white")
                ballot = prepare_ballot(photo, self.layout)
                self.assertIsNone(ballot.retake, ballot.note)
                self.assertEqual(ballot.summary.state, VoteStatus.VALID)
                self.assertEqual(ballot.summary.reading.names, (self.layout.names[0],))

    def test_resampled_print_does_not_look_like_glare(self):
        for marked in (False, True):
            with self.subTest(marked=marked):
                page = np.array(self.layout.template)
                if marked:
                    stamp(page, 848, 150)
                photo = cv2.resize(page, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
                ballot = prepare_ballot(Image.fromarray(photo), self.layout)
                self.assertIsNone(ballot.retake, ballot.note)
                self.assertEqual(ballot.summary.reading.names, (self.layout.names[0],) if marked else ())
                if marked:
                    self.assertEqual(ballot.summary.state, VoteStatus.VALID)

    def test_local_contrast_loss_on_white_stock_still_requires_retake(self):
        for loss, scale in ((.15, 1.), (.3, .4), (.8, 1.)):
            with self.subTest(loss=loss, scale=scale):
                page = np.array(self.layout.template)
                stamp(page, 848, 150)
                area = page[48:240, 990:1258]
                area[:] = area * (1 - loss) + 255 * loss
                photo = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                ballot = prepare_ballot(Image.fromarray(photo), self.layout)
                self.assertIsNotNone(ballot.retake)
                self.assertEqual(ballot.retake.code, RetakeCode.GLARE)
                self.assertIn("第 2 欄", ballot.retake.message)
                self.assertFalse(ballot.summary.reading.names)

    def test_highlight_between_intact_rules_can_hide_a_stamp(self):
        page = np.array(self.layout.template) * .82
        y, x = np.indices(page.shape[:2])
        flare = np.clip((48 - np.hypot(x - 1400, y - 144)) / 8, 0, 1)
        photo = Image.fromarray(np.minimum(255, page + 255 * flare[..., None]).astype(np.uint8))
        issue = alignment.capture_issue(Alignment(photo, np.eye(3), 1., ""), self.layout)
        self.assertIsNotNone(issue)
        self.assertEqual(issue.code, RetakeCode.GLARE)
        self.assertIn("第 3 欄", issue.message)

    def test_capture_reuses_printed_rules_but_tracks_exposure_and_layout_edits(self):
        template = Image.new("RGB", (240, 160), "white")
        template.paste("black", (10, 0, 13, 160))
        labels = np.zeros((160, 240), np.uint8)
        labels[20:140, 30:210] = 1
        layout = Layout(("A",), labels, template)
        page = np.full((160, 240, 3), 200, np.uint8)

        def check():
            return alignment.capture_issue(Alignment(Image.fromarray(page), np.eye(3), 1., ""), layout)

        with patch.object(cv2, "morphologyEx", wraps=cv2.morphologyEx) as morphology:
            self.assertIsNone(check())
            first = morphology.call_count
            cv2.circle(page, (120, 80), 9, (255,) * 3, -1)
            self.assertEqual(check().code, RetakeCode.GLARE)
            self.assertEqual(morphology.call_count, first)

        labels[:, 90:] = 0
        self.assertIsNone(check())
        labels[20:140, 90:210] = 1
        self.assertEqual(check().code, RetakeCode.GLARE)
        # Grey excludes the spot from paper without adding a black printed rule.
        template.paste("gray", (110, 70, 131, 91))
        self.assertIsNone(check())

    def test_weak_probes_cannot_override_recoverable_or_uncertain_geometry(self):
        gray = np.zeros((520, 650), np.uint8)
        visible = np.ones_like(gray, bool)
        for case in ("only one", "disagree", "clipped", "good frame", "local warp", "failed probes",
                     "small image", "small projection", "near warp"):
            scene = gray[:500] if case == "small image" else gray
            if case == "small projection":
                scene = np.zeros((1040, 3200), np.uint8)
            flat = alignment._RegistrationPlane(scene, gray)
            lum = alignment._RegistrationPlane(scene, gray)
            seed = np.eye(3)
            if case == "small projection":
                # 988 camera pixels, but only 494 on the scaled image.
                seed[1, 1] = .95
            other = seed.copy()
            if case == "disagree":
                other[0, 2] = 100
            flat.seed = Mock(return_value=seed)
            lum.seed = Mock(side_effect=[
                None if case == "only one" else other,
                seed if case == "good frame" else None,
            ])
            coverage = np.zeros_like(visible) if case == "clipped" else visible
            score = {"local warp": .75, "near warp": .73}.get(case, .5)
            lum.verify = Mock(side_effect=[(.5, visible), (score, coverage), (.95, visible)])
            def probe(scene, template, matrix, criteria, phase):
                return matrix, .4

            outcome = cv2.error("failed") if case == "failed probes" else probe
            with (self.subTest(case=case),
                  patch.object(alignment, "_seed_correlation", return_value=.2),
                  patch.object(alignment, "_coarse_ecc", side_effect=outcome)):
                self.assertIsNone(alignment._layout_mismatch(flat, Mock(return_value=lum)))

    def test_printed_frames_align_rotated_photos_without_orb_or_ecc(self):
        template = self.layout.template
        quad = [(97, 85), (1115, 60), (1030, 730), (148, 711)]
        photo, camera = photograph(template, quad, (1231, 803))
        points = np.float32([[[733, 68], [962, 990], [1285, 68], [1514, 990]]])
        expected = cv2.perspectiveTransform(points, camera)
        for turns in range(4):
            with (self.subTest(turns=turns),
                  patch.object(alignment, "_feature_homography", side_effect=AssertionError("ORB")),
                  patch.object(cv2, "findTransformECC", side_effect=AssertionError("ECC"))):
                result = align_to_template(photo, template, zones=self.layout.labels)
                self.assertTrue(result.ok, result.message)
                self.assertGreaterEqual(result.score, .97)
                observed = alignment.project_points(points, result.matrix, result.offsets)
                np.testing.assert_allclose(observed, expected, atol=1.5)
            x, y = expected[0].T
            expected = np.stack((y, photo.width - 1 - x), axis=-1)[None]
            photo = photo.transpose(Image.Transpose.ROTATE_90)

    @staticmethod
    def symmetric_grid(*, print_names=True):
        page = np.full((601, 901, 3), 255, np.uint8)
        labels = np.zeros(page.shape[:2], np.uint8)
        for x in range(50, 851, 200):
            cv2.line(page, (x, 50), (x, 550), (0, 0, 0), 3)
        for y in range(50, 551, 100):
            cv2.line(page, (50, y), (850, y), (0, 0, 0), 3)
        names = ("Alan", "Bob", "Carol", "Dan")
        for i, name in enumerate(names):
            x = 50 + 200 * i
            labels[55:546, x + 5:x + 196] = i + 1
            if print_names:
                cv2.putText(page, name, (x + 35, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (180,) * 3)
        return Layout(names, labels, Image.fromarray(page))

    def test_symmetric_grid_cannot_reverse_candidate_ownership(self):
        # The faint names distinguish the two directions for ORB, but the
        # printed rules alone match equally well after a half turn.
        layout = self.symmetric_grid()
        page = np.array(layout.template)
        stamp(page, 150, 200, 24, 2)
        for margin in (50, 0):
            photo = Image.fromarray(cv2.flip(page, -1))
            if margin:
                photo = ImageOps.expand(photo, margin, "white")
            with (self.subTest(margin=margin),
                  patch.object(alignment, "_feature_homography", wraps=alignment._feature_homography) as orb):
                ballot = prepare_ballot(photo, layout)
                self.assertEqual(ballot.summary.reading.owners, ("Alan",))
                self.assertEqual(ballot.summary.state, VoteStatus.VALID)
                self.assertTrue(orb.called)

    def test_symmetric_grid_without_direction_evidence_only_keeps_exact_blank(self):
        layout = self.symmetric_grid(print_names=False)
        blank = prepare_ballot(layout.template.copy(), layout)
        self.assertTrue(blank.matches_blank)
        page = np.array(layout.template)
        stamp(page, 150, 200, 24, 2)
        with patch.object(alignment, "_feature_homography", return_value=None):
            ballot = prepare_ballot(Image.fromarray(page), layout)
        self.assertIsNotNone(ballot.retake)
        self.assertFalse(ballot.summary.reading.owners)

    def test_added_stamps_cannot_trigger_local_warp_on_a_flat_page(self):
        page = np.array(self.layout.template)
        for x in (848, 1124):
            stamp(page, x, 142)
        photo, _ = photograph(Image.fromarray(page), [(97, 85), (1115, 60), (1030, 730), (148, 711)],
                              (1231, 803))
        with patch.object(alignment, "_refine_local_warp", wraps=alignment._refine_local_warp) as warp:
            ballot = prepare_ballot(photo, self.layout)
        self.assertFalse(warp.called)
        self.assertIsNone(ballot.offsets)
        self.assertGreater(ballot.alignment.score, .99)
        self.assertEqual(ballot.summary.reading.owners, self.layout.names[:2])

    def test_fallback_cannot_count_ink_removal_as_a_warp_improvement(self):
        template = self.layout.template
        page = np.array(template)
        for x in (848, 1124):
            stamp(page, x, 142)
        # The fallback's earlier score included the two stamps. No geometric
        # correction can improve the neutral print on this exact grid.
        planar = Alignment(Image.fromarray(page), np.eye(3), .95, "")
        result = alignment._refine_local_warp(page, template.size, template.tobytes(),
                                              planar, self.layout.labels, .85)
        self.assertIs(result, planar)

    def test_rule_failure_retries_original_solver_on_unmodified_photo(self):
        template = self.layout.template
        photo, _ = photograph(template, [(97, 85), (1115, 60), (1030, 730), (148, 711)], (1231, 803))
        with patch.object(alignment, "_align_by_rules", return_value=None):
            original = align_to_template(photo, template, zones=self.layout.labels)
        self.assertTrue(original.ok)
        for failure in ("no frame", "tracking error", "weak print", "failed warp"):
            with self.subTest(failure=failure):
                if failure == "no frame":
                    fault = patch.object(alignment, "_rule_homography", return_value=None)
                elif failure == "tracking error":
                    fault = patch.object(cv2, "calcOpticalFlowPyrLK", side_effect=cv2.error("tracking"))
                else:
                    score = .70 if failure == "weak print" else .86
                    fault = patch.object(alignment, "_contrast_agreement", return_value=score)
                with (fault, patch.object(alignment, "_refine_local_warp", side_effect=lambda *a, **kw: a[3]) as warp,
                      patch.object(alignment, "_feature_homography", wraps=alignment._feature_homography) as orb):
                    result = align_to_template(photo, template, zones=self.layout.labels)
                self.assertTrue(orb.called)
                self.assertEqual(warp.called, failure == "failed warp")
                self.assertTrue(result.ok, result.message)
                np.testing.assert_array_equal(result.image, original.image)

    def test_frame_fit_cannot_accept_a_clipped_candidate_or_lower_requested_score(self):
        template = self.layout.template
        photo, _ = photograph(template, [(97, 85), (1115, 60), (1030, 730), (148, 711)], (1231, 803))
        clipped = photo.crop((0, 0, 780, photo.height))
        result = align_to_template(clipped, template, zones=self.layout.labels)
        self.assertFalse(result.ok)
        self.assertTrue(result.incomplete)
        with patch.object(alignment, "_contrast_agreement", return_value=.98):
            fit = alignment._align_by_rules(np.asarray(photo), template, template.tobytes(),
                                            .99, self.layout.labels)
        self.assertIsNone(fit)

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
        template = self.layout.template.resize((800, 560))
        page = np.asarray(template).copy()
        page[:16] = (65, 65, 65)
        zones = cv2.resize(self.layout.labels, template.size, interpolation=cv2.INTER_NEAREST)
        zones[3:8, 100:120] = 1
        # A clipped blank row adds warp padding before the visible strip.
        for crop in (0, 1):
            with self.subTest(crop=crop):
                result = align_to_template(Image.fromarray(page[crop:]), template, zones=zones)
                self.assertFalse(result.ok)
                self.assertTrue(result.incomplete, result.message)

    def test_sloping_camera_edge_checks_the_whole_visible_band(self):
        template = Image.new("RGB", (360, 220), "white")
        y, x = np.indices(template.size[::-1])
        depth = y - (1 + x // 24)
        page = np.array(template)
        strip = (depth >= 0) & (depth < 12)
        page[strip] = 65
        fit = Alignment(Image.fromarray(page), np.eye(3), 1., "", visible=depth >= 0)
        zones = np.uint8(y > 150)
        result = alignment._check_registration(fit, template, zones)
        self.assertTrue(result.ok)
        self.assertFalse(result.visible[strip].any())
        zones[1:3, 5:15] = 1
        self.assertTrue(alignment._check_registration(fit, template, zones).incomplete)

    def test_aligned_margin_excludes_desk_but_keeps_ink_and_checks_zone_coverage(self):
        template = self.layout.template.resize((800, 560))
        page = np.asarray(template).copy()
        cv2.circle(page, (102, 32), 10, (170, 25, 40), 3)
        # The template has a white margin above its printing. In the camera
        # this part of the template grid projects onto a strip of wood.
        y, x = np.indices((650, 900))
        grain = (12 * np.sin(x / 7 + np.sin(y / 19))).astype(np.int16)
        desk = np.uint8(np.array([108, 72, 48]) + grain[..., None])
        desk[62:610, 50:850] = page[12:]
        photo = Image.fromarray(desk)
        zones = cv2.resize(self.layout.labels, template.size, interpolation=cv2.INTER_NEAREST)
        result = align_to_template(photo, template, zones=zones)
        self.assertTrue(result.ok, result.message)
        aligned = np.asarray(result.image)
        self.assertGreater(aligned[:7].min(), 230)
        self.assertFalse(result.visible[:7, 100].any())
        self.assertGreater(alignment.red_ink(aligned[18:47, 87:118])[0].sum(), 150)
        np.testing.assert_array_equal(np.asarray(photo), desk)
        # The added zone falls inside the photograph, but outside the sheet.
        zones[2:6, 80:100] = 1
        clipped = align_to_template(photo, template, zones=zones)
        self.assertFalse(clipped.ok)
        self.assertTrue(clipped.incomplete, clipped.message)

    def test_tightly_framed_grid_keeps_all_cells_and_ink(self):
        # The stub is the largest bright rectangle. The other cells and
        # their ink must survive even when no outer paper margin is visible.
        page = np.full((480, 640, 3), 200, np.uint8)
        for x in (0, 230, 365, 500, 639):
            cv2.line(page, (x, 0), (x, 479), (10,) * 3, 2)
        for y in (0, 120, 240, 360, 479):
            left = 0 if y in (0, 479) else 230
            cv2.line(page, (left, y), (639, y), (10,) * 3, 2)
        template = Image.fromarray(page.copy())
        stamp(page, 430, 60)
        fit = align_to_template(Image.fromarray(page), template)
        self.assertTrue(fit.ok, fit.message)
        np.testing.assert_array_equal(fit.image, page)
        np.testing.assert_array_equal(fit.matrix, np.eye(3))

    def test_only_template_print_locates_form_among_similar_rectangles(self):
        template = self.layout.template.resize((600, 420))
        scene = np.full((500, 1300, 3), (100, 70, 45), np.uint8)
        scene[40:460, 25:625] = 235
        scene[40:460, 675:1275] = np.asarray(template)
        fit = align_to_template(Image.fromarray(scene), template)
        self.assertTrue(fit.ok, fit.message)
        points = np.float32([[[20, 20], [580, 400]]])
        observed = alignment.project_points(points, fit.matrix, fit.offsets)
        np.testing.assert_allclose(observed, points + (675, 40), atol=1.5)

    def test_no_layout_preserves_all_original_pixels_and_marks(self):
        scene = np.full((280, 400, 3), 65, np.uint8)
        scene[35:245, 45:355] = 235
        stamp(scene, 22, 120, 16, 2)
        stamp(scene, 150, 170, 20, 2)
        ballot = prepare_ballot(Image.fromarray(scene), None)
        np.testing.assert_array_equal(ballot.image, scene)
        self.assertEqual(len(ballot.marks), 2)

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
                alignment._ECC_CRITERIA,
            )
        grids = [(c.args[0].shape, c.args[1].shape) for c in solve.call_args_list]
        self.assertEqual(grids[0], ((157, 218), (176, 241)))
        for coarse, dense in zip(solve.call_args_list[0].args[:2], solve.call_args_list[1].args[:2]):
            np.testing.assert_array_equal(coarse, cv2.GaussianBlur(dense, (5, 5), 0)[::2, ::2])
        self.assertIn((template.shape, photo.shape), grids)
        corners = np.float32([[(0, 0), (434, 0), (434, 312), (0, 312)]])
        error = cv2.perspectiveTransform(corners, result) - cv2.perspectiveTransform(corners, truth)
        self.assertLess(np.linalg.norm(error, axis=-1).max(), .5)

    def test_confirmation_grid_preserves_origin_and_dense_stopping_criteria(self):
        template = np.zeros((313, 435), np.float32)
        photo = np.zeros((351, 481), np.float32)
        seed = np.float64([[1.04, .08, 11], [-.035, .99, 24], [.0001, -.00005, 1]])
        criteria = alignment._ECC_CRITERIA
        with patch.object(cv2, "findTransformECC", side_effect=lambda *args: (1., args[2])) as solve:
            result = alignment._sampled_ecc(photo, template, seed, criteria, phase=1)
        coarse, dense = solve.call_args_list
        self.assertEqual((coarse.args[0].shape, coarse.args[1].shape), ((156, 217), (175, 240)))
        up = np.float64([[2, 0, 1], [0, 2, 1], [0, 0, 1]])
        np.testing.assert_allclose(up @ coarse.args[2], seed @ up, atol=1e-6)
        self.assertEqual(dense.args[4], criteria)
        np.testing.assert_allclose(result, seed, atol=1e-6)

    def test_marginal_fit_retries_original_seed_when_confirmation_fails(self):
        rgb = np.full((355, 481, 3), 255, np.uint8)
        seed = np.float64([[1, 0, 20], [0, 1, 15], [0, 0, 1]])
        first = seed.copy()
        first[0, 2] += 2
        for failure in (None, "shift", "score", "local"):
            flat = alignment._RegistrationPlane(rgb[..., 0], np.full((310, 430), 255, np.uint8))
            check = first.copy()
            check[0, 2] += .4 if failure == "shift" else .05
            scores = [.84, .80 if failure == "score" else .84, .84]
            accepted = Alignment(Image.fromarray(rgb), first, .98, "", offsets=np.zeros((2, 2, 2)))
            local = [Alignment(None, check, .84, ""), accepted] if failure == "local" else [accepted]
            correct = Mock(side_effect=local)
            with (self.subTest(failure=failure),
                  patch.object(flat, "seed", return_value=seed),
                  patch.object(flat, "refine", side_effect=[first, check, first]) as refine,
                  patch.object(alignment, "edge_agreement", return_value=.80),
                  patch.object(alignment, "_contrast_agreement", side_effect=scores)):
                result = alignment._align_once(rgb, flat, Mock(return_value=flat), .85, None,
                                               alignment._sampled_ecc, correct)
                self.assertIs(result, accepted)
                self.assertEqual(refine.call_count, 3 if failure else 2)
                if failure:
                    self.assertIs(refine.call_args.args[0], seed)
                    self.assertIsNone(refine.call_args.args[1])

    def test_strong_coarse_fit_skips_preview_and_reuses_estimate(self):
        rgb = np.full((355, 481, 3), 255, np.uint8)
        template = Image.new("RGB", (430, 310), "white")
        seed = np.float64([[1, 0, 20], [0, 1, 15], [0, 0, 1]])

        def solve(t, s, matrix, *args):
            if t.shape == (155, 215):
                matrix[0, 2] += 1
            return .96, matrix

        with (patch.object(alignment, "_feature_homography", return_value=seed),
              patch.object(alignment, "_seed_correlation", return_value=.83),
              patch.object(alignment, "edge_agreement", return_value=.98),
              patch.object(alignment, "_ecc_input", wraps=alignment._ecc_input) as prepare,
              patch.object(alignment, "_luminance", wraps=alignment._luminance) as luminance,
              patch.object(cv2, "findTransformECC", side_effect=solve) as ecc):
            result = alignment._align_page(rgb, template, .85, None)
        self.assertTrue(result.ok)
        self.assertEqual(result.matrix[0, 2], 22)
        self.assertEqual(prepare.call_count, 2)  # One scene and one template.
        self.assertEqual([c.args[4][1] for c in ecc.call_args_list], [50, 2])
        luminance.assert_not_called()

    def test_preview_only_skips_first_dense_pass_after_checked_local_warp(self):
        rgb = np.full((355, 481, 3), 255, np.uint8)
        template = Image.new("RGB", (430, 310), "white")
        seed = np.float64([[1, 0, 20], [0, 1, 15], [0, 0, 1]])
        accepted = Alignment(template, seed, .98, "", offsets=np.zeros((2, 2, 2)))
        for failure in (None, "coverage", "threshold", "score", "local"):
            visible = np.ones(template.size[::-1], bool)
            visible[5, 5] = failure != "coverage"
            scores = [.8595 if failure == "threshold" else .84,
                      .846 if failure == "score" else .84, .84, .84, .84]
            local = [Alignment(None, seed, .84, ""), accepted] if failure == "local" else [accepted]
            # Use a different dense fit on fallback so the failed local result
            # cannot satisfy the next request from the per-photo warp cache.
            def solve(t, s, matrix, motion, criteria, *args, failure=failure):
                if t.shape == template.size[::-1] and failure == "local" and ecc.call_count > 3:
                    matrix[0, 2] += .1
                return .8, matrix

            with (self.subTest(failure=failure),
                  patch.object(alignment, "_feature_homography", return_value=seed),
                  patch.object(alignment, "_seed_correlation", return_value=.7),
                  patch.object(alignment, "edge_agreement", return_value=.8),
                  patch.object(alignment._RegistrationPlane, "verify",
                               side_effect=[(s, visible if i == 0 else np.ones_like(visible))
                                            for i, s in enumerate(scores)]),
                  patch.object(alignment, "_refine_local_warp", side_effect=local),
                  patch.object(cv2, "findTransformECC", side_effect=solve) as ecc):
                result = alignment._align_page(rgb, template, .85, None)
                self.assertIs(result, accepted)
                calls = [call.args for call in ecc.call_args_list]
                self.assertEqual(sum(c[0].shape == (155, 215) for c in calls), 2)
                self.assertEqual(sum(c[4][1] == 2 for c in calls), int(bool(failure)))

    def test_confirmation_cache_is_scoped_to_plane_and_seed(self):
        gray = np.zeros((320, 400), np.uint8)
        plane = alignment._RegistrationPlane(gray, gray)
        seed = np.eye(3)
        with patch.object(alignment, "_refine_ecc", return_value=seed.copy()) as refine:
            plane.confirm(seed)
            plane.confirm(seed.copy())
            self.assertEqual(refine.call_count, 1)
            plane.confirm(seed + np.diag([.01, .01, 0]))
            alignment._RegistrationPlane(gray, gray).confirm(seed)
            self.assertEqual(refine.call_count, 3)

    def test_failed_solve_cannot_confirm_or_populate_the_cache(self):
        gray = np.zeros((320, 400), np.uint8)
        plane = alignment._RegistrationPlane(gray, gray)
        seed = np.eye(3)
        with patch.object(alignment, "_refine_ecc", side_effect=[seed, seed.copy()]) as refine:
            self.assertIsNone(plane.confirm(seed))
            np.testing.assert_array_equal(plane.confirm(seed), seed)
            self.assertEqual(refine.call_count, 2)

    def test_flow_mesh_matches_full_blur_at_band_seams_and_right_edge(self):
        rng = np.random.default_rng(174)
        # The last columns of a 50-column mesh can hit a scalar rounding path.
        flow = rng.standard_normal((811, 800, 2), dtype=np.float32)
        flow[::13, ::17] = 0
        expected = cv2.GaussianBlur(flow, (0, 0), 16)[::16, ::16]
        with (patch.object(cv2, "getNumThreads", return_value=4),
              patch.object(cv2, "GaussianBlur", wraps=cv2.GaussianBlur) as blur):
            actual = alignment._mesh_average(flow)
        np.testing.assert_array_equal(actual, expected, strict=True)
        self.assertTrue(all(call.args[0].size < flow.size for call in blur.call_args_list))

        for values in (flow[:, :-1], flow[..., 0], flow[:100]):
            with self.subTest(shape=values.shape):
                expected = cv2.GaussianBlur(values, (0, 0), 16)[::16, ::16]
                np.testing.assert_array_equal(alignment._mesh_average(values), expected, strict=True)

    def test_warp_cache_tracks_edits_to_the_blank(self):
        template = self.layout.template.resize((400, 280))
        self.addCleanup(alignment._warp_reference.cache_clear)

        def reference():
            return alignment._warp_reference(template.size, template.tobytes())

        first = reference()
        self.assertIs(first, reference())
        template.paste("red", (10, 10, 60, 60))
        self.assertFalse(np.array_equal(first[0], reference()[0]))

    def test_repeated_photos_reuse_only_template_features(self):
        template = self.layout.template
        zones = self.layout.labels
        photo, _ = photograph(template, [(97, 85), (1115, 60), (1030, 730), (148, 711)],
                              (1231, 803))
        for cache in (alignment._template_print, alignment._zone_anchors):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        with (patch.object(cv2, "goodFeaturesToTrack", wraps=cv2.goodFeaturesToTrack) as corners,
              patch.object(alignment, "_rule_frames", wraps=alignment._rule_frames) as frames):
            first = align_to_template(photo, template, zones=zones)
            second = align_to_template(photo.copy(), template.copy(), zones=zones.copy())
        self.assertTrue(first.ok, first.message)
        self.assertEqual(corners.call_count, 1)
        self.assertEqual(frames.call_count, 3)  # One template and two camera images.
        self.assertEqual(alignment._zone_anchors.cache_info().hits, 1)
        self.assertEqual(first.score, second.score)
        for key in ("image", "matrix", "offsets", "visible"):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))

    def test_zone_anchors_follow_template_and_mask_edits_and_photo_visibility(self):
        template = Image.new("RGB", (240, 160), "white")
        page = template.copy()
        zones = np.zeros((160, 240), np.uint8)
        zones[20:140, 20:220] = 3
        zones[60:100, 90:150] = 0

        def check(visible=None):
            fit = Alignment(page, np.eye(3), 1., "", visible=visible)
            return alignment._check_registration(fit, template, zones)

        self.assertTrue(check().ok)
        # The only printed frame surrounds a hole inside the third zone.
        template.paste("black", (90, 60, 150, 100))
        template.paste("white", (93, 63, 147, 97))
        self.assertIn("第 3 欄", check().message)
        visible = np.ones_like(zones, bool)
        visible[50:110, 80:160] = False
        self.assertTrue(check(visible).ok)
        self.assertIn("第 3 欄", check().message)
        zones[60:100, 90:150] = 3
        self.assertTrue(check().ok)

    def test_curved_photo_maps_zone_boundaries_and_rejects_clipped_zone(self):
        template = self.layout.template.resize((800, 560))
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
        self.assertIsNotNone(fit.offsets)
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
            def solve(template, scene, warp, *args, starts=starts, failure=failure):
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
                first = plane.refine(seed, Mock(return_value=sampled))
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
        template = cv2.resize(np.asarray(self.layout.template.convert("L")), (800, 560))
        corners = np.float32([[[0, 0], [799, 0], [799, 559], [0, 559]]])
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
