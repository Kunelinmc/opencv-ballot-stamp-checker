import unittest
from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageOps

from ballot_service import compare_blank, polar_details
from models import Field, MarkKind, VoteStatus
from recognition import analyze_polar, find_marks, patterns, read_vote


class PolarTests(unittest.TestCase):
    def test_template_rotations_and_mirrors_including_zero_degree_seam(self):
        for i, mask in enumerate(patterns()[0]):
            with self.subTest(template=i):
                result = analyze_polar(mask)
                normal = i < 60
                self.assertEqual(result.kind, MarkKind.OFFICIAL if normal else MarkKind.REVERSED)
                self.assertEqual(len(result.peaks_deg), 3)
                self.assertAlmostEqual(result.branch_deg, 56.31 if normal else -56.31, delta=3)

    def test_missing_ink_and_extra_spokes_require_review(self):
        stamp = patterns()[0][0].astype(np.uint8)
        for mask in (
            cv2.circle(stamp.copy(), (32, 32), 8, 0, -1),
            cv2.ellipse(stamp.copy(), (32, 32), (29, 29), 0, 5, 85, 0, 7),
            cv2.line(stamp.copy(), (32, 32), (32, 61), 1, 3),
            np.ones_like(stamp),
            np.zeros((13, 13), np.uint8),
        ):
            self.assertEqual(analyze_polar(mask).kind, MarkKind.UNKNOWN_SHAPE)

    @staticmethod
    def sheet(offset=0, ink=(182, 36, 42)):
        page = np.full((110, 110, 3), 255, np.uint8)
        cv2.rectangle(page, (5, 5), (104, 104), (0, 0, 0), 1)
        cv2.circle(page, (52, 52), 29, ink, 3)
        cv2.line(page, (23, 52 + offset), (81, 52 + offset), ink, 3)
        cv2.line(page, (52, 52 + offset), (36, 28 + offset), ink, 3)
        return Image.fromarray(page)

    def test_dark_stamps_are_cross_checked_but_never_assigned(self):
        blank = self.sheet(ink=(255, 255, 255))
        for offset in (0, -2):
            page = self.sheet(offset, ink=(10, 25, 100))
            for image, template, kind in (
                (page, MarkKind.OFFICIAL, MarkKind.DARK_OFFICIAL),
                (ImageOps.mirror(page), MarkKind.REVERSED, MarkKind.REVERSED),
            ):
                with self.subTest(offset=offset, template=template):
                    mark, = find_marks(image, blank)
                    self.assertEqual(mark.template_kind, template)
                    self.assertEqual(mark.polar.kind, MarkKind.UNKNOWN_SHAPE if offset else template)
                    self.assertEqual(mark.kind, MarkKind.UNKNOWN_SHAPE if offset else kind)
                    reading = read_vote([mark], [Field("甲", (0, 0, 109, 109))], compared_blank=True)
                    self.assertEqual(reading.status, VoteStatus.REVIEW)
                    self.assertEqual(reading.owners, (None,))

    def test_disagreement_keeps_ink_but_withholds_ownership_in_both_directions(self):
        # A 2 px displacement passes the template but breaks the diameter check.
        page = self.sheet(offset=2)
        for image, template in ((page, MarkKind.OFFICIAL), (ImageOps.mirror(page), MarkKind.REVERSED)):
            with self.subTest(template=template):
                mark, = find_marks(image)
                self.assertEqual(mark.template_kind, template)
                self.assertEqual(mark.kind, MarkKind.UNKNOWN_SHAPE)
                self.assertGreater(mark.polar.diameter_error_deg, 12)
                self.assertIn(mark.polar.reason, polar_details(mark))
                x, y, r, b = mark.box
                np.testing.assert_array_equal(mark.pixels, np.asarray(image)[y:b+1, x:r+1, 0] == 182)
                reading = read_vote([mark], [Field("甲", (0, 0, 109, 109))])
                self.assertEqual(reading.status, VoteStatus.REVIEW)
                self.assertIn("模板與極座標", reading.reason)
                self.assertEqual(reading.owners, (None,))

    def test_disputed_stamp_cannot_be_used_as_a_blank(self):
        page = self.sheet(offset=2)
        reference = BytesIO()
        page.save(reference, format="PNG")
        with self.assertRaisesRegex(ValueError, "參考圖上已偵測到圈印"):
            compare_blank(reference, page, [])

    def test_polar_cannot_override_template_or_reverse_its_direction(self):
        for template in (MarkKind.UNKNOWN_SHAPE, MarkKind.REVERSED):
            with self.subTest(template=template), patch("recognition.classify_shape", return_value=template.value):
                mark, = find_marks(self.sheet())
                self.assertEqual(mark.kind, MarkKind.UNKNOWN_SHAPE)
                if template == MarkKind.UNKNOWN_SHAPE:
                    self.assertIsNone(mark.polar)
                else:
                    self.assertEqual(mark.polar.kind, MarkKind.OFFICIAL)
                    self.assertEqual(mark.template_kind, template)
