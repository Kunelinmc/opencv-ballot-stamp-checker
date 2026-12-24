import unittest
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ballot_service import compare_blank, prepare_ballot
from models import Field, Layout, MarkKind, VoteStatus, load_photo
from recognition import classify_shape, find_marks, read_vote
from tests.helpers import seal_mask


class BallotTests(unittest.TestCase):
    @staticmethod
    def ruled_sheet():
        sheet = np.full((210, 310, 3), 250, np.uint8)
        for x in (40, 130, 220):
            cv2.line(sheet, (x, 50), (x, 160), (10, 10, 10), 2)
        for y in (50, 105, 160):
            cv2.line(sheet, (40, y), (220, y), (10, 10, 10), 2)
        cv2.putText(sheet, "B", (195, 131), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 2)
        return sheet

    def test_ink_at_paper_edge_keeps_a_ballot_in_review(self):
        sheet = self.ruled_sheet()
        labels = np.zeros(sheet.shape[:2], np.uint8)
        labels[52:157, 43:128] = 1
        layout = Layout(("甲",), labels, Image.fromarray(sheet.copy()))
        ink = (180, 30, 30)
        cv2.circle(sheet, (79, 77), 18, ink, 2)
        cv2.line(sheet, (61, 77), (97, 77), ink, 2)
        cv2.line(sheet, (79, 77), (69, 62), ink, 2)
        for width, colour in ((75, ink), (45, (62, 62, 62))):
            with self.subTest(colour=colour):
                photo = np.full((280, 400, 3), 65, np.uint8)
                photo[35:245, 45:355] = sheet
                photo[35:38, 145:145+width] = colour
                ballot = prepare_ballot(Image.fromarray(photo), layout)
                self.assertIsNone(ballot.retake)
                self.assertCountEqual([m.kind for m in ballot.marks],
                                      [MarkKind.OFFICIAL, MarkKind.IMAGE_EDGE])
                self.assertEqual(ballot.summary.reading.status, VoteStatus.REVIEW)

    def test_manual_blank_comparison_on_a_desk(self):
        photo = np.full((280, 400, 3), 65, np.uint8)
        photo[35:245, 45:355] = self.ruled_sheet()
        blank = BytesIO()
        Image.fromarray(photo).save(blank, format="PNG")
        for difference in ("none", "ink", "desk"):
            with self.subTest(difference=difference):
                page = photo.copy()
                if difference == "ink":
                    page[35:38, 145:190] = (180, 30, 30)
                elif difference == "desk":
                    page[5:8, 25:45] = (180, 30, 30)
                ballot = prepare_ballot(Image.fromarray(page), None)
                marks, matches, _ = compare_blank(blank, ballot.image, ballot.fields)
                self.assertEqual(matches, difference == "none")
                self.assertEqual(len(marks), int(difference == "ink"))

    def test_manual_blank_keeps_red_ink_on_dark_print_outside_fields(self):
        sheet = self.ruled_sheet()
        sheet[17:32, 90:160] = 40
        blank = BytesIO()
        Image.fromarray(sheet).save(blank, format="PNG")
        # The added red stroke is brighter than the printed background.
        sheet[23:26, 105:140] = (180, 30, 30)
        marks, matches, _ = compare_blank(blank, Image.fromarray(sheet), None)
        self.assertFalse(matches)
        self.assertEqual(len(marks), 1)
        mark, = marks
        self.assertEqual(mark.kind, MarkKind.UNKNOWN_SHAPE)
        self.assertEqual(mark.box, (105, 23, 139, 25))

    def test_overlapping_rings_keep_separate_boxes_and_do_not_double_count_ink(self):
        ink = (165, 30, 40)
        for offset in ((2, 12), (25, 15), (40, 0)):
            with self.subTest(offset=offset):
                rgb = np.full((150, 260, 3), 255, np.uint8)
                for x, y in ((60, 65), (60+offset[0], 65+offset[1]), (195, 80)):
                    cv2.circle(rgb, (x, y), 29, ink, 3)
                    cv2.line(rgb, (x-29, y), (x+29, y), ink, 3)
                    cv2.line(rgb, (x, y), (x-16, y-24), ink, 3)
                marks = find_marks(Image.fromarray(rgb))
                self.assertCountEqual([m.kind for m in marks],
                                      [MarkKind.OVERLAPPING, MarkKind.OVERLAPPING, MarkKind.OFFICIAL])
                coverage = np.zeros(rgb.shape[:2], np.uint8)
                for m in marks:
                    self.assertEqual(m.polar is None, m.kind == MarkKind.OVERLAPPING)
                    x, y, r, b = m.box
                    coverage[y:b+1, x:r+1] += m.pixels
                np.testing.assert_array_equal(coverage, rgb[:, :, 0] != 255)
                reading = read_vote(marks, [Field("甲", (0, 0, 259, 149))])
                self.assertEqual(reading.status, "需複核")

    def test_broken_ring_and_detached_spoke_are_one_impression(self):
        rgb = np.full((110, 110, 3), 255, np.uint8)
        ink = (162, 35, 42)
        cv2.circle(rgb, (53, 55), 29, ink, 3)
        cv2.line(rgb, (24, 55), (82, 55), ink, 3)
        cv2.circle(rgb, (37, 31), 9, (255, 255, 255), -1)
        cv2.line(rgb, (49, 49), (40, 36), ink, 3)
        mark, = find_marks(Image.fromarray(rgb))
        self.assertEqual(mark.kind, MarkKind.OFFICIAL)
        self.assertEqual(mark.polar.kind, MarkKind.OFFICIAL)
        self.assertEqual(len(mark.polar.peaks_deg), 3)

    def test_detached_spoke_and_faint_red_diameter_on_printed_rule(self):
        def photograph(*, rule=True, stroke=True):
            blank = np.full((155, 155, 3), 255, np.uint8)
            page = np.full_like(blank, 210)
            if rule:
                cv2.line(blank, (10, 75), (140, 75), (0, 0, 0), 3)
                cv2.line(page, (10, 75), (140, 75), (24, 24, 24), 3)
            ink = (161, 43, 50)
            cv2.circle(page, (75, 75), 29, ink, 2)
            cv2.circle(page, (59, 51), 8, (210, 210, 210), -1)
            cv2.line(page, (71, 69), (62, 56), ink, 2)
            if stroke:
                faint = (50, 12, 15) if rule else (180, 142, 145)
                cv2.line(page, (75, 75), (103, 75), faint, 2)
            cv2.line(page, (46, 75), (75, 75), ink, 2)
            return Image.fromarray(page), Image.fromarray(blank)

        page, blank = photograph()
        marks = find_marks(page, blank)
        self.assertEqual([m.kind for m in marks], [MarkKind.OFFICIAL])
        self.assertEqual(marks[0].polar.kind, MarkKind.OFFICIAL)
        reflected = find_marks(ImageOps.mirror(page), ImageOps.mirror(blank))
        self.assertEqual([m.kind for m in reflected], [MarkKind.REVERSED])
        self.assertEqual(reflected[0].polar.kind, MarkKind.REVERSED)

        # Neither a black rule alone nor weak contrast away from print can
        # supply the missing half of a diameter during the second check.
        for options in ({"stroke": False}, {"rule": False}):
            with self.subTest(**options):
                marks = find_marks(*photograph(**options))
                self.assertTrue(marks)
                self.assertTrue(all(m.kind == MarkKind.UNKNOWN_SHAPE for m in marks))

    def test_registered_scan_ignores_black_and_blue_strokes_but_keeps_red(self):
        blank = Image.new("RGB", (160, 120), "white")
        page = blank.copy()
        pen = ImageDraw.Draw(page)
        pen.line((20, 20, 70, 36), fill="black", width=3)
        pen.line((20, 50, 70, 66), fill="blue", width=3)
        self.assertEqual(find_marks(page, blank), [])
        pen.line((20, 80, 70, 96), fill="#ad2534", width=3)
        mark, = find_marks(page, blank)
        self.assertEqual(mark.kind, MarkKind.UNKNOWN_SHAPE)
        self.assertGreaterEqual(mark.box[1], 79)

    def test_camera_ignores_displaced_print_and_added_pen_stroke(self):
        ref = np.full((180, 220, 3), 255, np.uint8)
        photo = np.full_like(ref, 216)
        for image, bottom in ((ref, 78), (photo, 86)):
            cv2.line(image, (55, 78), (115, bottom), (20, 20, 20), 3)
            cv2.line(image, (115, 37), (115, bottom), (20, 20, 20), 3)
        cv2.line(photo, (136, 71), (149, 73), (28, 25, 30), 2)
        marks = find_marks(Image.fromarray(photo), Image.fromarray(ref))
        self.assertEqual(marks, [])

    def test_camera_ignores_bowed_rule_and_parallel_pen_stroke(self):
        ref = np.full((600, 480, 3), 255, np.uint8)
        photo = np.full_like(ref, 210)
        for page, offset in ((ref, 0), (photo, 9)):
            cv2.line(page, (80, 70), (80 + offset, 520), (25,) * 3, 3)
            cv2.line(page, (80 + offset, 520), (320, 520), (25,) * 3, 3)
        for intact in (False, True):
            if intact:
                cv2.line(photo, (80, 70), (80, 520), (25,) * 3, 3)
            for transpose in (False, True):
                with self.subTest(intact=intact, transpose=transpose):
                    pair = (photo, ref) if not transpose else (cv2.transpose(photo), cv2.transpose(ref))
                    marks = find_marks(*(Image.fromarray(p) for p in pair))
                    self.assertEqual(marks, [])

    def test_hand_drawn_mark_rotated_and_scaled(self):
        glyph = Image.new("RGB", (100, 100), "white")
        pen = ImageDraw.Draw(glyph)
        pen.ellipse((17, 17, 83, 83), outline="#bd2637", width=4)
        pen.line((18, 49, 82, 49), fill="#bd2637", width=4)
        pen.line((50, 49, 32, 22), fill="#bd2637", width=4)
        for size in (54, 100, 180):
            for angle in (0, 19, 74, 187, 269):
                with self.subTest(size=size, angle=angle):
                    mark = glyph.rotate(angle, Image.Resampling.BICUBIC, fillcolor="white").resize((size, size))
                    self.assertEqual([m.kind for m in find_marks(mark)], ["圈選章"])
                    self.assertEqual([m.kind for m in find_marks(ImageOps.mirror(mark))], ["疑似反印"])

    def test_other_symbols(self):
        for kind in ("ring", "cross", "filled", "wrong_branch"):
            glyph = np.zeros((65, 65), np.uint8)
            cv2.circle(glyph, (32, 32), 29, 1, -1 if kind == "filled" else 3)
            if kind in ("cross", "wrong_branch"):
                cv2.line(glyph, (3, 32), (61, 32), 1, 3)
                cv2.line(glyph, (32, 3), (32, 61 if kind == "cross" else 32), 1, 3)
            with self.subTest(kind=kind):
                self.assertEqual(classify_shape(glyph), "形狀待查")

    def test_camera_ignores_thin_pen_stroke_under_color_cast(self):
        blank = Image.new("RGB", (260, 160), "white")
        ImageDraw.Draw(blank).rectangle((16, 20, 241, 140), outline="black", width=2)
        page = blank.copy()
        ImageDraw.Draw(page).line((77, 54, 114, 68), fill="#242427", width=2)
        gains = np.linspace(.52, .91, page.width)[None, :, None] * [1.15, .82, .76]
        noise = np.random.default_rng(504).normal(0, 5, (page.height, page.width, 1))
        photo = Image.fromarray(np.clip(np.asarray(page) * gains + noise, 0, 255).astype(np.uint8))
        marks = find_marks(photo, blank)
        self.assertEqual(marks, [])

    def test_round_private_seal(self):
        sheet = Image.new("RGB", (120, 140), "white")
        sheet.paste("#ad2534", (30, 20), seal_mask(round_frame=True))
        self.assertEqual([m.kind for m in find_marks(sheet)], ["疑似圓框私章"])

    def test_empty_reading_requires_review_unless_blank_matches(self):
        fields = [Field("甲", (0, 0, 10, 10))]
        self.assertEqual(read_vote([], fields, matches_blank=True).status, "疑似無效")
        self.assertEqual(read_vote([], fields).status, "需複核")

    def test_photo_loading_honors_orientation_and_white_background(self):
        image = Image.new("RGBA", (2, 1))
        image.putpixel((1, 0), (30, 40, 50, 255))
        exif = Image.Exif()
        exif[274] = 6  # display 90 degrees clockwise
        stream = BytesIO()
        image.save(stream, format="PNG", exif=exif)
        stream.seek(0)
        photo = load_photo(stream)
        self.assertEqual(photo.size, (1, 2))
        self.assertEqual(list(photo.getdata()), [(255, 255, 255), (30, 40, 50)])


if __name__ == "__main__":
    unittest.main()
