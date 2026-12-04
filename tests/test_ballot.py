import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from detect import (Field, align_to_template, classify_shape, find_marks, load_layout, printed_lines_match,
                    read_vote, suggest_columns)
from tests.helpers import CASES, LAYOUT, NAMES, SAMPLE, example, photograph, seal_mask


class BallotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(SAMPLE) as ref:
            cls.blank = ref.convert("RGB")
        cls.fields = [Field(name, box) for name, box in zip(NAMES, suggest_columns(cls.blank, expected_count=len(NAMES)))]

    def test_examples(self):
        expected = [
            ("位置初判有效", (NAMES[1],)), ("位置初判有效", (NAMES[1],)),
            ("疑似無效", (NAMES[0], NAMES[2])), ("需複核", ()),
            ("需複核", (NAMES[2],)), ("需複核", ()),
            ("疑似無效", ()), ("疑似無效", (NAMES[1],)),
        ]
        self.assertEqual(len(self.fields), 3)
        layout = load_layout(LAYOUT)
        modes = (("boxes", self.fields, None), ("zones", layout.fields(), layout.labels))
        for case, result in zip(CASES, expected):
            marks = find_marks(example(case), self.blank)
            for mode, fields, zones in modes:
                with self.subTest(case=case, mode=mode):
                    reading = read_vote(marks, fields, compared_blank=True, zones=zones)
                    self.assertEqual((reading.status, reading.names), result)
        r = read_vote(find_marks(example(CASES[3]), self.blank), self.fields)
        self.assertEqual(r.assignments, ((NAMES[0], NAMES[1]),))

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

    def test_private_and_printed_seals(self):
        stamp = example("只有姓名私章")
        for angle in (0, 19, 51, 88):
            with self.subTest(angle=angle):
                stamp_only = stamp.crop((702, 99, 768, 205))
                rotated = stamp_only.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white")
                self.assertEqual([m.kind for m in find_marks(rotated)], ["疑似方框私章"])
        sheet = Image.new("RGB", (120, 140), "white")
        sheet.paste("#ad2534", (30, 20), seal_mask(round_frame=True))
        self.assertEqual([m.kind for m in find_marks(sheet)], ["疑似圓框私章"])
        both = example("圈選章加蓋私章")
        # With no blank, inspect the voting row alone (the portraits also contain red).
        voting_row = both.crop((0, 0, both.width, 205))
        self.assertEqual({m.kind for m in find_marks(voting_row)}, {"圈選章", "疑似方框私章"})
        self.assertEqual(read_vote(find_marks(voting_row), self.fields).status, "需複核")
        # The same shape printed on a verified blank is not added private ink.
        marks = find_marks(both, stamp)
        self.assertEqual([m.kind for m in marks], ["圈選章"])
        self.assertEqual(read_vote(marks, self.fields, compared_blank=True).status, "位置初判有效")

    def test_dark_private_ink_against_blank(self):
        for color in ((18, 18, 18), (20, 30, 130)):
            page = np.array(example("只有姓名私章"))
            background = np.array(self.blank)
            page[(page != background).any(axis=2)] = color
            marks = find_marks(Image.fromarray(page), self.blank)
            self.assertEqual([m.kind for m in marks], ["疑似方框私章"])
        incomplete = example("只有姓名私章").crop((711, 99, 768, 205))
        self.assertEqual(find_marks(incomplete)[0].kind, "影像邊緣")

    def test_camera_color_cast_keeps_a_thin_added_pen_stroke(self):
        blank = Image.new("RGB", (260, 160), "white")
        ImageDraw.Draw(blank).rectangle((16, 20, 241, 140), outline="black", width=2)
        page = blank.copy()
        ImageDraw.Draw(page).line((77, 54, 114, 68), fill="#242427", width=2)
        gains = np.linspace(.52, .91, page.width)[None, :, None] * [1.15, .82, .76]
        noise = np.random.default_rng(504).normal(0, 5, (page.height, page.width, 1))
        photo = Image.fromarray(np.clip(np.asarray(page) * gains + noise, 0, 255).astype(np.uint8))
        marks = find_marks(photo, blank)
        self.assertEqual([mark.kind for mark in marks], ["新增深色筆跡"])
        x, y, right, bottom = marks[0].box
        self.assertTrue(x <= 79 and right >= 112 and y <= 56 and bottom >= 66)

    def test_bright_noisy_photograph_of_blank_has_no_marks(self):
        photo, _ = photograph(self.blank, [(107, 34), (952, 47), (941, 617), (71, 598)], (1050, 680))
        pixels = np.asarray(photo)
        y = np.linspace(0, 1, photo.height)[:, None, None]
        light = (.99 + .03 * y) * [1.045, 1., .945]
        noise = np.random.default_rng(318).normal(0, 4, pixels.shape)
        photo = Image.fromarray(np.clip(pixels * light + noise, 0, 255).astype(np.uint8))
        aligned = align_to_template(photo, self.blank)
        self.assertTrue(aligned.ok, aligned.message)
        self.assertEqual(find_marks(aligned.image, self.blank), [])

    def test_blurred_print_on_white_paper_has_no_added_ink(self):
        blurred = cv2.GaussianBlur(np.asarray(self.blank), (0, 0), 2)
        self.assertEqual(find_marks(Image.fromarray(blurred), self.blank), [])

    def test_coherent_faint_stamp_in_a_dim_photo(self):
        pale = Image.blend(self.blank, example(CASES[0]), .22)
        light = np.linspace(.77, .96, pale.width)[None, :, None]
        noise = np.random.default_rng(822).normal(0, 1.8, (pale.height, pale.width, 3))
        photo = Image.fromarray(np.clip(np.asarray(pale) * light + noise, 0, 255).astype(np.uint8))
        marks = find_marks(photo, self.blank)
        self.assertEqual([m.kind for m in marks], ["圈選章"])
        self.assertEqual(read_vote(marks, self.fields, compared_blank=True).names, (NAMES[1],))

    def test_clipped_ink_requires_review_in_a_dim_photo(self):
        for color in ("#bd2637", "#253072", "#212121"):
            with self.subTest(color=color):
                page = example(CASES[0])
                ImageDraw.Draw(page).line((250, 0, 282, 4), fill=color, width=3)
                photo = Image.fromarray((np.asarray(page) * .82).astype(np.uint8))
                marks = find_marks(photo, self.blank)
                self.assertEqual([m.kind for m in marks], ["影像邊緣", "圈選章"])
                self.assertEqual(read_vote(marks, self.fields, compared_blank=True).status, "需複核")

    def test_faint_second_stamp_requires_review_after_dimming(self):
        page = example(CASES[2])
        box = (804, 110, 914, 194)
        page.paste(Image.blend(self.blank.crop(box), page.crop(box), .16), box)
        photo = Image.fromarray((np.asarray(page) * .82).astype(np.uint8))
        marks = find_marks(photo, self.blank)
        reading = read_vote(marks, self.fields, compared_blank=True)
        self.assertEqual(reading.status, "需複核")
        self.assertEqual(set(reading.names), {NAMES[0], NAMES[2]})

    def test_printed_red_and_new_black_ink(self):
        ref = self.blank.copy()
        ImageDraw.Draw(ref).rectangle((12, 20, 24, 53), fill="red")
        page = example(CASES[0])
        ImageDraw.Draw(page).rectangle((12, 20, 24, 53), fill="red")
        self.assertEqual(read_vote(find_marks(page), self.fields).status, "需複核")
        self.assertEqual(read_vote(find_marks(page, ref), self.fields).status, "位置初判有效")
        ImageDraw.Draw(page).line((108, 115, 146, 147), fill="#232325", width=3)
        r = read_vote(find_marks(page, ref), self.fields)
        self.assertEqual(r.status, "需複核")
        self.assertIn("新增深色筆跡", r.reason)

    def test_darker_red_ink_on_printed_portrait(self):
        page = self.blank.copy()
        ImageDraw.Draw(page).line((826, 393, 866, 393), fill="#931323", width=4)
        marks = find_marks(page, self.blank)
        self.assertEqual(len(marks), 1)
        self.assertEqual(marks[0].box, (826, 392, 866, 395))

    def test_faint_stroke_at_sharp_portrait_edge_requires_review(self):
        page = example(CASES[0])
        # A thin pink stroke follows the lower edge of the third candidate's red shirt.
        stroke = (831, 403, 860, 403)
        ImageDraw.Draw(page).line(stroke, fill="#f0b9bd")
        marks = find_marks(page, self.blank)
        self.assertIn(stroke, [mark.box for mark in marks])
        self.assertEqual(read_vote(marks, self.fields, compared_blank=True).status, "需複核")

    def test_darker_red_stroke_on_a_dim_portrait_requires_review(self):
        page = example(CASES[0])
        ImageDraw.Draw(page).line((826, 393, 866, 393), fill="#931323", width=4)
        photo = Image.fromarray((np.asarray(page) * .82).astype(np.uint8))
        marks = find_marks(photo, self.blank)
        self.assertEqual(read_vote(marks, self.fields, compared_blank=True).status, "需複核")
        self.assertEqual(len(marks), 2)
        x, y, right, bottom = marks[1].box
        self.assertTrue(x <= 830 and right >= 862 and y <= 394 <= bottom)

    def test_dim_shifted_print_does_not_add_a_portrait_mark(self):
        shifted = self.blank.transform(
            self.blank.size, Image.Transform.AFFINE, (1, 0, 2, 0, 1, 2), fillcolor="white"
        )
        light = np.linspace(.74, .86, shifted.width)[None, :, None] * [1.01, .95, .98]
        photo = Image.fromarray((np.asarray(shifted) * light).astype(np.uint8))
        self.assertEqual(find_marks(photo, self.blank), [])

    def test_missing_faint_and_clipped(self):
        self.assertEqual(read_vote([], self.fields, matches_blank=True).status, "疑似無效")
        self.assertEqual(read_vote([], self.fields).status, "需複核")
        clipped = example(CASES[0]).crop((650, 105, 760, 205))
        self.assertIn("影像邊緣", {m.kind for m in find_marks(clipped)})
        sheet = example(CASES[2])
        faint = sheet.crop((492, 103, 592, 203))
        pale = Image.blend(faint, Image.new("RGB", faint.size, "white"), .68)
        sheet.paste(pale, (492, 103))
        self.assertEqual(read_vote(find_marks(sheet, self.blank), self.fields).status, "需複核")

    def test_blank_registration(self):
        self.assertTrue(printed_lines_match(example(CASES[2]), self.blank))
        shifted = self.blank.transform(self.blank.size, Image.Transform.AFFINE, (1, 0, 8, 0, 1, 9))
        self.assertFalse(printed_lines_match(example(CASES[0]), shifted))
        with self.assertRaises(ValueError):
            find_marks(example(CASES[0]), self.blank.resize((300, 300)))


if __name__ == "__main__":
    unittest.main()
