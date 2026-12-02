import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from detect import Field, classify_shape, find_marks, printed_lines_match, read_vote, suggest_columns
from tests.helpers import CASES, FIXTURES, NAMES, SAMPLE, SAMPLES, example


class BallotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Image.open(SAMPLE) as ref:
            cls.blank = ref.convert("RGB")
        cls.fields = [Field(name, box) for name, box in zip(NAMES, suggest_columns(cls.blank))]

    def test_examples(self):
        expected = [
            ("位置初判有效", (NAMES[1],)), ("位置初判有效", (NAMES[1],)),
            ("疑似無效", (NAMES[0], NAMES[2])), ("需複核", ()),
            ("需複核", (NAMES[2],)), ("需複核", ()),
            ("疑似無效", ()), ("疑似無效", (NAMES[1],)),
        ]
        self.assertEqual(len(self.fields), 3)
        for case, result in zip(CASES, expected):
            with self.subTest(case=case):
                image = example(case)
                reading = read_vote(find_marks(image, self.blank), self.fields, compared_blank=True)
                self.assertEqual((reading.status, reading.names), result)
        r = read_vote(find_marks(example(CASES[3])), self.fields)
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
                stamp_only = stamp.crop((525, 210, 660, 370))
                rotated = stamp_only.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white")
                self.assertEqual([m.kind for m in find_marks(rotated)], ["疑似方框私章"])
        with Image.open(FIXTURES / "round-seal-form.png") as sheet:
            self.assertEqual([m.kind for m in find_marks(sheet)], ["疑似圓框私章"])
        both = example("圈選章加蓋私章")
        self.assertEqual({m.kind for m in find_marks(both)}, {"圈選章", "疑似方框私章"})
        self.assertEqual(read_vote(find_marks(both), self.fields).status, "需複核")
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
        incomplete = example("只有姓名私章").crop((566, 245, 645, 360))
        self.assertEqual(find_marks(incomplete)[0].kind, "影像邊緣")

    def test_shadow_is_not_added_ink_when_comparing_with_blank(self):
        with Image.open(SAMPLES / "05.png") as scan:
            self.assertEqual([m.kind for m in find_marks(scan, self.blank)], ["圈選章"])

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

    def test_missing_faint_and_clipped(self):
        self.assertEqual(read_vote([], self.fields, matches_blank=True).status, "疑似無效")
        self.assertEqual(read_vote([], self.fields).status, "需複核")
        clipped = example(CASES[0]).crop((500, 231, 700, 350))
        self.assertIn("影像邊緣", {m.kind for m in find_marks(clipped)})
        sheet = example(CASES[2])
        faint = sheet.crop((175, 244, 275, 354))
        pale = Image.blend(faint, Image.new("RGB", faint.size, "white"), .68)
        sheet.paste(pale, (175, 244))
        self.assertEqual(read_vote(find_marks(sheet), self.fields).status, "需複核")

    def test_blank_registration(self):
        self.assertTrue(printed_lines_match(example(CASES[2]), self.blank))
        shifted = self.blank.transform(self.blank.size, Image.Transform.AFFINE, (1, 0, 8, 0, 1, 9))
        self.assertFalse(printed_lines_match(example(CASES[0]), shifted))
        with self.assertRaises(ValueError):
            find_marks(example(CASES[0]), self.blank.resize((300, 300)))


if __name__ == "__main__":
    unittest.main()
