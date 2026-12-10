from io import BytesIO
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from detect import classify_shape, find_marks, read_vote
from models import Field, load_photo
from tests.helpers import seal_mask


class BallotTests(unittest.TestCase):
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
