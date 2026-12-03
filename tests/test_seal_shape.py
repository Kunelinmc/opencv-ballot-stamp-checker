import unittest

import cv2
import numpy as np
from PIL import Image

from detect import find_marks
from tests.helpers import FIXTURES


class CameraSealTests(unittest.TestCase):
    def photograph(self, mask):
        blank = Image.new("RGB", (160, 140), "white")
        pixels = np.array(blank, dtype=np.float32)
        h, w = mask.shape
        # Blue ink on shaded paper. Thin strokes inside a seal blur more than the frame.
        pixels[22:22+h, 36:36+w] -= mask[:, :, None] * np.float32([222, 187, 73])
        photo = Image.fromarray((.83 * cv2.GaussianBlur(pixels, (0, 0), .4)).astype(np.uint8))
        return [mark.kind for mark in find_marks(photo, blank)]

    def test_small_blue_lettered_seal(self):
        with Image.open(FIXTURES / "sample-private-seal.png") as seal:
            mask = np.array(seal.resize((36, 60), Image.Resampling.LANCZOS), dtype=np.float32) / 255
        self.assertEqual(self.photograph(mask), ["疑似方框私章"])

    def test_simple_ink_inside_a_blue_frame_is_not_lettering(self):
        for symbol in ("empty", "dots", "cross", "bars"):
            with self.subTest(symbol=symbol):
                mask = np.zeros((60, 36), np.float32)
                cv2.rectangle(mask, (1, 1), (34, 58), 1, 3)
                if symbol == "dots":
                    for x, y in ((11, 20), (24, 20), (11, 41), (24, 41)):
                        cv2.circle(mask, (x, y), 2, .8, -1)
                elif symbol == "cross":
                    cv2.line(mask, (9, 28), (27, 28), .8, 2)
                    cv2.line(mask, (18, 16), (18, 40), .8, 2)
                elif symbol == "bars":
                    for y in (21, 38):
                        cv2.line(mask, (9, y), (27, y), .8, 2)
                self.assertEqual(self.photograph(mask), ["新增深色筆跡"])
