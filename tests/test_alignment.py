import unittest

import cv2
import numpy as np
from PIL import Image

from detect import align_to_template, find_marks, load_layout, read_vote
from tests.helpers import CASES, FIXTURES, LAYOUT, NAMES, example, photograph


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_layout(LAYOUT)

    def test_registered_scan_keeps_original_pixels(self):
        page = example(CASES[0])
        result = align_to_template(page, self.layout.template)
        self.assertTrue(result.ok)
        self.assertTrue(np.array_equal(np.asarray(result.image), np.asarray(page)))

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
