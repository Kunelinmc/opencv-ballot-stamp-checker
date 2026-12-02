import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from detect import Mark, find_marks, load_layout, read_vote, save_layout, zone_shares, zones_from_mask
from tests.helpers import CASES, LAYOUT, NAMES, example


class ZoneMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_layout(LAYOUT)
        cls.fields = cls.layout.fields()

    def test_layout_file(self):
        self.assertEqual(self.layout.names, NAMES)
        self.assertEqual(self.layout.size, self.layout.template.size)
        self.assertEqual([f.box for f in self.fields],
                         [(477, 100, 608, 686), (634, 100, 765, 686), (792, 100, 923, 686)])
        # The stub, legend, gutters and footer belong to no candidate.
        for x, y in ((200, 150), (415, 150), (621, 150), (779, 150), (850, 710)):
            self.assertEqual(self.layout.labels[y, x], 0)

    def test_mask_output_preserves_template_with_same_stem(self):
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / "election.png"
            self.layout.template.save(template)
            original = template.read_bytes()
            config = template.with_suffix(".json")
            mask = save_layout(config, NAMES, [f.box for f in self.fields], template.name)
            self.assertTrue(template.read_bytes() == original, "空白票樣被覆寫")
            self.assertNotEqual(mask.resolve(), template.resolve())
            self.assertEqual(load_layout(config).names, NAMES)

    def test_output_alias_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / "blank.png"
            self.layout.template.save(template)
            original = template.read_bytes()
            config = Path(folder) / "election-layout.json"
            mask = Path(folder) / "election-zones.png"
            mask.hardlink_to(template)
            with self.assertRaises(ValueError):
                save_layout(config, NAMES, [f.box for f in self.fields], template.name)
            self.assertFalse(config.exists())
            self.assertTrue(template.read_bytes() == original)

    def test_mask_rejects_blended_colours(self):
        mask = np.zeros((20, 30, 3), np.uint8)
        mask[:, :10] = (255, 0, 0)
        mask[:, 20:] = (0, 0, 255)
        colors = ((255, 0, 0), (0, 0, 255))
        labels = zones_from_mask(Image.fromarray(mask), colors)
        self.assertEqual(sorted(np.unique(labels)), [0, 1, 2])
        mask[5, 10] = (128, 0, 128)  # an anti-aliased edge pixel
        with self.assertRaisesRegex(ValueError, "反鋸齒"):
            zones_from_mask(Image.fromarray(mask), colors)
        with self.assertRaisesRegex(ValueError, "找不到"):
            zones_from_mask(Image.fromarray(mask[:, :10]), colors)

    def test_layout_json_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(folder / "m.png")
            (folder / "l.json").write_text(json.dumps(
                {"mask": "m.png", "zones": [{"color": "#000000", "name": "甲"}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "黑色"):
                load_layout(folder / "l.json")

    def test_examples_with_zones(self):
        blank = self.layout.template
        expected = [
            ("位置初判有效", (NAMES[1],)), ("位置初判有效", (NAMES[1],)),
            ("疑似無效", (NAMES[0], NAMES[2])), ("需複核", ()),
            ("需複核", (NAMES[2],)), ("需複核", ()),
            ("疑似無效", ()), ("疑似無效", (NAMES[1],)),
        ]
        for case, result in zip(CASES, expected):
            with self.subTest(case=case):
                marks = find_marks(example(case), blank)
                reading = read_vote(marks, self.fields, compared_blank=True, zones=self.layout.labels)
                self.assertEqual((reading.status, reading.names), result)

    def test_shares_on_dividing_line(self):
        marks = find_marks(example(CASES[3]), self.layout.template)
        shares = zone_shares(marks[0], self.layout.labels, 3)
        self.assertGreater(shares[1], 0.3)
        self.assertGreater(shares[2], 0.3)
        reading = read_vote(marks, self.fields, zones=self.layout.labels)
        self.assertEqual(reading.assignments, ((NAMES[0], NAMES[1]),))
        self.assertEqual(reading.status, "需複核")

    def test_mark_outside_every_zone(self):
        mark = Mark((380, 120, 440, 180), "圈選章", 80.0)  # in the legend
        reading = read_vote([mark], self.fields, zones=self.layout.labels)
        self.assertEqual((reading.assignments, reading.status), (((),), "需複核"))

    def test_zone_mask_size_mismatch(self):
        with self.assertRaises(ValueError):
            read_vote([Mark((1200, 730, 1250, 770), "圈選章", 80.0)], self.fields, zones=self.layout.labels)


if __name__ == "__main__":
    unittest.main()
