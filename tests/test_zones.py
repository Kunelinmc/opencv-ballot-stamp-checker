import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from layout import load_layout, zones_from_mask
from models import Layout, Mark, MarkKind, VoteStatus
from recognition import read_vote, zone_shares
from tests.helpers import LAYOUT, NAMES


class ZoneMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_layout(LAYOUT)
        cls.fields = cls.layout.fields()

    def test_layout_file(self):
        self.assertEqual(self.layout.names, NAMES)
        self.assertEqual(self.layout.size, self.layout.template.size)
        self.assertEqual([f.box for f in self.fields],
                         [(730, 58, 965, 997), (1006, 58, 1241, 997), (1282, 58, 1517, 997)])
        # The stub, legend, gutters and footer belong to no candidate.
        for x, y in ((200, 150), (625, 150), (986, 150), (1262, 150), (1400, 1020)):
            self.assertEqual(self.layout.labels[y, x], 0)

    def test_fields_bound_disconnected_pixels_without_listing_every_coordinate(self):
        labels = np.zeros((70, 100), np.uint8)
        labels[5:30, 9:80] = 1
        labels[10:20, 20:35] = 0
        labels[62, 93] = 1
        layout = Layout(("A",), labels)
        with patch.object(np, "nonzero", wraps=np.nonzero) as coordinates:
            self.assertEqual(layout.fields()[0].box, (9, 5, 93, 62))
            self.assertTrue(all(c.args[0].ndim == 1 for c in coordinates.call_args_list))
        labels[62, 93] = 0
        self.assertEqual(layout.fields()[0].box, (9, 5, 79, 29))
        single = Layout(("A",), np.ones((1, 1), np.uint8))
        self.assertEqual(single.fields()[0].box, (0, 0, 0, 0))
        thin = np.zeros((4, 101), np.uint8)
        thin[1, :2] = 1
        self.assertEqual(Layout(("A",), thin).fields()[0].box, (0, 1, 1, 1))
        labels.fill(0)
        with self.assertRaises(ValueError):
            layout.fields()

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

    def test_shares_on_dividing_line(self):
        marks = [Mark((926, 120, 1045, 180), "圈選章", 80.0)]
        shares = zone_shares(marks[0], self.layout.labels, 3)
        self.assertGreater(shares[1], 0.3)
        self.assertGreater(shares[2], 0.3)
        reading = read_vote(marks, self.fields, zones=self.layout.labels)
        self.assertEqual(reading.assignments, ((NAMES[0], NAMES[1]),))
        self.assertEqual(reading.status, "需複核")

    def test_ownership_uses_ink_pixels_at_both_thresholds(self):
        # This V2 box spans 40 columns each of candidate 1, gutter and candidate 2.
        # Keep the box fixed and distribute exactly 100 ink pixels across it.
        box = (926, 120, 1045, 121)
        for first, second, hits, owner in (
            (59, 1, NAMES[:1], None),
            (60, 1, NAMES[:1], NAMES[0]),
            (60, 2, NAMES[:2], None),
        ):
            with self.subTest(first=first, second=second):
                outside = 100 - first - second
                pixels = np.zeros((2, 120), dtype=bool)
                pixels[:, :40].flat[:first] = True
                pixels[:, 40:80].flat[:outside] = True
                pixels[1, -second:] = True
                mark = Mark(box, MarkKind.OFFICIAL, 80.0, pixels)
                shares = zone_shares(mark, self.layout.labels, len(self.fields))
                np.testing.assert_allclose(shares, [outside / 100, first / 100, second / 100, 0])
                reading = read_vote([mark], self.fields, zones=self.layout.labels)
                self.assertEqual(reading.assignments, (hits,))
                self.assertEqual(reading.owners, (owner,))
                self.assertEqual(reading.status, VoteStatus.VALID if owner else VoteStatus.REVIEW)

    def test_mark_outside_every_zone(self):
        mark = Mark((595, 120, 655, 180), "圈選章", 80.0)  # in the legend
        reading = read_vote([mark], self.fields, zones=self.layout.labels)
        self.assertEqual((reading.assignments, reading.status), (((),), "需複核"))

    def test_zone_mask_size_mismatch(self):
        with self.assertRaises(ValueError):
            read_vote([Mark((1580, 1100, 1630, 1140), "圈選章", 80.0)], self.fields, zones=self.layout.labels)


if __name__ == "__main__":
    unittest.main()
