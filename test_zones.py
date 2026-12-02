import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from ballot import (Mark, align_to_template, find_marks, load_layout, read_vote, save_layout, zone_shares,
                    zones_from_mask)
from app import BallotPanel, CASES, LAYOUT, NAMES, SAMPLE, example, main


def photograph(image, quad, size):
    """Simulate an angled photo: warp the page onto ``quad`` inside a larger canvas."""
    w, h = image.size
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    matrix = cv2.getPerspectiveTransform(src, np.float32(quad))
    out = cv2.warpPerspective(np.asarray(image), matrix, size, borderValue=(200, 196, 188))
    return Image.fromarray(out), matrix


class ZoneMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_layout(LAYOUT)
        cls.fields = cls.layout.fields()

    def test_layout_file(self):
        self.assertEqual(self.layout.names, NAMES)
        self.assertEqual(self.layout.size, self.layout.template.size)
        self.assertEqual([f.box for f in self.fields],
                         [(78, 225, 372, 579), (378, 225, 672, 579), (678, 225, 972, 579)])
        # Dividing lines and margins belong to no candidate.
        self.assertEqual(self.layout.labels[300, 375], 0)
        self.assertEqual(self.layout.labels[100, 500], 0)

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
        marks = find_marks(example(CASES[3]))  # stamp centred on the 1|2 line
        shares = zone_shares(marks[0], self.layout.labels, 3)
        self.assertGreater(shares[1], 0.3)
        self.assertGreater(shares[2], 0.3)
        reading = read_vote(marks, self.fields, zones=self.layout.labels)
        self.assertEqual(reading.assignments, ((NAMES[0], NAMES[1]),))
        self.assertEqual(reading.status, "需複核")

    def test_mark_outside_every_zone(self):
        mark = Mark((480, 160, 540, 200), "圈選章", 80.0)  # above the table
        reading = read_vote([mark], self.fields, zones=self.layout.labels)
        self.assertEqual((reading.assignments, reading.status), (((),), "需複核"))

    def test_zone_mask_size_mismatch(self):
        with self.assertRaises(ValueError):
            read_vote([Mark((1040, 680, 1100, 720), "圈選章", 80.0)], self.fields, zones=self.layout.labels)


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
        # Move a second stamp entirely inside the 150 px strip lost in the scan.
        page.paste(page.crop((489, 263, 561, 335)), (77, 263))
        self.assertEqual(len(find_marks(page)), 2)
        cropped = page.crop((150, 0, *page.size))
        self.assertEqual(len(find_marks(cropped)), 1)
        result = align_to_template(cropped, self.layout.template)
        self.assertFalse(result.ok)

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
                reading = read_vote(find_marks(result.image), self.layout.fields(), zones=self.layout.labels)
                self.assertEqual((reading.status, reading.names), ("疑似無效", (NAMES[0], NAMES[2])))

    def test_unrelated_form_is_rejected(self):
        with Image.open(Path(__file__).parent / "assets" / "round-seal-form.png") as form:
            result = align_to_template(form.convert("RGB"), self.layout.template)
        self.assertFalse(result.ok)
        self.assertIsNone(result.image)
        self.assertTrue(result.message)


class AppStartupTests(unittest.TestCase):
    def test_main_window_opens_a_ballot_with_ctrl_o(self):
        root = tk.Tk()
        root.attributes("-alpha", 0)
        self.addCleanup(root.destroy)
        with patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop"):
            main()

        panels = [widget for widget in root.winfo_children() if isinstance(widget, BallotPanel)]
        self.assertEqual(len(panels), 1)
        ballot = panels[0]
        root.update()
        ballot.canvas.focus_force()
        with patch("tkinter.filedialog.askopenfilename", return_value=str(SAMPLE)):
            ballot.canvas.event_generate("<Control-o>")
        self.assertEqual(ballot.document_name.get(), SAMPLE.name)
        self.assertEqual(ballot.state.get(), "待核對欄位")


class BallotPanelTests(unittest.TestCase):
    def setUp(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.addCleanup(root.update_idletasks)
        self.window = BallotPanel(root)

    def test_swapped_candidate_names_require_confirmation(self):
        page = example(CASES[0])
        first, second = (80, 380, 370, 575), (380, 380, 670, 575)
        first_name, second_name = page.crop(first), page.crop(second)
        page.paste(first_name, second)
        page.paste(second_name, first)
        self.window.install_image(Path("swapped.png"), page)
        self.assertEqual(self.window.state.get(), "待核對欄位")
        self.assertEqual(self.window.metrics.get(), "")
        self.assertIsNotNone(self.window.zones)
        with patch("app.simpledialog.askstring", return_value="，".join((NAMES[1], NAMES[0], NAMES[2]))):
            self.window.edit_names()
        self.window.confirm_button.invoke()
        self.assertEqual(self.window.state.get(), "位置初判有效")
        self.assertEqual(self.window.result.names, (NAMES[0],))
        self.window.install_image(Path("next.png"), page)
        self.assertEqual(self.window.state.get(), "待核對欄位")

    def test_missing_candidate_area_requires_rescan_but_trimmed_margin_can_be_confirmed(self):
        page = example(CASES[0])
        self.window.install_image(Path("cropped.png"), page.crop((150, 0, *page.size)))
        self.assertEqual(self.window.state.get(), "需複核")
        self.window.confirm_button.invoke()
        self.assertEqual(self.window.state.get(), "需複核")
        self.window.install_image(Path("margin.png"), page.crop((40, 0, *page.size)))
        self.assertIsNotNone(self.window.zones)
        self.window.confirm_button.invoke()
        self.assertEqual(self.window.state.get(), "位置初判有效")


if __name__ == "__main__":
    unittest.main()
