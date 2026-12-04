import json
import tempfile
import tkinter as tk
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import patch

import cv2
import numpy as np
from PIL import ImageTk

from app import BallotPanel, main
from photo_quality import load_photo
from tests.helpers import (CASES, LAYOUT, NAMES, SAMPLE, example, new_test_root,
                           photograph, wait_for_ballot, wait_for_tk)


class AppStartupTests(unittest.TestCase):
    def test_main_window_opens_a_ballot_with_ctrl_o(self):
        root = new_test_root()
        root.attributes("-alpha", 0)
        self.addCleanup(root.destroy)
        with patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop"):
            main()

        panels = [widget for widget in root.winfo_children() if isinstance(widget, BallotPanel)]
        self.assertEqual(len(panels), 1)
        ballot = panels[0]
        self.assertIsNone(ballot.source_image)
        self.assertEqual(ballot.document_name.get(), "請開啟選票影像")
        root.update()
        ballot.canvas.focus_force()
        with patch("tkinter.filedialog.askopenfilename", return_value=str(SAMPLE)):
            ballot.canvas.event_generate("<Control-o>")
            wait_for_ballot(ballot)
        self.assertEqual(ballot.document_name.get(), SAMPLE.name)
        self.assertEqual(ballot.state.get(), "待核對欄位")


class BallotPanelTests(unittest.TestCase):
    def setUp(self):
        root = new_test_root()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.addCleanup(root.update_idletasks)
        self.window = BallotPanel(root)
        wait_for_ballot(self.window)

    def test_open_file_keeps_tk_responsive_during_recognition(self):
        panel = self.window
        ui_thread = get_ident()
        threads = []
        started, release, responded = Event(), Event(), Event()

        def slow_find_marks(image, blank):
            threads.append(get_ident())
            started.set()
            if release.wait(4):
                responded.set()
            return []

        with patch("app.filedialog.askopenfilename", return_value=str(SAMPLE)), \
             patch("app.find_marks", side_effect=slow_find_marks):
            panel.open_file()
            wait_for_tk(panel, started.is_set)
            try:
                self.assertNotIn(ui_thread, threads)
                panel.after_idle(release.set)
                wait_for_tk(panel, release.is_set)
                wait_for_ballot(panel)
            finally:
                release.set()
        self.assertEqual(panel.state.get(), "待核對欄位")
        self.assertTrue(responded.is_set())
        self.assertEqual(panel.document_name.get(), SAMPLE.name)

    def test_newest_selection_supersedes_failed_and_queued_loads(self):
        panel = self.window
        previous = panel.source_image
        started, release = Event(), Event()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "ballot.png"
        example(CASES[0]).save(path)
        loaded = []

        def load_in_order(path):
            loaded.append(path.name)
            if path.name == "first.jpg":
                started.set()
                release.wait(5)
                raise OSError("old request failed")
            return load_photo(path)

        with patch("app.load_photo", side_effect=load_in_order), patch("app.messagebox.showerror") as error:
            panel.load(Path("first.jpg"))
            try:
                wait_for_tk(panel, started.is_set)
                panel.load(Path("skipped.jpg"))
                panel.load(path)
                self.assertIs(panel.source_image, previous)
                self.assertEqual(panel.confirm_button["state"], "disabled")
            finally:
                release.set()
            wait_for_ballot(panel)
        error.assert_not_called()
        self.assertEqual(loaded, ["first.jpg", path.name])
        panel.confirm_button.invoke()
        self.assertEqual(panel.result.names, (NAMES[1],))

    def test_failed_load_preserves_the_displayed_ballot_and_allows_retry(self):
        panel = self.window
        panel.install_image("ballot.png", example(CASES[0]))
        wait_for_ballot(panel)
        previous = panel.source_image
        with tempfile.TemporaryDirectory() as folder, patch("app.messagebox.showerror") as error:
            panel.load(Path(folder) / "missing.jpg")
            wait_for_ballot(panel)
        error.assert_called_once()
        self.assertIs(panel.source_image, previous)
        self.assertEqual(panel.document_name.get(), "ballot.png")
        panel.confirm_button.invoke()
        self.assertEqual(panel.result.names, (NAMES[1],))
        panel.load(SAMPLE)
        wait_for_ballot(panel)
        self.assertEqual(panel.document_name.get(), SAMPLE.name)

    def test_destroy_with_recognition_in_flight_discards_callbacks(self):
        panel = self.window
        started, release, finished = Event(), Event(), Event()

        def slow_decode(path):
            started.set()
            release.wait(5)
            finished.set()
            raise OSError("after close")

        with patch("app.load_photo", side_effect=slow_decode), patch("app.messagebox.showerror") as error:
            panel.load(Path("closing.jpg"))
            try:
                wait_for_tk(panel, started.is_set)
                panel.load(SAMPLE)
                panel.destroy()
            finally:
                release.set()
            self.assertTrue(finished.wait(2))
            panel.root.update()
        error.assert_not_called()

    def test_manual_blank_comparison_preserves_unconfirmed_ownership(self):
        panel = self.window
        panel.layout = None
        panel.install_image("ballot.png", example(CASES[0]))
        wait_for_ballot(panel)
        with patch("app.filedialog.askopenfilename", return_value=str(SAMPLE)):
            panel.blank_button.invoke()
            wait_for_ballot(panel)
        self.assertTrue(panel.using_blank)
        self.assertFalse(panel.matches_blank)
        self.assertEqual([mark.kind for mark in panel.marks], ["圈選章"])
        self.assertEqual(panel.result.names, ())

    def test_opened_photo_displays_original_pixels(self):
        panel = self.window
        source, _ = photograph(example(CASES[0]), [(40, 30), (560, 10), (580, 390), (20, 370)], (620, 420))
        panel.install_image("angled.jpg", source)
        wait_for_ballot(panel)
        w, h = source.size
        canvas = panel.canvas
        with patch.object(canvas, "winfo_width", return_value=w + 32), \
             patch.object(canvas, "winfo_height", return_value=h + 32):
            panel.fit()
        self.assertEqual([canvas.type(item) for item in canvas.find_all()], ["image"])
        displayed = ImageTk.getimage(panel.photo).crop((16, 16, w + 16, h + 16))
        np.testing.assert_array_equal(displayed.convert("RGB"), source)

    def test_opened_seal_and_blank_require_confirmation(self):
        panel = self.window
        for case in (CASES[5], CASES[7]):
            with self.subTest(case=case):
                panel.install_image("ballot.png", example(case))
                wait_for_ballot(panel)
                self.assertEqual(panel.state.get(), "待核對欄位")
                panel.confirm_button.invoke()
                self.assertEqual(panel.result.status, "疑似無效")

    def test_zone_outline_shows_holes_and_disconnected_regions(self):
        panel = self.window
        labels = panel.layout.labels.copy()
        labels[110:195, 636:713] = 0
        labels[100:115, 100:115] = 1
        panel.layout = replace(panel.layout, labels=labels)
        panel.install_image("ballot.png", example(CASES[0]))
        wait_for_ballot(panel)
        panel.confirm_button.invoke()
        self.assertEqual(panel.result.assignments, ((),))
        panel.scale, panel.ox, panel.oy = 1, 0, 0
        panel.show_annotations.set(True)
        panel.render()
        outlines = [panel.canvas.coords(item) for item in panel.canvas.find_all()
                    if panel.canvas.type(item) in ("line", "polygon")]
        bounds = [(min(p[::2]), min(p[1::2]), max(p[::2]), max(p[1::2])) for p in outlines]
        for expected in ((636, 110, 713, 195), (100, 100, 115, 115)):
            self.assertTrue(any(np.allclose(box, expected, atol=2) for box in bounds), bounds)

    def test_annotations_follow_the_original_photo(self):
        panel = self.window
        photo, matrix = photograph(example(CASES[0]),
            [(160, 130), (1390, 205), (1340, 990), (95, 900)], (1500, 1050))
        panel.install_image(Path("angled.jpg"), photo)
        wait_for_ballot(panel)
        panel.scale, panel.ox, panel.oy = 0.7, -20, 15
        panel.mark_list.selection_set(0)
        with patch.object(panel.canvas, "winfo_width", return_value=1000), \
             patch.object(panel.canvas, "winfo_height", return_value=700):
            panel.focus_mark(None)
        x0, y0, x1, y1 = panel.marks[0].box
        corners = np.float64([[(x0, y0), (x1+1, y0), (x1+1, y1+1), (x0, y1+1)]])
        expected = cv2.perspectiveTransform(corners, matrix)[0] * 0.7 + (-20, 15)
        outline = panel.canvas.find_withtag("rect")[0]
        actual = np.array(panel.canvas.coords(outline)).reshape(-1, 2)
        np.testing.assert_allclose(actual, expected, atol=1)
        zone = next(item for item in panel.canvas.find_all() if panel.canvas.type(item) == "line")
        actual = np.array(panel.canvas.coords(zone)).reshape(-1, 2)
        corners = np.float64([[(477, 100), (477, 686), (608, 686), (608, 100)]])
        expected = cv2.perspectiveTransform(corners, matrix)[0] * 0.7 + (-20, 15)
        for point in expected:
            self.assertLess(np.linalg.norm(actual - point, axis=1).min(), 2)

    def test_candidate_fields_are_read_only(self):
        panel = self.window
        self.assertFalse(panel.confirm_button.winfo_manager())
        panel.load(SAMPLE)
        wait_for_ballot(panel)
        for event in ("<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>"):
            self.assertFalse(panel.canvas.bind(event))
        self.assertTrue(panel.confirm_button.winfo_manager())
        panel.confirm_button.invoke()
        self.assertFalse(panel.confirm_button.winfo_manager())
        self.assertEqual(tuple(field.name for field in panel.fields), NAMES)

    def test_swapped_candidate_names_require_matching_layout_and_confirmation(self):
        page = example(CASES[0])
        first, second = (480, 420, 607, 569), (637, 420, 764, 569)
        first_name, second_name = page.crop(first), page.crop(second)
        page.paste(first_name, second)
        page.paste(second_name, first)
        self.window.install_image(Path("swapped.png"), page)
        wait_for_ballot(self.window)
        self.assertEqual(self.window.state.get(), "待核對欄位")
        self.assertEqual(self.window.metrics.get(), "")
        self.assertIsNotNone(self.window.active_layout)
        self.window.confirm_button.invoke()
        self.assertEqual(self.window.state.get(), "需複核")
        with tempfile.TemporaryDirectory() as folder:
            spec = json.loads(LAYOUT.read_text(encoding="utf-8"))
            # The new layout needs the same printed names on its blank as on the scan.
            blank = self.window.layout.template.copy()
            blank.paste(second_name, first)
            blank.paste(first_name, second)
            blank.save(Path(folder) / spec["template"])
            spec["mask"] = str(LAYOUT.parent / spec["mask"])
            spec["zones"][0]["name"], spec["zones"][1]["name"] = NAMES[1], NAMES[0]
            config = Path(folder) / "swapped-layout.json"
            config.write_text(json.dumps(spec), encoding="utf-8")
            with patch("tkinter.filedialog.askopenfilename", return_value=str(config)), \
                 patch("tkinter.messagebox.showinfo"):
                self.window.choose_layout()
        self.window.install_image(Path("swapped.png"), page)
        wait_for_ballot(self.window)
        self.window.confirm_button.invoke()
        self.assertEqual(self.window.state.get(), "位置初判有效")
        self.assertEqual(self.window.result.names, (NAMES[0],))
        self.window.install_image(Path("next.png"), page)
        wait_for_ballot(self.window)
        self.assertEqual(self.window.state.get(), "待核對欄位")

    def test_unmatched_layout_requires_review(self):
        self.window.layout = None
        self.window.install_image(Path("scan.png"), example(CASES[0]))
        wait_for_ballot(self.window)
        self.assertEqual(self.window.state.get(), "需複核")
        self.assertFalse(self.window.confirm_button.winfo_manager())
        self.assertEqual(self.window.result.names, ())

    def test_missing_candidate_area_requires_rescan_but_trimmed_margin_can_be_confirmed(self):
        page = example(CASES[0])
        self.window.install_image(Path("cropped.png"), page.crop((550, 0, *page.size)))
        wait_for_ballot(self.window)
        self.assertEqual(self.window.state.get(), "需複核")
        self.window.confirm_button.invoke()
        self.assertEqual(self.window.state.get(), "需複核")
        self.window.install_image(Path("margin.png"), page.crop((40, 0, *page.size)))
        wait_for_ballot(self.window)
        self.assertIsNotNone(self.window.active_layout)
        self.window.confirm_button.invoke()
        self.assertEqual(self.window.state.get(), "位置初判有效")


if __name__ == "__main__":
    unittest.main()
