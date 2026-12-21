import tempfile
import tkinter as tk
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from app import BallotPanel, main
from models import load_photo
from tests.helpers import BLANK_TEMPLATE, NAMES, new_test_root, wait_for_ballot, wait_for_tk


class AppStartupTests(unittest.TestCase):
    def test_polar_details_keep_confirmation_visible_at_125_percent(self):
        root = new_test_root()
        self.addCleanup(root.destroy)
        root.attributes("-alpha", 0)
        root.tk.call("tk", "scaling", 120 / 72)
        root.geometry("1170x678")
        panel = BallotPanel(root)
        panel.pack(fill="both", expand=True)
        page = panel.layout.template.copy()
        draw = ImageDraw.Draw(page)
        draw.ellipse((907, 115, 973, 181), outline="#bd2637", width=4)
        draw.line((908, 147, 972, 147), fill="#bd2637", width=4)
        draw.line((940, 147, 922, 120), fill="#bd2637", width=4)
        panel.install_image("stamp.png", page)
        wait_for_ballot(panel)
        panel.mark_list.selection_set(0)
        panel.focus_mark(None)
        root.update()
        self.assertTrue(panel.polar_label.winfo_ismapped())
        button = panel.confirm_button
        self.assertTrue(button.winfo_ismapped())
        self.assertEqual(button.winfo_height(), button.winfo_reqheight())
        view = panel.sidebar_view
        height = view.winfo_height()
        button_y = button.winfo_rooty()
        view.yview_moveto(1)
        root.update()
        self.assertEqual(view.yview()[1], 1)
        self.assertEqual(button.winfo_rooty(), button_y)
        button.invoke()
        root.update()
        self.assertTrue(panel.confirmed)
        self.assertGreater(view.winfo_height(), height)
        self.assertEqual(view.yview()[0], 0)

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
        with patch("tkinter.filedialog.askopenfilename", return_value=str(BLANK_TEMPLATE)):
            ballot.canvas.event_generate("<Control-o>")
            wait_for_ballot(ballot)
        self.assertEqual(ballot.document_name.get(), BLANK_TEMPLATE.name)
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

        with patch("app.filedialog.askopenfilename", return_value=str(BLANK_TEMPLATE)), \
             patch("ballot_service.find_marks", side_effect=slow_find_marks):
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
        self.assertEqual(panel.document_name.get(), BLANK_TEMPLATE.name)

    def test_newest_selection_supersedes_failed_and_queued_loads(self):
        panel = self.window
        previous = panel.source_image
        started, release = Event(), Event()
        loaded = []

        def load_in_order(path):
            loaded.append(path.name)
            if path.name == "first.jpg":
                started.set()
                release.wait(5)
                raise OSError("old request failed")
            return load_photo(path)

        with patch("ballot_service.load_photo", side_effect=load_in_order), patch("app.messagebox.showerror") as error:
            panel.load(Path("first.jpg"))
            try:
                wait_for_tk(panel, started.is_set)
                panel.load(Path("skipped.jpg"))
                panel.load(BLANK_TEMPLATE)
                self.assertIs(panel.source_image, previous)
                self.assertEqual(panel.confirm_button["state"], "disabled")
            finally:
                release.set()
            wait_for_ballot(panel)
        error.assert_not_called()
        self.assertEqual(loaded, ["first.jpg", BLANK_TEMPLATE.name])
        self.assertEqual(panel.document_name.get(), BLANK_TEMPLATE.name)

    def test_failed_load_preserves_the_displayed_ballot_and_allows_retry(self):
        panel = self.window
        self.assertEqual(panel.elapsed.get(), "")
        with patch("app.perf_counter", side_effect=[10.0, 11.25]):
            panel.install_image("ballot.png", panel.layout.template)
            wait_for_ballot(panel)
        self.assertEqual(panel.elapsed.get(), "本次辨識耗時：1.25 秒")
        previous = panel.source_image
        with tempfile.TemporaryDirectory() as folder, patch("app.messagebox.showerror") as error:
            panel.load(Path(folder) / "missing.jpg")
            wait_for_ballot(panel)
        error.assert_called_once()
        self.assertIs(panel.source_image, previous)
        self.assertEqual(panel.document_name.get(), "ballot.png")
        self.assertEqual(panel.elapsed.get(), "本次辨識耗時：1.25 秒")
        with patch("app.perf_counter", side_effect=[20.0, 20.5]):
            panel.load(BLANK_TEMPLATE)
            wait_for_ballot(panel)
        self.assertEqual(panel.document_name.get(), BLANK_TEMPLATE.name)
        self.assertEqual(panel.elapsed.get(), "本次辨識耗時：0.50 秒")

    def test_destroy_with_recognition_in_flight_discards_callbacks(self):
        panel = self.window
        started, release, finished = Event(), Event(), Event()

        def slow_decode(path):
            started.set()
            release.wait(5)
            finished.set()
            raise OSError("after close")

        with patch("ballot_service.load_photo", side_effect=slow_decode), patch("app.messagebox.showerror") as error:
            panel.load(Path("closing.jpg"))
            try:
                wait_for_tk(panel, started.is_set)
                panel.load(BLANK_TEMPLATE)
                panel.destroy()
            finally:
                release.set()
            self.assertTrue(finished.wait(2))
            panel.root.update()
        error.assert_not_called()

    def test_opened_photo_displays_original_pixels(self):
        panel = self.window
        panel.layout = None
        source = Image.new("RGB", (64, 48), "navy")
        source.putpixel((10, 12), (240, 150, 50))
        panel.install_image("image.png", source)
        wait_for_ballot(panel)
        w, h = source.size
        canvas = panel.canvas
        with patch.object(canvas, "winfo_width", return_value=w + 32), \
             patch.object(canvas, "winfo_height", return_value=h + 32):
            panel.fit()
        self.assertEqual([canvas.type(item) for item in canvas.find_all()], ["image"])
        displayed = ImageTk.getimage(panel.photo).crop((16, 16, w + 16, h + 16))
        np.testing.assert_array_equal(displayed.convert("RGB"), source)

    def test_polar_details_follow_selection_and_clear_on_reload(self):
        panel = self.window
        panel.layout = None
        page = Image.new("RGB", (155, 100), "white")
        draw = ImageDraw.Draw(page)
        draw.ellipse((17, 17, 83, 83), outline="#bd2637", width=4)
        draw.line((18, 49, 82, 49), fill="#bd2637", width=4)
        draw.line((50, 49, 32, 22), fill="#bd2637", width=4)
        draw.rectangle((110, 45, 140, 51), fill="#bd2637")
        panel.install_image("test.png", page)
        wait_for_ballot(panel)
        for i in (0, 1, 0):
            panel.mark_list.selection_clear(0, "end")
            panel.mark_list.selection_set(i)
            panel.focus_mark(None)
            self.assertEqual(bool(panel.polar_label.winfo_manager()), i == 0)
            if i == 0:
                self.assertIn("模板與極座標相符", panel.polar_label["text"])
                self.assertIn("夾角", panel.polar_label["text"])
        panel.install_image("empty.png", Image.new("RGB", page.size, "white"))
        wait_for_ballot(panel)
        self.assertFalse(panel.polar_label.winfo_manager())

    def test_zone_outline_shows_holes_and_disconnected_regions(self):
        panel = self.window
        labels = panel.layout.labels.copy()
        labels[110:195, 636:713] = 0
        labels[100:115, 100:115] = 1
        panel.layout = replace(panel.layout, labels=labels)
        panel.load(BLANK_TEMPLATE)
        wait_for_ballot(panel)
        panel.confirm_button.invoke()
        panel.scale, panel.ox, panel.oy = 1, 0, 0
        panel.show_annotations.set(True)
        panel.render()
        outlines = [panel.canvas.coords(item) for item in panel.canvas.find_all()
                    if panel.canvas.type(item) in ("line", "polygon")]
        bounds = [(min(p[::2]), min(p[1::2]), max(p[::2]), max(p[1::2])) for p in outlines]
        for expected in ((636, 110, 713, 195), (100, 100, 115, 115)):
            self.assertTrue(any(np.allclose(box, expected, atol=2) for box in bounds), bounds)

    def test_candidate_fields_are_read_only(self):
        panel = self.window
        self.assertFalse(panel.confirm_button.winfo_manager())
        panel.load(BLANK_TEMPLATE)
        wait_for_ballot(panel)
        for event in ("<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>"):
            self.assertFalse(panel.canvas.bind(event))
        self.assertTrue(panel.confirm_button.winfo_manager())
        panel.confirm_button.invoke()
        self.assertFalse(panel.confirm_button.winfo_manager())
        self.assertEqual(tuple(field.name for field in panel.fields), NAMES)

    def test_unmatched_layout_requires_review(self):
        self.window.layout = None
        self.window.load(BLANK_TEMPLATE)
        wait_for_ballot(self.window)
        self.assertEqual(self.window.state.get(), "需複核")
        self.assertFalse(self.window.confirm_button.winfo_manager())
        self.assertEqual(self.window.result.names, ())


if __name__ == "__main__":
    unittest.main()
