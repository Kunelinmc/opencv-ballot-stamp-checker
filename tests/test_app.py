import json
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
from models import Retake, RetakeCode, load_photo
from tests.helpers import BLANK_TEMPLATE, LAYOUT, NAMES, mismatched_form, new_test_root, wait_for_ballot, wait_for_tk


def stamped_page(template, x):
    page = template.copy()
    draw = ImageDraw.Draw(page)
    draw.ellipse((x - 33, 115, x + 33, 181), outline="#bd2637", width=4)
    draw.line((x - 32, 147, x + 32, 147), fill="#bd2637", width=4)
    draw.line((x, 147, x - 18, 120), fill="#bd2637", width=4)
    return page


class AppStartupTests(unittest.TestCase):
    def test_loading_replaces_the_entire_previous_review_until_latest_result(self):
        root = new_test_root()
        self.addCleanup(root.destroy)
        root.attributes("-alpha", 0)
        root.geometry("1170x678")
        panel = BallotPanel(root)
        panel.pack(fill="both", expand=True)
        panel.load(BLANK_TEMPLATE)
        wait_for_ballot(panel)
        panel.show_annotations.set(True)
        panel.render()
        root.update()
        review = (panel.canvas, panel.status_label, panel.mark_list, panel.listbox)
        self.assertTrue(all(widget.winfo_viewable() for widget in review))

        panel.load(BLANK_TEMPLATE)
        panel.install_image("Webcam 拍攝", panel.layout.template)
        try:
            # Apply geometry changes without polling the worker for completion.
            root.update_idletasks()
            self.assertTrue(panel.loading_label.winfo_viewable())
            self.assertTrue(panel.progress_bar.winfo_viewable())
            self.assertTrue(panel.progress_label.winfo_viewable())
            self.assertIn("Webcam 拍攝", panel.loading_label["text"])
            self.assertFalse(any(widget.winfo_viewable() for widget in review))
        finally:
            wait_for_ballot(panel)
        root.update()
        self.assertFalse(panel.loading_label.winfo_viewable())
        self.assertFalse(panel.progress_bar.winfo_viewable())
        self.assertTrue(all(widget.winfo_viewable() for widget in review))
        self.assertEqual(panel.document_name.get(), "Webcam 拍攝")
        self.assertEqual(panel.state.get(), "疑似無效")
        self.assertIn('空白票', panel.reason.get())

    def test_automatic_reading_and_polar_details_at_125_percent(self):
        root = new_test_root()
        self.addCleanup(root.destroy)
        root.attributes("-alpha", 0)
        root.tk.call("tk", "scaling", 120 / 72)
        root.geometry("1170x678")
        panel = BallotPanel(root)
        panel.pack(fill="both", expand=True)
        panel.install_image("stamp.png", stamped_page(panel.layout.template, 1400))
        wait_for_ballot(panel)
        self.assertEqual(panel.state.get(), "位置初判有效")
        self.assertEqual(panel.result.names, (NAMES[2],))
        self.assertIn(NAMES[2], panel.metrics.get())
        self.assertIn(NAMES[2], panel.mark_list.get(0))
        self.assertIn("1 處印跡", panel.listbox.get(2))
        self.assertEqual(panel.progress_label["text"], "步驟 5 / 5　判讀圈選位置與候選人歸屬")
        panel.mark_list.selection_set(0)
        panel.focus_mark(None)
        root.update()
        self.assertTrue(panel.polar_label.winfo_ismapped())
        view = panel.sidebar_view
        view.yview_moveto(1)
        root.update()
        self.assertEqual(view.yview()[1], 1)

        panel.install_image("edge.png", stamped_page(panel.layout.template, 1532))
        wait_for_ballot(panel)
        self.assertEqual(panel.state.get(), "需複核")
        self.assertEqual(panel.result.names, ())
        self.assertEqual(panel.result.owners, (None,))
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
        self.assertEqual(ballot.state.get(), "疑似無效")


class BallotPanelTests(unittest.TestCase):
    def setUp(self):
        root = new_test_root()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.addCleanup(root.update_idletasks)
        self.window = BallotPanel(root)
        wait_for_ballot(self.window)

    def test_mismatched_print_then_matching_photo(self):
        panel = self.window
        panel.install_image("scan.png", stamped_page(mismatched_form(panel.layout.template), 848))
        wait_for_ballot(panel)
        self.assertIsNone(panel.active_layout)
        self.assertEqual(panel.retake.code, RetakeCode.ALIGN_FAILED)
        self.assertEqual(panel.result.names, ())
        panel.install_image("scan.png", stamped_page(panel.layout.template, 848))
        wait_for_ballot(panel)
        self.assertIs(panel.active_layout, panel.layout)
        self.assertEqual(panel.result.names, (NAMES[0],))

    def test_manual_mask_requires_a_template(self):
        panel = self.window
        original = panel.layout
        missing_template = replace(original, template=None)
        with patch("app.filedialog.askopenfilename", return_value=str(LAYOUT)), \
             patch("app.load_layout", return_value=missing_template), \
             patch("app.messagebox.showinfo"), patch("app.messagebox.showerror") as error:
            panel.choose_layout()
        error.assert_called_once()
        self.assertIs(panel.layout, original)

    def test_manual_layout_uses_its_own_template_and_mask(self):
        panel = self.window
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            Image.new("RGB", (120, 80), "white").save(folder / "空白.png")
            Image.new("RGB", (120, 80), "red").save(folder / "區域.png")
            spec = {"template": "空白.png", "mask": "區域.png",
                    "zones": [{"color": "#FF0000", "name": "A"}]}
            path = folder / "名單.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            with patch("app.filedialog.askopenfilename", return_value=str(path)), \
                 patch("app.messagebox.showinfo"), patch("app.messagebox.showerror") as error:
                panel.choose_layout()
            error.assert_not_called()
        self.assertEqual(panel.layout.names, ("A",))
        self.assertEqual(panel.layout.template.size, (120, 80))

    def test_open_file_keeps_tk_responsive_during_recognition(self):
        panel = self.window
        ui_thread = get_ident()
        threads = []
        started, release, responded = Event(), Event(), Event()

        def slow_find_marks(image, blank, *, visible=None):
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
                wait_for_tk(panel, lambda: panel.progress_bar["value"] == 3, timeout=2)
                self.assertEqual(panel.progress_bar["maximum"], 5)
                self.assertEqual(panel.progress_label["text"], "步驟 4 / 5　偵測印跡與比對章型")
                panel.after_idle(release.set)
                wait_for_tk(panel, release.is_set)
                wait_for_ballot(panel)
            finally:
                release.set()
        self.assertEqual(panel.state.get(), "疑似無效")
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
                self.assertEqual(panel.blank_button["state"], "disabled")
                self.assertEqual(panel.progress_bar["value"], 0)
                self.assertIn("等待", panel.progress_label["text"])
            finally:
                release.set()
            wait_for_ballot(panel)
        error.assert_not_called()
        self.assertEqual(loaded, ["first.jpg", BLANK_TEMPLATE.name])
        self.assertEqual(panel.document_name.get(), BLANK_TEMPLATE.name)

    def test_blank_comparison_reports_its_own_steps(self):
        panel = self.window
        panel.layout = None
        panel.load(BLANK_TEMPLATE)
        wait_for_ballot(panel)
        self.assertNotIn("已比對底圖", panel.mark_summary.get())
        with patch("app.filedialog.askopenfilename", return_value=str(BLANK_TEMPLATE)), \
             patch("app.messagebox.showerror") as error:
            panel.choose_blank()
            self.assertEqual(panel.progress_bar["value"], 0)
            wait_for_ballot(panel)
        error.assert_not_called()
        self.assertEqual(panel.progress_label["text"], "步驟 4 / 4　比對選票印跡")
        self.assertIn("已比對底圖", panel.mark_summary.get())
        self.assertEqual(panel.state.get(), "需複核")
        self.assertEqual(panel.result.names, ())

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
        self.assertIn("ballot.png", error.call_args.args[1])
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
        labels[110:195, 1036:1113] = 0
        labels[100:115, 100:115] = 1
        panel.layout = replace(panel.layout, labels=labels)
        panel.load(BLANK_TEMPLATE)
        wait_for_ballot(panel)
        panel.scale, panel.ox, panel.oy = 1, 0, 0
        panel.show_annotations.set(True)
        panel.render()
        outlines = [panel.canvas.coords(item) for item in panel.canvas.find_all()
                    if panel.canvas.type(item) in ("line", "polygon")]
        bounds = [(min(p[::2]), min(p[1::2]), max(p[::2]), max(p[1::2])) for p in outlines]
        for expected in ((1036, 110, 1113, 195), (100, 100, 115, 115)):
            self.assertTrue(any(np.allclose(box, expected, atol=2) for box in bounds), bounds)

    def test_candidate_fields_are_read_only(self):
        panel = self.window
        panel.load(BLANK_TEMPLATE)
        wait_for_ballot(panel)
        for event in ("<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>"):
            self.assertFalse(panel.canvas.bind(event))
        self.assertEqual(tuple(field.name for field in panel.fields), NAMES)

    def test_incomplete_ballot_skips_automatic_reading(self):
        panel = self.window
        issue = Retake(RetakeCode.INCOMPLETE, "範圍不全")
        with patch("ballot_service.capture_issue", return_value=issue), patch("ballot_service.read_vote") as read:
            panel.load(BLANK_TEMPLATE)
            wait_for_ballot(panel)
        read.assert_not_called()
        self.assertEqual(panel.state.get(), "需複核")
        self.assertEqual(panel.metrics.get(), "未判讀")
        self.assertEqual(panel.result.names, ())
        self.assertIsNone(panel.active_layout)

    def test_unmatched_layout_requires_review(self):
        self.window.layout = None
        self.window.load(BLANK_TEMPLATE)
        wait_for_ballot(self.window)
        self.assertEqual(self.window.state.get(), "需複核")
        self.assertEqual(self.window.result.names, ())


if __name__ == "__main__":
    unittest.main()
