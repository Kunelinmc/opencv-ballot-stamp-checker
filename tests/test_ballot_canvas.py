import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageTk

from alignment import project_points
from ballot_canvas import BallotCanvas
from models import Field, Layout, Mark, MarkKind
from tests.helpers import new_test_root


class BallotCanvasTests(unittest.TestCase):
    def setUp(self):
        self.root = new_test_root()
        self.addCleanup(self.root.destroy)
        self.root.attributes("-alpha", 0)
        self.root.geometry("352x232")
        self.show = tk.BooleanVar(self.root, True)
        self.canvas = BallotCanvas(self.root, font_family="Arial", show_annotations=self.show)
        self.canvas.pack(fill="both", expand=True)
        self.root.update()
        self.image = Image.new("RGB", (320, 200), "white")
        self.canvas.set_document(self.image, np.eye(3))
        self.mark = Mark((45, 55, 64, 74), MarkKind.OFFICIAL, 1)
        self.canvas.set_annotations(fields=[Field("A", (20, 30, 90, 100))], marks=[self.mark],
                                    owners=("A",), active_layout=None)
        self.canvas.render()

    def test_selection_and_visibility_reuse_photo_until_focus_changes_view(self):
        c = self.canvas
        photo = c.photo
        c.focus_box(self.mark.box)
        c.set_selection((0,))
        c.render()
        self.assertIs(c.photo, photo)
        self.assertEqual(len(c.find_withtag("rect")), 3)
        self.show.set(False)
        c.render()
        self.assertEqual([c.type(item) for item in c.find_all()], ["image"])
        self.show.set(True)
        c.render()
        self.assertIs(c.photo, photo)
        self.assertEqual(len(c.find_withtag("rect")), 3)

        c.scale, c.ox = 2, -250
        c.render()
        self.assertIsNot(c.photo, photo)
        photo = c.photo
        c.focus_box(self.mark.box)
        c.render()
        self.assertIsNot(c.photo, photo)
        np.testing.assert_allclose(c.canvas_points([(55, 65)])[0], (c.winfo_width() / 2, c.winfo_height() / 2))

    def test_same_size_document_replaces_pixels_and_cancels_previous_motion(self):
        c = self.canvas
        c.zoom(SimpleNamespace(x=100, y=80), 1)
        c.set_document(Image.new("RGB", self.image.size, "navy"), np.eye(3))
        with patch.object(c, "render", wraps=c.render) as render:
            self.root.update_idletasks()
            render.assert_not_called()
        c.render()
        self.assertEqual(ImageTk.getimage(c.photo).getpixel((100, 80))[:3], (0, 0, 128))

    def test_motion_burst_renders_once_at_final_position(self):
        c = self.canvas
        mouse = SimpleNamespace(x=100, y=80)
        origin = (c.ox, c.oy)
        with patch.object(c, "render", wraps=c.render) as render:
            c.zoom(mouse, 1)
            c.zoom(mouse, 1)
            c.pan = (100, 80)
            c.move_view(SimpleNamespace(x=105, y=82))
            c.move_view(SimpleNamespace(x=110, y=78))
            render.assert_not_called()
            self.root.update_idletasks()
            render.assert_called_once()
        self.assertAlmostEqual(c.scale, c.fit_scale * 1.35**2)
        self.assertAlmostEqual(c.ox, 110 - (100 - origin[0]) * 1.35**2)
        self.assertAlmostEqual(c.oy, 78 - (80 - origin[1]) * 1.35**2)

    def test_immediate_render_and_destroy_cancel_queued_draws(self):
        c = self.canvas
        mouse = SimpleNamespace(x=90, y=70)
        with patch.object(c, "render", wraps=c.render) as render:
            c.zoom(mouse, 1)
            c.render()
            self.root.update_idletasks()
            render.assert_called_once()
            c.zoom(mouse, 1)
            pending = set(self.root.tk.call("after", "info"))
            c.destroy()
            self.assertTrue(pending - set(self.root.tk.call("after", "info")))

    def test_projected_outlines_follow_view_and_invalidate_on_new_data(self):
        c = self.canvas
        labels = np.zeros((200, 320), np.uint8)
        labels[30:100, 20:90] = 1
        layout = Layout(("A",), labels)
        offsets = np.zeros((14, 21, 2), np.float32)
        offsets[:, :, 0] = np.arange(14)[:, None]
        c.set_document(self.image, np.eye(3), offsets)
        c.set_annotations(fields=layout.fields(), marks=[self.mark], owners=("A",), active_layout=layout)
        c.render()

        def outlines():
            return [np.array(c.coords(item)).reshape(-1, 2) for item in c.find_all()
                    if c.type(item) in ("line", "polygon")]

        before = outlines()
        origin, scale = (c.ox, c.oy), c.scale
        self.assertEqual(len(before), 2)
        self.assertGreater(len(before[0]), 5)
        with patch("ballot_canvas.project_points", wraps=project_points) as project:
            c.scale, c.ox, c.oy = 2, -10, 5
            c.render()
            self.assertEqual(project.call_count, 0)
        for old, new in zip(before, outlines()):
            np.testing.assert_allclose(new, (old - origin) / scale * 2 + (-10, 5), atol=1e-4)

        c.set_document(self.image.copy(), np.eye(3))
        c.render()
        np.testing.assert_allclose(outlines()[1][0], np.array([45, 55]) * scale + origin)
        previous_zone = outlines()[0]
        shifted = Layout(("A",), np.roll(labels, 10, axis=1))
        c.set_annotations(fields=shifted.fields(), marks=[], owners=(), active_layout=shifted)
        c.render()
        np.testing.assert_allclose(outlines()[0], previous_zone + (10 * scale, 0))

    def test_selection_margin_stays_four_pixels_when_zooming(self):
        c = self.canvas
        c.set_selection((0,))
        for scale in (1, 2, 1.35):
            c.scale = scale
            c.render()
            mark, selection = c.find_withtag("rect")[-2:]
            np.testing.assert_allclose(np.subtract(c.coords(mark), c.coords(selection)),
                                       (4, 4, -4, 4, -4, -4, 4, -4))
