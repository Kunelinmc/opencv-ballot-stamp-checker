"""Interactive Tk canvas for zooming, panning, and projecting ballot annotations."""
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from alignment import project_points
from models import PRIVATE_SEALS, MarkKind

TEAL = "#007568"
BOARD = "#e4eae9"


class BallotCanvas(tk.Canvas):
    def __init__(self, parent, *, font_family: str, show_annotations: tk.BooleanVar):
        super().__init__(parent, bg=BOARD, highlightthickness=0)
        self.font_family = font_family
        self.show_annotations = show_annotations

        self.source_image: Image.Image | None = None
        self.photo = None
        self._image_view = None
        self._render_job = None
        self._projections: dict[tuple, np.ndarray] = {}
        self.to_source = np.eye(3)
        self.offsets = None
        self.ox, self.oy = 0.0, 0.0
        self.scale = self.fit_scale = 1.0
        self.pan = None

        self._fields = []
        self._marks = []
        self._owners = ()
        self._active_layout = None
        self._selected: tuple[int, ...] = ()

        self.bind("<Configure>", self._on_resize)
        self.bind("<MouseWheel>", lambda e: self.zoom(e, e.delta))
        windowing_system = self.tk.call("tk", "windowingsystem")
        if windowing_system == "x11":
            self.bind("<Button-4>", lambda e: self.zoom(e, 1))
            self.bind("<Button-5>", lambda e: self.zoom(e, -1))
        for button in ((2, 3) if windowing_system == "aqua" else (3,)):
            self.bind(f"<ButtonPress-{button}>", lambda e: setattr(self, "pan", (e.x, e.y)))
            self.bind(f"<B{button}-Motion>", self.move_view)
            self.bind(f"<ButtonRelease-{button}>", lambda _: setattr(self, "pan", None))

    def set_document(self, source_image, to_source, offsets=None):
        self._cancel_render()
        self._image_view = None
        self._projections.clear()
        self.source_image = source_image
        self.to_source = to_source
        self.offsets = offsets
        self.pan = None
        self.fit(redraw=False)

    def set_annotations(self, *, fields, marks, owners, active_layout, selected=()):
        self._projections.clear()
        self._fields = fields
        self._marks = marks
        self._owners = owners
        self._active_layout = active_layout
        self._selected = tuple(selected)

    def set_selection(self, selected):
        self._selected = tuple(selected)

    def _on_resize(self, _event):
        self.fit(redraw=False)
        self._request_render()

    def fit(self, redraw=True):
        if self.source_image is None:
            return
        cw, ch = self.winfo_width(), self.winfo_height()
        w, h = self.source_image.size
        self.fit_scale = min(max(cw - 32, 1) / w, max(ch - 32, 1) / h)
        self.scale = self.fit_scale
        self.ox = (cw - w * self.scale) / 2
        self.oy = (ch - h * self.scale) / 2
        if redraw:
            self.render()

    def _request_render(self):
        if self.source_image is not None and self._render_job is None:
            self._render_job = self.after_idle(self._flush_render)

    def _flush_render(self):
        self._render_job = None
        self.render()

    def _cancel_render(self):
        if self._render_job is not None:
            self.after_cancel(self._render_job)
            self._render_job = None

    def destroy(self):
        self._cancel_render()
        super().destroy()

    def render(self):
        self._cancel_render()
        if self.source_image is None:
            return
        cw, ch = self.winfo_width(), self.winfo_height()
        view = (cw, ch, self.scale, self.ox, self.oy)
        if view != self._image_view:
            self._render_image(cw, ch)
            self._image_view = view
        self.delete("annotation")
        if self.show_annotations.get():
            self.draw_annotations()

    def _render_image(self, cw, ch):
        s = self.scale
        view = self.source_image.transform(
            (cw, ch),
            Image.Transform.EXTENT,
            (-self.ox / s, -self.oy / s, (cw - self.ox) / s, (ch - self.oy) / s),
            Image.Resampling.BILINEAR,
            fillcolor=BOARD,
        )
        self.photo = ImageTk.PhotoImage(view)
        self.delete("background")
        self.create_image(0, 0, image=self.photo, anchor="nw", tags="background")

    def canvas_points(self, points, *, outline=False, cache_key=None):
        # Only the template-to-photo projection survives a change of view.
        source = self._projections.get(cache_key)
        if source is None:
            source = self._project(points, outline)
            if cache_key is not None:
                self._projections[cache_key] = source
        return source * self.scale + (self.ox, self.oy)

    def _project(self, points, outline):
        points = np.asarray(points, np.float64)
        if outline and self.offsets is not None:
            # A long straight template edge can follow a curved line in the photo.
            edges = np.roll(points, -1, axis=0) - points
            pieces = np.maximum(1, np.ceil(np.linalg.norm(edges, axis=1) / 8)).astype(int)
            points = np.concatenate(
                [start + edge * (np.arange(n) / n)[:, None] for start, edge, n in zip(points, edges, pieces)]
            )
        return project_points(points[None], self.to_source, self.offsets)[0]

    def draw_rect(self, rect, color, dashed=False, *, cache=True):
        x0, y0, x1, y1 = rect
        corners = self.canvas_points(
            [(x0, y0), (x1 + 1, y0), (x1 + 1, y1 + 1), (x0, y1 + 1)],
            outline=True, cache_key=("rect", *rect) if cache else None,
        )
        self.create_polygon(
            *corners.ravel(),
            fill="",
            outline=color,
            width=2,
            dash=(6, 4) if dashed else (),
            tags=("annotation", "rect"),
        )
        return corners[0]

    def zoom(self, event, delta):
        if self.source_image is None or not delta:
            return
        old = self.scale
        self.scale = min(max(3, self.fit_scale), max(self.fit_scale, old * (1.35 if delta > 0 else 1 / 1.35)))
        if self.scale == old:
            return
        if self.scale == self.fit_scale:
            self.fit(redraw=False)
        else:
            self.ox = event.x - (event.x - self.ox) * self.scale / old
            self.oy = event.y - (event.y - self.oy) * self.scale / old
        self._request_render()

    def move_view(self, event):
        if self.pan is not None and self.scale > self.fit_scale:
            x, y = self.pan
            self.ox += event.x - x
            self.oy += event.y - y
            self.pan = event.x, event.y
            self._request_render()

    def focus_box(self, box):
        x0, y0, x1, y1 = box
        x, y = self.canvas_points([((x0 + x1 + 1) / 2, (y0 + y1 + 1) / 2)])[0]
        cw, ch = self.winfo_width(), self.winfo_height()
        if not (0 <= x < cw and 0 <= y < ch):
            self.ox += cw / 2 - x
            self.oy += ch / 2 - y

    def draw_annotations(self):
        for i, field in enumerate(self._fields, 1):
            if self._active_layout is not None:
                for j, (points, outer) in enumerate(self._active_layout.outlines[i - 1]):
                    if len(points) == 1:
                        x, y = points[0]
                        anchor = self.draw_rect((x, y, x, y), "#607782", dashed=True)
                    else:
                        boundary = self.canvas_points(points + 0.5, outline=True, cache_key=("zone", i, j))
                        anchor = boundary[0]
                        self.create_line(*boundary.ravel(), *anchor, fill="#607782", width=2,
                                         dash=(6, 4), tags="annotation")
                    if outer:
                        self.draw_field_label(i, anchor)
            else:
                self.draw_field_label(i, self.draw_rect(field.box, "#607782", dashed=True))
        selection = self._selected
        indices = list(range(min(150, len(self._marks))))
        if selection and selection[0] >= 150:
            indices.append(selection[0])
        for idx in indices:
            m, owner = self._marks[idx], self._owners[idx]
            color = TEAL if m.kind == MarkKind.OFFICIAL and (self._active_layout is None or owner) else "#b36600"
            if m.kind in PRIVATE_SEALS:
                color = "#a43137"
            x, y = self.draw_rect(m.box, color)
            if len(self._marks) <= 15 or idx in selection:
                self.create_text(x, y, text=f"#{idx + 1}", fill=color, anchor="sw",
                                 font=(self.font_family, 10, "bold"), tags="annotation")
            if idx in selection:
                # The selection margin depends on zoom, unlike the mark itself.
                x0, y0, x1, y1 = m.box
                self.draw_rect(
                    (x0 - 4 / self.scale, y0 - 4 / self.scale, x1 + 4 / self.scale, y1 + 4 / self.scale),
                    color,
                    dashed=True,
                    cache=False,
                )

    def draw_field_label(self, number, anchor):
        x, y = anchor
        self.create_text(x + 3, y + 2, text=f"欄 {number}", anchor="nw", fill="#385363",
                         font=(self.font_family, 10, "bold"), tags="annotation")
