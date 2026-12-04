from pathlib import Path
from dataclasses import dataclass
from functools import partial
from queue import Empty, SimpleQueue
from threading import Thread
import json
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk
import webbrowser

import numpy as np
from PIL import Image, ImageChops, ImageOps, ImageTk

from detect import (PRIVATE_SEALS, Field, Layout, Mark, Reading, align_to_template, find_marks, load_layout,
                    printed_lines_match, project_points, read_vote, suggest_columns)
from photo_quality import Retake, capture_issue, load_photo
from webcam import WebcamDialog


TEXT, MUTED, PAPER = "#172b32", "#52656b", "#ffffff"
TEAL, BOARD = "#007568", "#e4eae9"

ASSETS = Path(__file__).resolve().parent / "assets"
SAMPLES = ASSETS / "samples"
GUIDE = "https://info.cec.gov.tw/vote2026/static/file/fb2c5ff658f6446b84b6b9479dd69da3.pdf"
COLORS = {"位置初判有效": TEAL, "疑似無效": "#a33629", "需複核": "#855805", "需重拍": "#a33629"}


def load_sample_catalog():
    catalog = json.loads((SAMPLES / "cases.json").read_text(encoding="utf-8"))
    cases = catalog["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("清單內沒有範例。")
    cases = cases + catalog.get("webcam_cases", [])
    for case in cases:
        if not isinstance(case, dict) or not all(isinstance(case.get(key), str) and case[key].strip()
                                                 for key in ("file", "scenario")):
            raise ValueError("範例須提供檔名及情境。")
    return cases, SAMPLES / catalog["layout"]


@dataclass
class PreparedBallot:
    source: Image.Image
    image: Image.Image
    matrix: np.ndarray
    layout: Layout | None
    fields: list[Field]
    marks: list[Mark]
    matches_blank: bool
    note: str
    retake: Retake | None
    offsets: np.ndarray | None = None


def detect_with_reference(image, blank):
    marks = find_marks(image, blank)
    matches = blank is not None and ImageChops.difference(image, blank).getbbox() is None
    return marks, matches


def prepare_ballot(source, layout):
    if not isinstance(source, Image.Image):
        source = load_photo(source)
    image, matrix, offsets, note = source, np.eye(3), None, ""
    blank = layout.template if layout is not None else None
    if blank is not None:
        aligned = align_to_template(source, blank, zones=layout.labels)
        note = aligned.message
        retake = capture_issue(aligned, layout)
        if retake:
            return PreparedBallot(source, source, matrix, None, [], [], False, note, retake)
        image, matrix, offsets = aligned.image, aligned.matrix, aligned.offsets
        fields = layout.fields()
    else:
        layout = None
        fields = [Field("", box) for box in suggest_columns(image)]
    marks, matches = detect_with_reference(image, blank)
    return PreparedBallot(source, image, matrix, layout, fields, marks, matches, note, None, offsets)


def compare_blank(path, image, fields):
    with Image.open(path) as source:
        blank = ImageOps.exif_transpose(source).convert("RGB")
    if not printed_lines_match(image, blank):
        raise ValueError("請使用尺寸相同且印刷框線已對齊的空白票樣。")
    if any(mark.kind in ("圈選章", "疑似反印") for mark in find_marks(blank)):
        raise ValueError("參考圖上已偵測到圈印，請改用尚未圈選的空白票樣。")
    marks, matches = detect_with_reference(image, blank)
    if fields is None:
        fields = [Field("", box) for box in suggest_columns(image)]
    return marks, matches, fields


def run_image_job(work, results):
    # Only the Tk thread owns widgets and completion callbacks.
    try:
        result = work()
    except Exception as error:
        result = error.with_traceback(None)
    results.put(result)


class BallotPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.root = self.winfo_toplevel()
        self.font_family = tkfont.nametofont("TkDefaultFont", root=self).actual("family")
        self.fields = []
        self.marks = []
        self.confirmed = False
        self.active_layout = None
        catalog_error = ""
        try:
            self.sample_cases, layout_path = load_sample_catalog()
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.sample_cases = []
            layout_path = ASSETS / "ballot-layout.json"
            catalog_error = f"無法載入範例清單：{error}"
        try:
            self.sample_layout = load_layout(layout_path)
        except (ValueError, OSError, KeyError) as error:
            self.sample_layout = None
            print(f"無法載入預設分區設定：{error}")
        self.layout = self.sample_layout
        self.document_name = tk.StringVar(self)
        self.source_image = self.image = self.photo = None
        self.retake = None
        self.webcam = None
        self._results = SimpleQueue()
        self._load_timer = None
        self._next_job = None
        self.show_annotations = tk.BooleanVar(self, value=False)
        self.pan = None
        self.result = None
        self.ox, self.oy = 0, 0
        self.scale = self.fit_scale = 1.0
        self.state = tk.StringVar()
        self.reason = tk.StringVar(value=catalog_error)
        self.metrics = tk.StringVar()

        header = tk.Frame(self, bg=PAPER, padx=20, pady=12)
        header.pack(fill="x")
        self.button(header, "開啟影像…", self.open_file, primary=True).pack(side="right")
        self.webcam_button = self.button(header, "Webcam 拍攝…", self.open_webcam)
        self.webcam_button.pack(side="right", padx=(8, 0))
        sample_button = self.button(header, "載入範例", self.load_sample)
        sample_button.configure(state="normal" if self.sample_cases else "disabled")
        sample_button.pack(side="right", padx=8)
        self.blank_button = self.button(header, "比對空白票樣…", self.choose_blank)
        self.blank_button.configure(state="disabled")
        self.blank_button.pack(side="right", padx=4)
        self.button(header, "載入分區遮罩…", self.choose_layout).pack(side="right", padx=4)
        tk.Label(header, textvariable=self.document_name, anchor="w", font=(self.font_family, 16, "bold"),
                 fg=TEXT, bg=PAPER).pack(side="left", fill="x", expand=True)
        tk.Frame(self, bg="#cad6d3", height=1).pack(fill="x")

        # Pack the bottom bar first so it stays visible in a smaller window.
        footer = tk.Frame(self, bg="#f2f6f5", padx=14, pady=6)
        footer.pack(side="bottom", fill="x")
        tk.Checkbutton(footer, text="顯示辨識框", variable=self.show_annotations, command=self.render,
                       bg="#f2f6f5", fg=TEXT).pack(side="left", padx=(0, 10))
        tk.Label(footer, text="點選右側章型清單可定位印跡。紅框為疑似私章。", bg="#f2f6f5", fg=TEXT, font=(self.font_family, 10)).pack(side="left")
        tk.Label(footer, text="滾輪縮放  ·  右鍵拖曳平移", bg="#f2f6f5", fg=MUTED, font=(self.font_family, 10)).pack(side="right")
        content = tk.Frame(self, bg=PAPER)
        content.pack(fill="both", expand=True)
        sidebar = tk.Frame(content, bg=PAPER, padx=17, pady=13, width=345)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)
        self.canvas = tk.Canvas(content, bg=BOARD, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.build_controls(sidebar)
        self.canvas.bind("<Configure>", lambda _: self.fit())
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom(e, e.delta))
        windowing_system = self.tk.call("tk", "windowingsystem")
        if windowing_system == "x11":
            self.canvas.bind("<Button-4>", lambda e: self.zoom(e, 1))
            self.canvas.bind("<Button-5>", lambda e: self.zoom(e, -1))
        for button in ((2, 3) if windowing_system == "aqua" else (3,)):
            self.canvas.bind(f"<ButtonPress-{button}>", lambda e: setattr(self, "pan", (e.x, e.y)))
            self.canvas.bind(f"<B{button}-Motion>", self.move_view)
            self.canvas.bind(f"<ButtonRelease-{button}>", lambda _: setattr(self, "pan", None))
        if self.sample_cases:
            self.load_sample()
        else:
            self.document_name.set("請開啟選票影像")

    def label(self, parent, value, size, fg, bold=False, wrap=0, pady=0):
        opts = {"textvariable": value} if isinstance(value, tk.Variable) else {"text": value}
        widget = tk.Label(parent, **opts, anchor="w", justify="left", bg=PAPER, fg=fg,
                          wraplength=wrap, font=(self.font_family, size, "bold" if bold else "normal"))
        widget.pack(fill="x", pady=pady)
        return widget

    def button(self, parent, text, command, primary=False):
        return tk.Button(parent, text=text, command=command, font=(self.font_family, 10, "bold"),
                         relief="flat", borderwidth=0, cursor="hand2", padx=12, pady=5,
                         bg=TEAL if primary else "#edf3f1", fg="white" if primary else TEXT,
                         activebackground="#cfe3de", activeforeground=TEXT)

    def open_file(self):
        path = filedialog.askopenfilename(parent=self.root, title="選擇選票影像",
            filetypes=[("選票影像", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("所有檔案", "*.*")])
        if path:
            self.load(Path(path))

    def open_webcam(self):
        if self.webcam is not None and self.webcam.winfo_exists():
            self.webcam.lift()
            return
        self.webcam = WebcamDialog(self, lambda image: self.install_image("Webcam 拍攝", image))

    def load(self, path, *, sample=False):
        self.install_image(path, sample=sample)

    def fit(self, redraw=True):
        if self.source_image is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        w, h = self.source_image.size
        self.fit_scale = min(max(cw - 32, 1) / w, max(ch - 32, 1) / h)
        self.scale = self.fit_scale
        self.ox = (cw - w * self.scale) / 2
        self.oy = (ch - h * self.scale) / 2
        if redraw:
            self.render()

    def render(self):
        if self.source_image is None:
            return
        cw, ch, s = self.canvas.winfo_width(), self.canvas.winfo_height(), self.scale
        view = self.source_image.transform((cw, ch), Image.Transform.EXTENT,
            (-self.ox / s, -self.oy / s, (cw - self.ox) / s, (ch - self.oy) / s),
            Image.Resampling.BILINEAR, fillcolor=BOARD)
        self.photo = ImageTk.PhotoImage(view)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        if self.show_annotations.get():
            self.draw_annotations()

    def canvas_points(self, points, *, outline=False):
        points = np.asarray(points, np.float64)
        if outline and self.offsets is not None:
            # A long straight template edge can follow a curved line in the photo.
            edges = np.roll(points, -1, axis=0) - points
            pieces = np.maximum(1, np.ceil(np.linalg.norm(edges, axis=1) / 8)).astype(int)
            points = np.concatenate([start + edge * (np.arange(n) / n)[:, None]
                                     for start, edge, n in zip(points, edges, pieces)])
        source = project_points(points[None], self.to_source, self.offsets)[0]
        return source * self.scale + (self.ox, self.oy)

    def draw_rect(self, rect, color, dashed=False):
        x0, y0, x1, y1 = rect
        corners = self.canvas_points([(x0, y0), (x1 + 1, y0), (x1 + 1, y1 + 1), (x0, y1 + 1)], outline=True)
        self.canvas.create_polygon(*corners.ravel(), fill="", outline=color, width=2,
                                   dash=(6, 4) if dashed else (), tags="rect")
        return corners[0]

    def zoom(self, event, delta):
        if self.source_image is None or not delta:
            return
        old = self.scale
        self.scale = min(max(3, self.fit_scale), max(self.fit_scale, old * (1.35 if delta > 0 else 1 / 1.35)))
        if self.scale == self.fit_scale:
            self.fit()
        else:
            self.ox = event.x - (event.x - self.ox) * self.scale / old
            self.oy = event.y - (event.y - self.oy) * self.scale / old
            self.render()

    def move_view(self, event):
        if self.pan is not None and self.scale > self.fit_scale:
            x, y = self.pan
            self.ox += event.x - x
            self.oy += event.y - y
            self.pan = event.x, event.y
            self.render()

    def build_controls(self, parent):
        sampler = tk.Frame(parent, bg=PAPER)
        sampler.pack(fill="x", pady=(0, 8))
        tk.Label(sampler, text="範例票樣", bg=PAPER, fg=TEXT, font=(self.font_family, 10)).pack(side="left", padx=(0, 5))
        labels = [f"{case['file']} · {case['scenario']}" for case in self.sample_cases]
        self.sample_picker = ttk.Combobox(sampler, values=labels, state="readonly")
        self.sample_picker.pack(side="left", fill="x", expand=True)
        if labels:
            self.sample_picker.current(0)
        else:
            self.sample_picker.configure(state="disabled")
        self.sample_picker.bind("<<ComboboxSelected>>", lambda _: self.load_sample())
        self.label(parent, "圈選位置初判", 10, MUTED)
        self.loading_label = tk.Label(parent, bg=PAPER, fg=TEAL, anchor="w", wraplength=305)
        self.status_label = self.label(parent, self.state, 21, TEXT, bold=True)
        self.label(parent, self.metrics, 13, TEXT, bold=True, wrap=305)
        self.label(parent, self.reason, 10, TEXT, wrap=305, pady=3)
        self.mark_summary = tk.StringVar()
        self.label(parent, self.mark_summary, 9, MUTED, wrap=305)
        self.align_note = tk.StringVar()
        self.align_label = self.label(parent, self.align_note, 9, MUTED, wrap=305)
        self.label(parent, "逐枚章型比對", 11, TEXT, bold=True)
        mark_frame = tk.Frame(parent, bg=PAPER)
        mark_frame.pack(fill="x", pady=2)
        self.mark_list = tk.Listbox(mark_frame, height=2, font=(self.font_family, 10), activestyle="none",
                                   exportselection=False, selectbackground="#d0e9e2", selectforeground=TEXT)
        mark_scroll = ttk.Scrollbar(mark_frame, orient="vertical", command=self.mark_list.yview)
        self.mark_list.configure(yscrollcommand=mark_scroll.set)
        mark_scroll.pack(side="right", fill="y")
        self.mark_list.pack(fill="x", expand=True)
        self.mark_list.bind("<<ListboxSelect>>", self.focus_mark)
        ttk.Separator(parent).pack(fill="x", pady=8)
        self.label(parent, "候選人欄位", 12, TEXT, bold=True)
        list_frame = tk.Frame(parent, bg=PAPER)
        list_frame.pack(fill="x", pady=4)
        self.listbox = tk.Listbox(list_frame, height=4, font=(self.font_family, 10), activestyle="none",
                                  exportselection=False, selectbackground="#d0e9e2", selectforeground=TEXT)
        scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="x", expand=True)
        confirmation = tk.Frame(parent, bg=PAPER)
        confirmation.pack(fill="x")
        self.confirm_button = self.button(confirmation, "名單相符，確認判讀", self.confirm, primary=True)
        ttk.Separator(parent).pack(fill="x", pady=7)
        self.label(parent, "圖樣相符只表示外觀吻合。工具是否由選委會製備及選票效力，仍須由選務人員核實。", 9, MUTED, wrap=303, pady=4)
        link = tk.Button(parent, text="查看中選會有效票與無效票圖例 ↗", command=lambda: webbrowser.open(GUIDE),
                         bg=PAPER, fg=TEAL, relief="flat", cursor="hand2", anchor="w", font=(self.font_family, 9))
        link.pack(fill="x")

    def load_sample(self):
        index = self.sample_picker.current()
        if index >= 0:
            self.load(SAMPLES / self.sample_cases[index]["file"], sample=True)

    def install_image(self, path, paper=None, *, sample=False):
        layout = self.sample_layout if sample else self.layout
        self._submit_job(f"正在處理 {Path(path).name}…", "無法開啟影像",
                         partial(prepare_ballot, path if paper is None else paper, layout),
                         partial(self._show_ballot, path, sample))

    def _submit_job(self, message, error_title, work, apply):
        self.loading_label.configure(text=message)
        self.loading_label.pack(fill="x", before=self.status_label)
        self.confirm_button.configure(state="disabled")
        self.blank_button.configure(state="disabled")
        job = work, apply, error_title
        if self._load_timer is None:
            self._start_job(*job)
        else:
            # Keep only the newest request while the current OpenCV call finishes.
            self._next_job = job

    def _start_job(self, work, apply, error_title):
        Thread(target=run_image_job, args=(work, self._results), daemon=True).start()
        self._load_timer = self.after(25, self._finish_job, apply, error_title)

    def _finish_job(self, apply, error_title):
        try:
            result = self._results.get_nowait()
        except Empty:
            self._load_timer = self.after(25, self._finish_job, apply, error_title)
            return
        self._load_timer = None
        if self._next_job:
            job, self._next_job = self._next_job, None
            self._start_job(*job)
            return
        self.loading_label.pack_forget()
        self.confirm_button.configure(state="normal")
        if not isinstance(result, Exception):
            apply(result)
        manual_blank = self.image is not None and self.active_layout is None and (
            self.retake is None or self.retake.code == "對齊失敗")
        self.blank_button.configure(state="normal" if manual_blank else "disabled")
        if isinstance(result, Exception):
            messagebox.showerror(error_title, str(result), parent=self.root)

    def destroy(self):
        if self._load_timer is not None:
            self.after_cancel(self._load_timer)
            self._load_timer = None
        self._next_job = None
        super().destroy()
        # Widgets point back to their parents. Release our references on the
        # Tk thread so cyclic GC in a later image worker cannot finalize Tcl.
        for name, widget in list(vars(self).items()):
            if isinstance(widget, tk.BaseWidget) and widget is not self.master and widget is not self.root:
                setattr(self, name, None)

    def _show_ballot(self, path, sample, ballot):
        self.source_image, self.image = ballot.source, ballot.image
        self.to_source, self.offsets = ballot.matrix, ballot.offsets
        self.active_layout = ballot.layout
        self.using_blank = ballot.layout is not None
        self.confirmed = sample and self.using_blank
        self.retake = ballot.retake
        self.fields, self.marks = ballot.fields, ballot.marks
        self.matches_blank = ballot.matches_blank
        self.pan = None
        self.align_note.set(ballot.note)
        self.align_label.configure(fg="#a33629" if self.retake else MUTED)
        self.webcam_button.configure(text="Webcam 重拍…" if self.retake else "Webcam 拍攝…")
        self.document_name.set(Path(path).name)
        self.fit(redraw=False)
        self.assess()

    def choose_layout(self):
        path = filedialog.askopenfilename(parent=self.root, title="選擇分區設定檔",
            filetypes=[("分區設定", "*.json")])
        if not path:
            return
        try:
            layout = load_layout(path)
        except (ValueError, OSError, KeyError) as error:
            messagebox.showerror("無法載入分區遮罩", str(error), parent=self.root)
            return
        if layout.template is None:
            messagebox.showerror("無法載入分區遮罩", "設定檔須指定空白票樣（template），才能對齊掃描影像。",
                                 parent=self.root)
            return
        self.layout = layout
        messagebox.showinfo("已載入分區遮罩",
            f"共 {len(layout.names)} 位候選人：{'、'.join(layout.names)}。\n"
            "之後開啟的選票會先對齊到這份空白票樣，再依遮罩判斷印跡屬於哪一區。", parent=self.root)

    def choose_blank(self):
        if self._load_timer is not None or self.image is None or (self.retake and self.retake.code != "對齊失敗"):
            return
        path = filedialog.askopenfilename(parent=self.root, title="選擇同版、同尺寸且已對齊的完整空白票樣",
            filetypes=[("空白票樣", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")])
        if not path:
            return
        self._submit_job(f"正在比對 {Path(path).name}…", "無法比對空白票樣",
                         partial(compare_blank, path, self.image, None if self.retake else self.fields),
                         self._show_blank_comparison)

    def _show_blank_comparison(self, comparison):
        self.marks, self.matches_blank, self.fields = comparison
        self.using_blank = True
        self.retake = None
        self.webcam_button.configure(text="Webcam 拍攝…")
        self.assess()

    def confirm(self):
        if self._load_timer is None and self.active_layout is not None:
            self.confirmed = True
            self.assess()

    def assess(self):
        # The layout proposes names; only confirmed names may own a detected mark.
        if self.retake:
            self.result = Reading("未判讀", self.retake.message, (), (), ())
        else:
            self.result = read_vote(self.marks, self.fields if self.confirmed else [],
                                    matches_blank=self.matches_blank, compared_blank=self.using_blank,
                                    zones=self.active_layout.labels if self.confirmed else None)
        self.mark_list.delete(0, "end")
        for i, (mark, hits) in enumerate(zip(self.marks, self.result.assignments), 1):
            kind = "官方圈選章圖樣相符" if mark.kind == "圈選章" else mark.kind
            place = "、".join(hits) if self.confirmed else ""
            self.mark_list.insert("end", f"{i}　{kind}" + (f"　·　{place}" if place else ""))
        self.listbox.delete(0, "end")
        for i, field in enumerate(self.fields, 1):
            hits = sum(field.name in owners for owners in self.result.assignments) if self.confirmed else 0
            count = f"　·　{hits} 處印跡" if hits else ""
            self.listbox.insert("end", f"欄 {i}　{field.name or '未對應名單'}{count}")
        if self.retake:
            self.state.set("需複核" if self.retake.code == "範圍不全" else "需重拍")
            self.metrics.set("未判讀")
            self.reason.set(self.retake.message)
        elif self.confirmed:
            self.state.set(self.result.status)
            self.reason.set(self.result.reason)
            certain = "、".join(self.result.names)
            possible = {name for owners in self.result.assignments for name in owners}
            if certain:
                self.metrics.set("可歸屬　" + certain)
            elif possible:
                self.metrics.set("涉及欄位　" + "、".join(f.name for f in self.fields if f.name in possible))
            else:
                self.metrics.set("候選人歸屬未定")
        elif self.active_layout is not None:
            self.state.set("待核對欄位")
            self.metrics.set("")
            self.reason.set("請逐欄核對票面號次與版型名單。若不相符，請載入正確的分區遮罩後重新開啟影像。")
        else:
            self.state.set("需複核")
            self.metrics.set("")
            self.reason.set("無法依目前版型判定候選人歸屬。請載入相符的分區遮罩後重新開啟影像。")
        if self.active_layout is not None and not self.confirmed:
            self.confirm_button.pack(fill="x", pady=5)
        else:
            self.confirm_button.pack_forget()
        known = sum(m.kind == "圈選章" for m in self.marks)
        suspect = sum(m.kind in PRIVATE_SEALS for m in self.marks)
        summary = f"圖樣相符 {known}　疑似私章 {suspect}　其餘待查 {len(self.marks)-known-suspect}"
        self.mark_summary.set("" if self.retake else summary + ("　已比對底圖" if self.using_blank else "") +
                              ("（顯示前 150 處）" if len(self.marks) > 150 else ""))
        self.status_label.configure(fg=COLORS.get(self.state.get(), MUTED))
        self.render()

    def focus_mark(self, _event):
        selection = self.mark_list.curselection()
        if not selection:
            return
        x0, y0, x1, y1 = self.marks[selection[0]].box
        x, y = self.canvas_points([((x0+x1+1)/2, (y0+y1+1)/2)])[0]
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if not (0 <= x < cw and 0 <= y < ch):
            self.ox += cw/2 - x
            self.oy += ch/2 - y
        self.show_annotations.set(True)
        self.render()

    def draw_annotations(self):
        for i, field in enumerate(self.fields, 1):
            if self.active_layout is not None:
                for points, outer in self.active_layout.outlines[i-1]:
                    if len(points) == 1:
                        x, y = points[0]
                        anchor = self.draw_rect((x, y, x, y), "#607782", dashed=True)
                    else:
                        boundary = self.canvas_points(points + 0.5, outline=True)
                        anchor = boundary[0]
                        self.canvas.create_line(*boundary.ravel(), *anchor, fill="#607782", width=2, dash=(6, 4))
                    if outer:
                        self.draw_field_label(i, anchor)
            else:
                self.draw_field_label(i, self.draw_rect(field.box, "#607782", dashed=True))
        selection = self.mark_list.curselection()
        indices = list(range(min(150, len(self.marks))))
        if selection and selection[0] >= 150:
            indices.append(selection[0])
        for idx in indices:
            m, owner = self.marks[idx], self.result.owners[idx]
            color = TEAL if m.kind == "圈選章" and (not self.confirmed or owner) else "#b36600"
            if m.kind in PRIVATE_SEALS:
                color = "#a43137"
            x, y = self.draw_rect(m.box, color)
            if len(self.marks) <= 15 or idx in selection:
                self.canvas.create_text(x, y, text=f"#{idx+1}", fill=color, anchor="sw", font=(self.font_family, 10, "bold"))
            if idx in selection:
                x0, y0, x1, y1 = m.box
                self.draw_rect((x0-4/self.scale, y0-4/self.scale, x1+4/self.scale, y1+4/self.scale), color, dashed=True)

    def draw_field_label(self, number, anchor):
        x, y = anchor
        self.canvas.create_text(x + 3, y + 2, text=f"欄 {number}", anchor="nw", fill="#385363",
                                font=(self.font_family, 10, "bold"))


def main():
    root = tk.Tk()
    root.title("選票圈選辨識")
    root.geometry(f"{min(1170, root.winfo_screenwidth() - 45)}x{min(790, root.winfo_screenheight() - 90)}")
    root.minsize(760, 590)
    ballot = BallotPanel(root)
    ballot.pack(fill="both", expand=True)
    root.bind("<Control-o>", lambda _: ballot.open_file())
    if root.tk.call("tk", "windowingsystem") == "aqua":
        root.bind("<Command-o>", lambda _: ballot.open_file())
    root.mainloop()


if __name__ == "__main__":
    main()
