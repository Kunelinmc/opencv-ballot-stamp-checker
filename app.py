from pathlib import Path
import json
import re
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, simpledialog, ttk
import webbrowser

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageOps, ImageTk

from ballot import (PRIVATE_SEALS, Field, align_to_template, find_marks, load_layout, read_vote,
                    suggest_columns)


TEXT, MUTED, PAPER = "#172b32", "#52656b", "#ffffff"
TEAL, BOARD = "#007568", "#e4eae9"

ASSETS = Path(__file__).resolve().parent / "assets"
SAMPLE = ASSETS / "ballot-blank.png"
LAYOUT = ASSETS / "ballot-layout.json"
NAMES = ("1 林甲辰", "2 陳乙安", "3 吳丙禾")
CASES = ("單人單印", "同一人兩印", "兩人各一印", "跨越分隔線", "疑似折疊反印", "完全空白",
         "只有姓名私章", "圈選章加蓋私章")
GUIDE = "https://info.cec.gov.tw/vote2026/static/file/fb2c5ff658f6446b84b6b9479dd69da3.pdf"
COLORS = {"位置初判有效": TEAL, "疑似無效": "#a33629", "需複核": "#855805"}


def example(case):
    with Image.open(SAMPLE) as src:
        pixels = np.array(src.convert("RGB"))
    stamps = {
        CASES[0]: [(525, 299, False)],
        CASES[1]: [(500, 294, False), (590, 494, False)],
        CASES[2]: [(225, 299, False), (825, 299, False)],
        CASES[3]: [(376, 298, False)],
        CASES[4]: [(225, 299, True), (825, 299, False)],
        CASES[5]: [],
        CASES[6]: [],
        CASES[7]: [(525, 299, False)],
    }
    for x, y, mirror in stamps[case]:
        ink = (225, 135, 135) if mirror else (183, 28, 42)
        cv2.circle(pixels, (x, y), 32, ink, 4, cv2.LINE_AA)
        cv2.line(pixels, (x-29, y-13), (x+29, y+13), ink, 4, cv2.LINE_AA)
        tip = (x+26, y-19) if mirror else (x-5, y-32)
        cv2.line(pixels, (x, y), tip, ink, 4, cv2.LINE_AA)
    page = Image.fromarray(pixels)
    if case in CASES[6:]:
        with Image.open(ASSETS / "sample-private-seal.png") as seal:
            page.paste("#ad2534", (565, 253), seal)
    return page


class BallotPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.root = self.winfo_toplevel()
        self.font_family = tkfont.nametofont("TkDefaultFont", root=self).actual("family")
        self.fields = []
        self.marks = []
        self.confirmed = False
        self.last_layout = None
        self.zones = None
        self.layout = None
        if LAYOUT.exists():
            try:
                self.layout = load_layout(LAYOUT)
            except (ValueError, OSError, KeyError) as error:
                print(f"無法載入預設分區設定：{error}")
        self.document_name = tk.StringVar(self)
        self.image = self.marked = self.photo = None
        self.start = self.draft = self.pan = None
        self.result = None
        self.ox, self.oy, self.scale = 0, 0, 1.0
        self.state = tk.StringVar()
        self.reason = tk.StringVar()
        self.metrics = tk.StringVar()
        self.hint = tk.StringVar()

        header = tk.Frame(self, bg=PAPER, padx=20, pady=12)
        header.pack(fill="x")
        self.button(header, "開啟影像…", self.open_file, primary=True).pack(side="right")
        self.button(header, "載入範例", self.load_sample).pack(side="right", padx=8)
        self.button(header, "比對空白票樣…", self.choose_blank).pack(side="right", padx=4)
        self.button(header, "載入分區遮罩…", self.choose_layout).pack(side="right", padx=4)
        tk.Label(header, textvariable=self.document_name, anchor="w", font=(self.font_family, 16, "bold"),
                 fg=TEXT, bg=PAPER).pack(side="left", fill="x", expand=True)
        tk.Frame(self, bg="#cad6d3", height=1).pack(fill="x")

        # Pack the bottom bar first so it stays visible in a smaller window.
        footer = tk.Frame(self, bg="#f2f6f5", padx=14, pady=6)
        footer.pack(side="bottom", fill="x")
        tk.Label(footer, textvariable=self.hint, bg="#f2f6f5", fg=TEXT, font=(self.font_family, 10)).pack(side="left")
        tk.Label(footer, text="滾輪縮放  ·  右鍵拖曳平移", bg="#f2f6f5", fg=MUTED, font=(self.font_family, 10)).pack(side="right")
        content = tk.Frame(self, bg=PAPER)
        content.pack(fill="both", expand=True)
        sidebar = tk.Frame(content, bg=PAPER, padx=17, pady=13, width=345)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)
        self.canvas = tk.Canvas(content, bg=BOARD, cursor="crosshair", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.build_controls(sidebar)
        self.canvas.bind("<Configure>", lambda _: self.fit())
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom(e, e.delta))
        windowing_system = self.tk.call("tk", "windowingsystem")
        if windowing_system == "x11":
            self.canvas.bind("<Button-4>", lambda e: self.zoom(e, 1))
            self.canvas.bind("<Button-5>", lambda e: self.zoom(e, -1))
        for button in ((2, 3) if windowing_system == "aqua" else (3,)):
            self.canvas.bind(f"<ButtonPress-{button}>", lambda e: setattr(self, "pan", (e.x, e.y)))
            self.canvas.bind(f"<B{button}-Motion>", self.move_view)
            self.canvas.bind(f"<ButtonRelease-{button}>", lambda _: setattr(self, "pan", None))
        self.load_sample()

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

    def load(self, path):
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGBA")
                paper = Image.new("RGB", image.size, "white")
                paper.paste(image, mask=image.getchannel("A"))
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            messagebox.showerror("無法開啟影像", str(err), parent=self.root)
            return
        self.install_image(path, paper)

    def fit(self, redraw=True):
        if self.image is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.fit_scale = min(max(cw - 32, 1) / self.image.width, max(ch - 32, 1) / self.image.height)
        self.scale = self.fit_scale
        self.ox = (cw - self.image.width * self.scale) / 2
        self.oy = (ch - self.image.height * self.scale) / 2
        if redraw:
            self.render()

    def render(self):
        if self.marked is None:
            return
        cw, ch, s = self.canvas.winfo_width(), self.canvas.winfo_height(), self.scale
        view = self.marked.transform((cw, ch), Image.Transform.EXTENT,
            (-self.ox / s, -self.oy / s, (cw - self.ox) / s, (ch - self.oy) / s),
            Image.Resampling.BILINEAR, fillcolor=BOARD)
        self.photo = ImageTk.PhotoImage(view)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.draw_annotations()
        if self.draft:
            self.draw_rect(self.draft, TEAL, dashed=True, tag="draft")

    def draw_rect(self, rect, color, dashed=False, tag="rect"):
        x0, y0, x1, y1 = rect
        self.canvas.create_rectangle(self.ox + x0 * self.scale, self.oy + y0 * self.scale,
            self.ox + (x1 + 1) * self.scale, self.oy + (y1 + 1) * self.scale,
            outline=color, width=2, dash=(6, 4) if dashed else (), tags=tag)

    def point(self, event, clamp=False):
        x = int(np.floor((event.x - self.ox) / self.scale))
        y = int(np.floor((event.y - self.oy) / self.scale))
        if clamp:
            return max(0, min(x, self.image.width - 1)), max(0, min(y, self.image.height - 1))
        return (x, y) if 0 <= x < self.image.width and 0 <= y < self.image.height else None

    def begin(self, event):
        if not self.confirmed:
            self.start = self.point(event)

    def drag(self, event):
        if self.start is None:
            return
        x0, y0 = self.start
        x1, y1 = self.point(event, clamp=True)
        self.draft = min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
        self.canvas.delete("draft")
        self.draw_rect(self.draft, TEAL, dashed=True, tag="draft")

    def finish(self, event):
        if self.start is None:
            return
        self.drag(event)
        x0, y0, x1, y1 = self.draft
        rect = self.draft
        self.start = self.draft = None
        if x1 - x0 >= 10 and y1 - y0 >= 10:
            self.set_zones(None)
            self.fields.append(Field("", rect))
        self.assess()

    def zoom(self, event, delta):
        if self.start is not None or not delta:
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
        self.label(parent, "圈選位置初判", 10, MUTED)
        self.status_label = self.label(parent, self.state, 21, TEXT, bold=True)
        self.name_label = self.label(parent, self.metrics, 13, TEXT, bold=True, wrap=305)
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
        row = tk.Frame(parent, bg=PAPER)
        row.pack(fill="x")
        for text, command in (("找欄", self.auto_fields), ("填名單", self.edit_names), ("移除欄", self.remove)):
            self.button(row, text, command).pack(side="left", padx=(0, 4))
        self.confirm_button = self.button(parent, "確認欄位並判讀", self.confirm, primary=True)
        self.confirm_button.pack(fill="x", pady=5)
        self.label(parent, "請對照票面號次或姓名，確認框線涵蓋每位候選人的完整欄位。", 9, MUTED, wrap=303)
        ttk.Separator(parent).pack(fill="x", pady=7)
        sampler = tk.Frame(parent, bg=PAPER)
        sampler.pack(fill="x")
        tk.Label(sampler, text="測試情境", bg=PAPER, fg=TEXT, font=(self.font_family, 10)).pack(side="left")
        self.case = tk.StringVar(value=CASES[0])
        picker = ttk.Combobox(sampler, textvariable=self.case, values=CASES, width=15, state="readonly")
        picker.pack(side="right")
        picker.bind("<<ComboboxSelected>>", lambda _: self.load_sample())
        self.label(parent, "圖樣相符只表示外觀吻合。工具是否由選委會製備及選票效力，仍須由選務人員核實。", 9, MUTED, wrap=303, pady=4)
        link = tk.Button(parent, text="查看中選會有效票與無效票圖例 ↗", command=lambda: webbrowser.open(GUIDE),
                         bg=PAPER, fg=TEAL, relief="flat", cursor="hand2", anchor="w", font=(self.font_family, 9))
        link.pack(fill="x")

    def load_sample(self):
        page = example(self.case.get())
        with Image.open(SAMPLE) as blank:
            blank = blank.convert("RGB")
        if self.layout is not None and self.layout.size == page.size:
            self.install_image(Path(f"模擬選票 · {self.case.get()}"), page, self.layout.fields(), blank,
                               zones=self.layout)
            self.align_note.set("模擬選票直接套用分區遮罩。")
            return
        fields = [Field(name, (75 + i*300, 222, 375 + i*300, 580)) for i, name in enumerate(NAMES)]
        self.install_image(Path(f"模擬選票 · {self.case.get()}"), page, fields, blank)

    def install_image(self, path, paper, fields=None, blank=None, zones=None):
        note, warn = "", False
        self.on_sample = self.confirmed = fields is not None
        self.incomplete_scan = False
        if fields is None and self.layout is not None and self.layout.template is not None:
            aligned = align_to_template(paper, self.layout.template, zones=self.layout.labels)
            note, warn = aligned.message, not aligned.ok
            self.incomplete_scan = aligned.incomplete
            if aligned.ok:
                paper, fields, zones = aligned.image, self.layout.fields(), self.layout
            elif not self.incomplete_scan:
                note += "\n已改用自動找欄，請逐欄核對。"
        self.image = self.marked = paper
        self.start = self.draft = self.pan = None
        self.reused = False
        self.set_zones(zones)
        if self.incomplete_scan:
            self.fields = []
        elif fields is not None:
            self.fields = list(fields)
        elif self.last_layout and self.last_layout[0] == paper.size:
            self.fields = list(self.last_layout[1])
            self.reused = True
        else:
            self.fields = [Field("", b) for b in suggest_columns(paper)]
        self.align_note.set(note)
        self.align_label.configure(fg="#a33629" if warn else MUTED)
        self.apply_reference(blank)
        self.document_name.set(path.name)
        self.fit(redraw=False)
        self.assess()

    def set_zones(self, layout):
        """Use a layout's pixel zones for ownership, or drop them (None)."""
        self.zones = None if layout is None else layout.labels
        self.marked = self.image if layout is None else layout.tint(self.image)

    def choose_layout(self):
        path = filedialog.askopenfilename(parent=self.root, title="選擇分區設定檔",
            filetypes=[("分區設定", "*.json")])
        if not path:
            return
        try:
            layout = load_layout(path)
        except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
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

    def apply_reference(self, blank):
        self.marks = find_marks(self.image, blank)
        self.using_blank = blank is not None
        self.matches_blank = self.using_blank and ImageChops.difference(self.image, blank).getbbox() is None

    def choose_blank(self):
        layout = self.layout
        if (self.zones is not None and layout is not None and layout.template is not None
                and layout.template.size == self.image.size):
            # The scan is already warped onto the layout's blank template.
            self.apply_reference(layout.template)
            self.assess()
            return
        path = filedialog.askopenfilename(parent=self.root, title="選擇同版、同尺寸且已對齊的完整空白票樣",
            filetypes=[("空白票樣", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")])
        if not path:
            return
        try:
            with Image.open(path) as src:
                ref = ImageOps.exif_transpose(src).convert("RGB")
            if ref.size != self.image.size or not printed_lines_match(self.image, ref):
                raise ValueError("請使用尺寸相同且印刷框線已對齊的空白票樣。")
            if any(m.kind in ("圈選章", "疑似反印") for m in find_marks(ref)):
                raise ValueError("參考圖上已偵測到圈印，請改用尚未圈選的空白票樣。")
            self.apply_reference(ref)
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            messagebox.showerror("無法比對空白票樣", str(error), parent=self.root)
            return
        self.assess()

    def auto_fields(self):
        self.reused = False
        self.set_zones(None)
        boxes = suggest_columns(self.image)
        if not boxes:
            messagebox.showinfo("找不到直式欄位", "可直接在圖上拖曳，逐一框出每位候選人的完整欄位。", parent=self.root)
            self.confirmed = False
        else:
            existing = {f.box: f.name for f in self.fields}
            self.fields = [Field(existing.get(b, ""), b) for b in boxes]
            self.confirmed = False
        self.assess()

    def edit_names(self):
        if not self.fields:
            messagebox.showinfo("尚無欄位", "先在圖上框選欄位，或按「找欄」。", parent=self.root)
            return
        value = simpledialog.askstring("候選人名單", f"依圖上欄 1 至欄 {len(self.fields)} 的順序，輸入各自的號次或姓名。\n每欄以逗號分隔。",
            initialvalue="，".join(f.name for f in self.fields), parent=self.root)
        if value is None:
            return
        names = [s.strip() for s in re.split("[,，、]", value)]
        if len(names) != len(self.fields) or not all(names) or len(set(names)) != len(names):
            messagebox.showerror("名單與欄位不符", f"請提供 {len(self.fields)} 個可區分的姓名或號次。", parent=self.root)
            return
        self.fields = [Field(name, f.box) for f, name in zip(self.fields, names)]
        self.confirmed = False
        self.assess()

    def remove(self):
        selection = self.listbox.curselection()
        if selection:
            self.fields.pop(selection[0])
            self.set_zones(None)
            self.confirmed = False
            self.assess()

    def confirm(self):
        if self.confirmed:
            self.confirmed = False
        elif self.fields and all(f.name for f in self.fields):
            self.confirmed = True
            if not self.on_sample:
                self.last_layout = self.image.size, tuple(self.fields)
        else:
            messagebox.showinfo("需要核對候選人", "請先畫出所有候選人欄位，再用「填名單」輸入各欄號次或姓名。", parent=self.root)
            return
        self.assess()

    def assess(self):
        # The layout proposes names; only confirmed names may own a detected mark.
        self.result = read_vote(self.marks, self.fields if self.confirmed else [],
                                matches_blank=self.matches_blank, compared_blank=self.using_blank,
                                zones=self.zones if self.confirmed else None)
        self.mark_list.delete(0, "end")
        for i, (mark, hits) in enumerate(zip(self.marks, self.result.assignments), 1):
            kind = "官方圈選章圖樣相符" if mark.kind == "圈選章" else mark.kind
            place = "、".join(hits) if self.confirmed else ""
            self.mark_list.insert("end", f"{i}　{kind}" + (f"　·　{place}" if place else ""))
        self.listbox.delete(0, "end")
        for i, field in enumerate(self.fields, 1):
            hits = sum(field.name in owners for owners in self.result.assignments) if self.confirmed else 0
            count = f"　·　{hits} 處印跡" if hits else ""
            self.listbox.insert("end", f"欄 {i}　{field.name or '待填號次或姓名'}{count}")
        if self.incomplete_scan:
            self.state.set("需複核")
            self.metrics.set("")
            self.reason.set("請重新掃描，讓每位候選人的完整欄位都入鏡。")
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
        else:
            self.state.set("待核對欄位")
            self.metrics.set("")
            if self.zones is not None:
                self.reason.set("已帶入版型名單。請逐欄核對票面號次及姓名；順序不同可按「填名單」更正，再確認判讀。")
            elif self.reused:
                self.reason.set("已帶入上張同尺寸選票的欄位與名單。請確認框線與姓名對齊新票，版型不同可按「找欄」。")
            else:
                self.reason.set("請檢查圖上欄位，填入票面名單後按「確認欄位並判讀」。可拖曳補畫遺漏欄位。")
        self.confirm_button.configure(text="編輯候選人欄位" if self.confirmed else "確認欄位並判讀",
                                      state="disabled" if self.incomplete_scan else "normal")
        self.hint.set("點選右側章型清單可定位印跡。紅框為疑似私章。" if self.confirmed else "拖曳可新增候選人欄位，章型比對可直接查看。")
        known = sum(m.kind == "圈選章" for m in self.marks)
        suspect = sum(m.kind in PRIVATE_SEALS for m in self.marks)
        summary = f"圖樣相符 {known}　疑似私章 {suspect}　其餘待查 {len(self.marks)-known-suspect}"
        self.mark_summary.set(summary + ("　已比對底圖" if self.using_blank else "") +
                              ("（顯示前 150 處）" if len(self.marks) > 150 else ""))
        self.status_label.configure(fg=COLORS.get(self.state.get(), MUTED))
        self.render()

    def focus_mark(self, _event):
        selection = self.mark_list.curselection()
        if not selection:
            return
        x0, y0, x1, y1 = self.marks[selection[0]].box
        x, y = (x0+x1+1)/2, (y0+y1+1)/2
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if not (0 <= self.ox+x*self.scale < cw and 0 <= self.oy+y*self.scale < ch):
            self.ox, self.oy = cw/2-x*self.scale, ch/2-y*self.scale
        self.render()

    def draw_annotations(self):
        for i, field in enumerate(self.fields, 1):
            self.draw_rect(field.box, "#607782", dashed=True)
            x, y = field.box[:2]
            self.canvas.create_text(self.ox + x*self.scale + 3, self.oy + y*self.scale + 2, text=f"欄 {i}",
                anchor="nw", fill="#385363", font=(self.font_family, 10, "bold"))
        selection = self.mark_list.curselection()
        indices = list(range(min(150, len(self.marks))))
        if selection and selection[0] >= 150:
            indices.append(selection[0])
        for idx in indices:
            m, owner = self.marks[idx], self.result.owners[idx]
            color = TEAL if m.kind == "圈選章" and (not self.confirmed or owner) else "#b36600"
            if m.kind in PRIVATE_SEALS:
                color = "#a43137"
            self.draw_rect(m.box, color)
            if len(self.marks) <= 15 or idx in selection:
                x = self.ox + m.box[0]*self.scale
                y = self.oy + m.box[1]*self.scale
                self.canvas.create_text(x, y, text=f"#{idx+1}", fill=color, anchor="sw", font=(self.font_family, 10, "bold"))
            if idx in selection:
                x0, y0, x1, y1 = m.box
                self.draw_rect((x0-4/self.scale, y0-4/self.scale, x1+4/self.scale, y1+4/self.scale), color, dashed=True)


def printed_lines_match(page, ref):
    # Verify fixed dark printing before subtracting reds at the same pixel coordinates.
    e = []
    for im in (page, ref):
        a = np.array(im.convert("RGB"))
        dark = (a.max(2) < 125).astype(np.uint8) * 255
        e.append(cv2.Canny(dark, 40, 100))
    kernel = np.ones((3, 3), np.uint8)
    for a, b in (e, e[::-1]):
        n = cv2.countNonZero(a)
        if n < 40 or cv2.countNonZero(a & cv2.dilate(b, kernel)) < n * .90:
            return False
    return True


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
