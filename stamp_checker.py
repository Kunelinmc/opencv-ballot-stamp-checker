from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk


SAMPLE = Path(__file__).with_name("example.png")
SAMPLE_BOX = (764, 421, 970, 617)
FONT = "Microsoft JhengHei UI"
TEXT, MUTED, PAPER = "#172b32", "#52656b", "#ffffff"
TEAL, BLUE, BOARD = "#007568", "#2459e0", "#e4eae9"
STATE_COLORS = {"框內": TEAL, "越界": "#a33629", "需複核": "#865c07"}


@dataclass
class Inspection:
    state: str
    reason: str
    total: int
    gap: int | None
    outside: int
    overlay: Image.Image | None


def inspect_image(image, box, scope=None, tolerance=2):
    """Analyse original RGB pixels. Both rectangles include their end pixels."""
    sx, sy, ex, ey = scope or (0, 0, image.width - 1, image.height - 1)
    crop = image.crop((sx, sy, ex + 1, ey + 1))
    hsv = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2HSV)
    ink = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 60, 40), (10, 255, 255)),
        cv2.inRange(hsv, (170, 60, 40), (179, 255, 255)),
    )
    total = cv2.countNonZero(ink)
    if total < 80:
        return Inspection("印泥不足", "偵測到的紅色像素少於 80 個。請確認印色及搜尋範圍。", total, None, 0, None)

    left, top, right, bottom = box
    x, y, w, h = cv2.boundingRect(ink)
    gap = min(sx + x - left, sy + y - top,
              right - (sx + x + w - 1), bottom - (sy + y + h - 1))
    outside = ink.copy()
    x0, y0 = max(left, sx), max(top, sy)
    x1, y1 = min(right, ex), min(bottom, ey)
    if x0 <= x1 and y0 <= y1:
        outside[y0 - sy:y1 - sy + 1, x0 - sx:x1 - sx + 1] = 0
    count = cv2.countNonZero(outside)

    if x == 0 or y == 0 or x + w == crop.width or y + h == crop.height:
        state, reason = "需複核", "印泥碰到影像或搜尋範圍邊緣。請確認整枚章印都在畫面中。"
    elif gap < -tolerance:
        state, reason = "越界", f"印泥最遠超出蓋章區 {-gap} 像素，超過目前容差。"
    elif gap <= tolerance:
        state, reason = "需複核", "印泥落在框線的容差範圍內，請放大確認。"
    else:
        state, reason = "框內", f"全部偵測到的印泥都在框內，最近距離為 {gap} 像素。"
    return Inspection(state, reason, total, gap, count, Image.fromarray(outside) if count else None)


class StampWindow:
    title = "印章位置檢查"

    def __init__(self, root):
        self.root = root
        root.title(self.title)
        root.geometry(f"{min(1170, root.winfo_screenwidth() - 45)}x{min(760, root.winfo_screenheight() - 90)}")
        root.minsize(760, 560)
        root.configure(bg=PAPER)
        self.image = self.marked = self.photo = None
        self.box = self.scope = self.start = self.draft = self.pan = None
        self.result = None
        self.mode = "box"
        self.ox, self.oy, self.scale = 0, 0, 1.0
        self.tolerance = tk.StringVar(value="2")
        self.state = tk.StringVar()
        self.reason = tk.StringVar()
        self.metrics = tk.StringVar()
        self.hint = tk.StringVar()

        header = tk.Frame(root, bg=PAPER, padx=20, pady=12)
        header.pack(fill="x")
        tk.Label(header, text=self.title, font=(FONT, 19, "bold"), fg=TEXT, bg=PAPER).pack(side="left")
        self.button(header, "開啟影像…", self.open_file, primary=True).pack(side="right")
        self.button(header, "載入範例", self.load_sample).pack(side="right", padx=8)
        self.header_controls(header)
        tk.Frame(root, bg="#cad6d3", height=1).pack(fill="x")

        # Pack the bottom bar first so it stays visible in a smaller window.
        footer = tk.Frame(root, bg="#f2f6f5", padx=14, pady=6)
        footer.pack(side="bottom", fill="x")
        tk.Label(footer, textvariable=self.hint, bg="#f2f6f5", fg=TEXT, font=(FONT, 10)).pack(side="left")
        tk.Label(footer, text="滾輪縮放  ·  右鍵拖曳平移", bg="#f2f6f5", fg=MUTED, font=(FONT, 10)).pack(side="right")
        content = tk.Frame(root, bg=PAPER)
        content.pack(fill="both", expand=True)
        sidebar = tk.Frame(content, bg=PAPER, padx=17, pady=13, width=self.sidebar_width)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)
        self.canvas = tk.Canvas(content, bg=BOARD, cursor="crosshair", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.build_controls(sidebar)
        self.canvas.bind("<Configure>", lambda _: self.fit())
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<ButtonPress-3>", lambda e: setattr(self, "pan", (e.x, e.y)))
        self.canvas.bind("<B3-Motion>", self.move_view)
        self.canvas.bind("<ButtonRelease-3>", lambda _: setattr(self, "pan", None))
        root.bind("<Control-o>", lambda _: self.open_file())
        self.load_sample()

    sidebar_width = 268

    def header_controls(self, header):
        def open_ballot():
            from ballot_window import BallotWindow
            BallotWindow(tk.Toplevel(self.root))
        self.button(header, "選票圈選辨識", open_ballot).pack(side="right", padx=4)

    def build_controls(self, sidebar):
        self.label(sidebar, "檢查結果", 10, MUTED)
        self.status_label = self.label(sidebar, self.state, 24, TEXT, bold=True)
        self.label(sidebar, self.reason, 10, TEXT, wrap=225)
        self.label(sidebar, self.metrics, 10, MUTED, pady=7)
        tk.Frame(sidebar, bg="#d5dfdd", height=1).pack(fill="x", pady=7)
        self.label(sidebar, "判定設定", 12, TEXT, bold=True, pady=4)
        row = tk.Frame(sidebar, bg=PAPER)
        row.pack(fill="x", pady=(0, 6))
        tk.Label(row, text="框線容差（像素）", bg=PAPER, fg=TEXT, font=(FONT, 10)).pack(side="left")
        select = ttk.Combobox(row, width=4, state="readonly", values=(0, 1, 2, 3, 5, 10), textvariable=self.tolerance)
        select.pack(side="right")
        select.bind("<<ComboboxSelected>>", lambda _: self.assess())
        self.box_button = self.button(sidebar, "畫蓋章區", lambda: self.set_mode("box"))
        self.box_button.pack(fill="x", pady=2)
        self.scope_button = self.button(sidebar, "限定印章搜尋範圍", lambda: self.set_mode("scope"))
        self.scope_button.pack(fill="x", pady=2)
        self.reset_scope = self.button(sidebar, "恢復搜尋全圖", self.clear_scope)
        self.reset_scope.pack(fill="x", pady=2)
        self.label(sidebar, "同頁有其他紅字或印章時，可框住整枚目標章印，縮小搜尋範圍。", 10, MUTED, wrap=225, pady=4)
        tk.Frame(sidebar, bg="#d5dfdd", height=1).pack(fill="x", pady=6)
        self.label(sidebar, "綠框  蓋章區", 10, TEAL)
        self.label(sidebar, "藍色  越界印泥", 10, BLUE)
        self.label(sidebar, "虛線  自訂搜尋範圍", 10, MUTED)

    @staticmethod
    def label(parent, value, size, fg, bold=False, wrap=0, pady=0):
        opts = {"textvariable": value} if isinstance(value, tk.Variable) else {"text": value}
        widget = tk.Label(parent, **opts, anchor="w", justify="left", bg=PAPER, fg=fg,
                          wraplength=wrap, font=(FONT, size, "bold" if bold else "normal"))
        widget.pack(fill="x", pady=pady)
        return widget

    @staticmethod
    def button(parent, text, command, primary=False):
        return tk.Button(parent, text=text, command=command, font=(FONT, 10, "bold"),
                         relief="flat", borderwidth=0, cursor="hand2", padx=12, pady=5,
                         bg=TEAL if primary else "#edf3f1", fg="white" if primary else TEXT,
                         activebackground="#cfe3de", activeforeground=TEXT)

    def open_file(self):
        path = filedialog.askopenfilename(parent=self.root, title="選擇表單影像",
            filetypes=[("表單影像", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("所有檔案", "*.*")])
        if path:
            self.load(Path(path))

    def load_sample(self):
        self.load(SAMPLE, SAMPLE_BOX)

    def load(self, path, box=None):
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGBA")
                paper = Image.new("RGB", image.size, "white")
                paper.paste(image, mask=image.getchannel("A"))
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            messagebox.showerror("無法開啟影像", str(err), parent=self.root)
            return
        self.install_image(path, paper, box)

    def install_image(self, path, paper, box=None):
        self.image, self.box, self.scope = paper, box, None
        self.start = self.draft = self.pan = None
        self.root.title(f"{path.name}  ·  {self.title}")
        self.set_mode("box")
        self.fit(redraw=False)
        self.assess()

    def set_mode(self, mode):
        self.mode = mode
        self.start = self.draft = None
        self.box_button.configure(bg="#cde8e1" if mode == "box" else "#edf3f1")
        self.scope_button.configure(bg="#cde8e1" if mode == "scope" else "#edf3f1")
        self.hint.set("沿蓋章欄的內緣拖曳，設定蓋章區。" if mode == "box"
                      else "拖曳框住整枚章印，四周留白，包含越界部分。")

    def clear_scope(self):
        self.scope = None
        self.set_mode("box")
        self.assess()

    def assess(self):
        self.reset_scope.configure(state="normal" if self.scope else "disabled")
        self.marked = self.image
        self.result = None
        if self.box is None:
            self.state.set("待框選")
            self.reason.set("在影像上沿著允許蓋章的矩形區域拖曳，放開後即會判定。")
            self.metrics.set("")
        else:
            r = self.result = inspect_image(self.image, self.box, self.scope, int(self.tolerance.get()))
            self.state.set(r.state)
            self.reason.set(r.reason)
            self.metrics.set(f"偵測印泥　{r.total:,} 像素" if r.gap is None else
                             f"框外印泥　{r.outside:,} / {r.total:,} 像素\n框外占比　{r.outside / r.total:.1%}")
            if r.overlay is not None:
                self.marked = self.image.copy()
                origin = self.scope[:2] if self.scope else (0, 0)
                self.marked.paste(BLUE, (*origin, origin[0] + r.overlay.width, origin[1] + r.overlay.height), r.overlay)
        self.status_label.configure(fg=STATE_COLORS.get(self.state.get(), MUTED))
        self.render()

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
            self.draw_rect(self.draft, TEAL if self.mode == "box" else MUTED, dashed=True, tag="draft")

    def draw_annotations(self):
        if self.scope:
            self.draw_rect(self.scope, MUTED, dashed=True)
        if self.box:
            self.draw_rect(self.box, TEAL)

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
        self.start = self.point(event)

    def drag(self, event):
        if self.start is None:
            return
        x0, y0 = self.start
        x1, y1 = self.point(event, clamp=True)
        self.draft = min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
        self.canvas.delete("draft")
        self.draw_rect(self.draft, TEAL if self.mode == "box" else MUTED, dashed=True, tag="draft")

    def finish(self, event):
        if self.start is None:
            return
        self.drag(event)
        x0, y0, x1, y1 = self.draft
        rect = self.draft
        self.start = self.draft = None
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            self.commit_rect(rect)
        self.assess()

    def commit_rect(self, rect):
        if self.mode == "box":
            self.box = rect
        else:
            self.scope = rect

    def wheel(self, event):
        if self.start is not None or not event.delta:
            return
        old = self.scale
        self.scale = min(max(3, self.fit_scale), max(self.fit_scale, old * (1.35 if event.delta > 0 else 1 / 1.35)))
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


if __name__ == "__main__":
    root = tk.Tk()
    StampWindow(root)
    root.mainloop()
