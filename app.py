from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk
import webbrowser

from ballot_canvas import BallotCanvas
from ballot_service import (
    Progress,
    can_compare_blank,
    compare_blank,
    polar_details,
    prepare_ballot,
    review_ballot,
)
from layout import load_layout
from models import PreparedBallot, ReviewSummary, VoteStatus
from webcam import WebcamDialog


TEXT, MUTED, PAPER = "#172b32", "#52656b", "#ffffff"
TEAL = "#007568"

ASSETS = Path(__file__).resolve().parent / "assets"
GUIDE = "https://info.cec.gov.tw/vote2026/static/file/fb2c5ff658f6446b84b6b9479dd69da3.pdf"
COLORS = {
    VoteStatus.VALID.value: TEAL,
    VoteStatus.INVALID.value: "#a33629",
    VoteStatus.REVIEW.value: "#855805",
    VoteStatus.RETAKE.value: "#a33629",
}


def run_image_job(work, results):
    # Only the Tk thread owns widgets and completion callbacks.
    started = perf_counter()
    try:
        result = work(report=results.put)
    except Exception as error:
        result = error.with_traceback(None)
    results.put((result, perf_counter() - started))


class _JobRunner:
    """Runs one background job at a time on a daemon thread, keeping only the newest queued job."""

    def __init__(self, widget: tk.Widget, *, on_progress, on_done):
        self._widget = widget
        self._on_progress = on_progress
        self._on_done = on_done
        self._results = SimpleQueue()
        self._timer = None
        self._next_job = None

    @property
    def busy(self) -> bool:
        return self._timer is not None

    def submit(self, work, apply, error_title):
        job = (work, apply, error_title)
        if self._timer is None:
            self._start(*job)
        else:
            # Keep only the newest request while the current OpenCV call finishes.
            self._next_job = job

    def _start(self, work, apply, error_title):
        Thread(target=run_image_job, args=(work, self._results), daemon=True).start()
        self._timer = self._widget.after(25, self._poll, apply, error_title)

    def _poll(self, apply, error_title):
        try:
            while True:
                event = self._results.get_nowait()
                if not isinstance(event, Progress):
                    result, elapsed_seconds = event
                    break
                if self._next_job is None:
                    self._on_progress(event)
        except Empty:
            self._timer = self._widget.after(25, self._poll, apply, error_title)
            return
        self._timer = None
        if self._next_job:
            job, self._next_job = self._next_job, None
            self._start(*job)
            return
        self._on_done(result, elapsed_seconds, apply, error_title)

    def cancel(self):
        if self._timer is not None:
            self._widget.after_cancel(self._timer)
            self._timer = None
        self._next_job = None


class BallotPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PAPER)
        self.root = self.winfo_toplevel()
        self.font_family = tkfont.nametofont("TkDefaultFont", root=self).actual("family")
        self.fields = []
        self.marks = []
        self.active_layout = None
        try:
            self.layout = load_layout(ASSETS / "ballot-layout-v2.json")
        except (ValueError, OSError, KeyError) as error:
            self.layout = None
            print(f"無法載入預設分區設定：{error}")
        self.document_name = tk.StringVar(self, value="請開啟選票影像")
        self.source_image = self.image = None
        self.retake = None
        self.webcam = None
        self._jobs = _JobRunner(self, on_progress=self._show_progress, on_done=self._finish_job)
        self.show_annotations = tk.BooleanVar(self, value=False)
        self.result = None
        self.state = tk.StringVar()
        self.reason = tk.StringVar()
        self.metrics = tk.StringVar()

        header = tk.Frame(self, bg=PAPER, padx=20, pady=12)
        header.pack(fill="x")
        self.button(header, "開啟影像…", self.open_file, primary=True).pack(side="right")
        self.webcam_button = self.button(header, "Webcam 拍攝…", self.open_webcam)
        self.webcam_button.pack(side="right", padx=(8, 0))
        self.blank_button = self.button(header, "比對空白票樣…", self.choose_blank)
        self.blank_button.configure(state="disabled")
        self.blank_button.pack(side="right", padx=4)
        self.button(header, "載入分區遮罩…", self.choose_layout).pack(side="right", padx=4)
        self.document_label = tk.Label(header, textvariable=self.document_name, anchor="w",
                                       font=(self.font_family, 16, "bold"), fg=TEXT, bg=PAPER)
        self.document_label.pack(side="left", fill="x", expand=True)
        tk.Frame(self, bg="#cad6d3", height=1).pack(fill="x")

        self.loading_view = tk.Frame(self, bg=PAPER)
        self.loading_label = tk.Label(self.loading_view, bg=PAPER, fg=TEAL, wraplength=620,
                                      font=(self.font_family, 16, "bold"))
        self.loading_label.pack()
        self.progress_bar = ttk.Progressbar(self.loading_view, length=360, mode="determinate")
        self.progress_bar.pack(pady=(16, 8))
        self.progress_label = tk.Label(self.loading_view, bg=PAPER, fg=MUTED, font=(self.font_family, 11))
        self.progress_label.pack()
        self.review = tk.Frame(self, bg=PAPER)
        self.review.pack(fill="both", expand=True)

        # Pack the bottom bar first so it stays visible in a smaller window.
        footer = tk.Frame(self.review, bg="#f2f6f5", padx=14, pady=6)
        footer.pack(side="bottom", fill="x")
        tk.Checkbutton(footer, text="顯示辨識框", variable=self.show_annotations, command=self.render,
                       bg="#f2f6f5", fg=TEXT).pack(side="left", padx=(0, 10))
        tk.Label(footer, text="點選右側章型清單可定位印跡。紅框為疑似私章。", bg="#f2f6f5", fg=TEXT,
                 font=(self.font_family, 10)).pack(side="left")
        tk.Label(footer, text="滾輪縮放  ·  右鍵拖曳平移", bg="#f2f6f5", fg=MUTED,
                 font=(self.font_family, 10)).pack(side="right")

        content = tk.Frame(self.review, bg=PAPER)
        content.pack(fill="both", expand=True)
        sidebar = tk.Frame(content, bg=PAPER, padx=8, pady=13, width=345)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)
        self.canvas = BallotCanvas(content, font_family=self.font_family, show_annotations=self.show_annotations)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.build_sidebar(sidebar)

    @property
    def photo(self):
        return self.canvas.photo

    @property
    def scale(self):
        return self.canvas.scale

    @scale.setter
    def scale(self, value):
        self.canvas.scale = value

    @property
    def ox(self):
        return self.canvas.ox

    @ox.setter
    def ox(self, value):
        self.canvas.ox = value

    @property
    def oy(self):
        return self.canvas.oy

    @oy.setter
    def oy(self, value):
        self.canvas.oy = value

    def fit(self, redraw=True):
        self.canvas.fit(redraw=redraw)

    def render(self):
        self.canvas.set_selection(self.mark_list.curselection())
        self.canvas.render()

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
        previous = self.webcam.preferred_camera if self.webcam is not None else None
        self.webcam = WebcamDialog(self, lambda image: self.install_image("Webcam 拍攝", image), previous)

    def load(self, path):
        self.install_image(path)

    def build_sidebar(self, sidebar):
        body = tk.Frame(sidebar, bg=PAPER)
        body.pack(fill="both", expand=True)
        view = self.sidebar_view = tk.Canvas(body, bg=PAPER, highlightthickness=0)
        scroll = ttk.Scrollbar(body, orient="vertical", command=view.yview)
        view.pack(fill="both", expand=True)
        controls = tk.Frame(view, bg=PAPER)
        window = view.create_window(0, 0, anchor="nw", window=controls)

        def update_scroll(first, last):
            scroll.set(first, last)
            if float(first) == 0 and float(last) == 1:
                scroll.pack_forget()
            elif not scroll.winfo_manager():
                scroll.pack(side="right", fill="y", before=view)

        view.configure(yscrollcommand=update_scroll)
        view.bind("<Configure>", lambda e: view.itemconfigure(window, width=e.width))
        controls.bind("<Configure>", lambda _: view.configure(scrollregion=view.bbox(window)))
        self.build_controls(controls)

        # The two listboxes keep their own wheel bindings.
        def scroll_details(event):
            up = event.num == 4 or event.delta > 0
            view.yview_scroll(-1 if up else 1, "units")

        x11 = self.tk.call("tk", "windowingsystem") == "x11"
        for widget in (view, controls, *controls.winfo_children()):
            widget.bind("<MouseWheel>", scroll_details)
            if x11:
                widget.bind("<Button-4>", scroll_details)
                widget.bind("<Button-5>", scroll_details)

    def build_controls(self, parent):
        heading = tk.Frame(parent, bg=PAPER)
        heading.pack(fill="x")
        self.elapsed = tk.StringVar(self)
        tk.Label(heading, textvariable=self.elapsed, bg=PAPER, fg=MUTED,
                 font=(self.font_family, 9)).pack(side="right")
        self.label(heading, "圈選位置初判", 10, MUTED)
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
        self.polar_label = self.label(parent, "", 9, MUTED, wrap=305)
        self.polar_label.pack_forget()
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
        ttk.Separator(parent).pack(fill="x", pady=7)
        self.label(parent, "圖樣相符只表示外觀吻合。工具是否由選委會製備及選票效力，仍須由選務人員核實。",
                   9, MUTED, wrap=303, pady=4)
        link = tk.Button(parent, text="查看中選會有效票與無效票圖例 ↗", command=lambda: webbrowser.open(GUIDE),
                         bg=PAPER, fg=TEAL, relief="flat", cursor="hand2", anchor="w", font=(self.font_family, 9))
        link.pack(fill="x")

    def install_image(self, path, paper=None):
        self._submit_job(f"正在處理 {Path(path).name}…", "無法開啟影像",
                         partial(prepare_ballot, path if paper is None else paper, self.layout),
                         partial(self._show_ballot, path))

    def _submit_job(self, message, error_title, work, apply):
        # Keep the last completed review intact in case the new request fails.
        self.document_label.pack_forget()
        self.review.pack_forget()
        self.webcam_button.configure(text="Webcam 拍攝…")
        self.loading_label.configure(text=message)
        self.progress_bar.configure(value=0)
        self.progress_label.configure(text="等待上一筆處理完成…" if self._jobs.busy else "準備中…")
        self.loading_view.pack(expand=True)
        self.blank_button.configure(state="disabled")
        self._jobs.submit(work, apply, error_title)

    def _show_progress(self, progress: Progress):
        # The current step is still running. Count only completed steps.
        self.progress_bar.configure(maximum=progress.total, value=progress.step - 1)
        self.progress_label.configure(text=f"步驟 {progress.step} / {progress.total}　{progress.label}")

    def _finish_job(self, result, elapsed_seconds, apply, error_title):
        if not isinstance(result, Exception):
            apply(result)
            self.elapsed.set(f"本次辨識耗時：{elapsed_seconds:.2f} 秒")
        self.loading_view.pack_forget()
        self.document_label.pack(side="left", fill="x", expand=True)
        self.review.pack(fill="both", expand=True)
        self.webcam_button.configure(text="Webcam 重拍…" if self.retake else "Webcam 拍攝…")
        manual_blank = can_compare_blank(self.image, self.active_layout, self.retake)
        self.blank_button.configure(state="normal" if manual_blank else "disabled")
        if isinstance(result, Exception):
            message = str(result)
            if self.source_image is not None:
                message += f"\n\n已恢復先前的判讀畫面（{self.document_name.get()}）。"
            messagebox.showerror(error_title, message, parent=self.root)

    def destroy(self):
        self._jobs.cancel()
        super().destroy()
        # Widgets point back to their parents. Release our references on the
        # Tk thread so cyclic GC in a later image worker cannot finalize Tcl.
        for name, widget in list(vars(self).items()):
            if isinstance(widget, tk.BaseWidget) and widget is not self.master and widget is not self.root:
                setattr(self, name, None)

    def _show_ballot(self, path, ballot: PreparedBallot):
        self.source_image, self.image = ballot.source, ballot.image
        self.active_layout = ballot.layout
        self.retake = ballot.retake
        self.fields, self.marks = ballot.fields, ballot.marks
        self.align_note.set(ballot.note)
        self.align_label.configure(fg="#a33629" if self.retake else MUTED)
        self.document_name.set(Path(path).name)
        self.canvas.set_document(ballot.source, ballot.matrix, ballot.offsets)
        self._show_review(ballot.summary)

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
        if self._jobs.busy or not can_compare_blank(self.image, self.active_layout, self.retake):
            return
        path = filedialog.askopenfilename(parent=self.root, title="選擇同版、同尺寸且已對齊的完整空白票樣",
            filetypes=[("空白票樣", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")])
        if not path:
            return
        self._submit_job(f"正在比對 {Path(path).name}…", "無法比對空白票樣",
                         partial(compare_blank, path, self.image, None if self.retake else self.fields),
                         self._show_blank_comparison)

    def _show_blank_comparison(self, comparison):
        self.marks, matches_blank, self.fields = comparison
        self.retake = None
        summary = review_ballot(
            self.marks, self.fields, active_layout=None, using_blank=True,
            matches_blank=matches_blank, retake=None,
        )
        self._show_review(summary)

    def _show_review(self, summary: ReviewSummary):
        self.result = summary.reading
        self.sidebar_view.yview_moveto(0)
        self.polar_label.pack_forget()
        self.mark_list.delete(0, "end")
        for item in summary.mark_items:
            self.mark_list.insert("end", item)
        self.listbox.delete(0, "end")
        for item in summary.field_items:
            self.listbox.insert("end", item)
        self.state.set(summary.state)
        self.metrics.set(summary.metrics)
        self.reason.set(summary.reason)
        self.mark_summary.set(summary.mark_summary)
        self.status_label.configure(fg=COLORS.get(self.state.get(), MUTED))
        self.canvas.set_annotations(
            fields=self.fields,
            marks=self.marks,
            owners=self.result.owners,
            active_layout=self.active_layout,
            selected=self.mark_list.curselection(),
        )
        self.canvas.render()

    def focus_mark(self, _event):
        selection = self.mark_list.curselection()
        self.polar_label.pack_forget()
        if not selection:
            return
        mark = self.marks[selection[0]]
        detail = polar_details(mark)
        if detail:
            self.polar_label.configure(text=detail)
            self.polar_label.pack(after=self.mark_list.master, fill="x")
        self.canvas.focus_box(mark.box)
        self.show_annotations.set(True)
        self.render()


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
