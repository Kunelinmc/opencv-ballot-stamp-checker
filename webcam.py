"""Local webcam preview and single-frame capture for Tk."""
from collections import deque
from dataclasses import dataclass
import sys
from threading import Condition, Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk


# Only wait for a previous reader of the same device to release its handle.
_camera_available = Condition()
_busy_cameras = set()
MAX_FRAME_AGE_SECONDS = 1.0
REOPEN_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True)
class _Camera:
    index: int
    name: str = ""
    path: str = ""
    backend: int = cv2.CAP_ANY

    @property
    def label(self):
        return f"{self.index}  {self.name}" if self.name else f"相機 {self.index}"

    def matches(self, other):
        if self.path and other.path:
            return self.path == other.path
        return self.index == other.index


def _camera_choices():
    # Enumerate one backend so a physical camera only appears once.
    backend = {"win32": cv2.CAP_DSHOW, "darwin": cv2.CAP_AVFOUNDATION}.get(sys.platform, cv2.CAP_V4L2)
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        devices = sorted(enumerate_cameras(backend), key=lambda device: device.index)
        if devices:
            return [_Camera(d.index, d.name, d.path, d.backend) for d in devices]
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        pass
    # Offer indices without opening every device to probe it.
    return [_Camera(i) for i in range(10)]


def _resolve_camera(choices, preferred):
    """Return the active camera and the preference to keep for the next refresh."""
    if preferred is None:
        return choices[0], choices[0]
    if preferred.path:
        for camera in choices:
            if camera.path == preferred.path:
                return camera, camera
    for camera in choices:
        if camera.matches(preferred):
            # Keep a known path when enumeration temporarily falls back to indices.
            return camera, preferred if preferred.path else camera
    return choices[0], preferred


def _read_camera(stopped, updates, selected, discovery):
    if discovery is not None:
        choices = _camera_choices()
        selected, preferred = _resolve_camera(choices, selected)
        discovery.append((choices, selected, preferred))

    def available():
        return stopped.is_set() or not any(selected.matches(c) for c in _busy_cameras)

    with _camera_available:
        ready = _camera_available.wait_for(available, timeout=REOPEN_TIMEOUT_SECONDS)
        if stopped.is_set():
            return
        if not ready:
            updates.append("相機尚未釋放。請選擇其他相機，或稍後按「重新整理」。")
            return
        _busy_cameras.add(selected)
    try:
        _stream_camera(stopped, updates, selected)
    finally:
        with _camera_available:
            _busy_cameras.remove(selected)
            _camera_available.notify_all()


def _stream_camera(stopped, updates, selected):
    camera = None
    try:
        camera = cv2.VideoCapture(selected.index, selected.backend)
        if not camera.isOpened():
            updates.append("無法開啟相機。請選擇其他相機，或確認連線、存取權限及相機是否被占用。")
            return
        if stopped.is_set():
            return
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        warmup_retries = 10
        while not stopped.is_set():
            ok, frame = camera.read()
            if not ok or frame is None or not frame.size:
                if warmup_retries:
                    warmup_retries -= 1
                    stopped.wait(0.1)
                    continue
                updates.append("無法讀取相機畫面。請選擇其他相機，或確認連線後按「重新整理」。")
                return
            warmup_retries = 0
            updates.append((monotonic(), frame))
            stopped.wait(0.03)
    except (cv2.error, OSError):
        updates.append("無法取得相機畫面。請確認相機連線與存取權限後按「重新整理」。")
    finally:
        if camera is not None:
            camera.release()


class WebcamDialog(tk.Toplevel):
    def __init__(self, parent, on_capture, previous=None):
        super().__init__(parent)
        self.title("Webcam 拍攝")
        self.transient(parent.winfo_toplevel())
        width = min(820, self.winfo_screenwidth() - 40)
        height = min(600, self.winfo_screenheight() - 90)
        self.geometry(f"{width}x{height}")
        self.on_capture = on_capture
        self.frame = None
        self.frame_read_at = 0.0
        self.photo = None
        self.preferred_camera = previous
        self.stopped = self.timer = None

        sources = ttk.Frame(self, padding=8)
        sources.pack(fill="x")
        self.reload = ttk.Button(sources, text="重新整理", command=self.reload_cameras)
        self.reload.pack(side="right")
        self.source_label = ttk.Label(sources, text="相機")
        self.source_label.pack(side="left")
        self.selector = ttk.Combobox(sources, state="disabled")
        self.selector.pack(side="left", fill="x", expand=True, padx=8)
        self.selector.bind("<<ComboboxSelected>>", self.select_camera)

        controls = ttk.Frame(self, padding=8)
        controls.pack(side="bottom", fill="x")
        self.shutter = ttk.Button(controls, text="拍攝並辨識", command=self.capture, state="disabled")
        self.shutter.pack(side="right")
        ttk.Button(controls, text="取消", command=self.destroy).pack(side="right", padx=8)
        ttk.Label(controls, text="請將整張選票放入畫面，待印章清晰後拍攝。").pack(side="left")
        self.preview = tk.Label(self, bg="#172b32", fg="white", text="正在開啟相機…", wraplength=420)
        self.preview.pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda _: self.destroy())
        self.grab_set()
        self.reload_cameras()

    def reload_cameras(self):
        self.reload.configure(state="disabled")
        self.selector.configure(state="disabled")
        self.selector.set("正在尋找相機…")
        self.start_camera(discover=True)

    def select_camera(self, event):
        self.preferred_camera = self.cameras[self.selector.current()]
        self.start_camera()

    def start_camera(self, discover=False):
        self.stop_camera()
        self.clear_preview("正在開啟相機…")
        self.stopped = Event()
        # Keep device discovery separate so the first frame cannot overwrite it.
        self.discovery = deque() if discover else None
        self.updates = deque(maxlen=1)
        args = (self.stopped, self.updates, self.preferred_camera, self.discovery)
        Thread(target=_read_camera, args=args, daemon=True).start()
        self.timer = self.after(30, self.refresh)

    def stop_camera(self):
        if self.stopped is not None:
            self.stopped.set()
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None

    def clear_preview(self, message):
        self.frame = self.photo = None
        self.preview.configure(image="", text=message)
        self.shutter.configure(state="disabled")

    def expire_stale_frame(self):
        if self.frame is not None and monotonic() - self.frame_read_at >= MAX_FRAME_AGE_SECONDS:
            self.clear_preview("相機畫面已停格，正在等待新畫面。")

    def refresh(self):
        self.timer = self.after(40, self.refresh)
        if self.discovery is not None:
            if not self.discovery:
                return
            self.cameras, selected, self.preferred_camera = self.discovery.popleft()
            self.discovery = None
            manual = selected.backend == cv2.CAP_ANY
            self.source_label.configure(text="手動選擇編號" if manual else "相機")
            self.selector.configure(values=[c.label for c in self.cameras], state="readonly")
            self.selector.current(self.cameras.index(selected))
            self.reload.configure(state="normal")
            self.selector.focus_set()
        if self.updates:
            update = self.updates.popleft()
            if isinstance(update, str):
                self.stop_camera()
                self.clear_preview(update)
                return
            self.frame_read_at, frame = update
            self.frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            preview = self.frame.copy()
            preview.thumbnail((max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())))
            self.photo = ImageTk.PhotoImage(preview, master=self)
            self.preview.configure(image=self.photo, text="")
            self.shutter.configure(state="normal")
        self.expire_stale_frame()

    def capture(self):
        self.expire_stale_frame()
        if self.frame is not None:
            image = self.frame
            self.destroy()
            self.on_capture(image)

    def destroy(self):
        self.stop_camera()
        self.frame = self.photo = None
        self.updates = None
        super().destroy()
