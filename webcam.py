"""Local webcam preview and single-frame capture for Tk."""
from collections import deque
from threading import Event, Lock, Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk


# A slow driver can still be closing when the user reopens the preview.
_camera_lock = Lock()
MAX_FRAME_AGE_SECONDS = 1.0


def _read_camera(stopped, updates):
    with _camera_lock:
        if stopped.is_set():
            return
        camera = None
        try:
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                updates.append("無法開啟相機。請確認 Webcam 已連接、允許相機存取，並關閉占用相機的程式。")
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
                    updates.append("無法讀取相機畫面。請確認連線後重新開啟 Webcam。")
                    return
                warmup_retries = 0
                updates.append((monotonic(), frame))
                stopped.wait(0.03)
        except (cv2.error, OSError):
            updates.append("無法取得相機畫面。請確認相機連線與存取權限，再重新開啟 Webcam。")
        finally:
            if camera is not None:
                camera.release()


class WebcamDialog(tk.Toplevel):
    def __init__(self, parent, on_capture):
        super().__init__(parent)
        self.title("Webcam 拍攝")
        self.transient(parent.winfo_toplevel())
        width = min(820, self.winfo_screenwidth() - 40)
        height = min(550, self.winfo_screenheight() - 90)
        self.geometry(f"{width}x{height}")
        self.on_capture = on_capture
        self.frame = None
        self.frame_read_at = 0.0
        self.photo = None
        self.stopped = Event()
        self.updates = deque(maxlen=1)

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
        self.shutter.focus_set()
        Thread(target=_read_camera, args=(self.stopped, self.updates), daemon=True).start()
        self.timer = self.after(30, self.refresh)

    def clear_preview(self, message):
        self.frame = self.photo = None
        self.preview.configure(image="", text=message)
        self.shutter.configure(state="disabled")

    def expire_stale_frame(self):
        if self.frame is not None and monotonic() - self.frame_read_at >= MAX_FRAME_AGE_SECONDS:
            self.clear_preview("相機畫面已停格，正在等待新畫面。")

    def refresh(self):
        self.timer = None
        if self.updates:
            update = self.updates.popleft()
            if isinstance(update, str):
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
        self.timer = self.after(40, self.refresh)

    def capture(self):
        self.expire_stale_frame()
        if self.frame is not None:
            image = self.frame
            self.destroy()
            self.on_capture(image)

    def destroy(self):
        self.stopped.set()
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        self.frame = self.photo = None
        self.updates = None
        super().destroy()
