import gc
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
SAMPLES = ASSETS / "samples"
SAMPLE = ASSETS / "ballot-blank.png"
LAYOUT = ASSETS / "ballot-layout.json"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

NAMES = ("1 林甲辰", "2 陳乙安", "3 吳丙禾")
CASES = ("單人單印", "同一人兩印", "兩人各一印", "跨越分隔線", "疑似折疊反印", "完全空白",
         "只有姓名私章", "圈選章加蓋私章")


def new_test_root():
    # Dialog mocks retain parent windows in call history. Collect the previous
    # test's destroyed interpreter on the Tk thread before starting another.
    gc.collect()
    import tkinter as tk
    return tk.Tk()


def wait_for_tk(widget, condition, timeout=20):
    deadline = monotonic() + timeout
    while not condition():
        if monotonic() >= deadline:
            raise AssertionError("Timed out waiting for the Tk event loop")
        widget.update()
        sleep(0.005)


def wait_for_ballot(panel):
    wait_for_tk(panel, lambda: not panel.loading_label.winfo_manager())


def example(case):
    with Image.open(SAMPLE) as src:
        pixels = np.array(src.convert("RGB"))
    stamps = {
        CASES[0]: [(670, 152, False)],
        CASES[1]: [(670, 152, False), (730, 625, False)],
        CASES[2]: [(542, 152, False), (857, 152, False)],
        CASES[3]: [(621, 152, False)],
        CASES[4]: [(542, 152, True), (857, 152, False)],
        CASES[5]: [],
        CASES[6]: [],
        CASES[7]: [(670, 152, False)],
    }
    for x, y, mirror in stamps[case]:
        ink = (225, 135, 135) if mirror else (183, 28, 42)
        cv2.circle(pixels, (x, y), 32, ink, 4, cv2.LINE_AA)
        cv2.line(pixels, (x-29, y-13), (x+29, y+13), ink, 4, cv2.LINE_AA)
        tip = (x+26, y-19) if mirror else (x-5, y-32)
        cv2.line(pixels, (x, y), tip, ink, 4, cv2.LINE_AA)
    page = Image.fromarray(pixels)
    if case in CASES[6:]:
        with Image.open(FIXTURES / "sample-private-seal.png") as seal:
            page.paste("#ad2534", (710, 107), seal)
    return page


def photograph(image, quad, size):
    """Simulate an angled photo: warp the page onto ``quad`` inside a larger canvas."""
    w, h = image.size
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    matrix = cv2.getPerspectiveTransform(src, np.float32(quad))
    out = cv2.warpPerspective(np.asarray(image), matrix, size, borderValue=(200, 196, 188))
    return Image.fromarray(out), matrix
