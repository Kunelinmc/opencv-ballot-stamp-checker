import gc
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
SAMPLE = ASSETS / "ballot-blank.png"
LAYOUT = ASSETS / "ballot-layout.json"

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


def seal_mask(round_frame=False):
    mask = Image.new("L", (53, 91))
    draw = ImageDraw.Draw(mask)
    frame = draw.ellipse if round_frame else draw.rectangle
    frame((0, 0, 52, 90), outline=255, width=4)
    for y in (18, 51):
        draw.rectangle((15, y, 37, y + 21), outline=255, width=3)
        draw.line((15, y + 10, 37, y + 10), fill=255, width=3)
        draw.line((26, y, 26, y + 21), fill=255, width=3)
    return mask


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
        page.paste("#ad2534", (710, 107), seal_mask())
    return page


def glare_photo():
    pixels = np.array(example(CASES[2]))
    patch = pixels[84:222, 780:948]
    patch[:] = np.minimum(255, patch * .20 + 215)
    return photograph(Image.fromarray(pixels), [(70, 48), (992, 25), (1010, 660), (48, 637)], (1060, 710))[0]


def photograph(image, quad, size):
    """Simulate an angled photo: warp the page onto ``quad`` inside a larger canvas."""
    w, h = image.size
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    matrix = cv2.getPerspectiveTransform(src, np.float32(quad))
    out = cv2.warpPerspective(np.asarray(image), matrix, size, borderValue=(200, 196, 188))
    return Image.fromarray(out), matrix
