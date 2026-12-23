import gc
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
BLANK_TEMPLATE = ASSETS / "ballot-blank-v2.png"
LAYOUT = ASSETS / "ballot-layout-v2.json"

NAMES = ("1 林甲辰", "2 陳乙安", "3 吳丙禾")


def mismatched_form(template):
    """Keep the stub and replace the candidate columns with a different grid."""
    page = np.array(template)
    page[:, 700:] = 255
    for x in range(720, 1531, 135):
        cv2.line(page, (x, 80), (x, 1020), (0,) * 3, 4)
    for y in np.linspace(80, 1020, 7, dtype=int):
        cv2.line(page, (720, y), (1530, y), (0,) * 3, 4)
    return Image.fromarray(page)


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
    wait_for_tk(panel, lambda: not panel._jobs.busy)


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


def photograph(image, quad, size):
    """Simulate an angled photo: warp the page onto ``quad`` inside a larger canvas."""
    w, h = image.size
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    matrix = cv2.getPerspectiveTransform(src, np.float32(quad))
    out = cv2.warpPerspective(np.asarray(image), matrix, size, borderValue=(200, 196, 188))
    return Image.fromarray(out), matrix
