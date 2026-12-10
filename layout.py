"""Predefined ballot layouts (colour-coded zone masks) and column suggestion."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from alignment import red_ink
from models import Layout


OUTSIDE = (0, 0, 0)


def parse_color(value):
    text = value.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"顏色須為 #RRGGBB：{value}")
    return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))


def zones_from_mask(mask, colors):
    """Label map from an RGB mask. Any colour other than black or a zone colour is an error."""
    rgb = np.asarray(mask.convert("RGB"))
    labels = np.zeros(rgb.shape[:2], np.uint8)
    known = np.all(rgb == OUTSIDE, axis=2)
    for i, color in enumerate(colors, 1):
        hit = np.all(rgb == color, axis=2)
        if not hit.any():
            raise ValueError(
                f"遮罩中找不到第 {i} 區的顏色 #{bytes(color).hex().upper()}。"
            )
        labels[hit] = i
        known |= hit
    if not known.all():
        stray = int(np.count_nonzero(~known))
        raise ValueError(
            f"遮罩有 {stray} 個像素不是黑色或指定的分區顏色。"
            "請關閉反鋸齒或柔邊筆刷，並存成 PNG（不可用 JPEG）。"
        )
    return labels


def load_layout(path):
    """Read a layout JSON: {"template": ..., "mask": ..., "zones": [{"color", "name"}, ...]}."""
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    zones = spec.get("zones") or []
    names = tuple(str(z["name"]).strip() for z in zones)
    colors = tuple(parse_color(z["color"]) for z in zones)
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("分區設定須列出至少一位、且名稱互不相同的候選人。")
    if len(set(colors)) != len(colors) or OUTSIDE in colors:
        raise ValueError("各分區顏色須互不相同，且不可使用代表欄外的黑色。")
    with Image.open(path.parent / spec["mask"]) as source:
        labels = zones_from_mask(source, colors)
    template = None
    if spec.get("template"):
        with Image.open(path.parent / spec["template"]) as source:
            template = source.convert("RGB")
        if template.size != (labels.shape[1], labels.shape[0]):
            raise ValueError("分區遮罩與空白票樣的像素尺寸須相同。")
    return Layout(names, labels, template)


def suggest_columns(image, *, expected_count=None):
    """Find side-by-side rectangular ballot cells; users confirm the names and bounds."""
    height, width = image.height, image.width
    scale = min(1, 1500 / max(height, width))
    rgb = np.asarray(image.convert("RGB"))
    small = (
        cv2.resize(
            rgb,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1
        else rgb
    )
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray[red_ink(small)[0] != 0] = 255
    dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = dark.shape
    v = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(12, h // 9), 1), np.uint8))
    bars = []
    for c in cv2.findContours(v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh >= h * 0.24 and bw <= max(9, w * 0.025):
            bars.append((x + bw // 2, y, y + bh - 1))
    if len(bars) < 3:
        return []
    # Headers, outer ticket borders and other unrelated tall rules must not
    # become a candidate. Group lines by their top and bottom coordinates.
    tol = max(4, h * 0.025)
    group = max(
        (
            [z for z in bars if abs(z[1] - b[1]) <= tol and abs(z[2] - b[2]) <= tol]
            for b in bars
        ),
        key=len,
    )
    group.sort()
    result = []
    for (x0, y0, b0), (x1, y1, b1) in zip(group, group[1:]):
        if x1 - x0 < max(12, w * 0.028):
            continue
        y, b = max(y0, y1), min(b0, b1)
        # Some formats have a wide white gutter between adjacent candidates.
        # A real column has horizontal rules joining its two vertical lines.
        strip = dark[y : b + 1, x0 + 2 : x1 - 1]
        if not strip.size or np.count_nonzero(np.mean(strip > 0, axis=1) >= 0.72) < 2:
            continue
        result.append(tuple(round(z / scale) for z in (x0, y, x1, b)))
    # A stub and row legend can share the candidates' outer frame height.
    # Use a known roster size only if there is a unique run of equal-width cells.
    if expected_count is not None and 1 < expected_count < len(result):
        runs = []
        for start in range(len(result) - expected_count + 1):
            cells = result[start : start + expected_count]
            widths = [right - left for left, _, right, _ in cells]
            if max(widths) - min(widths) <= max(3, min(widths) * 0.05):
                runs.append(cells)
        if len(runs) == 1:
            return runs[0]
    return result
