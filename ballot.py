"""Optical screening of single-choice ballots with a red, circular voting mark."""
from dataclasses import dataclass
from functools import lru_cache
from math import cos, radians, sin

import cv2
import numpy as np


@dataclass(frozen=True)
class Field:
    name: str
    box: tuple[int, int, int, int]  # inclusive, in original image pixels


@dataclass(frozen=True)
class Mark:
    box: tuple[int, int, int, int]
    kind: str
    strength: float


@dataclass(frozen=True)
class Reading:
    status: str
    reason: str
    names: tuple[str, ...]
    assignments: tuple[tuple[str, ...], ...]
    owners: tuple[str | None, ...]


def red_ink(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = (hsv[:, :, 0] < 13) | (hsv[:, :, 0] >= 167)
    r = rgb[:, :, 0].astype(np.int16)
    excess = r - np.maximum(rgb[:, :, 1], rgb[:, :, 2])
    mask = (red & (excess >= 17) & (hsv[:, :, 1] >= 22)).astype(np.uint8)
    return mask, excess


@lru_cache(maxsize=1)
def patterns():
    # The CEC diagram has a diameter and one oblique radius. Its mirror has
    # different handedness even when the entire imprint is freely rotated.
    templates = []
    for mirror in (1, -1):
        for degrees in range(0, 360, 6):
            a = radians(degrees)
            def point(x, y):
                return (round(32 + x * cos(a) - y * sin(a)),
                        round(32 + x * sin(a) + y * cos(a)))
            mask = np.zeros((65, 65), np.uint8)
            cv2.circle(mask, (32, 32), 29, 1, 3)
            cv2.line(mask, point(-29, 0), point(29, 0), 1, 3)
            cv2.line(mask, point(0, 0), point(-16 * mirror, -24), 1, 3)
            templates.append(mask)
    stack = np.stack(templates)
    yy, xx = np.ogrid[:65, :65]
    interior = (xx - 32) ** 2 + (yy - 32) ** 2 < 22 ** 2
    # Tolerance for ink thickness is independent of the original scan scale.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = np.stack([cv2.dilate(m, kernel) for m in templates])
    return stack.astype(bool), dilated.astype(bool), interior, kernel


def classify_shape(crop):
    h, w = crop.shape
    if min(h, w) < 14:
        return "形狀待查"
    if not 0.73 <= w / h <= 1.36:
        return private_seal_shape(crop)
    glyph = np.zeros((65, 65), np.uint8)
    glyph[2:63, 2:63] = cv2.resize(crop.astype(np.float32), (61, 61), interpolation=cv2.INTER_AREA) > 0.26
    template, expanded, inner, kernel = patterns()
    seen = glyph.astype(bool)
    spread = cv2.dilate(glyph, kernel).astype(bool)
    # Check coverage in both directions. The inner strokes must match even
    # when the circular outline alone accounts for most of the colored ink.
    def agreement(area):
        obs = seen & area
        ref = template & area
        precision = (expanded & obs).sum((1, 2)) / max(1, obs.sum())
        recall = (ref & spread).sum((1, 2)) / ref.sum((1, 2))
        return np.minimum(precision, recall)
    full = agreement(np.ones_like(inner))
    core = agreement(inner)
    score = np.minimum(full, core)
    normal, reflected = np.max(score.reshape(2, -1), axis=1)
    if normal >= 0.88 and normal - reflected >= 0.055:
        return "圈選章"
    if reflected >= 0.88 and reflected - normal >= 0.055:
        return "疑似反印"
    return private_seal_shape(crop)


PRIVATE_SEALS = {"疑似方框私章", "疑似圓框私章"}


def enclosed_lettering(patch):
    """Look for detached, two-dimensional strokes inside a seal-shaped frame."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
    strokes = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if min(x, y, 80-x-w, 80-y-h) < 5 or min(w, h) < 6 or area < 22:
            continue
        if area > .76*w*h:
            continue  # solids, specks and short simple lines
        char = (labels[y:y+h, x:x+w] == i).astype(np.int8)
        # Lettering has scan lines which enter and leave several distinct strokes.
        runs_x = np.count_nonzero(np.diff(char, axis=1, prepend=0) > 0, axis=1)
        runs_y = np.count_nonzero(np.diff(char, axis=0, prepend=0) > 0, axis=0)
        if np.count_nonzero(runs_x >= 3) + np.count_nonzero(runs_y >= 3) >= 3:
            return True
        if np.count_nonzero(runs_x >= 2) + np.count_nonzero(runs_y >= 2) >= 4:
            strokes += 1
    return strokes >= 2


def private_seal_shape(crop):
    # A bad template match alone is insufficient. Require an identifiable
    # closed frame and independent, character-like ink inside that frame.
    if min(crop.shape) < 18:
        return "形狀待查"
    scale = min(1, 200 / max(crop.shape))
    if scale < 1:
        size = (max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale)))
        crop = (cv2.resize(crop.astype(np.float32), size,
                           interpolation=cv2.INTER_AREA) > .3).astype(np.uint8)
    contours = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    target = np.float32([(0, 0), (79, 0), (79, 79), (0, 79)])
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < crop.size * .34:
            break
        rect = cv2.minAreaRect(c)
        w, h = rect[1]
        if min(w, h) < 12 or min(w, h)/max(w, h) < .37:
            continue
        hull = cv2.convexHull(c)
        fullness = cv2.contourArea(hull) / (w*h)
        corners = cv2.approxPolyDP(hull, .025*cv2.arcLength(hull, True), True)
        square = len(corners) == 4 and fullness >= .92
        round_frame = .73 <= fullness <= .85 and area / cv2.contourArea(hull) >= .93
        if not (square or round_frame):
            continue
        matrix = cv2.getPerspectiveTransform(cv2.boxPoints(rect), target)
        if round_frame:
            rim = cv2.perspectiveTransform(hull.astype(np.float32), matrix).reshape(-1, 2)
            radii = np.linalg.norm((rim - 39.5) / 39.5, axis=1)
            if len(radii) < 8 or np.max(np.abs(radii-1)) > .13:
                continue
        patch = cv2.warpPerspective(crop, matrix, (80, 80), flags=cv2.INTER_NEAREST)
        if square:
            edges = (patch[:5], patch[-5:], patch[:, :5].T, patch[:, -5:].T)
            if min(np.any(edge, axis=0).mean() for edge in edges) < .86:
                continue
        if enclosed_lettering(patch):
            return "疑似方框私章" if square else "疑似圓框私章"
    return "形狀待查"


def find_marks(image, blank=None):
    rgb = np.asarray(image.convert("RGB"))
    ink, strength = red_ink(rgb)
    marks = []
    if blank is not None:
        if blank.size != image.size:
            raise ValueError("空白票樣與選票的像素尺寸須相同。")
        ref = np.asarray(blank.convert("RGB"))
        ref_mask, _ = red_ink(ref)
        # Suppress matching preprinted reds only. A new, darker impression on
        # top of a colored background must still be available for inspection.
        similar = np.max(cv2.absdiff(rgb, ref), axis=2) <= 22
        ink[(ref_mask != 0) & similar] = 0
        # Newly added dark or blue strokes can be separated from printed text
        # only when the user supplies a registered blank of this exact form.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
        ref_dark = cv2.erode(ref_gray, np.ones((3, 3), np.uint8)).astype(np.int16)
        new_dark = ((ref_dark - gray > 52) & (gray < 175) & (ink == 0) & ~similar).astype(np.uint8)
        for c in cv2.findContours(new_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            crop = new_dark[y:y+h, x:x+w]
            if w*h < 16 or cv2.countNonZero(crop) < 10:
                continue
            shape = classify_shape(crop)
            if x == 0 or y == 0 or x+w == image.width or y+h == image.height:
                kind = "影像邊緣"
            elif shape in PRIVATE_SEALS or shape == "疑似反印":
                kind = shape
            elif shape == "圈選章":
                kind = "圈選圖樣相符，印色待查"
            else:
                kind = "新增深色筆跡"
            marks.append(Mark((x, y, x+w-1, y+h-1), kind, 0))
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 6:
            continue
        crop = ink[y:y+h, x:x+w]
        if cv2.countNonZero(crop) < 5:
            continue
        kind = classify_shape(crop)
        level = float(np.median(strength[y:y+h, x:x+w][crop != 0]))
        if x == 0 or y == 0 or x + w == image.width or y + h == image.height:
            kind = "影像邊緣"
        marks.append(Mark((x, y, x+w-1, y+h-1), kind, level))
    return sorted(marks, key=lambda m: (m.box[1], m.box[0]))


def intersects(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def read_vote(marks, fields, *, matches_blank=False, compared_blank=False):
    assignments, attributed, uncertain = [], [], []
    for mark in marks:
        box = mark.box
        hits = tuple(f.name for f in fields if intersects(box, f.box))
        assignments.append(hits)
        if mark.kind != "圈選章":
            attributed.append(None)
            uncertain.append(mark.kind)
            continue
        # A clear impression may extend into an unassigned gutter or margin.
        # Any contact with two candidate boxes still requires human review.
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        owners = [f for f in fields if min(cx-f.box[0], cy-f.box[1],
                                            f.box[2]-cx, f.box[3]-cy) > 2]
        if len(owners) == len(hits) == 1:
            attributed.append(owners[0].name)
        else:
            attributed.append(None)
            uncertain.append("壓線、跨欄或位於欄外")
    names = tuple(f.name for f in fields if f.name in attributed)
    if not fields:
        state, reason = "待設定欄位", "先建立候選人欄位，再比對圈印位置。"
    elif not marks and matches_blank:
        state, reason = "疑似無效", "影像與已核對的空白票樣逐像素相同，疑似完全空白票。"
    elif not marks:
        state, reason = "需複核", "未檢出紅色圈印。請核對是否空白、印色過淡或影像為灰階。"
    elif any(m.kind in PRIVATE_SEALS for m in marks):
        if compared_blank:
            state, reason = "疑似無效", "比對空白票樣後仍有疑似私章。請核對原票，確認是否另蓋私章。"
        else:
            state, reason = "需複核", "有框內帶文字狀筆畫的疑似私章。請比對空白票樣，排除票面原有的印刷圖樣。"
    elif uncertain:
        state, reason = "需複核", "影像有" + "、".join(dict.fromkeys(uncertain)) + "，請核對原票。"
    elif len(names) > 1:
        levels = [m.strength for m in marks]
        if min(levels) < 0.55 * max(levels):
            state, reason = "需複核", "不同欄位的圈印深淺差異明顯，請核對是否為折疊反印。"
        else:
            state, reason = "疑似無效", "至少兩位候選人欄內各有清楚圈印，請核對是否確實複選。"
    else:
        state, reason = "位置初判有效", f"{len(marks)} 枚清楚圈印均可歸屬同一候選人。"
    return Reading(state, reason, names, tuple(assignments), tuple(attributed))


def suggest_columns(image):
    """Find side-by-side rectangular ballot cells; users confirm the names and bounds."""
    height, width = image.height, image.width
    scale = min(1, 1500 / max(height, width))
    rgb = np.asarray(image.convert("RGB"))
    small = cv2.resize(rgb, (max(1, round(width*scale)), max(1, round(height*scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray[red_ink(small)[0] != 0] = 255
    dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = dark.shape
    v = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(12, h//9), 1), np.uint8))
    bars = []
    for c in cv2.findContours(v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh >= h * 0.24 and bw <= max(9, w * .025):
            bars.append((x + bw // 2, y, y + bh - 1))
    if len(bars) < 3:
        return []
    # Headers, outer ticket borders and other unrelated tall rules must not
    # become a candidate. Group lines by their top and bottom coordinates.
    tol = max(4, h * 0.025)
    group = max(([z for z in bars if abs(z[1]-b[1]) <= tol and abs(z[2]-b[2]) <= tol] for b in bars), key=len)
    group.sort()
    result = []
    for (x0, y0, b0), (x1, y1, b1) in zip(group, group[1:]):
        if x1-x0 < max(12, w * 0.028):
            continue
        y, b = max(y0, y1), min(b0, b1)
        # Some formats have a wide white gutter between adjacent candidates.
        # A real column has horizontal rules joining its two vertical lines.
        strip = dark[y:b+1, x0+2:x1-1]
        if not strip.size or np.count_nonzero(np.mean(strip > 0, axis=1) >= 0.72) < 2:
            continue
        result.append(tuple(round(z / scale) for z in (x0, y, x1, b)))
    return result
