"""Optical screening of single-choice ballots with a red, circular voting mark."""
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import combinations
import json
from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Field:
    name: str
    box: tuple[int, int, int, int]  # inclusive, in original image pixels


@dataclass(frozen=True)
class Mark:
    box: tuple[int, int, int, int]
    kind: str
    strength: float
    # Ink pixels inside ``box`` (same shape as the box). Used for zone shares.
    pixels: np.ndarray | None = field(default=None, compare=False, repr=False)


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


def _camera_ink(rgb, ref, paper):
    """Compare local, white-balanced ink densities in an aligned photograph."""
    raw = rgb.astype(np.float32)
    smooth = cv2.GaussianBlur(raw, (0, 0), 1.2)
    paper = paper.astype(np.float32)
    window = (49, 49)
    count = cv2.boxFilter(paper, -1, window, normalize=False)

    def paper_mean(samples):
        weights = paper if samples.ndim == 2 else paper[:, :, None]
        divisor = count if samples.ndim == 2 else count[:, :, None]
        return cv2.boxFilter(
            samples * weights, -1, window, normalize=False
        ) / np.maximum(1, divisor)

    white = np.where(
        count[:, :, None] > 5,
        paper_mean(smooth),
        cv2.dilate(smooth, np.ones(window, np.uint8)),
    )
    gain = 255 / np.maximum(22, cv2.GaussianBlur(white, (0, 0), 4))
    flat = np.minimum(270, smooth * gain)
    reference = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), 1.2)

    def red_excess(colors):
        return colors[:, :, 0] - np.maximum(colors[:, :, 1], colors[:, :, 2])

    # Allow for print bleed and small residual registration differences.
    near = np.ones((11, 11), np.uint8)
    reference_red = red_excess(reference)
    red = red_excess(flat) - np.maximum(0, cv2.dilate(reference_red, near))
    gray = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)
    dark = cv2.erode(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), near) - gray

    # The local noise floor rises in shadows after white balancing. Estimate
    # it from high-frequency camera residuals on paper in each channel.
    residual = (raw - smooth) * gain
    chroma_noise = np.abs(
        residual[:, :, 0] - 0.5 * (residual[:, :, 1] + residual[:, :, 2])
    )
    luma_noise = np.abs(cv2.cvtColor(residual, cv2.COLOR_RGB2GRAY))
    gain = gain.max(axis=2)
    red_limit = np.maximum(
        np.maximum(36, 13 * gain), 5 * paper_mean(np.minimum(45, chroma_noise))
    )
    dark_limit = np.maximum(
        np.maximum(54, 21 * gain), 3.5 * paper_mean(np.minimum(65, luma_noise))
    )
    # A dark red stroke on red print can lose red-channel brightness while
    # adding little luminance contrast or red excess. Compare against the
    # darkest nearby reference red, only inside continuous printed color.
    red_loss = cv2.erode(reference[:, :, 0], near) - flat[:, :, 0]
    on_red = (cv2.erode(reference_red, near) > red_limit) & (dark > dark_limit / 3)
    dark = np.where(on_red, np.hypot(dark, np.maximum(0, red_loss)), dark)
    # On unprinted paper, coincident weak color and luminance changes can
    # preserve a faint ring. The core or stamp-shape check still has to pass.
    red_body = (red > 0.5 * red_limit) | (
        (paper != 0) & (red > red_limit / 3) & (dark > dark_limit / 3)
    )
    body = (red_body | (dark > 0.63 * dark_limit)).astype(np.uint8)
    # Printed colors can shift under clipped highlights. Weak red needs
    # corroborating darkening before it can start a new mark.
    core = (dark > dark_limit) | (
        (red > red_limit) & ((dark > 0.38 * dark_limit) | (red > 68))
    )
    # Paper/desk mixing can darken the rim. Keep clipped strokes with clear
    # red color or a darkening of at least half the white-balanced range.
    rim = min(body.shape) // 100
    if rim:
        support = (red > red_limit) | (dark > np.maximum(128, 2 * dark_limit))
        support[rim:-rim, rim:-rim] = True
        core &= support
    return red, dark, red_body, body, core


def _dark_kind(shape):
    if shape == "圈選章":
        return "圈選圖樣相符，印色待查"
    if shape == "形狀待查":
        return "新增深色筆跡"
    return shape


def _contrast_shape(scores, region, pixels):
    # A camera may blur chroma more than luminance, especially after JPEG
    # encoding. Separate the stroke from optical blur at its local contrast.
    for score in scores:
        patch = np.where(pixels, np.clip(score[region], 0, 255), 0).astype(np.uint8)
        _, glyph = cv2.threshold(patch, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        left, top, w, h = cv2.boundingRect(glyph)
        if w and h:
            kind = classify_shape(glyph[top : top + h, left : left + w])
            if kind != "形狀待查":
                return kind
    return "形狀待查"


def _camera_marks(rgb, ref, paper):
    red, dark, red_body, body, core = _camera_ink(rgb, ref, paper)
    marks = []
    contours = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if max(w, h) < 10 or w * h < 30:
            continue
        region = np.s_[y : y + h, x : x + w]
        enclosed = np.zeros((h, w), np.uint8)
        cv2.drawContours(enclosed, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
        pixels = (enclosed & body[region]) != 0
        strong = core[region] & pixels
        strong_count = np.count_nonzero(strong)
        if strong_count < max(10, pixels.sum() * 0.10):
            # A faint stamp may never reach the core threshold. Its outer
            # ring and handed inner strokes must still match in the color
            # channel alone, at the local noise-adjusted body threshold.
            if min(w, h) < 14 or not 0.73 <= w / h <= 1.36:
                continue
            pixels &= red_body[region]
            kind = classify_shape(pixels.astype(np.uint8))
            if kind not in ("圈選章", "疑似反印"):
                continue
            is_red = True
        else:
            is_red = np.count_nonzero(red_body[region] & strong) > 0.5 * strong_count
            kind = _contrast_shape((red, dark) if is_red else (dark,), region, pixels)
            if not is_red and kind == "形狀待查":
                # Thin lettering inside a private seal can disappear when
                # thresholding the frame's much stronger strokes.
                kind = private_seal_shape(pixels.astype(np.uint8))
        level = float(np.median(red[region][pixels])) if is_red else 0.0
        if not is_red:
            kind = _dark_kind(kind)
        if x == 0 or y == 0 or x + w == rgb.shape[1] or y + h == rgb.shape[0]:
            kind = "影像邊緣"
        marks.append(Mark((x, y, x + w - 1, y + h - 1), kind, level, pixels))
    return sorted(marks, key=lambda m: (m.box[1], m.box[0]))


def find_marks(image, blank=None):
    rgb = np.asarray(image.convert("RGB"))
    if blank is not None:
        if blank.size != image.size:
            raise ValueError("空白票樣與選票的像素尺寸須相同。")
        ref = np.asarray(blank.convert("RGB"))
        original_error = cv2.absdiff(rgb, ref).max(axis=2)
        # Sample the interior of unprinted areas so resampling a printed
        # edge cannot masquerade as a widespread change in paper color.
        paper = (
            cv2.erode(
                (ref.min(axis=2) > 235).astype(np.uint8), np.ones((9, 9), np.uint8)
            )
            != 0
        )
        if np.count_nonzero(paper & (original_error > 5)) > 0.10 * np.count_nonzero(
            paper
        ):
            return _camera_marks(rgb, ref, paper)
        # A bright photo may reproduce white paper almost exactly. Check
        # whether blurring the reference explains widespread changes in print.
        softened = cv2.GaussianBlur(ref, (5, 5), 1.25)
        softened_error = cv2.absdiff(rgb, softened).max(axis=2)
        print_pixels = ref.max(axis=2) < 170
        blur_gain = cv2.subtract(original_error, softened_error)
        if np.count_nonzero(print_pixels & (blur_gain > 8)) > max(
            40, 0.15 * np.count_nonzero(print_pixels)
        ):
            return _camera_marks(rgb, ref, paper)
    ink, strength = red_ink(rgb)
    marks = []
    if blank is not None:
        ref_mask, _ = red_ink(ref)
        similar = original_error <= 22
        if ref_mask.any():
            ink[(ref_mask != 0) & similar] = 0
            near_print = cv2.dilate(ref_mask, np.ones((5, 5), np.uint8)) != 0
            # Blur also lightens the dark side of a printed edge. Require that
            # nearby evidence before discarding a pink stroke as colour bleed.
            lighter = cv2.subtract(rgb, ref).max(axis=2) > 4
            blur_evidence = lighter & (softened_error < original_error)
            near_blur = (
                cv2.dilate(blur_evidence.astype(np.uint8), np.ones((9, 9), np.uint8))
                != 0
            )
            ink[near_print & near_blur & (similar | (softened_error <= 22))] = 0
        # Newly added dark or blue strokes can be separated from printed text
        # only when the user supplies a registered blank of this exact form.
        gray = normalize_lighting(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)).astype(
            np.int16
        )
        ref_gray = normalize_lighting(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY))
        ref_dark = cv2.erode(ref_gray, np.ones((3, 3), np.uint8)).astype(np.int16)
        new_dark = (
            (ref_dark - gray > 52) & (gray < 175) & (ink == 0) & ~similar
        ).astype(np.uint8)
        for c in cv2.findContours(new_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, w, h = cv2.boundingRect(c)
            crop = new_dark[y : y + h, x : x + w]
            if w * h < 16 or cv2.countNonZero(crop) < 10:
                continue
            shape = classify_shape(crop)
            if x == 0 or y == 0 or x + w == image.width or y + h == image.height:
                kind = "影像邊緣"
            else:
                kind = _dark_kind(shape)
            marks.append(Mark((x, y, x + w - 1, y + h - 1), kind, 0, crop != 0))
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 6:
            continue
        crop = ink[y : y + h, x : x + w]
        if cv2.countNonZero(crop) < 5:
            continue
        kind = classify_shape(crop)
        level = float(np.median(strength[y : y + h, x : x + w][crop != 0]))
        if x == 0 or y == 0 or x + w == image.width or y + h == image.height:
            kind = "影像邊緣"
        marks.append(Mark((x, y, x + w - 1, y + h - 1), kind, level, crop != 0))
    return sorted(marks, key=lambda m: (m.box[1], m.box[0]))


def intersects(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


# A zone counts as touched when at least this share of a mark's ink lies in it.
# Small enough to catch a stamp resting on a dividing line, large enough to
# ignore anti-aliasing and sub-pixel alignment residue.
ZONE_TOUCH = 0.02
# A clear impression is attributed only when this share falls in one zone.
ZONE_OWN = 0.6


def zone_shares(mark, zones, count):
    """Share of the mark's ink in each label: index 0 is outside, i is zone i."""
    x0, y0, x1, y1 = mark.box
    if x0 < 0 or y0 < 0 or x1 >= zones.shape[1] or y1 >= zones.shape[0]:
        raise ValueError("印跡超出分區遮罩範圍，選票與遮罩尺寸不一致。")
    region = zones[y0 : y1 + 1, x0 : x1 + 1]
    pixels = mark.pixels
    if pixels is None or pixels.shape != region.shape or not pixels.any():
        pixels = np.ones(region.shape, bool)
    counts = np.bincount(region[pixels].ravel(), minlength=count + 1)[: count + 1]
    return counts / max(1, counts.sum())


def read_vote(marks, fields, *, matches_blank=False, compared_blank=False, zones=None):
    """Judge one ballot.

    ``zones`` is an optional label map (0 = outside, i = ``fields[i-1]``) in the
    same pixel grid as the marks. When given, ownership is decided by the share
    of each mark's ink pixels per zone instead of bounding-box overlap.
    """
    if zones is not None and int(zones.max()) > len(fields):
        raise ValueError("分區遮罩的區域數多於候選人欄位。")
    assignments, attributed, uncertain = [], [], []
    for mark in marks:
        box = mark.box
        if zones is not None:
            shares = zone_shares(mark, zones, len(fields))
            touched = [i for i in range(1, len(fields) + 1) if shares[i] >= ZONE_TOUCH]
            hits = tuple(fields[i - 1].name for i in touched)
        else:
            hits = tuple(f.name for f in fields if intersects(box, f.box))
        assignments.append(hits)
        if mark.kind != "圈選章":
            attributed.append(None)
            uncertain.append(mark.kind)
            continue
        if zones is not None:
            if len(touched) == 1 and shares[touched[0]] >= ZONE_OWN:
                attributed.append(hits[0])
            else:
                attributed.append(None)
                uncertain.append("壓線、跨欄或位於欄外")
            continue
        # A clear impression may extend into an unassigned gutter or margin.
        # Any contact with two candidate boxes still requires human review.
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        owners = [
            f
            for f in fields
            if min(cx - f.box[0], cy - f.box[1], f.box[2] - cx, f.box[3] - cy) > 2
        ]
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
        state, reason = (
            "需複核",
            "未檢出紅色圈印。請核對是否空白、印色過淡或影像為灰階。",
        )
    elif any(m.kind in PRIVATE_SEALS for m in marks):
        if compared_blank:
            state, reason = (
                "疑似無效",
                "比對空白票樣後仍有疑似私章。請核對原票，確認是否另蓋私章。",
            )
        else:
            state, reason = (
                "需複核",
                "有框內帶文字狀筆畫的疑似私章。請比對空白票樣，排除票面原有的印刷圖樣。",
            )
    elif uncertain:
        state, reason = (
            "需複核",
            "影像有" + "、".join(dict.fromkeys(uncertain)) + "，請核對原票。",
        )
    elif len(names) > 1:
        levels = [m.strength for m in marks]
        if min(levels) < 0.55 * max(levels):
            state, reason = (
                "需複核",
                "不同欄位的圈印深淺差異明顯，請核對是否為折疊反印。",
            )
        else:
            state, reason = (
                "疑似無效",
                "至少兩位候選人欄內各有清楚圈印，請核對是否確實複選。",
            )
    else:
        state, reason = "位置初判有效", f"{len(marks)} 枚清楚圈印均可歸屬同一候選人。"
    return Reading(state, reason, names, tuple(assignments), tuple(attributed))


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


# ---------------------------------------------------------------------------
# Predefined layout: a colour-coded zone mask drawn over a blank template.
# ---------------------------------------------------------------------------

OUTSIDE = (0, 0, 0)
ZONE_PALETTE = (
    (255, 0, 0),
    (0, 0, 255),
    (0, 255, 0),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 0, 255),
    (0, 128, 0),
    (128, 0, 0),
)


@dataclass(frozen=True)
class Layout:
    names: tuple[str, ...]
    labels: np.ndarray = field(compare=False, repr=False)  # uint8, 0 = outside
    template: Image.Image | None = field(default=None, compare=False, repr=False)

    @property
    def size(self):
        return self.labels.shape[1], self.labels.shape[0]

    def fields(self):
        """Bounding box of each zone, for display and for the legacy box rules."""
        result = []
        for i, name in enumerate(self.names, 1):
            ys, xs = np.nonzero(self.labels == i)
            result.append(
                Field(
                    name, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                )
            )
        return result

    @cached_property
    def outlines(self):
        """All boundaries per candidate, including holes and separate regions."""
        outlines = []
        for label in range(1, len(self.names) + 1):
            mask = (self.labels == label).astype(np.uint8)
            contours, hierarchy = cv2.findContours(
                mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            outlines.append(
                [
                    (contour.reshape(-1, 2), parent == -1)
                    for contour, (_, _, _, parent) in zip(contours, hierarchy[0])
                ]
            )
        return outlines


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


def save_layout(path, names, boxes, template_name, inset=3):
    """Write a first-draft mask (one rectangle per box) and its layout JSON."""
    path = Path(path)
    template_path = path.parent / template_name
    mask_path = path.with_name(path.stem.replace("-layout", "-zones") + ".png")
    if mask_path in (path, template_path):
        mask_path = path.with_name(path.stem + "-zones.png")
    for a, b in combinations((template_path, path, mask_path), 2):
        if a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b)):
            raise ValueError("空白票樣、分區設定與遮罩須使用三個不同的檔案。")
    with Image.open(template_path) as source:
        size = source.size
    if len(boxes) > len(ZONE_PALETTE):
        raise ValueError(f"最多支援 {len(ZONE_PALETTE)} 個分區。")
    mask = np.zeros((size[1], size[0], 3), np.uint8)
    for (x0, y0, x1, y1), color in zip(boxes, ZONE_PALETTE):
        mask[y0 + inset : y1 - inset + 1, x0 + inset : x1 - inset + 1] = color
    Image.fromarray(mask).save(mask_path)
    spec = {
        "template": template_name,
        "mask": mask_path.name,
        "zones": [
            {"color": "#" + bytes(c).hex().upper(), "name": n}
            for n, c in zip(names, ZONE_PALETTE)
        ],
    }
    path.write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return mask_path


# ---------------------------------------------------------------------------
# Registration of a scanned ballot onto the blank template.
# ---------------------------------------------------------------------------

ALIGN_MIN_SCORE = 0.85


@dataclass(frozen=True)
class Alignment:
    image: Image.Image | None  # scan resampled into template pixels
    matrix: np.ndarray | None  # 3x3, template coordinates -> scan coordinates
    score: float  # share of printed template edges found in the result
    message: str
    incomplete: bool = False  # part of the required area lies outside the scan
    offsets: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def ok(self):
        return self.image is not None


def normalize_lighting(gray):
    """Divide out slow changes in paper brightness before comparing ink."""
    k = max(15, round(max(gray.shape) / 70)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.GaussianBlur(
        cv2.morphologyEx(gray, cv2.MORPH_CLOSE, disk), (0, 0), k / 2
    )
    flat = gray.astype(np.float32) / np.maximum(background, 1).astype(np.float32) * 255
    return np.clip(flat, 0, 255).astype(np.uint8)


def flatten_paper(rgb):
    """Grey image with red ink removed and uneven lighting (shadows) divided out."""
    flat = normalize_lighting(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    ink = cv2.dilate(red_ink(rgb)[0], np.ones((3, 3), np.uint8)) != 0
    flat[ink] = 255
    return flat


def printed_lines_match(page, ref):
    """Verify that the fixed dark printing overlaps in both directions."""
    if page.size != ref.size:
        return False
    edges = []
    for image in (page, ref):
        rgb = np.asarray(image.convert("RGB"))
        dark = (rgb.max(2) < 125).astype(np.uint8) * 255
        edges.append(cv2.Canny(dark, 40, 100))
    kernel = np.ones((3, 3), np.uint8)
    for a, b in (edges, edges[::-1]):
        count = cv2.countNonZero(a)
        if count < 40 or cv2.countNonZero(a & cv2.dilate(b, kernel)) < count * 0.90:
            return False
    return True


def printed_edges(flat):
    dark = (flat < 150).astype(np.uint8) * 255
    return cv2.Canny(dark, 40, 100)


def edge_agreement(flat_template, flat_image, tolerance=2):
    """Share of the template's printed edges lying within ``tolerance`` px of the image's."""
    reference = printed_edges(flat_template)
    total = cv2.countNonZero(reference)
    if total < 40:
        return 0.0
    size = 2 * tolerance + 1
    near = cv2.dilate(printed_edges(flat_image), np.ones((size, size), np.uint8))
    return cv2.countNonZero(reference & near) / total


def _scaled(gray, limit=1600):
    s = min(1.0, limit / max(gray.shape))
    if s < 1:
        gray = cv2.resize(
            gray,
            (round(gray.shape[1] * s), round(gray.shape[0] * s)),
            interpolation=cv2.INTER_AREA,
        )
    return gray, s


def _luminance(rgb):
    return normalize_lighting(cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 3))


@lru_cache(maxsize=2)
def _template_plane(size, pixels, *, luminance=False):
    # Key by content because callers can edit a PIL template in place.
    width, height = size
    rgb = np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
    return _luminance(rgb) if luminance else flatten_paper(rgb)


def _orb_features(gray):
    return cv2.ORB_create(6000).detectAndCompute(gray, None)


@lru_cache(maxsize=2)
def _template_features(shape, pixels):
    return _orb_features(np.frombuffer(pixels, np.uint8).reshape(shape))


def _feature_homography(small_image, small_template):
    """Template -> image homography from ORB matches, or None."""
    k1, d1 = _template_features(small_template.shape, small_template.tobytes())
    k2, d2 = _orb_features(small_image)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < 12:
        return None
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if matrix is None or int(inliers.sum()) < 12:
        return None
    return matrix


def _sampled_ecc(scene, template, matrix, criteria):
    # Filter before sampling. (x, y) on this grid is exactly (2x, 2y) on the
    # template, even for odd dimensions. The camera grid keeps its original scale.
    sampled = cv2.GaussianBlur(template, (5, 5), 0)[::2, ::2].copy()
    smooth_scene = cv2.GaussianBlur(scene, (5, 5), 0)
    start = (matrix @ np.diag([2., 2., 1.])).astype(np.float32)
    _, coarse = cv2.findTransformECC(
        sampled, smooth_scene, start, cv2.MOTION_HOMOGRAPHY, criteria, None, 1
    )
    estimate = coarse @ np.diag([.5, .5, 1.])
    _, refined = cv2.findTransformECC(
        template, scene, estimate.astype(np.float32), cv2.MOTION_HOMOGRAPHY,
        (criteria[0], 2, criteria[2]), None, 5
    )
    # Check the correction across the sheet: a small translation at its centre
    # can still move a distant candidate column by several camera pixels.
    h, w = template.shape
    corners = np.float32([[(0, 0), (w-1, 0), (w-1, h-1), (0, h-1)]])
    before = cv2.perspectiveTransform(corners, estimate)
    after = cv2.perspectiveTransform(corners, refined)
    if np.isfinite(refined).all() and np.max(np.linalg.norm(after - before, axis=-1)) < .5:
        return refined.astype(np.float64)
    return None


def _seed_correlation(scene, template, matrix):
    # A well-matched seed normally converges in just a few dense iterations.
    sample = template[::8, ::8]
    observed = cv2.warpPerspective(
        scene, matrix @ np.diag([8., 8., 1.]), sample.shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255,
    )
    return cv2.computeECC(sample, observed)


def _refine_ecc(small_image, small_template, matrix, sample_ecc=_sampled_ecc):
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
    template = cv2.GaussianBlur(small_template, (5, 5), 0).astype(np.float32)
    scene = cv2.GaussianBlur(small_image, (5, 5), 0).astype(np.float32)
    # Keep at least 128 samples per template axis. Correlation selects a solver
    # only; the full-resolution print and coverage tests decide acceptance.
    if (sample_ecc is not None and min(template.shape) >= 256
            and _seed_correlation(small_image, small_template, matrix) < .90):
        try:
            refined = sample_ecc(scene, template, matrix, criteria)
        except cv2.error:
            refined = None
        if refined is not None:
            return refined
    try:
        _, refined = cv2.findTransformECC(
            template, scene, matrix.astype(np.float32), cv2.MOTION_HOMOGRAPHY, criteria, None, 5
        )
    except cv2.error:
        return matrix
    return refined.astype(np.float64)


def _rule_frames(gray):
    """Intersections of four long printed rules enclosing a cell, clockwise from its top left."""
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9
    )
    contours = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    frames = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < gray.size * 0.01:
            break
        quad = cv2.approxPolyDP(contour, 0.012 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        points = quad[:, 0].astype(np.float32)
        if cv2.contourArea(points, oriented=True) < 0:
            points = points[::-1]
        points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
        if np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).min() < 15:
            continue
        frames.append(points)
        if len(frames) == 4:
            break
    return frames


def _print_contrast(gray):
    # A defocused or motion-blurred rule can be light grey throughout. Measure
    # its contrast against nearby paper after smoothing sensor noise.
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.4)
    return cv2.subtract(cv2.GaussianBlur(smooth, (0, 0), 6), smooth, dtype=cv2.CV_16S)


def _rule_homography(image, template):
    image_frames = _rule_frames(image)
    if not image_frames:
        return None
    # Rank cell correspondences on printing across the form; identical cells
    # on their own cannot tell which candidate column they belong to.
    y, x = np.nonzero(_print_contrast(template) > 24)
    if len(x) < 40:
        return None
    step = max(1, len(x) // 4000)
    points = np.float32(np.column_stack((x[::step], y[::step]))).reshape(-1, 1, 2)
    near = cv2.dilate(_print_contrast(image), np.ones((5, 5), np.uint8))
    best_score, best = 0, None
    for source in _rule_frames(template):
        for target in image_frames:
            matrix = cv2.getPerspectiveTransform(source, target)
            coords = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
            xx, yy = np.rint(coords).astype(np.int64).T
            inside = (
                (xx >= 0) & (xx < image.shape[1]) & (yy >= 0) & (yy < image.shape[0])
            )
            score = np.count_nonzero(near[yy[inside], xx[inside]] > 16)
            if score > best_score:
                best_score, best = score, matrix
    return best


def _contrast_agreement(reference, observed, visible):
    """Bidirectional printed-ridge coverage on the observed part of the form."""

    def ink_level(contrast):
        sample = contrast[::4, ::4][visible[::4, ::4]]
        if not sample.size:
            return 24
        # Median absolute deviation estimates noise on the paper. High-gain
        # cameras need stronger evidence before a fluctuation counts as print.
        deviation = np.median(np.abs(sample - np.median(sample)))
        return max(24, 4 * 1.4826 * deviation)

    ref_level, obs_level = ink_level(reference), ink_level(observed)
    scores = []
    for expected, actual, level, other_level in (
        (reference, observed, ref_level, obs_level),
        (observed, reference, obs_level, ref_level),
    ):
        strong = expected > level
        count = np.count_nonzero(strong)
        strong &= visible
        seen = np.count_nonzero(strong)
        if seen < max(40, count * 0.25):
            return 0.0
        near = cv2.dilate(actual, np.ones((5, 5), np.uint8)) > other_level * (2 / 3)
        scores.append(np.count_nonzero(strong & near) / seen)
    return min(scores)


class _RegistrationPlane:
    """One preprocessed image pair and its starting estimates for both ECC passes."""

    def __init__(self, image, template):
        self.image, self.template = image, template
        self.small_image, self.image_scale = _scaled(image)
        self.small_template, self.template_scale = _scaled(template)
        self._seeds = {}

    def seed(self, estimate):
        if estimate not in self._seeds:
            self._seeds[estimate] = estimate(self.small_image, self.small_template)
        return self._seeds[estimate]

    def refine(self, start, sample_ecc):
        small = _refine_ecc(self.small_image, self.small_template, start, sample_ecc)
        to_image = np.diag([1 / self.image_scale, 1 / self.image_scale, 1.0])
        to_small = np.diag([self.template_scale, self.template_scale, 1.0])
        return to_image @ small @ to_small

    @cached_property
    def print_contrast(self):
        return _print_contrast(self.template)


def _inside_camera(matrix, template_size, image_size):
    w, h = template_size
    corners = np.float32([[(0, 0), (w-1, 0), (w-1, h-1), (0, h-1)]])
    projected = cv2.perspectiveTransform(corners, matrix)
    return (cv2.isContourConvex(projected) and cv2.contourArea(projected, oriented=True) > 0
            and np.all(projected >= 1) and np.all(projected <= np.array(image_size) - 2))


_MESH_STEP = 16  # template pixels between displacement samples


def project_points(points, matrix, offsets=None):
    """Map a grid of template coordinates into the original camera image."""
    if offsets is not None:
        points = np.asarray(points, np.float32)
        points = points + cv2.remap(offsets, points / _MESH_STEP, None, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
    return cv2.perspectiveTransform(points, matrix)


def _print_distance(gray):
    # A narrow band around each printed stroke gives thin rules a gradient
    # on both sides, even when the photographed rule is several pixels away.
    paper = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    distance = cv2.distanceTransform(paper, cv2.DIST_L2, 5)
    return (np.minimum(distance, 6) * (255 / 6)).astype(np.uint8)


def _refine_paper_warp(rgb, template, planar, zones, min_score):
    h, w = template.shape[:2]
    if min(h, w) < 64:
        return planar
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    page = cv2.warpPerspective(rgb, planar.matrix, (w, h), flags=flags, borderValue=(255, 255, 255))
    # A color template may have been printed in grayscale. Keep its portrait
    # detail in both versions; suppress added red ink elsewhere on the page.
    printed_red = cv2.dilate(red_ink(template)[0], np.ones((11, 11), np.uint8))

    def neutral_print(image):
        gray = _luminance(image)
        gray[(red_ink(image)[0] != 0) & (printed_red == 0)] = 255
        return gray

    reference = _luminance(template)
    solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    solver.setFinestScale(1)
    print_band = _print_distance(reference)
    flow = solver.calc(print_band, _print_distance(neutral_print(page)), None)
    # Unprinted interiors have no motion evidence. Interpolate their geometry
    # from the surrounding print so the shape of an added seal is preserved.
    support = (print_band < 255).astype(np.float32)

    def mesh_average(values):
        return cv2.GaussianBlur(values, (0, 0), _MESH_STEP)[::_MESH_STEP, ::_MESH_STEP]

    weights = mesh_average(support)
    missing = (weights < .08).astype(np.uint8)
    if missing.all():
        return planar
    offsets = mesh_average(flow * support[..., None]) / np.maximum(weights[..., None], .01)
    offsets = cv2.merge([cv2.inpaint(axis, missing, 3, cv2.INPAINT_NS) for axis in cv2.split(offsets)])
    if not np.isfinite(offsets).all() or np.abs(offsets).max() > .05 * min(h, w):
        return planar

    # Check the Jacobian at all four corners of every bilinear mesh cell.
    # Reject folds or severe pinching that could hide a stroke.
    dx = np.diff(offsets, axis=1) / _MESH_STEP + (1, 0)
    dy = np.diff(offsets, axis=0) / _MESH_STEP + (0, 1)
    for horizontal in (dx[:-1], dx[1:]):
        for vertical in (dy[:, :-1], dy[:, 1:]):
            area = horizontal[..., 0] * vertical[..., 1] - horizontal[..., 1] * vertical[..., 0]
            if area.min() < .12 or area.max() > 3:
                return planar

    y, x = np.indices((h, w), dtype=np.float32)
    camera = project_points(np.dstack((x, y)), planar.matrix, offsets)
    visible = ((camera[..., 0] >= 0) & (camera[..., 0] <= rgb.shape[1] - 1)
               & (camera[..., 1] >= 0) & (camera[..., 1] <= rgb.shape[0] - 1))
    if not np.all(visible if zones is None else visible[zones != 0]):
        return planar
    corrected = cv2.remap(rgb, camera, None, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    score = _contrast_agreement(_print_contrast(reference), _print_contrast(neutral_print(corrected)), visible)
    if score < max(.97, min_score, planar.score + .02):
        return planar
    return Alignment(Image.fromarray(corrected), planar.matrix, score,
                     f"已依局部印刷框線校正，框線吻合 {score:.0%}。", offsets=offsets)


def align_to_template(image, template, min_score=ALIGN_MIN_SCORE, *, zones=None):
    """Warp a scanned ballot into the template's pixel grid.

    Uses ORB feature matching (robust to large shifts, rotation and scale)
    followed by ECC refinement (sub-pixel), on lighting-flattened grey images
    with red ink removed so the votes themselves do not steer the fit. The
    scan must cover every nonzero zone pixel (the whole template if omitted).
    """
    rgb = np.asarray(image.convert("RGB"))
    if zones is not None and zones.shape != (template.height, template.width):
        raise ValueError("分區遮罩與空白票樣的像素尺寸須相同。")
    pixels = (template if template.mode == "RGB" else template.convert("RGB")).tobytes()
    flat_image = flatten_paper(rgb)
    flat_template = _template_plane(template.size, pixels)
    if image.size == template.size:
        # Most scans from a fixed scanner are already registered: keep the
        # original pixels (no resampling blur) when the printing lines up.
        score = edge_agreement(flat_template, flat_image, tolerance=1)
        if (
            score >= max(0.99, min_score)
            and edge_agreement(flat_image, flat_template) >= min_score
        ):
            return Alignment(
                image.convert("RGB"),
                np.eye(3),
                score,
                f"影像已與空白票樣對齊，印刷框線吻合 {score:.0%}。",
            )
    flat = _RegistrationPlane(flat_image, flat_template)

    @lru_cache(maxsize=1)
    def luminance_plane():
        return _RegistrationPlane(_luminance(rgb), _template_plane(template.size, pixels, luminance=True))

    used_sampling = False

    def sample(scene, reference, matrix, criteria):
        nonlocal used_sampling
        # Use dense ECC directly when the seed already puts the page at the frame edge.
        if not _inside_camera(matrix, reference.shape[::-1], scene.shape[::-1]):
            return None
        refined = _sampled_ecc(scene, reference, matrix, criteria)
        if refined is not None:
            used_sampling = True
        return refined

    result = _align_once(rgb, flat, luminance_plane, min_score, zones, sample)
    if used_sampling and not (result.ok and result.score >= min(1.0, min_score + .01)
                              and _inside_camera(result.matrix, template.size, image.size)):
        # Recheck uncertain sampled fits from the original seeds.
        result = _align_once(rgb, flat, luminance_plane, min_score, zones, None)
    # Only refine an identifiable, imperfect planar fit. Clipped photographs
    # and unrelated forms must not acquire a new candidate area by warping.
    if result.matrix is not None and not result.incomplete and .75 <= result.score < .97:
        reference = np.frombuffer(pixels, np.uint8).reshape(template.height, template.width, 3)
        return _refine_paper_warp(rgb, reference, result, zones, min_score)
    return result


def _align_once(rgb, flat, luminance_plane, min_score, zones, sample_ecc):
    h, w = flat.template.shape
    same_size = rgb.shape[:2] == (h, w)
    candidates = []
    if same_size:
        candidates.append(np.eye(3))
    found = flat.seed(_feature_homography)
    if found is not None:
        candidates.append(found)
    corners = np.float32([(0, 0), (w, 0), (w, h), (0, h)]).reshape(-1, 1, 2)
    best = Alignment(None, None, 0.0, "")
    for start in candidates:
        matrix = flat.refine(start, sample_ecc)
        matrix /= matrix[2, 2]
        moved = cv2.perspectiveTransform(corners, matrix).reshape(
            -1, 2
        ) - corners.reshape(-1, 2)
        if same_size and np.abs(moved).max() < 0.5:
            # Already registered: keep original pixels (no resampling blur).
            aligned, matrix = rgb, np.eye(3)
        else:
            aligned = cv2.warpPerspective(
                rgb,
                matrix,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
        flat_aligned = flatten_paper(aligned)
        score = min(
            edge_agreement(flat.template, flat_aligned),
            edge_agreement(flat_aligned, flat.template),
        )
        if score > best.score:
            best = Alignment(Image.fromarray(aligned), matrix, score, "")
        if score >= 0.97:
            break
    if best.score < max(0.97, min_score) or best.matrix is None:
        # A warm cast can flag most of the paper as red. Recover geometry from
        # median-filtered luminance, including printed frame corners on forms
        # with too little distinct texture for feature matching.
        gray_plane = luminance_plane()
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP

        def verify(matrix):
            gray = cv2.warpPerspective(
                gray_plane.image, matrix, (w, h), flags=flags, borderValue=255
            )
            coverage = cv2.warpPerspective(
                np.full(gray_plane.image.shape, 255, np.uint8),
                matrix,
                (w, h),
                flags=flags,
                borderValue=0,
            )
            return _contrast_agreement(
                gray_plane.print_contrast, _print_contrast(gray), coverage == 255
            )

        if best.matrix is not None:
            best = Alignment(best.image, best.matrix, verify(best.matrix), "")
        for estimate in (_rule_homography, _feature_homography):
            if best.score >= max(0.97, min_score):
                break
            start = gray_plane.seed(estimate)
            if start is None:
                continue
            matrix = gray_plane.refine(start, sample_ecc)
            projected = cv2.perspectiveTransform(corners, matrix)
            if (
                not cv2.isContourConvex(projected)
                or cv2.contourArea(projected, oriented=True) <= 0
            ):
                continue
            score = verify(matrix)
            if score > best.score:
                aligned = cv2.warpPerspective(
                    rgb, matrix, (w, h), flags=flags, borderValue=(255, 255, 255)
                )
                best = Alignment(Image.fromarray(aligned), matrix, score, "")
    if best.matrix is None or best.score < min_score:
        return Alignment(None, best.matrix, best.score,
                         f"對齊後框線只吻合 {best.score:.0%}（需 {min_score:.0%}），可能不是同版選票或影像變形過大。")
    # Warp source coverage with the same interpolation as the scan to find border fill.
    coverage = cv2.warpPerspective(np.full(rgb.shape[:2], 255, np.uint8), best.matrix, (w, h),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
    missing = coverage < 255
    if zones is not None:
        missing &= zones != 0
    if missing.any():
        return Alignment(None, best.matrix, best.score, "掃描範圍未涵蓋完整判讀區域，請人工複核。", incomplete=True)
    return Alignment(best.image, best.matrix, best.score, f"已對齊空白票樣，印刷框線吻合 {best.score:.0%}。")
