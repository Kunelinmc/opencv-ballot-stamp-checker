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


def find_marks(image, blank=None):
    rgb = np.asarray(image.convert("RGB"))
    ink, strength = red_ink(rgb)
    marks = []
    if blank is not None:
        if blank.size != image.size:
            raise ValueError("空白票樣與選票的像素尺寸須相同。")
        ref = np.asarray(blank.convert("RGB"))
        ref_mask, _ = red_ink(ref)
        original_error = cv2.absdiff(rgb, ref).max(axis=2)
        similar = original_error <= 22
        if ref_mask.any():
            ink[(ref_mask != 0) & similar] = 0
            near_print = cv2.dilate(ref_mask, np.ones((5, 5), np.uint8)) != 0
            softened = cv2.GaussianBlur(ref, (5, 5), 1.25)
            softened_error = cv2.absdiff(rgb, softened).max(axis=2)
            # Blur also lightens the dark side of a printed edge. Require that
            # nearby evidence before discarding a pink stroke as colour bleed.
            lighter = cv2.subtract(rgb, ref).max(axis=2) > 4
            blur_evidence = lighter & (softened_error < original_error)
            near_blur = cv2.dilate(blur_evidence.astype(np.uint8), np.ones((9, 9), np.uint8)) != 0
            ink[near_print & near_blur & (similar | (softened_error <= 22))] = 0
        # Newly added dark or blue strokes can be separated from printed text
        # only when the user supplies a registered blank of this exact form.
        gray = normalize_lighting(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)).astype(np.int16)
        ref_gray = normalize_lighting(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY))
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
            marks.append(Mark((x, y, x+w-1, y+h-1), kind, 0, crop != 0))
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
        marks.append(Mark((x, y, x+w-1, y+h-1), kind, level, crop != 0))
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
    region = zones[y0:y1+1, x0:x1+1]
    pixels = mark.pixels
    if pixels is None or pixels.shape != region.shape or not pixels.any():
        pixels = np.ones(region.shape, bool)
    counts = np.bincount(region[pixels].ravel(), minlength=count + 1)[:count + 1]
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
            hits = tuple(fields[i-1].name for i in touched)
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


def suggest_columns(image, *, expected_count=None):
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
    # A stub and row legend can share the candidates' outer frame height.
    # Use a known roster size only if there is a unique run of equal-width cells.
    if expected_count is not None and 1 < expected_count < len(result):
        runs = []
        for start in range(len(result) - expected_count + 1):
            cells = result[start:start+expected_count]
            widths = [right-left for left, _, right, _ in cells]
            if max(widths) - min(widths) <= max(3, min(widths) * .05):
                runs.append(cells)
        if len(runs) == 1:
            return runs[0]
    return result



# ---------------------------------------------------------------------------
# Predefined layout: a colour-coded zone mask drawn over a blank template.
# ---------------------------------------------------------------------------

OUTSIDE = (0, 0, 0)
ZONE_PALETTE = ((255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0), (255, 0, 255),
                (0, 255, 255), (255, 128, 0), (128, 0, 255), (0, 128, 0), (128, 0, 0))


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
            result.append(Field(name, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
        return result

    @cached_property
    def outlines(self):
        """All boundaries per candidate, including holes and separate regions."""
        outlines = []
        for label in range(1, len(self.names) + 1):
            mask = (self.labels == label).astype(np.uint8)
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            outlines.append([(contour.reshape(-1, 2), parent == -1)
                             for contour, (_, _, _, parent) in zip(contours, hierarchy[0])])
        return outlines


def parse_color(value):
    text = value.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"顏色須為 #RRGGBB：{value}")
    return tuple(int(text[i:i+2], 16) for i in (0, 2, 4))


def zones_from_mask(mask, colors):
    """Label map from an RGB mask. Any colour other than black or a zone colour is an error."""
    rgb = np.asarray(mask.convert("RGB"))
    labels = np.zeros(rgb.shape[:2], np.uint8)
    known = np.all(rgb == OUTSIDE, axis=2)
    for i, color in enumerate(colors, 1):
        hit = np.all(rgb == color, axis=2)
        if not hit.any():
            raise ValueError(f"遮罩中找不到第 {i} 區的顏色 #{bytes(color).hex().upper()}。")
        labels[hit] = i
        known |= hit
    if not known.all():
        stray = int(np.count_nonzero(~known))
        raise ValueError(f"遮罩有 {stray} 個像素不是黑色或指定的分區顏色。"
                         "請關閉反鋸齒或柔邊筆刷，並存成 PNG（不可用 JPEG）。")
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
        mask[y0+inset:y1-inset+1, x0+inset:x1-inset+1] = color
    Image.fromarray(mask).save(mask_path)
    spec = {
        "template": template_name,
        "mask": mask_path.name,
        "zones": [{"color": "#" + bytes(c).hex().upper(), "name": n}
                  for n, c in zip(names, ZONE_PALETTE)],
    }
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return mask_path


# ---------------------------------------------------------------------------
# Registration of a scanned ballot onto the blank template.
# ---------------------------------------------------------------------------

ALIGN_MIN_SCORE = 0.85


@dataclass(frozen=True)
class Alignment:
    image: Image.Image | None      # scan resampled into template pixels
    matrix: np.ndarray | None      # 3x3, template coordinates -> scan coordinates
    score: float                   # share of printed template edges found in the result
    message: str
    incomplete: bool = False       # part of the required area lies outside the scan

    @property
    def ok(self):
        return self.image is not None


def normalize_lighting(gray):
    """Divide out slow changes in paper brightness before comparing ink."""
    k = max(15, round(max(gray.shape) / 70)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, disk), (0, 0), k / 2)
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
        if count < 40 or cv2.countNonZero(a & cv2.dilate(b, kernel)) < count * .90:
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
        gray = cv2.resize(gray, (round(gray.shape[1]*s), round(gray.shape[0]*s)),
                          interpolation=cv2.INTER_AREA)
    return gray, s


def _feature_homography(small_image, small_template):
    """Template -> image homography from ORB matches, or None."""
    orb = cv2.ORB_create(6000)
    k1, d1 = orb.detectAndCompute(small_template, None)
    k2, d2 = orb.detectAndCompute(small_image, None)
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


def _refine_ecc(small_image, small_template, matrix):
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
    t = cv2.GaussianBlur(small_template, (5, 5), 0).astype(np.float32)
    i = cv2.GaussianBlur(small_image, (5, 5), 0).astype(np.float32)
    try:
        _, refined = cv2.findTransformECC(t, i, matrix.astype(np.float32),
                                          cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
    except cv2.error:
        return matrix
    return refined.astype(np.float64)


def align_to_template(image, template, min_score=ALIGN_MIN_SCORE, *, zones=None):
    """Warp a scanned ballot into the template's pixel grid.

    Uses ORB feature matching (robust to large shifts, rotation and scale)
    followed by ECC refinement (sub-pixel), on lighting-flattened grey images
    with red ink removed so the votes themselves do not steer the fit. The
    scan must cover every nonzero zone pixel (the whole template if omitted).
    """
    rgb = np.asarray(image.convert("RGB"))
    ref = np.asarray(template.convert("RGB"))
    if zones is not None and zones.shape != ref.shape[:2]:
        raise ValueError("分區遮罩與空白票樣的像素尺寸須相同。")
    flat_image, flat_template = flatten_paper(rgb), flatten_paper(ref)
    if image.size == template.size:
        # Most scans from a fixed scanner are already registered: keep the
        # original pixels (no resampling blur) when the printing lines up.
        score = edge_agreement(flat_template, flat_image, tolerance=1)
        if score >= 0.99:
            return Alignment(image.convert("RGB"), np.eye(3), score,
                             f"影像已與空白票樣對齊，印刷框線吻合 {score:.0%}。")
    small_image, si = _scaled(flat_image)
    small_template, st = _scaled(flat_template)

    candidates = []
    if image.size == template.size:
        candidates.append(np.diag([si / st, si / st, 1.0]))
    found = _feature_homography(small_image, small_template)
    if found is not None:
        candidates.append(found)
    if not candidates:
        return Alignment(None, None, 0.0, "找不到足夠的對應特徵點，無法對齊空白票樣。")

    w, h = template.size
    corners = np.float32([(0, 0), (w, 0), (w, h), (0, h)]).reshape(-1, 1, 2)
    best = Alignment(None, None, 0.0, "")
    for start in candidates:
        small = _refine_ecc(small_image, small_template, start)
        matrix = np.diag([1 / si, 1 / si, 1.0]) @ small @ np.diag([st, st, 1.0])
        matrix /= matrix[2, 2]
        moved = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2) - corners.reshape(-1, 2)
        if image.size == template.size and np.abs(moved).max() < 0.5:
            # Already registered: keep original pixels (no resampling blur).
            aligned, matrix = rgb, np.eye(3)
        else:
            aligned = cv2.warpPerspective(rgb, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        score = edge_agreement(flat_template, flatten_paper(aligned))
        if score > best.score:
            best = Alignment(Image.fromarray(aligned), matrix, score, "")
        if score >= 0.97:
            break
    if best.matrix is None or best.score < min_score:
        return Alignment(None, best.matrix, best.score,
                         f"對齊後框線只吻合 {best.score:.0%}（需 {min_score:.0%}），可能不是同版選票或影像變形過大。")
    # Warp source coverage with the same interpolation as the scan to find border fill.
    coverage = cv2.warpPerspective(np.full(flat_image.shape, 255, np.uint8), best.matrix, (w, h),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
    missing = coverage < 255
    if zones is not None:
        missing &= zones != 0
    if missing.any():
        return Alignment(None, best.matrix, best.score, "掃描範圍未涵蓋完整判讀區域，請人工複核。", incomplete=True)
    return Alignment(best.image, best.matrix, best.score, f"已對齊空白票樣，印刷框線吻合 {best.score:.0%}。")
