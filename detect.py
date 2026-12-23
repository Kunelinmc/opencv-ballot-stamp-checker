"""Optical screening of single-choice ballots: mark detection, shape matching, and vote rules."""
from dataclasses import replace
from functools import lru_cache
from math import atan2, cos, degrees, radians, sin

import cv2
import numpy as np

from alignment import (
    ALIGN_MIN_SCORE,
    align_to_template,
    edge_agreement,
    flatten_paper,
    normalize_lighting,
    printed_edges,
    printed_lines_match,
    project_points,
    red_ink,
)
from layout import (
    OUTSIDE,
    load_layout,
    parse_color,
    suggest_columns,
    zones_from_mask,
)
from models import (
    PRIVATE_SEALS,
    Alignment,
    Field,
    Layout,
    Mark,
    MarkKind,
    PolarResult,
    Reading,
    VoteStatus,
)


# Endpoint of the oblique radius in the unrotated, unreflected template.
BRANCH_X, BRANCH_Y = -16, -24
BRANCH_DEG = degrees(atan2(-BRANCH_Y, -BRANCH_X))
MIN_RING = 0.85
MIN_CENTER = 0.15
MIN_PROFILE = 0.50
MAX_DIAMETER_ERROR = 12.0
MAX_BRANCH_ERROR = 10.0


def normalized_glyph(crop):
    """Fit a tightly cropped binary impression to the template's 65×65 grid."""
    h, w = crop.shape
    if min(h, w) < 14 or not 0.73 <= w / h <= 1.36:
        return None
    glyph = np.zeros((65, 65), np.uint8)
    ink = (crop != 0).astype(np.float32)
    glyph[2:63, 2:63] = cv2.resize(ink, (61, 61), interpolation=cv2.INTER_AREA) > 0.26
    return glyph


def _peak_angles(profile):
    # Cut the circle at the weakest signal to keep a spoke crossing 0° intact.
    cut = int(profile.argmin())
    p = np.roll(profile, -cut)
    edges = np.diff((p >= MIN_PROFILE).astype(np.int8), prepend=0, append=0)
    peaks = []
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if stop - start < 3:
            continue
        center = np.average(np.arange(start, stop), weights=p[start:stop])
        peaks.append(float((center + cut) % 360))
    return tuple(sorted(peaks))


def analyze_polar(pixels) -> PolarResult:
    """Check the rim and handedness of a final mask, without using template scores."""
    glyph = normalized_glyph(pixels)
    unknown = MarkKind.UNKNOWN_SHAPE.value
    if glyph is None:
        return PolarResult(unknown, "尺寸或長寬比不合")

    # Rows are degrees clockwise from the right, columns are radii in pixels.
    polar = cv2.warpPolar(
        glyph.astype(np.float32), (32, 360), (32.0, 32.0), 32.0,
        cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS,
    )
    ring = float(np.mean(polar[:, 25:32].max(axis=1) >= 0.5))
    peaks = _peak_angles(polar[:, 9:23].mean(axis=1))
    if ring < MIN_RING:
        return PolarResult(unknown, "外圈覆蓋不足", ring, peaks)
    if len(peaks) != 3:
        return PolarResult(unknown, "無法分出三條射線", ring, peaks)
    if polar[:, 2:6].mean() < MIN_CENTER:
        return PolarResult(unknown, "圓心附近缺墨", ring, peaks)

    # Pick the most nearly antipodal pair. Rotate the second end back by
    # 180° before averaging, then measure the branch relative to this axis.
    a, b, c = peaks
    pairs = [(a, b, c), (a, c, b), (b, c, a)]
    left, right, branch = min(pairs, key=lambda t: abs(t[1] - t[0] - 180))
    error = abs(right - left - 180)
    if error > MAX_DIAMETER_ERROR:
        return PolarResult(unknown, "找不到可信的直徑", ring, peaks, error)
    axis = (left + (right - 180)) / 2
    delta = (branch - axis + 90) % 180 - 90
    if abs(abs(delta) - BRANCH_DEG) > MAX_BRANCH_ERROR:
        return PolarResult(unknown, "斜線角度不符", ring, peaks, error, delta)
    kind = MarkKind.OFFICIAL.value if delta > 0 else MarkKind.REVERSED.value
    return PolarResult(kind, "外圈與射線方向相符", ring, peaks, error, delta)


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
            cv2.line(mask, point(0, 0), point(BRANCH_X * mirror, BRANCH_Y), 1, 3)
            templates.append(mask)
    stack = np.stack(templates)
    yy, xx = np.ogrid[:65, :65]
    interior = (xx - 32) ** 2 + (yy - 32) ** 2 < 22 ** 2
    # Tolerance for ink thickness is independent of the original scan scale.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = np.stack([cv2.dilate(m, kernel) for m in templates])
    return stack.astype(bool), dilated.astype(bool), interior, kernel


def classify_shape(crop):
    glyph = normalized_glyph(crop)
    if glyph is None:
        return private_seal_shape(crop)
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
        return MarkKind.OFFICIAL.value
    if reflected >= 0.88 and reflected - normal >= 0.055:
        return MarkKind.REVERSED.value
    return private_seal_shape(crop)


def enclosed_lettering(patch):
    """Look for detached, two-dimensional strokes inside a seal-shaped frame."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
    strokes = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if min(x, y, 80 - x - w, 80 - y - h) < 5 or min(w, h) < 6 or area < 22:
            continue
        if area > .76 * w * h:
            continue  # solids, specks and short simple lines
        char = (labels[y:y + h, x:x + w] == i).astype(np.int8)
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
        return MarkKind.UNKNOWN_SHAPE.value
    scale = min(1, 200 / max(crop.shape))
    if scale < 1:
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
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
        if min(w, h) < 12 or min(w, h) / max(w, h) < .37:
            continue
        hull = cv2.convexHull(c)
        fullness = cv2.contourArea(hull) / (w * h)
        corners = cv2.approxPolyDP(hull, .025 * cv2.arcLength(hull, True), True)
        square = len(corners) == 4 and fullness >= .92
        round_frame = .73 <= fullness <= .85 and area / cv2.contourArea(hull) >= .93
        if not (square or round_frame):
            continue
        matrix = cv2.getPerspectiveTransform(cv2.boxPoints(rect), target)
        if round_frame:
            rim = cv2.perspectiveTransform(hull.astype(np.float32), matrix).reshape(-1, 2)
            radii = np.linalg.norm((rim - 39.5) / 39.5, axis=1)
            if len(radii) < 8 or np.max(np.abs(radii - 1)) > .13:
                continue
        patch = cv2.warpPerspective(crop, matrix, (80, 80), flags=cv2.INTER_NEAREST)
        if square:
            edges = (patch[:5], patch[-5:], patch[:, :5].T, patch[:, -5:].T)
            if min(np.any(edge, axis=0).mean() for edge in edges) < .86:
                continue
        if enclosed_lettering(patch):
            return MarkKind.SQUARE_SEAL.value if square else MarkKind.ROUND_SEAL.value
    return MarkKind.UNKNOWN_SHAPE.value


_PAPER_WINDOW = (49, 49)


def _paper_gain(smooth, paper):
    """Estimate local illumination from unprinted pixels at template resolution."""
    count = cv2.boxFilter(paper, cv2.CV_32F, _PAPER_WINDOW, normalize=False)
    np.maximum(count, 1, out=count)
    white = cv2.boxFilter(cv2.copyTo(smooth, paper), -1, _PAPER_WINDOW, normalize=False)
    white /= count[..., None]
    # Only fill neighbourhoods with too little visible paper.
    sparse = (count <= 5).astype(np.uint8)
    if cv2.countNonZero(sparse):
        cv2.copyTo(cv2.dilate(smooth, np.ones(_PAPER_WINDOW, np.uint8)), sparse, white)
    return 255 / np.maximum(22, cv2.GaussianBlur(white, (0, 0), 4)), count


def _camera_ink(rgb, ref, paper):
    """Compare local, white-balanced ink densities in an aligned photograph."""
    raw = rgb.astype(np.float32)
    smooth = cv2.GaussianBlur(raw, (0, 0), 1.2)
    paper = paper.astype(np.uint8)
    gain, count = _paper_gain(smooth, paper)

    def paper_mean(samples):
        return cv2.boxFilter(cv2.copyTo(samples, paper), -1, _PAPER_WINDOW, normalize=False) / count

    flat = np.minimum(270, smooth * gain)
    reference = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), 1.2)

    def red_excess(colors):
        return colors[:, :, 0] - np.maximum(colors[:, :, 1], colors[:, :, 2])

    # Allow for print bleed and small residual registration differences.
    near = np.ones((11, 11), np.uint8)
    reference_red = red_excess(reference)
    red = red_excess(flat) - np.maximum(0, cv2.dilate(reference_red, near))
    gray = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)
    darkest_print = cv2.erode(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), near)
    dark = darkest_print - gray

    # The local noise floor rises in shadows after white balancing. Estimate
    # it from high-frequency camera residuals on paper in each channel.
    residual = (raw - smooth) * gain
    chroma_noise = np.abs(
        residual[:, :, 0] - 0.5 * (residual[:, :, 1] + residual[:, :, 2])
    )
    luma_noise = np.abs(cv2.cvtColor(residual, cv2.COLOR_RGB2GRAY))
    gain = _max_channel(gain)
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
    red_on_print = red_body & (darkest_print < 150)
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
    return red, dark, red_body, body, core, red_on_print


def _dark_kind(shape):
    if shape == MarkKind.OFFICIAL:
        return MarkKind.DARK_OFFICIAL.value
    if shape == MarkKind.UNKNOWN_SHAPE:
        return MarkKind.DARK_STROKE.value
    return shape


def _trimmed_shape(glyph):
    left, top, w, h = cv2.boundingRect(glyph)
    if not w or not h:
        return MarkKind.UNKNOWN_SHAPE.value
    return classify_shape(glyph[top : top + h, left : left + w])


def _contrast_shape(scores, region, pixels, *, red_on_print=None):
    # A camera may blur chroma more than luminance, especially after JPEG
    # encoding. Separate the stroke from optical blur at its local contrast.
    for score in scores:
        patch = np.where(pixels, np.clip(score[region], 0, 255), 0).astype(np.uint8)
        _, glyph = cv2.threshold(patch, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kind = _trimmed_shape(glyph)
        if kind != MarkKind.UNKNOWN_SHAPE:
            return kind
        # A black rule can attenuate red ink below the stamp-wide Otsu
        # threshold. Retry with measured red pixels near the reference print,
        # never the printed line itself or pixels outside the joined mark.
        if red_on_print is not None:
            recovered = red_on_print[region] & pixels & (glyph == 0)
            if recovered.any():
                return _trimmed_shape(glyph | recovered)
    return MarkKind.UNKNOWN_SHAPE.value


@lru_cache(maxsize=32)
def _ring_kernel(radius):
    kernel = np.zeros((2 * radius + 3,) * 2, np.uint8)
    cv2.circle(kernel, (radius + 1, radius + 1), radius, 255, 1, cv2.LINE_AA)
    return kernel.astype(np.float32) / kernel.sum()


def _ring_centres(patch):
    _, ink = cv2.threshold(patch, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    signal = cv2.GaussianBlur(ink.astype(np.float32), (3, 3), .8)
    # At each possible centre, measure how much of the circumference has ink.
    bands = {r: cv2.filter2D(signal, -1, _ring_kernel(r), borderType=cv2.BORDER_CONSTANT)
             for r in range(12, 41)}
    quality = np.zeros_like(signal)
    radii = np.zeros(ink.shape, np.int32)
    for r in range(17, 36):
        contrast = bands[r] - np.maximum(bands[r - 5], bands[r + 5])
        good = (bands[r] >= .73) & (contrast >= .40) & (quality < contrast)
        quality[good] = contrast[good]
        radii[good] = r
    distance = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    angles = np.arange(96) * (2 * np.pi / 96)
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    rings = []
    while len(rings) < 3:
        _, peak, _, centre = cv2.minMaxLoc(quality)
        if peak <= 0:
            break
        x, y = centre
        radius = radii[y, x]
        cv2.circle(quality, centre, round(.34 * radius), 0, -1)
        px, py = np.rint(centre + radius * unit).astype(int).T
        inside = (px >= 0) & (px < ink.shape[1]) & (py >= 0) & (py < ink.shape[0])
        supported = np.zeros(len(unit), bool)
        supported[inside] = distance[py[inside], px[inside]] <= 2
        if supported.mean() >= .90 and supported.reshape(12, 8).any(axis=1).all():
            rings.append((np.asarray(centre), radius))
    return rings


def _split_rings(mark, red):
    """Separate two offset rims only when pigment supports both circumferences."""
    h, w = mark.pixels.shape
    side = min(h, w)
    if side < 20 or max(h, w) > 2.4 * side:
        return [mark]
    x, y, right, bottom = mark.box
    patch = np.where(mark.pixels, red[y:bottom+1, x:right+1], 0)
    scale = 65 / side
    patch = cv2.resize(np.uint8(np.clip(patch, 0, 255)), (round(w*scale), round(h*scale)),
                       interpolation=cv2.INTER_AREA)
    rings = _ring_centres(patch)
    if len(rings) != 2:
        return [mark]
    (c1, r1), (c2, r2) = rings
    spacing = np.linalg.norm(c1 - c2)
    if min(r1, r2) < .83 * max(r1, r2) or not .32 * max(r1, r2) < spacing < r1 + r2:
        return [mark]
    ys, xs = np.nonzero(mark.pixels)
    points = (np.column_stack((xs, ys)) + .5) * scale - .5
    d1, d2 = (np.linalg.norm(points - c, axis=1) for c in (c1, c2))
    if np.mean((d1 <= r1 + 4) | (d2 <= r2 + 4)) < .97:
        return [mark]
    # Keep every observed pixel once. Ambiguous shared strokes cannot
    # establish either impression's handedness.
    in_first, in_second = d1 <= r1 + 3, d2 <= r2 + 3
    first = np.abs(d1 - r1) <= np.abs(d2 - r2)
    first[in_first != in_second] = in_first[in_first != in_second]
    if first.all() or not first.any():
        return [mark]
    result = []
    for selected in (first, ~first):
        yy, xx = ys[selected], xs[selected]
        left, top = xx.min(), yy.min()
        pixels = np.zeros((yy.max()-top+1, xx.max()-left+1), bool)
        pixels[yy-top, xx-left] = True
        box = (x+left, y+top, x+xx.max(), y+yy.max())
        result.append(Mark(box, MarkKind.OVERLAPPING.value, mark.strength, pixels))
    return result


def _cross_check_stamp(mark):
    """Only corroborate a template match. Never promote an unresolved shape."""
    # Ink colour affects eligibility, but the template describes shape alone.
    template_kind = MarkKind.OFFICIAL.value if mark.kind == MarkKind.DARK_OFFICIAL else mark.kind
    if template_kind not in (MarkKind.OFFICIAL, MarkKind.REVERSED) or mark.pixels is None:
        return mark
    polar = analyze_polar(mark.pixels)
    kind = mark.kind if polar.kind == template_kind else MarkKind.UNKNOWN_SHAPE.value
    return replace(mark, kind=kind, template_kind=template_kind, polar=polar)


def _resolve_red_marks(marks, red, *, red_on_print=None):
    """Recover disconnected inner strokes and independently visible overlapping rings."""
    fragments = set()
    result = []
    unknown = [i for i, m in enumerate(marks) if m.kind == MarkKind.UNKNOWN_SHAPE and m.strength > 0]
    for i in sorted(unknown, key=lambda i: marks[i].pixels.size, reverse=True):
        if i in fragments:
            continue
        mark = marks[i]
        x, y, r, b = mark.box
        h, w = mark.pixels.shape
        # Joining a spoke cannot turn a tiny speck or a long stroke into a round stamp.
        possible_parts = unknown if min(h, w) >= 14 and .73 <= w / h <= 1.36 else ()
        for j in possible_parts:
            part = marks[j]
            l, t, rr, bb = part.box
            if (j == i or j in fragments or part.pixels.size > .18 * mark.pixels.size
                    or not (x <= l <= rr <= r and y <= t <= bb <= b)):
                continue
            # An inner spoke runs outwards from near the centre. Preserve
            # isolated dots and other independent marks inside a large box.
            yy, xx = np.nonzero(part.pixels)
            radial = np.hypot(xx + l - (x+r)/2, yy + t - (y+b)/2)
            radius = min(r-x+1, b-y+1) / 2
            if radial.min() > .45 * radius or radial.max() - radial.min() < .35 * radius:
                continue
            if classify_shape(mark.pixels.astype(np.uint8)) != MarkKind.UNKNOWN_SHAPE:
                continue
            pixels = mark.pixels.copy()
            pixels[t-y:bb-y+1, l-x:rr-x+1] |= part.pixels
            shape = classify_shape(pixels.astype(np.uint8))
            if shape in (MarkKind.OFFICIAL, MarkKind.REVERSED):
                # The outline and the interior spoke explain one glyph.
                # Only promote it if the red contrast alone confirms its shape.
                verified = _contrast_shape(
                    (red,), np.s_[y:b+1, x:r+1], pixels, red_on_print=red_on_print
                )
                kind = shape if verified == shape else MarkKind.UNKNOWN_SHAPE.value
                mark = Mark(mark.box, kind, mark.strength, pixels)
                fragments.add(j)
                break
        if mark.kind == MarkKind.UNKNOWN_SHAPE:
            result.extend(_split_rings(mark, red))
        else:
            result.append(mark)
    unknown = set(unknown)
    result.extend(m for i, m in enumerate(marks) if i not in unknown)
    # Contrast thresholding can temporarily lose a rim or spoke. Only use
    # the final ink masks, after fragment recovery and overlap separation.
    result.sort(key=lambda m: (m.box[1], m.box[0]))
    return [_cross_check_stamp(mark) for mark in result]


_MIN_CAMERA_STROKE_LENGTH = 10


def _rule_profiles(window, pad):
    """Return cross-sections perpendicular to the rule, omitting end padding."""
    if window.shape[1] > window.shape[0]:
        window = window.T
    return window[pad:-pad]


def _displaced_print(rgb, ref, mark):
    """Check whether nearby print predicts a small residual or a bowed rule."""
    x, y, right, bottom = mark.box
    h, w = rgb.shape[:2]
    pad = max(6, min(16, round(min(h, w) / 100)))
    search = 2 * pad
    margin = pad + search
    if x < margin or y < margin or right + margin >= w or bottom + margin >= h:
        return False
    thickness, length = sorted(mark.pixels.shape)
    long_rule = length > 4 * pad
    if long_rule and (thickness > 2 * pad or length < 6 * thickness):
        return False
    window = np.s_[y-pad:bottom+pad+1, x-pad:right+pad+1]
    observed = cv2.cvtColor(rgb[window], cv2.COLOR_RGB2GRAY)
    reference = cv2.cvtColor(ref[y-margin:bottom+margin+1, x-margin:right+margin+1], cv2.COLOR_RGB2GRAY)
    support = np.ones_like(observed)
    if long_rule:
        # Require a continuous rule on the blank and a gap at its original
        # location in the photo. A second, parallel stroke leaves it intact.
        original = _rule_profiles(reference[search:-search, search:-search], pad)
        scene = _rule_profiles(observed, pad)
        rule = np.mean(original < 100, axis=0) > .95
        if not rule.any() or np.median(scene[:, rule].astype(np.int16) - original[:, rule]) < 40:
            return False
        # The remaining edge of a bowed line is useful evidence. Keep it
        # while excluding the entire suspected ink from the fit.
        support[pad:-pad, pad:-pad] = ~mark.pixels
    else:
        support[pad-1:-pad+1, pad-1:-pad+1] = 0
    if observed[support != 0].std() < 15 or reference.min() >= 150:
        return False
    # Estimate displacement from surrounding print, excluding the suspect stroke.
    scores = cv2.matchTemplate(reference, observed, cv2.TM_CCOEFF_NORMED, mask=support)
    scores[~np.isfinite(scores) | (scores > 1.0001)] = -1
    _, best, _, (sx, sy) = cv2.minMaxLoc(scores)
    min_fit, min_gain = (.70, .35) if long_rule else (.78, .15)
    if best < min_fit or best - scores[search, search] < min_gain:
        return False
    if long_rule:
        # Smoothing can join a pen stroke to the displaced rule. Check the
        # raw cross-sections against the fitted rule, whose full width may
        # have fallen outside the original window. Allow one pixel of blur
        # and ignore intersections shorter than the minimum stroke length.
        fitted = reference[sy:sy+observed.shape[0], sx:sx+observed.shape[1]]
        widths = (_rule_profiles(fitted, pad) < 100).sum(axis=1)
        dark = scene < .6 * scene.max(axis=1, keepdims=True)
        runs = dark[:, 0] + np.count_nonzero(~dark[:, :-1] & dark[:, 1:], axis=1)
        extra = (runs > 1) | (dark.sum(axis=1) > widths + 1)
        if np.count_nonzero(extra) >= _MIN_CAMERA_STROKE_LENGTH:
            return False
    yy, xx = np.nonzero(mark.pixels)
    radius, required = (4, .98) if long_rule else (2, .90)
    near = cv2.erode(reference, np.ones((2 * radius + 1,) * 2, np.uint8))
    if np.mean(near[yy+pad+sy, xx+pad+sx] < 150) < required:
        return False
    # A separate pen stroke parallel to an intact rule must survive. At a
    # displaced rule its former location in the photograph has grown lighter.
    old = rgb[y+yy+sy-search, x+xx+sx-search].astype(np.int16)
    new = rgb[y+yy, x+xx].astype(np.int16)
    change = old - new
    return np.median(change.min(axis=1)) > 12 and np.median(np.ptp(change, axis=1)) < 30


def _camera_marks(rgb, ref, paper):
    red, dark, red_body, body, core, red_on_print = _camera_ink(rgb, ref, paper)
    marks = []
    contours = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if max(w, h) < _MIN_CAMERA_STROKE_LENGTH or w * h < 30:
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
            if kind not in (MarkKind.OFFICIAL, MarkKind.REVERSED):
                continue
            is_red = True
        else:
            is_red = np.count_nonzero(red_body[region] & strong) > 0.5 * strong_count
            kind = _contrast_shape((red, dark) if is_red else (dark,), region, pixels)
            if not is_red and kind == MarkKind.UNKNOWN_SHAPE:
                # Thin lettering inside a private seal can disappear when
                # thresholding the frame's much stronger strokes.
                kind = private_seal_shape(pixels.astype(np.uint8))
        level = float(np.median(red[region][pixels])) if is_red else 0.0
        if not is_red:
            kind = _dark_kind(kind)
        if x == 0 or y == 0 or x + w == rgb.shape[1] or y + h == rgb.shape[0]:
            kind = MarkKind.IMAGE_EDGE.value
        mark = Mark((x, y, x + w - 1, y + h - 1), kind, level, pixels)
        if kind != MarkKind.DARK_STROKE or not _displaced_print(rgb, ref, mark):
            marks.append(mark)
    return _resolve_red_marks(marks, red, red_on_print=red_on_print)


def _max_channel(rgb):
    r, g, b = cv2.split(rgb)
    return cv2.max(cv2.max(r, g), b)


def find_marks(image, blank=None, *, visible=None):
    rgb = np.asarray(image.convert("RGB"))
    if blank is not None:
        if blank.size != image.size:
            raise ValueError("空白票樣與選票的像素尺寸須相同。")
        ref = np.asarray(blank.convert("RGB"))
        original_error = _max_channel(cv2.absdiff(rgb, ref))
        # Sample the interior of unprinted areas so resampling a printed
        # edge cannot masquerade as a widespread change in paper color.
        white = cv2.inRange(ref, (236, 236, 236), (255, 255, 255))
        paper = cv2.erode(white, np.ones((9, 9), np.uint8)) != 0
        if visible is not None:
            # The warp fills missing margins with white. They are not paper
            # samples, even when the template is unprinted at those pixels.
            paper &= visible
        if np.count_nonzero(paper & (original_error > 5)) > 0.10 * np.count_nonzero(
            paper
        ):
            return _camera_marks(rgb, ref, paper)
        # A bright photo may reproduce white paper almost exactly. Check
        # whether blurring the reference explains widespread changes in print.
        softened = cv2.GaussianBlur(ref, (5, 5), 1.25)
        softened_error = _max_channel(cv2.absdiff(rgb, softened))
        print_pixels = cv2.inRange(ref, (0, 0, 0), (169, 169, 169)) != 0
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
            lighter = _max_channel(cv2.subtract(rgb, ref)) > 4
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
                kind = MarkKind.IMAGE_EDGE.value
            else:
                kind = _dark_kind(shape)
            marks.append(Mark((x, y, x + w - 1, y + h - 1), kind, 0, crop != 0))
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 6:
            continue
        enclosed = np.zeros((h, w), np.uint8)
        cv2.drawContours(enclosed, [contour], 0, 1, cv2.FILLED, offset=(-x, -y))
        crop = ink[y : y + h, x : x + w] & enclosed
        if cv2.countNonZero(crop) < 5:
            continue
        kind = classify_shape(crop)
        level = float(np.median(strength[y : y + h, x : x + w][crop != 0]))
        if x == 0 or y == 0 or x + w == image.width or y + h == image.height:
            kind = MarkKind.IMAGE_EDGE.value
        marks.append(Mark((x, y, x + w - 1, y + h - 1), kind, level, crop != 0))
    return _resolve_red_marks(marks, strength)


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
        if mark.kind != MarkKind.OFFICIAL:
            attributed.append(None)
            if mark.polar is not None and mark.polar.kind != mark.template_kind:
                uncertain.append("模板與極座標判讀不一致的印跡")
            else:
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
        state, reason = VoteStatus.NEEDS_FIELDS.value, "先建立候選人欄位，再比對圈印位置。"
    elif not marks and matches_blank:
        state, reason = VoteStatus.INVALID.value, "影像與已核對的空白票樣逐像素相同，疑似完全空白票。"
    elif not marks:
        state, reason = (
            VoteStatus.REVIEW.value,
            "未檢出紅色圈印。請核對是否空白、印色過淡或影像為灰階。",
        )
    elif any(m.kind in PRIVATE_SEALS for m in marks):
        if compared_blank:
            state, reason = (
                VoteStatus.INVALID.value,
                "比對空白票樣後仍有疑似私章。請核對原票，確認是否另蓋私章。",
            )
        else:
            state, reason = (
                VoteStatus.REVIEW.value,
                "有框內帶文字狀筆畫的疑似私章。請比對空白票樣，排除票面原有的印刷圖樣。",
            )
    elif uncertain:
        state, reason = (
            VoteStatus.REVIEW.value,
            "影像有" + "、".join(dict.fromkeys(uncertain)) + "，請核對原票。",
        )
    elif len(names) > 1:
        levels = [m.strength for m in marks]
        if min(levels) < 0.55 * max(levels):
            state, reason = (
                VoteStatus.REVIEW.value,
                "不同欄位的圈印深淺差異明顯，請核對是否為折疊反印。",
            )
        else:
            state, reason = (
                VoteStatus.INVALID.value,
                "至少兩位候選人欄內各有清楚圈印，請核對是否確實複選。",
            )
    else:
        state, reason = VoteStatus.VALID.value, f"{len(marks)} 枚清楚圈印均可歸屬同一候選人。"
    return Reading(state, reason, names, tuple(assignments), tuple(attributed))
