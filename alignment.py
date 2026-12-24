"""Image preprocessing and registration of a ballot onto its blank template."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property, lru_cache, partial
from itertools import combinations

import cv2
import numpy as np
from PIL import Image

from models import Alignment, Layout, Retake, RetakeCode

ALIGN_MIN_SCORE = 0.85
_MESH_STEP = 16  # template pixels between displacement samples


def red_ink(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 22, 0), (12, 255, 255))
    red |= cv2.inRange(hsv, (167, 22, 0), (179, 255, 255))
    r, g, b = cv2.split(rgb)
    excess = cv2.subtract(r, cv2.max(g, b), dtype=cv2.CV_16S)
    mask = red & (excess >= 17)
    return mask, excess


def _divide_by_background(gray, background):
    # Keep the original float32 division and truncation, with one float buffer.
    np.maximum(background, 1, out=background)
    flat = np.divide(gray, background, dtype=np.float32)
    flat *= 255
    np.clip(flat, 0, 255, out=flat)
    return flat.astype(np.uint8)


def normalize_lighting(gray):
    """Divide out slow changes in paper brightness before comparing ink."""
    k = max(15, round(max(gray.shape) / 70)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    height = gray.shape[0]
    # Closing is dilation followed by erosion, so each output row depends on
    # two radii of input above and below it. Discard those margins at joins.
    margin = k - 1
    # Limit overlap and avoid thread overhead on small frames.
    workers = min(12, cv2.getNumThreads(), gray.size // 500_000, height // (4 * margin))
    if workers < 2 or gray.dtype != np.uint8:
        closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, disk)
        return _divide_by_background(gray, cv2.GaussianBlur(closed, (0, 0), k / 2))

    bands = [slice(height * i // workers, height * (i + 1) // workers) for i in range(workers)]
    result = np.empty_like(gray)

    def close_band(rows):
        top = max(0, rows.start - margin)
        band = cv2.morphologyEx(gray[top:rows.stop + margin], cv2.MORPH_CLOSE, disk)
        result[rows] = band[rows.start - top:rows.stop - top]

    def normalize_band(rows):
        result[rows] = _divide_by_background(gray[rows], background[rows])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(close_band, bands))
        # OpenCV already parallelizes the blur. Join first so it sees no seams.
        background = cv2.GaussianBlur(result, (0, 0), k / 2)
        list(pool.map(normalize_band, bands))
    return result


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


@lru_cache(maxsize=1)
def _ambiguous_scan_orientation(size, pixels):
    # The identity shortcut and the identity ECC seed rely on the same dark
    # edges. Faint lettering may be visible to ORB but absent from those edges.
    blank = _template_plane(size, pixels)
    turns = (1, 2, 3) if size[0] == size[1] else (2,)
    return any(edge_agreement(blank, np.rot90(blank, turn), tolerance=1) >= .97 for turn in turns)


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
    # Repeated cells and features outside the form can produce many weak
    # matches. Score models across noise scales before refining with ECC.
    matrix, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0)
    if matrix is None or int(inliers.sum()) < 12:
        return None
    return matrix


def _corner_shift(corners, before, after):
    delta = cv2.perspectiveTransform(corners, after) - cv2.perspectiveTransform(corners, before)
    return np.linalg.norm(delta, axis=-1).max()


def _coarse_ecc(scene, template, matrix, criteria, phase):
    # The confirmation pass starts from the original seed on the interleaved
    # grid (1, 3, 5, ...). Account for its origin on both sides of the warp.
    def sample(image):
        # pyrDown applies the same 5x5 kernel at even pixel centres only.
        if phase == 0:
            return cv2.pyrDown(image)
        return cv2.GaussianBlur(image, (5, 5), 0)[phase::2, phase::2].copy()

    sampled_template, sampled_scene = sample(template), sample(scene)
    up = np.float64([[2, 0, phase], [0, 2, phase], [0, 0, 1]])
    down = np.linalg.inv(up)
    start = (down @ matrix @ up).astype(np.float32)
    correlation, coarse = cv2.findTransformECC(
        sampled_template, sampled_scene, start, cv2.MOTION_HOMOGRAPHY, criteria, None, 1
    )
    return up @ coarse @ down, correlation


def _sampled_ecc(scene, template, matrix, criteria, *, phase=0, estimate=None):
    if estimate is None:
        estimate, _ = _coarse_ecc(scene, template, matrix, criteria, phase)
    _, refined = cv2.findTransformECC(
        template, scene, estimate.astype(np.float32), cv2.MOTION_HOMOGRAPHY,
        criteria if phase else (criteria[0], 2, criteria[2]), None, 5
    )
    # Check the correction across the sheet: a small translation at its centre
    # can still move a distant candidate column by several camera pixels.
    h, w = template.shape
    corners = np.float32([[(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]])
    if np.isfinite(refined).all() and _corner_shift(corners, estimate, refined) < .5:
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


_ECC_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 3e-5)
_STRONG_ECC = .90


def _ecc_input(gray):
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)


def _refine_ecc(small_image, small_template, matrix, sample_ecc=_sampled_ecc, *,
                dense_results=None, inputs=None):
    # The dense retry uses this same image pair, seed and stopping criteria.
    dense_start = matrix.astype(np.float32)
    key = dense_start.tobytes()
    if dense_results is not None and key in dense_results:
        return dense_results[key]
    criteria = _ECC_CRITERIA
    if inputs is None:
        inputs = _ecc_input(small_image), _ecc_input(small_template)
    scene, template = inputs
    # Keep at least 128 samples per template axis. Correlation selects a solver
    # only; the full-resolution print and coverage tests decide acceptance.
    if (sample_ecc is not None and min(template.shape) >= 256
            and _seed_correlation(small_image, small_template, matrix) < _STRONG_ECC):
        try:
            refined = sample_ecc(scene, template, matrix, criteria)
        except cv2.error:
            refined = None
        if refined is not None:
            return refined
    try:
        _, refined = cv2.findTransformECC(
            template, scene, dense_start, cv2.MOTION_HOMOGRAPHY, criteria, None, 5
        )
    except cv2.error:
        return matrix
    refined = refined.astype(np.float64)
    if dense_results is not None:
        dense_results[key] = refined
    return refined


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


class _TemplatePrint:
    """Fixed printing on one grayscale template, computed as each path needs it."""

    def __init__(self, shape, pixels):
        self.gray = np.frombuffer(pixels, np.uint8).reshape(shape)

    @cached_property
    def strong(self):
        return _print_contrast(self.gray) > 24

    @cached_property
    def points(self):
        y, x = np.nonzero(self.strong)
        step = max(1, len(x) // 4000)
        return np.float32(np.column_stack((x[::step], y[::step]))).reshape(-1, 1, 2)

    @cached_property
    def frames(self):
        return _rule_frames(self.gray)

    @cached_property
    def corners(self):
        return cv2.goodFeaturesToTrack(self.gray, 600, .01, 12)

    @cached_property
    def uniform(self):
        kernel = np.ones((5, 5), np.uint8)
        return cv2.morphologyEx(self.gray, cv2.MORPH_GRADIENT, kernel) == 0


@lru_cache(maxsize=2)
def _template_print(shape, pixels):
    # The frame solver and the fallback can use different grayscale planes.
    return _TemplatePrint(shape, pixels)


def _rule_homography(image, template):
    image_frames = _rule_frames(image)
    if not image_frames:
        return None
    # Rank cell correspondences on printing across the form; identical cells
    # on their own cannot tell which candidate column they belong to.
    reference = _template_print(template.shape, template.tobytes())
    points = reference.points
    if len(points) < 40:
        return None
    near = cv2.dilate(_print_contrast(image), np.ones((5, 5), np.uint8))
    # Both contours have the same winding, but the camera's top-left corner
    # can correspond to any of the four template corners after rotation.
    targets = [(shift, np.roll(frame, shift, axis=0)) for frame in image_frames for shift in range(4)]
    scores = [0] * 4
    best_score, best = 0, None
    for source in reference.frames:
        for shift, target in targets:
            matrix = cv2.getPerspectiveTransform(source, target)
            coords = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
            xx, yy = np.rint(coords).astype(np.int64).T
            inside = (
                (xx >= 0) & (xx < image.shape[1]) & (yy >= 0) & (yy < image.shape[0])
            )
            score = np.count_nonzero(near[yy[inside], xx[inside]] > 16)
            scores[shift] = max(scores[shift], score)
            if score > best_score:
                best_score, best = score, matrix
    # Different cells may confirm the same orientation. If another rotation
    # is within the 3% print tolerance, let features decide instead of using
    # contour order to assign candidate columns.
    if best_score - sorted(scores)[-2] <= .03 * len(points):
        return None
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
        self._dense_results = {}
        self._confirmation = {}
        self.preview_inputs = None

    def seed(self, estimate):
        if estimate not in self._seeds:
            self._seeds[estimate] = estimate(self.small_image, self.small_template)
        return self._seeds[estimate]

    def refine(self, start, sample_ecc, *, require_solution=False):
        # Hand off the preview's blurred images to the next solve on this
        # plane, then release them before the full-resolution local warp.
        inputs, self.preview_inputs = self.preview_inputs, None
        small = _refine_ecc(self.small_image, self.small_template, start, sample_ecc,
                            dense_results=self._dense_results, inputs=inputs)
        # _refine_ecc returns the original seed on solver failure. It can
        # still seed the ordinary search, but cannot confirm another fit.
        if require_solution and small is start:
            return None
        return self.to_camera(small)

    def to_camera(self, small):
        to_image = np.diag([1 / self.image_scale, 1 / self.image_scale, 1.0])
        to_small = np.diag([self.template_scale, self.template_scale, 1.0])
        return to_image @ small @ to_small

    def confirm(self, seed):
        # The preliminary and final checks use the same independent grid.
        key = seed.tobytes()
        if key in self._confirmation:
            return self._confirmation[key]
        matrix = self.refine(seed, partial(_sampled_ecc, phase=1), require_solution=True)
        if matrix is not None:
            self._confirmation[key] = matrix
        return matrix

    @cached_property
    def print_contrast(self):
        return _print_contrast(self.template)

    def verify(self, matrix):
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        size = self.template.shape[::-1]
        gray = cv2.warpPerspective(self.image, matrix, size, flags=flags, borderValue=255)
        visible = _camera_visibility(self.image.shape, matrix, size)
        score = _contrast_agreement(self.print_contrast, _print_contrast(gray), visible)
        return score, visible


def _camera_visibility(shape, matrix, size):
    """Require the full interpolation footprint to come from the input."""
    coverage = cv2.warpPerspective(np.full(shape, 255, np.uint8), matrix, size,
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
    return coverage == 255


def _projected_frame(matrix, template_size):
    w, h = template_size
    corners = np.float32([[(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]])
    projected = cv2.perspectiveTransform(corners, matrix)
    if not cv2.isContourConvex(projected) or cv2.contourArea(projected, oriented=True) <= 0:
        return None
    return projected


def _inside_camera(matrix, template_size, image_size):
    projected = _projected_frame(matrix, template_size)
    return (projected is not None and np.all(projected >= 1)
            and np.all(projected <= np.array(image_size) - 2))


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


def _mesh_average(values):
    """Smooth the supported flow, retaining only the mesh sample locations."""
    step = _MESH_STEP
    height, width = values.shape[:2]
    workers = min(4, cv2.getNumThreads(), height * width // 200_000, height)
    # Keep the original rounding for single-channel template weights, small
    # arrays and meshes whose last sample can land in a partial vector.
    if workers < 2 or values.shape[2:] != (2,) or values.dtype != np.float32 or width % step:
        return cv2.GaussianBlur(values, (0, 0), step)[::step, ::step]

    # Horizontal filtering needs no overlap between row bands. Only sampled
    # columns need the vertical pass. Pad its width to keep the final samples
    # on OpenCV's vectorized path (the scalar tail can round differently).
    columns = width // step
    reduced = np.zeros((height, columns + (-columns % step), 2), np.float32)

    def filter_rows(i):
        rows = slice(height * i // workers, height * (i + 1) // workers)
        horizontal = cv2.GaussianBlur(values[rows], (0, 1), step)
        reduced[rows, :columns] = horizontal[:, ::step]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(filter_rows, range(workers)))
    return cv2.GaussianBlur(reduced, (1, 0), step)[::step, :columns]


@lru_cache(maxsize=1)
def _warp_reference(size, pixels):
    """Reuse only the blank's lighting, printed strokes and mesh weights."""
    w, h = size
    template = np.frombuffer(pixels, np.uint8).reshape(h, w, 3)
    printed_red = cv2.dilate(red_ink(template)[0], np.ones((11, 11), np.uint8))
    reference = _template_plane(size, pixels, luminance=True)
    print_band = _print_distance(reference)
    support = (print_band < 255).astype(np.float32)
    weights = _mesh_average(support).copy()
    return printed_red, print_band, support, weights, _print_contrast(reference)


def _neutral_print(image, printed_red):
    # Keep red detail from the template (including portraits), but exclude
    # added stamps from both sides of the local-warp improvement test.
    gray = _luminance(image)
    gray[(red_ink(image)[0] != 0) & (printed_red == 0)] = 255
    return gray


def _refine_local_warp(rgb, size, pixels, planar, zones, min_score, *, page_print=None):
    w, h = size
    if min(h, w) < 64:
        return planar
    printed_red, print_band, support, weights, contrast = _warp_reference(size, pixels)
    baseline = planar.score
    if page_print is None:
        # The fallback solver scores a different plane. Recheck its fit on
        # the same neutral print used to verify the corrected image.
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        page = cv2.warpPerspective(rgb, planar.matrix, size, flags=flags, borderValue=(255, 255, 255))
        page_print = _neutral_print(page, printed_red)
        covered = _camera_visibility(rgb.shape[:2], planar.matrix, size)
        baseline = _contrast_agreement(contrast, _print_contrast(page_print), covered)
        if baseline > .98:
            return planar

    solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    solver.setFinestScale(1)
    flow = solver.calc(print_band, _print_distance(page_print), None)
    # Unprinted interiors have no motion evidence. Interpolate their geometry
    # from the surrounding print so the shape of an added seal is preserved.
    missing = (weights < .08).astype(np.uint8)
    if missing.all():
        return planar
    offsets = _mesh_average(flow * support[..., None]) / np.maximum(weights[..., None], .01)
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
    camera_visible = None if visible.all() else visible
    corrected = cv2.remap(rgb, camera, None, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    score = _contrast_agreement(contrast, _print_contrast(_neutral_print(corrected, printed_red)),
                                visible)
    if score < max(.97, min_score, baseline + .02):
        return planar
    return Alignment(Image.fromarray(corrected), planar.matrix, score,
                     f"已依局部印刷框線校正，框線吻合 {score:.0%}。", offsets=offsets,
                     visible=camera_visible)


def _track_printed_corners(reference, scene, seed):
    """Correct the extrapolation from a single frame using widely spaced print."""
    corners = _template_print(reference.shape, reference.tobytes()).corners
    if corners is None or len(corners) < 12:
        return None
    page = cv2.warpPerspective(scene, seed, reference.shape[::-1],
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    page = normalize_lighting(cv2.medianBlur(page, 3))
    tracked, status, error = cv2.calcOpticalFlowPyrLK(reference, page, corners, None)
    good = (status.ravel() != 0) & (error.ravel() < 80)
    if good.sum() < 12:
        return None
    correction, inliers = cv2.findHomography(corners[good], tracked[good], cv2.RANSAC, 4)
    if correction is None or inliers.sum() < 12:
        return None
    support = corners[good][inliers.ravel() != 0]
    if cv2.contourArea(cv2.convexHull(support)) < .15 * reference.size:
        return None
    return seed @ correction


def _align_by_rules(rgb, template, pixels, min_score, zones):
    """Return only a verified frame-based fit. None requests the original solver."""
    scene, _ = _scaled(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    reference = np.asarray(template.convert("L"))
    seed = _rule_homography(scene, reference)
    if seed is None:
        return None
    estimate = _track_printed_corners(reference, scene, seed)
    if estimate is None:
        return None
    # cv2.resize maps pixel centres. Account for rounding on each axis separately.
    sx, sy = rgb.shape[1] / scene.shape[1], rgb.shape[0] / scene.shape[0]
    matrix = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ estimate
    if _projected_frame(matrix, template.size) is None:
        return None
    visible = _camera_visibility(rgb.shape[:2], matrix, template.size)
    if not visible.all() and (zones is None or not visible[zones != 0].all()):
        return None
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    # Judge the original camera pixels across the whole form, including print
    # outside the matched cell. A small tracking residual alone is insufficient.
    page = cv2.warpPerspective(rgb, matrix, template.size, flags=flags, borderValue=(255, 255, 255))
    printed_red, _, _, _, contrast = _warp_reference(template.size, pixels)
    page_print = _neutral_print(page, printed_red)
    score = _contrast_agreement(contrast, _print_contrast(page_print), visible)
    if score >= max(.97, min_score):
        return Alignment(Image.fromarray(page), matrix, score, f"已依印刷框線定位，框線吻合 {score:.0%}。",
                         visible=None if visible.all() else visible)
    if .75 <= score < .97:
        planar = Alignment(None, matrix, score, "")
        result = _refine_local_warp(rgb, template.size, pixels, planar, zones, min_score,
                                    page_print=page_print)
        if result.ok:
            return result
    return None


@lru_cache(maxsize=1)
def _zone_anchors(reference, dtype, pixels):
    """Flat indices of printed pixels along each zone boundary, including holes."""
    zones = np.frombuffer(pixels, dtype).reshape(reference.gray.shape)
    rim = np.ones((11, 11), np.uint8)
    anchors = []
    for label in np.flatnonzero(np.bincount(zones.ravel())):
        if label == 0:
            continue
        border = cv2.morphologyEx(np.uint8(zones == label), cv2.MORPH_GRADIENT, rim)
        indices = np.flatnonzero(reference.strong & (border != 0))
        if indices.size >= 40:
            anchors.append((label, indices))
    return tuple(anchors)


def _check_registration(result, template, zones):
    """Check local print support and missing margins on the final template grid."""
    reference = _template_print(template.size[::-1], template.convert("L").tobytes())
    ref = reference.gray
    observed = np.asarray(result.image.convert("L"))
    kernel = np.ones((5, 5), np.uint8)
    if zones is not None:
        # A strong global score can hide a displaced or missing cell. Use
        # the same ridge evidence as frame matching, only where the template
        # actually has printing near a zone boundary (including holes).
        near = cv2.dilate(_print_contrast(normalize_lighting(observed)), kernel) > 16
        for label, indices in _zone_anchors(reference, zones.dtype, zones.tobytes()):
            # Visibility belongs to this photo only. Never edit the cached anchors.
            if result.visible is not None:
                indices = indices[result.visible.ravel()[indices]]
            count = indices.size
            if count >= 40 and np.count_nonzero(near.ravel()[indices]) < count / 2:
                return Alignment(None, result.matrix, result.score,
                                 f"第 {label} 欄邊界附近的印刷與票樣不符，請核對版型或重新拍攝。")

    # Compare only locally uniform reference pixels. Allow a global exposure
    # shift and the measured variation across the image, in either direction.
    uniform = reference.uniform
    if result.visible is not None:
        uniform = uniform & result.visible
    residual = cv2.subtract(observed, ref, dtype=cv2.CV_16S)
    sample = residual[::4, ::4][uniform[::4, ::4]]
    if not sample.size:
        return result
    shift = int(np.median(sample))
    mad = np.median(np.abs(sample - shift))
    unusual = uniform & (np.abs(residual - shift) > max(64, 6 * mad))
    if not unusual.any():
        return result

    # Only discount sustained bands reaching the visible boundary. Padding
    # can precede the first camera pixel, but cannot contribute to band size.
    h, w = ref.shape
    width = max(5, min(h, w) // 80) | 1
    bands = np.zeros_like(unusual)
    continuous = unusual if result.visible is None else unusual | ~result.visible
    for mask, path, output in ((unusual, continuous, bands), (unusual.T, continuous.T, bands.T)):
        span = max(width, mask.shape[1] // 4) | 1
        # Measure depth from each column's own edge before checking span,
        # so a sloping crop need not contain a full axis-aligned rectangle.
        for rows in (slice(None), slice(None, None, -1)):
            run = np.logical_and.accumulate(path[rows], axis=0) & mask[rows]
            deep = np.count_nonzero(run, axis=0, keepdims=True) >= width
            wide = cv2.morphologyEx(deep.astype(np.uint8), cv2.MORPH_OPEN,
                                    np.ones((1, span), np.uint8), borderValue=0)
            output[rows] |= run & (wide != 0)
    if not bands.any():
        return result
    if zones is None or np.any(bands & (zones != 0)):
        return Alignment(None, result.matrix, result.score, "判讀區域邊緣與票樣不符。", incomplete=True)
    # Check coverage before preserving red strokes for mark review. Warm
    # wood can also fall inside the red hue range, but skews toward yellow.
    aligned = np.array(result.image)
    red, excess = red_ink(aligned)
    yellow = cv2.subtract(aligned[..., 1], aligned[..., 2], dtype=cv2.CV_16S)
    bands &= ~((red != 0) & (excess > 2 * yellow))
    if not bands.any():
        return result
    visible = ~bands if result.visible is None else result.visible & ~bands
    aligned[bands] = 255
    return replace(result, image=Image.fromarray(aligned), visible=visible)


def align_to_template(image, template, min_score=ALIGN_MIN_SCORE, *, zones=None):
    """Warp a scanned ballot into the template's pixel grid.

    Try printed frames and sparse corner tracking before ORB and ECC.
    The scan must cover every nonzero zone pixel (the whole template if omitted).
    """
    original = np.asarray(image.convert("RGB"))
    if zones is not None and zones.shape != (template.height, template.width):
        raise ValueError("分區遮罩與空白票樣的像素尺寸須相同。")
    result = _align_page(original, template, min_score, zones)
    if not result.ok:
        return result
    return _check_registration(result, template, zones)


def _align_page(rgb, template, min_score, zones):
    image_size = rgb.shape[1::-1]
    pixels = (template if template.mode == "RGB" else template.convert("RGB")).tobytes()
    flat_template = _template_plane(template.size, pixels)
    flat_image = None
    # An exact blank contains no added marks whose ownership could change.
    use_identity = image_size == template.size and (
        not _ambiguous_scan_orientation(template.size, pixels) or rgb.tobytes() == pixels
    )
    identity_score = 0.
    if use_identity:
        # Most scans from a fixed scanner are already registered: keep the
        # original pixels (no resampling blur) when the printing lines up.
        flat_image = flatten_paper(rgb)
        identity_score = edge_agreement(flat_template, flat_image, tolerance=1)
        if (
            identity_score >= max(0.99, min_score)
            and edge_agreement(flat_image, flat_template) >= min_score
        ):
            return Alignment(
                Image.fromarray(rgb),
                np.eye(3),
                identity_score,
                f"影像已與空白票樣對齊，印刷框線吻合 {identity_score:.0%}。",
            )
    try:
        result = _align_by_rules(rgb, template, pixels, min_score, zones)
    except cv2.error:
        # Degenerate frames or a failed optical-flow solve are not fatal.
        result = None
    if result is not None:
        return result

    if flat_image is None:
        flat_image = flatten_paper(rgb)
    flat = _RegistrationPlane(flat_image, flat_template)

    @lru_cache(maxsize=1)
    def luminance_plane():
        return _RegistrationPlane(_luminance(rgb), _template_plane(template.size, pixels, luminance=True))

    # Only a rejection shortcut. Keep every original seed and stopping criterion
    # for the normal solver, including scans with a plausible identity fit.
    if min_score >= ALIGN_MIN_SCORE and identity_score < .75:
        mismatch = _layout_mismatch(flat, luminance_plane)
        if mismatch is not None:
            return mismatch

    used_sampling = False
    preview_seed = estimate = None

    def sample(scene, reference, matrix, criteria):
        nonlocal used_sampling
        # Use dense ECC directly when the seed already puts the page at the frame edge.
        if not _inside_camera(matrix, reference.shape[::-1], scene.shape[::-1]):
            return None
        refined = _sampled_ecc(scene, reference, matrix, criteria,
                               estimate=estimate if matrix is preview_seed else None)
        if refined is not None:
            used_sampling = True
        return refined

    local_results = {}

    def try_local(planar, *, allow_sampled=False):
        # Callers opt in to a sampled fit after checking its full-size printing and coverage.
        if used_sampling and not allow_sampled:
            return planar
        # A dense retry can recreate the same matrix. The score also affects acceptance.
        candidate = (planar.score, tuple(planar.matrix.flat))
        if candidate not in local_results:
            result = _refine_local_warp(rgb, template.size, pixels, planar, zones, min_score)
            local_results[candidate] = result if result.offsets is not None else None
        return local_results[candidate] or planar

    # On fully framed photographs the first dense fit may only be used to
    # check a second, independently converged fit. Try that check directly
    # with the coarse estimate. Never return the coarse transform itself.
    if image_size != template.size:
        preview_seed = flat.seed(_feature_homography)
        estimate, correlation = _preview_ecc(flat, preview_seed)
        # A strong coarse match usually passes the ordinary edge check.
        # Reuse its estimate there without building a full luminance plane.
        if estimate is not None and correlation < _STRONG_ECC:
            confirmed = _verify_preview(flat, preview_seed, estimate, luminance_plane,
                                        zones, min_score)
            if confirmed is not None:
                corrected = try_local(confirmed, allow_sampled=True)
                if corrected.offsets is not None:
                    return corrected

    result = _align_once(rgb, flat, luminance_plane, min_score, zones, sample, try_local,
                         use_identity=use_identity)
    if used_sampling and not (result.ok and result.score >= min(1.0, min_score + .01)
                              and _inside_camera(result.matrix, template.size, image_size)):
        # Recheck uncertain sampled fits from the original seeds.
        used_sampling = False
        result = _align_once(rgb, flat, luminance_plane, min_score, zones, None, try_local,
                             use_identity=use_identity)
    # Only refine an identifiable, imperfect planar fit. Clipped photographs
    # and unrelated forms must not acquire a new candidate area by warping.
    if result.matrix is not None and not result.incomplete and .75 <= result.score < .97:
        return try_local(result, allow_sampled=True)
    return result


def _layout_mismatch(flat, luminance_plane):
    """Reject a consistently located form with incompatible printing before dense ECC."""
    # Keep at least 128 pixels per axis on both sides of the quarter-scale probe.
    min_side = 4 * 128
    if min(*flat.small_template.shape, *flat.small_image.shape) < min_side:
        return None
    h, w = flat.template.shape
    corners = np.float32([[(0, 0), (w, 0), (w, h), (0, h)]])
    # _coarse_ecc downsamples once more, so the probe sees 1/16 of the pixels.
    up = np.diag([2., 2., 1.])
    down = np.diag([.5, .5, 1.])
    fits = []
    # Reuse the fallback solver's seeds. A well-correlated seed vetoes early rejection.
    for get_plane, estimate in ((lambda: flat, _feature_homography),
                                (luminance_plane, _feature_homography),
                                (luminance_plane, _rule_homography)):
        plane = get_plane()
        start = plane.seed(estimate)
        if start is None:
            continue
        if _seed_correlation(plane.small_image, plane.small_template, start) >= .55:
            return None
        try:
            fit, correlation = _coarse_ecc(
                cv2.pyrDown(plane.small_image), cv2.pyrDown(plane.small_template),
                down @ start @ up, (_ECC_CRITERIA[0], 15, .0005), 0,
            )
        except cv2.error:
            # A failed probe contributes no evidence in either direction.
            continue
        if not np.isfinite(correlation) or correlation >= .68 or not np.isfinite(fit).all():
            return None
        matrix = plane.to_camera(up @ fit @ down)
        score, visible = luminance_plane().verify(matrix)
        # Leave two percentage points below the local warp floor (.75) for refinement.
        if score >= .73:
            return None
        projected = cv2.perspectiveTransform(corners, matrix)
        if (score >= .25 and visible.mean() >= .60 and cv2.isContourConvex(projected)
                and cv2.contourArea(projected, oriented=True) > 0):
            # A large camera frame can still contain a small ballot.
            edges = projected - np.roll(projected, 1, axis=1)
            if np.linalg.norm(edges, axis=-1).min() * plane.image_scale < min_side:
                return None
            fits.append((score, projected))

    # Require two estimates to locate the same area of the photograph.
    # Never pass a provisional transform on to candidate attribution.
    for (a, first), (b, second) in combinations(fits, 2):
        distances = np.linalg.norm(first - second, axis=-1)
        if distances.mean() <= .07 * min(flat.image.shape):
            return Alignment(None, None, max(a, b), "初步比對發現印刷配置不符，請確認選票版型或重新拍攝。")
    return None


def _preview_ecc(flat, seed):
    scene, template = flat.small_image, flat.small_template
    if (seed is None or min(template.shape) < 256
            or not _inside_camera(seed, template.shape[::-1], scene.shape[::-1])
            or _seed_correlation(scene, template, seed) >= _STRONG_ECC):
        return None, None
    flat.preview_inputs = _ecc_input(scene), _ecc_input(template)
    try:
        return _coarse_ecc(*flat.preview_inputs, seed, _ECC_CRITERIA, 0)
    except cv2.error:
        return None, None


def _verify_preview(flat, seed, estimate, luminance_plane, zones, min_score):
    w, h = flat.template.shape[::-1]
    matrix = flat.to_camera(estimate)
    if not _inside_camera(matrix, (w, h), flat.image.shape[::-1]):
        return None
    verify = luminance_plane().verify
    score, visible = verify(matrix)
    # Keep a guard band around both thresholds since the first fit has
    # not had its two dense iterations. Both fits must be in the same band.
    upper = min(.97, min_score + .01)
    margin = .001
    if not .75 + margin <= score < upper - margin:
        return None
    if not np.all(visible if zones is None else visible[zones != 0]):
        return None
    corners = np.float32([[(0, 0), (w, 0), (w, h), (0, h)]])
    preview = Alignment(None, matrix, score, "")
    confirmed = _confirm_sampled_fit(flat, seed, preview, corners, verify, zones)
    if confirmed is not None and abs(confirmed.score - score) < margin:
        return confirmed
    return None


def _confirm_sampled_fit(flat, seed, first, corners, verify, zones):
    """Check an interior photo on the other sampling grid before a local warp."""
    matrix = flat.confirm(seed)
    if (matrix is None or not _inside_camera(matrix, flat.template.shape[::-1], flat.image.shape[::-1])
            or _corner_shift(corners, first.matrix, matrix) >= .25):
        return None
    score, covered = verify(matrix)
    if not (.75 <= score < .97 and abs(first.score - score) < .01):
        return None
    if not np.all(covered if zones is None else covered[zones != 0]):
        return None
    return Alignment(None, matrix, score, "")


def _align_once(rgb, flat, luminance_plane, min_score, zones, sample_ecc, try_local, *,
                use_identity=False):
    h, w = flat.template.shape
    same_size = rgb.shape[:2] == (h, w)
    candidates = []
    if use_identity:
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

        verify = gray_plane.verify

        if best.matrix is not None:
            score, visible = verify(best.matrix)
            best = Alignment(best.image, best.matrix, score, "")
            # Confirm a marginal fit from the original seed on a second grid,
            # then converge densely. If either the geometry or the full-size
            # print check disagrees, restart densely from the original seed.
            local = best
            interior_photo = not same_size and _inside_camera(best.matrix, (w, h), rgb.shape[1::-1])
            if (interior_photo and sample_ecc is not None
                    and .75 <= score < min(.97, min_score + .01)):
                confirmed = _confirm_sampled_fit(flat, found, best, corners, verify, zones)
                if confirmed is not None:
                    corrected = try_local(confirmed, allow_sampled=True)
                    if corrected.offsets is not None:
                        return corrected
                matrix = flat.refine(found, None)
                matrix /= matrix[2, 2]
                interior_photo = (_inside_camera(matrix, (w, h), rgb.shape[1::-1])
                                  and _corner_shift(corners, best.matrix, matrix) < 1.)
                if interior_photo:
                    local_score, visible = verify(matrix)
                    local = Alignment(None, matrix, local_score, "")
            # An identifiable, fully visible photo may try the same local
            # correction used at the end of the search. Only a verified warp wins.
            local_floor = .75 if interior_photo else max(.75, min_score)
            if (local_floor <= local.score < .97
                    and np.all(visible if zones is None else visible[zones != 0])):
                corrected = try_local(local, allow_sampled=interior_photo)
                if corrected.offsets is not None:
                    return corrected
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
            score, _ = verify(matrix)
            if score > best.score:
                aligned = cv2.warpPerspective(
                    rgb, matrix, (w, h), flags=flags, borderValue=(255, 255, 255)
                )
                best = Alignment(Image.fromarray(aligned), matrix, score, "")
    if best.matrix is None or best.score < min_score:
        return Alignment(None, best.matrix, best.score,
                         f"對齊後框線只吻合 {best.score:.0%}（需 {min_score:.0%}），可能不是同版選票或影像變形過大。")
    visible = _camera_visibility(rgb.shape[:2], best.matrix, (w, h))
    full_frame = visible.all()
    if not full_frame and (zones is None or not visible[zones != 0].all()):
        return Alignment(None, best.matrix, best.score, "掃描範圍未涵蓋完整判讀區域，請人工複核。", incomplete=True)
    return Alignment(best.image, best.matrix, best.score, f"已對齊空白票樣，印刷框線吻合 {best.score:.0%}。",
                     visible=None if full_frame else visible)


def _glare_between_rules(brightness, white, paper, zones, side):
    # A small saturated spot can hide a whole impression between two intact
    # rules. Look for a stamp-sized white plateau surrounded by darker paper.
    plateau = paper & (brightness >= .985 * white)
    radius = cv2.distanceTransform(plateau.astype(np.uint8), cv2.DIST_L2, 5)
    centres = (zones != 0) & (radius > .20 * side)
    if not centres.any():
        return None

    def ring_sum(values):
        plane = values.astype(np.float32)
        outer = cv2.boxFilter(plane, -1, (side * 2 + 1,) * 2, normalize=False)
        inner = cv2.boxFilter(plane, -1, (side, side), normalize=False)
        return outer - inner

    count = ring_sum(paper)
    dim = ring_sum(paper & (brightness < .89 * white))
    centres &= (count > side**2) & (dim > .80 * count)
    if centres.any():
        point = np.unravel_index(np.where(centres, radius, 0).argmax(), zones.shape)
        return Retake(RetakeCode.GLARE.value, f"第 {zones[point]} 欄附近有大片反光，可能遮住印跡。請避開反光後重拍。")
    return None


class _CaptureReference:
    """Fixed paper and rule statistics for the glare tests."""

    def __init__(self, ref, zones):
        self.paper = cv2.inRange(ref, (236, 236, 236), (255, 255, 255)) != 0
        self.zone_paper = self.paper & zones
        self.gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
        # Inspect an area about a stamp wide, including nearby printing.
        self.side = max(15, min(self.paper.shape) // 8) | 1
        dark = (self.gray < 64).astype(np.uint8)
        # Long rules stay in place even when names or portraits change.
        length = max(5, self.side // 2)
        horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
        vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
        self.printed = (horizontal | vertical) != 0
        self.paper_count = self.window_sum(self.paper)
        self.ink_count = self.window_sum(self.printed)
        self.supported = (zones & (self.paper_count > .45 * self.side**2)
                          & (self.ink_count > .01 * self.side**2))

    def window_sum(self, values):
        return cv2.boxFilter(values.astype(np.float32), -1, (self.side, self.side), normalize=False)


@lru_cache(maxsize=1)
def _capture_reference(size, pixels, zone_pixels):
    # Cache by content so in-place edits to either the blank or its zones take
    # effect immediately. The actual label numbers are read from the live layout.
    w, h = size
    ref = np.frombuffer(pixels, np.uint8).reshape(h, w, 3)
    zones = np.frombuffer(zone_pixels, np.bool_).reshape(h, w)
    return _CaptureReference(ref, zones)


def capture_issue(alignment: Alignment, layout: Layout) -> Retake | None:
    """Decide whether a registered photo has enough information for a vote reading."""
    if alignment.incomplete:
        return Retake(RetakeCode.INCOMPLETE.value, "候選人欄位未完整入鏡。請將整張票放入畫面後重拍。")
    if not alignment.ok:
        return Retake(RetakeCode.ALIGN_FAILED.value, "請確認版型相符，將鏡頭對正整張票後重拍。")

    template = layout.template
    pixels = (template if template.mode == "RGB" else template.convert("RGB")).tobytes()
    ref = _capture_reference(template.size, pixels, (layout.labels != 0).tobytes())
    if not ref.zone_paper.any():
        return None
    rgb = np.asarray(alignment.image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = cv2.medianBlur(gray, 3)
    # Camera exposure and white balance can move a clipped plateau below 255.
    white = np.percentile(brightness[ref.zone_paper], 99.9)
    paper, printed, supported = ref.paper, ref.printed, ref.supported
    paper_count, ink_count = ref.paper_count, ref.ink_count
    window_sum = ref.window_sum

    def rule_ink(image, white_level):
        # Average across the stroke and its blurred edges. Resampling spreads
        # ink across pixels, while flare reduces the total darkness in the band.
        band = cv2.blur(image, (11, 11))
        return window_sum(cv2.subtract(float(white_level), band) * printed)

    # A small contrast loss is meaningful only on a clipped plateau. Smooth
    # white stock can be close to the white point without piling up there.
    saturated = ((window_sum(paper & (brightness >= .99 * white)) >= .84 * paper_count)
                 & (window_sum(paper & (gray >= white)) >= .5 * paper_count))
    bright = window_sum(paper & (brightness >= .94 * white)) >= .84 * paper_count
    if not np.any(supported & bright):
        return _glare_between_rules(brightness, white, paper, layout.labels, ref.side)
    # Allow one pixel of registration error at printed edges.
    darkest = cv2.erode(gray, np.ones((3, 3), np.uint8))
    rule_level = window_sum(darkest * printed) / np.maximum(1, ink_count)
    paper_level = window_sum(brightness * paper) / np.maximum(1, paper_count)
    contrast = 1 - rule_level / np.maximum(1, paper_level)
    # Uniform blur softens rules across the page. A flare reduces contrast
    # locally compared with the other rules in this same photograph.
    typical = np.median(contrast[supported])
    loss = typical - contrast
    # Sensor noise can dither the clipped plateau. Require stronger print loss there.
    # Absolute contrast also catches a flare covering most of the comparison rules.
    # A curved rule may sit a few pixels away from its template position.
    # Look for surviving nearby ink before declaring a bright rule erased.
    nearby = cv2.erode(gray, np.ones((7, 7), np.uint8))
    nearby_level = window_sum(nearby * printed) / np.maximum(1, ink_count)
    nearby_contrast = 1 - nearby_level / np.maximum(1, paper_level)
    erased = bright & (nearby_contrast < np.maximum(.18, .30 * typical))
    # A window grazing a rule may miss its darkest row. Confirm the loss
    # over the wider neighbourhood and require adjacent windows to agree.
    faded = supported & saturated & (loss >= .10)
    if faded.any():
        nearby_loss = np.median(nearby_contrast[supported]) - nearby_contrast
        faded &= nearby_loss >= .05
    if faded.any():
        # Account for different rule widths on the blank and the overall
        # contrast of this photo before treating a local drop as glare.
        expected = rule_ink(ref.gray, 255)
        retained = rule_ink(gray, white) / np.maximum(1, expected)
        faded &= retained < .95 * np.median(retained[supported])
        kernel = np.ones((3, 3), np.uint8)
        faded = cv2.morphologyEx(faded.astype(np.uint8), cv2.MORPH_OPEN, kernel) != 0
    affected = faded | (supported & erased)
    if not affected.any():
        return _glare_between_rules(brightness, white, paper, layout.labels, ref.side)
    # A window can straddle columns. Report the column with the widest affected area.
    column = np.bincount(layout.labels[affected]).argmax()
    return Retake(RetakeCode.GLARE.value, f"第 {column} 欄附近局部過曝，印刷線條對比不足。請避開反光後重拍。")
