"""Decide whether a registered photo has enough information for a vote reading."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from detect import Alignment, Layout


def load_photo(path):
    """Decode a ballot file exactly as it is displayed, including orientation and alpha."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        paper = Image.new("RGB", image.size, "white")
        paper.paste(image, mask=image.getchannel("A"))
        return paper


@dataclass(frozen=True)
class Retake:
    code: str
    message: str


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
        return Retake("局部過曝", f"第 {zones[point]} 欄附近有大片反光，可能遮住印跡。請避開反光後重拍。")
    return None


def capture_issue(alignment: Alignment, layout: Layout) -> Retake | None:
    if alignment.incomplete:
        return Retake("範圍不全", "候選人欄位未完整入鏡。請將整張票放入畫面後重拍。")
    if not alignment.ok:
        return Retake("對齊失敗", "請確認版型相符，將鏡頭對正整張票後重拍。")

    rgb = np.asarray(alignment.image)
    ref = np.asarray(layout.template)
    paper = ref.min(axis=2) > 235
    zone_paper = paper & (layout.labels != 0)
    if not zone_paper.any():
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = cv2.medianBlur(gray, 3)
    # Camera exposure and white balance can move a clipped plateau below 255.
    white = np.percentile(brightness[zone_paper], 99.9)
    reference_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    # Inspect an area about a stamp wide, including printing next to the
    # candidate zone. Intact black rules distinguish bright stock from flare.
    side = max(15, min(paper.shape) // 8) | 1
    dark = (reference_gray < 64).astype(np.uint8)
    # Use long rules as witnesses. Different names or photographs on a form
    # can change the text pixels while leaving both the rails and exposure intact.
    length = max(5, side // 2)
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    printed = (horizontal | vertical) != 0

    def window_sum(values):
        return cv2.boxFilter(values.astype(np.float32), -1, (side, side), normalize=False)

    paper_count = window_sum(paper)
    ink_count = window_sum(printed)
    # A small contrast loss is meaningful only on a clipped plateau. Smooth
    # white stock can be close to the white point without piling up there.
    saturated = ((window_sum(paper & (brightness >= .99 * white)) >= .84 * paper_count)
                 & (window_sum(paper & (gray >= white)) >= .5 * paper_count))
    bright = window_sum(paper & (brightness >= .94 * white)) >= .84 * paper_count
    supported = (layout.labels != 0) & (paper_count > .45 * side**2) & (ink_count > .01 * side**2)
    if not np.any(supported & bright):
        return _glare_between_rules(brightness, white, paper, layout.labels, side)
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
    affected = supported & ((saturated & (loss >= .10)) | erased)
    if not affected.any():
        return _glare_between_rules(brightness, white, paper, layout.labels, side)
    # A window can straddle columns. Report the column with the widest affected area.
    column = np.bincount(layout.labels[affected]).argmax()
    return Retake("局部過曝", f"第 {column} 欄附近局部過曝，印刷線條對比不足。請避開反光後重拍。")
