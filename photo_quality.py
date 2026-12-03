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


def _glare_between_rules(channel, paper, zones, side):
    # A small saturated spot can hide a whole impression between two intact
    # rules. Look for a stamp-sized white plateau surrounded by darker paper.
    plateau = paper & (cv2.medianBlur(channel, 3) >= 251)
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
    dim = ring_sum(paper & (channel < 228))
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
    weakest_channel = rgb.min(axis=2)
    if weakest_channel.max() < 240:
        return None
    ref = np.asarray(layout.template)
    paper = ref.min(axis=2) > 235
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
    saturated = window_sum(paper & (weakest_channel >= 253)) >= .84 * paper_count
    bright = window_sum(paper & (weakest_channel >= 240)) >= .84 * paper_count
    supported = (layout.labels != 0) & (paper_count > .45 * side**2) & (ink_count > .01 * side**2)
    if not np.any(supported & bright):
        return _glare_between_rules(weakest_channel, paper, layout.labels, side)
    # Allow one pixel of registration error at printed edges.
    darkest = cv2.erode(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), np.ones((3, 3), np.uint8))
    lift = window_sum((darkest.astype(np.float32) - reference_gray) * printed) / np.maximum(1, ink_count)
    # Noise introduced after saturation can dither white pixels. In that
    # case require much stronger evidence that dark printing was erased.
    erased = bright & (lift >= 190)
    evidence = np.where(supported & (saturated | erased), lift, 0)
    point = np.unravel_index(np.argmax(evidence), evidence.shape)
    if evidence[point] < 55:
        return _glare_between_rules(weakest_channel, paper, layout.labels, side)
    column = layout.labels[point]
    return Retake("局部過曝", f"第 {column} 欄附近局部過曝，印刷線條對比不足。請避開反光後重拍。")
