"""Shared domain models, status constants, and image loading helpers."""
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageOps


class MarkKind(str, Enum):
    OFFICIAL = "圈選章"
    REVERSED = "疑似反印"
    SQUARE_SEAL = "疑似方框私章"
    ROUND_SEAL = "疑似圓框私章"
    UNKNOWN_SHAPE = "形狀待查"
    OVERLAPPING = "重疊圈印（章型待查）"
    DARK_OFFICIAL = "圈選圖樣相符，印色待查"
    IMAGE_EDGE = "影像邊緣"


PRIVATE_SEALS = frozenset({MarkKind.SQUARE_SEAL, MarkKind.ROUND_SEAL})


class VoteStatus(str, Enum):
    VALID = "位置初判有效"
    INVALID = "疑似無效"
    REVIEW = "需複核"
    NEEDS_FIELDS = "待設定欄位"
    UNREAD = "未判讀"
    RETAKE = "需重拍"


class RetakeCode(str, Enum):
    INCOMPLETE = "範圍不全"
    ALIGN_FAILED = "對齊失敗"
    GLARE = "局部過曝"


@dataclass(frozen=True)
class Field:
    name: str
    box: tuple[int, int, int, int]  # inclusive, in original image pixels


@dataclass(frozen=True)
class PolarResult:
    kind: str
    reason: str
    ring_coverage: float | None = None
    peaks_deg: tuple[float, ...] = ()
    diameter_error_deg: float | None = None
    branch_deg: float | None = None


@dataclass(frozen=True)
class Mark:
    box: tuple[int, int, int, int]
    kind: str
    strength: float
    # Ink pixels inside ``box`` (same shape as the box). Used for zone shares.
    pixels: np.ndarray | None = field(default=None, compare=False, repr=False)
    # Only single template matches are cross-checked. Keep both observations
    # even when their disagreement changes the final kind to UNKNOWN_SHAPE.
    template_kind: str | None = field(default=None, compare=False)
    polar: PolarResult | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Reading:
    status: str
    reason: str
    names: tuple[str, ...]
    assignments: tuple[tuple[str, ...], ...]
    owners: tuple[str | None, ...]


def mask_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Inclusive bounds without materializing the coordinates of every set pixel."""
    # OpenCV 4.9's boundingRect can miss the last pixel of a short run on
    # unaligned rows. Project onto each axis to include even isolated pixels.
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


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
            box = mask_bounds(self.labels == i)
            if box is None:
                raise ValueError(f"遮罩中找不到第 {i} 區。")
            result.append(Field(name, box))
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


@dataclass(frozen=True)
class Alignment:
    image: Image.Image | None  # scan resampled into template pixels
    matrix: np.ndarray | None  # 3x3, template coordinates -> scan coordinates
    score: float  # share of printed template edges found in the result
    message: str
    incomplete: bool = False  # missing or unsupported pixels in the required area
    offsets: np.ndarray | None = field(default=None, repr=False, compare=False)
    # Valid input samples, excluding fill and unreliable margins. None means full coverage.
    visible: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def ok(self):
        return self.image is not None


@dataclass(frozen=True)
class Retake:
    code: str
    message: str


@dataclass(frozen=True)
class ReviewSummary:
    reading: Reading
    state: str
    metrics: str
    reason: str
    mark_items: tuple[str, ...]
    field_items: tuple[str, ...]
    mark_summary: str


@dataclass
class PreparedBallot:
    source: Image.Image
    image: Image.Image
    matrix: np.ndarray
    layout: Layout | None
    fields: list[Field]
    marks: list[Mark]
    matches_blank: bool
    note: str
    retake: Retake | None
    summary: ReviewSummary
    offsets: np.ndarray | None = None
    alignment: Alignment | None = None


def load_photo(path):
    """Decode a ballot file exactly as it is displayed, including orientation and alpha."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        paper = Image.new("RGB", image.size, "white")
        paper.paste(image, mask=image.getchannel("A"))
        return paper


def is_identical_image(image, reference):
    """Return True when two RGB images have the same dimensions and identical pixels."""
    return (
        reference is not None
        and image.size == reference.size
        and ImageChops.difference(image, reference).getbbox() is None
    )
