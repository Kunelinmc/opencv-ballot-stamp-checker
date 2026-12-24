"""Application service: ballot inspection pipeline, blank comparison, and review state."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from alignment import align_to_template, capture_issue, printed_lines_match
from layout import suggest_columns
from models import (
    PRIVATE_SEALS,
    Field,
    Layout,
    Mark,
    MarkKind,
    PreparedBallot,
    Reading,
    Retake,
    RetakeCode,
    ReviewSummary,
    VoteStatus,
    is_identical_image,
    load_photo,
)
from recognition import find_marks, intersects, read_vote


@dataclass(frozen=True)
class Progress:
    step: int
    total: int
    label: str


def detect_with_reference(image, blank, visible=None):
    marks = find_marks(image, blank, visible=visible)
    matches = (visible is None or visible.all()) and is_identical_image(image, blank)
    return marks, matches


def prepare_ballot(source, layout: Layout | None, *, report=lambda _: None) -> PreparedBallot:
    report(Progress(1, 5, "準備選票影像"))
    if not isinstance(source, Image.Image):
        source = load_photo(source)
    image, matrix, offsets, note, aligned = source, np.eye(3), None, "", None
    retake = None
    blank = layout.template if layout is not None else None
    if blank is not None:
        report(Progress(2, 5, "對齊空白票樣"))
        aligned = align_to_template(source, blank, zones=layout.labels)
        report(Progress(3, 5, "檢查票面完整性與影像品質"))
        note = aligned.message
        retake = capture_issue(aligned, layout)
        if retake:
            layout, fields, marks, matches = None, [], [], False
        else:
            image, matrix, offsets = aligned.image, aligned.matrix, aligned.offsets
            fields = layout.fields()
            report(Progress(4, 5, "偵測印跡與比對章型"))
            marks, matches = detect_with_reference(image, blank, aligned.visible)
    else:
        layout = None
        report(Progress(2, 5, "準備原圖色彩"))
        image = source.convert("RGB")
        report(Progress(3, 5, "定位候選人欄位"))
        fields = [Field("", box) for box in suggest_columns(image)]
        report(Progress(4, 5, "偵測印跡與比對章型"))
        marks, matches = find_marks(image), False

    if not retake:
        report(Progress(5, 5, "判讀圈選位置與候選人歸屬" if layout is not None else "整理印跡供複核"))
    summary = review_ballot(
        marks, fields, active_layout=layout, using_blank=layout is not None,
        matches_blank=matches, retake=retake,
    )
    return PreparedBallot(
        source, image, matrix, layout, fields, marks, matches, note, retake,
        summary=summary, offsets=offsets, alignment=aligned,
    )


def _dark_surround(blank):
    """Find a dark surround without counting printed rules as connections."""
    dark = cv2.inRange(np.asarray(blank), (0, 0, 0), (124, 124, 124))
    width = max(5, min(blank.size) // 40) | 1
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((width, width), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    spans = ((stats[:, cv2.CC_STAT_WIDTH] == blank.width)
             & (stats[:, cv2.CC_STAT_HEIGHT] == blank.height))
    spans[0] = False
    return spans[labels]


def compare_blank(path, image, fields, *, report=lambda _: None):
    report(Progress(1, 4, "讀取空白票樣"))
    blank = load_photo(path)
    report(Progress(2, 4, "核對票面與印刷框線"))
    matches = is_identical_image(image.convert("RGB"), blank)
    if not printed_lines_match(image, blank):
        raise ValueError("請使用尺寸相同且印刷框線已對齊的空白票樣。")
    # A disputed template match still disqualifies a reference as blank.
    report(Progress(3, 4, "檢查空白票樣是否已有圈印"))
    stamps = (MarkKind.OFFICIAL, MarkKind.REVERSED, MarkKind.OVERLAPPING)
    if any((mark.template_kind or mark.kind) in stamps for mark in find_marks(blank)):
        raise ValueError("參考圖上已偵測到圈印，請改用尚未圈選的空白票樣。")
    report(Progress(4, 4, "比對選票印跡"))
    if fields is None:
        fields = [Field("", box) for box in suggest_columns(image)]

    # A red stroke can be brighter than dark printing. Only suppress
    # unclassified changes entirely on the surrounding background.
    surround = None

    def added_ink(mark):
        nonlocal surround
        if mark.kind != MarkKind.UNKNOWN_SHAPE or mark.template_kind or mark.pixels is None:
            return True
        if any(intersects(mark.box, field.box) for field in fields):
            return True
        if surround is None:
            surround = _dark_surround(blank)
        x, y, right, bottom = mark.box
        return not surround[y:bottom + 1, x:right + 1][mark.pixels].all()

    marks = [mark for mark in find_marks(image, blank) if added_ink(mark)]
    return marks, matches, fields


def can_compare_blank(image, active_layout, retake: Retake | None) -> bool:
    return image is not None and active_layout is None and (
        retake is None or retake.code == RetakeCode.ALIGN_FAILED
    )


def polar_details(mark: Mark) -> str:
    result = mark.polar
    if result is None:
        return ""
    if result.kind == mark.template_kind:
        verdict = "模板與極座標相符"
    else:
        finding = result.reason if result.kind == MarkKind.UNKNOWN_SHAPE else result.kind
        verdict = f"模板判為{mark.template_kind}，極座標判讀不符（{finding}）"
    parts = [verdict]
    if result.ring_coverage is not None:
        parts.append(f"外圈 {result.ring_coverage:.1%}")
    if result.branch_deg is not None:
        parts.append(f"夾角 {result.branch_deg:+.1f}°")
    return "　".join(parts)


def review_ballot(
    marks: list[Mark],
    fields: list[Field],
    *,
    active_layout: Layout | None,
    using_blank: bool,
    matches_blank: bool,
    retake: Retake | None,
) -> ReviewSummary:
    """Compute vote reading and UI display fields without touching any widgets."""
    # Only an aligned layout supplies candidate names and ownership zones.
    if retake:
        reading = Reading(VoteStatus.UNREAD.value, retake.message, (), (), ())
    else:
        reading = read_vote(
            marks,
            fields if active_layout is not None else [],
            matches_blank=matches_blank,
            compared_blank=using_blank,
            zones=active_layout.labels if active_layout is not None else None,
        )

    mark_items = []
    for i, (mark, hits) in enumerate(zip(marks, reading.assignments), 1):
        kind = "官方圈選章圖樣相符" if mark.kind == MarkKind.OFFICIAL else mark.kind
        place = "、".join(hits)
        mark_items.append(f"{i}　{kind}" + (f"　·　{place}" if place else ""))

    field_items = []
    for i, field in enumerate(fields, 1):
        hits = sum(field.name in owners for owners in reading.assignments)
        count = f"　·　{hits} 處印跡" if hits else ""
        field_items.append(f"欄 {i}　{field.name or '未對應名單'}{count}")

    if retake:
        state = VoteStatus.REVIEW.value if retake.code == RetakeCode.INCOMPLETE else VoteStatus.RETAKE.value
        metrics = VoteStatus.UNREAD.value
        reason = retake.message
    elif active_layout is not None:
        state = reading.status
        reason = reading.reason
        certain = "、".join(reading.names)
        possible = {name for owners in reading.assignments for name in owners}
        if certain:
            metrics = "可歸屬　" + certain
        elif possible:
            metrics = "涉及欄位　" + "、".join(f.name for f in fields if f.name in possible)
        else:
            metrics = "候選人歸屬未定"
    else:
        state = VoteStatus.REVIEW.value
        metrics = ""
        reason = "無法依目前版型判定候選人歸屬。請載入相符的分區遮罩後重新開啟影像。"

    known = sum(m.kind == MarkKind.OFFICIAL for m in marks)
    suspect = sum(m.kind in PRIVATE_SEALS for m in marks)
    summary = f"圖樣相符 {known}　疑似私章 {suspect}　其餘待查 {len(marks) - known - suspect}"
    mark_summary = (
        ""
        if retake
        else summary
        + ("　已比對底圖" if using_blank else "")
        + ("（顯示前 150 處）" if len(marks) > 150 else "")
    )
    return ReviewSummary(
        reading=reading,
        state=state,
        metrics=metrics,
        reason=reason,
        mark_items=tuple(mark_items),
        field_items=tuple(field_items),
        mark_summary=mark_summary,
    )
