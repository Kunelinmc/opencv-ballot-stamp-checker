"""Application service: ballot inspection pipeline, blank comparison, and review state."""
from dataclasses import dataclass

import numpy as np
from PIL import Image

from alignment import align_to_template, capture_issue, isolate_paper, printed_lines_match
from detect import find_marks, read_vote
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
    VoteStatus,
    is_identical_image,
    load_photo,
)


@dataclass(frozen=True)
class ReviewSummary:
    reading: Reading
    state: str
    metrics: str
    reason: str
    mark_items: tuple[str, ...]
    field_items: tuple[str, ...]
    mark_summary: str
    can_confirm: bool


def detect_with_reference(image, blank):
    marks = find_marks(image, blank)
    matches = is_identical_image(image, blank)
    return marks, matches


def _paper_image(image):
    cleaned, mask = isolate_paper(np.asarray(image.convert("RGB")))
    return Image.fromarray(cleaned) if mask is not None else image


def prepare_ballot(source, layout: Layout | None) -> PreparedBallot:
    if not isinstance(source, Image.Image):
        source = load_photo(source)
    image, matrix, offsets, note, aligned = source, np.eye(3), None, "", None
    blank = layout.template if layout is not None else None
    if blank is not None:
        aligned = align_to_template(source, blank, zones=layout.labels)
        note = aligned.message
        retake = capture_issue(aligned, layout)
        if retake:
            return PreparedBallot(
                source, source, matrix, None, [], [], False, note, retake, alignment=aligned
            )
        image, matrix, offsets = aligned.image, aligned.matrix, aligned.offsets
        fields = layout.fields()
        marks, matches = detect_with_reference(image, blank)
    else:
        layout = None
        paper = _paper_image(source)
        fields = [Field("", box) for box in suggest_columns(paper)]
        marks, matches = find_marks(paper), False
    return PreparedBallot(
        source, image, matrix, layout, fields, marks, matches, note, None, offsets, alignment=aligned
    )


def compare_blank(path, image, fields):
    blank = load_photo(path)
    matches = is_identical_image(image.convert("RGB"), blank)
    reference = _paper_image(blank)
    page = reference if matches else _paper_image(image)
    if not printed_lines_match(page, reference):
        raise ValueError("請使用尺寸相同且印刷框線已對齊的空白票樣。")
    # A disputed template match still disqualifies a reference as blank.
    stamps = (MarkKind.OFFICIAL, MarkKind.REVERSED, MarkKind.OVERLAPPING)
    if any((mark.template_kind or mark.kind) in stamps for mark in find_marks(reference)):
        raise ValueError("參考圖上已偵測到圈印，請改用尚未圈選的空白票樣。")
    marks = find_marks(page, reference)
    if fields is None:
        fields = [Field("", box) for box in suggest_columns(page)]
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
    confirmed: bool,
    using_blank: bool,
    matches_blank: bool,
    retake: Retake | None,
) -> ReviewSummary:
    """Compute vote reading and UI display fields without touching any widgets."""
    # The layout proposes names; only confirmed names may own a detected mark.
    if retake:
        reading = Reading(VoteStatus.UNREAD.value, retake.message, (), (), ())
    else:
        reading = read_vote(
            marks,
            fields if confirmed else [],
            matches_blank=matches_blank,
            compared_blank=using_blank,
            zones=active_layout.labels if confirmed else None,
        )

    mark_items = []
    for i, (mark, hits) in enumerate(zip(marks, reading.assignments), 1):
        kind = "官方圈選章圖樣相符" if mark.kind == MarkKind.OFFICIAL else mark.kind
        place = "、".join(hits) if confirmed else ""
        mark_items.append(f"{i}　{kind}" + (f"　·　{place}" if place else ""))

    field_items = []
    for i, field in enumerate(fields, 1):
        hits = sum(field.name in owners for owners in reading.assignments) if confirmed else 0
        count = f"　·　{hits} 處印跡" if hits else ""
        field_items.append(f"欄 {i}　{field.name or '未對應名單'}{count}")

    if retake:
        state = VoteStatus.REVIEW.value if retake.code == RetakeCode.INCOMPLETE else VoteStatus.RETAKE.value
        metrics = VoteStatus.UNREAD.value
        reason = retake.message
    elif confirmed:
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
    elif active_layout is not None:
        state = VoteStatus.PENDING_CONFIRM.value
        metrics = ""
        reason = "請逐欄核對票面號次與版型名單。若不相符，請載入正確的分區遮罩後重新開啟影像。"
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
        can_confirm=active_layout is not None and not confirmed,
    )
