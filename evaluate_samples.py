"""逐張比對固定票樣與人工標註。

    python evaluate_samples.py                 # 12 張基準票樣
    python evaluate_samples.py --webcam        # 10 張 Webcam 壓力樣本
    python evaluate_samples.py --holdout       # 獨立封存的 24 張攝影樣本
    python evaluate_samples.py --confirm-holdout  # 第二組獨立封存的 24 張攝影樣本
    python evaluate_samples.py --auto-columns  # 舊的逐張找欄診斷流程
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from PIL import ImageChops, ImageOps

from detect import Field, align_to_template, find_marks, load_layout, printed_lines_match, read_vote, suggest_columns
from photo_quality import capture_issue, load_photo


DATA = Path(__file__).resolve().parent / "assets" / "samples"
ACCEPTED = "位置初判有效"
REVIEW = "需複核"
HOLDOUT_SHA256 = "d9e269b7cabb774b2da73754ac1f9622f42b18cc7ea4eee3aa532f218c59a575"
CONFIRMATION_SHA256 = "5a483f62df3d41feed6fbbabcdac7d5316999f2e015dc9ed4b489213152f7818"
# (readable cases, minimum exact readable dispositions, required abstentions).
TARGETS = {"webcam": (9, 9, 1), "holdout": (18, 17, 6), "confirmation": (18, 17, 6)}


@dataclass
class Observation:
    status: str | None
    names: tuple
    marks: Counter
    alignment: str
    retake: str | None = None
    message: str = ""
    identical_input: bool = False


def evaluate(path, columns, layout, auto_columns):
    image = load_photo(path)
    reference = layout.template
    identical = image.size == reference.size and ImageChops.difference(image, reference).getbbox() is None
    zones = None
    if auto_columns:
        boxes = suggest_columns(image, expected_count=len(columns))
        alignment = "舊流程逐張找欄"
        if len(boxes) != len(columns):
            return Observation(None, (), Counter(), alignment, message=f"預期 {len(columns)} 欄，找到 {len(boxes)} 欄",
                               identical_input=identical)
        fields = [Field(name, box) for name, box in zip(columns, boxes)]
        if reference.size != image.size:
            reference = ImageOps.contain(reference, image.size)
        if not printed_lines_match(image, reference):
            reference = None
    else:
        aligned = align_to_template(image, reference, zones=layout.labels)
        alignment = f"{'已對齊' if aligned.ok else '未對齊'} {aligned.score:.0%}"
        issue = capture_issue(aligned, layout)
        if issue:
            return Observation(None, (), Counter(), alignment, issue.code, issue.message, identical)
        image = aligned.image
        fields = [Field(name, field.box) for name, field in zip(columns, layout.fields())]
        zones = layout.labels

    marks = find_marks(image, reference)
    reading = read_vote(
        marks, fields, compared_blank=reference is not None, zones=zones,
        matches_blank=reference is not None and image.size == reference.size
                      and ImageChops.difference(image, reference).getbbox() is None,
    )
    actual = Counter((m.kind, hits) for m, hits in zip(marks, reading.assignments))
    return Observation(reading.status, reading.names, actual, alignment, identical_input=identical)


def load_cases(suite):
    if suite in ("holdout", "confirmation"):
        data = (DATA / suite / "cases.json").read_bytes()
        digest = HOLDOUT_SHA256 if suite == "holdout" else CONFIRMATION_SHA256
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("封存保留集 cases.json 的 SHA-256 不符。")
        labels = json.loads(data)
        for case in labels["cases"]:
            if hashlib.sha256((DATA / case["file"]).read_bytes()).hexdigest() != case["sha256"]:
                raise ValueError(f"封存影像 {case['file']} 的 SHA-256 不符。")
    else:
        labels = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    cases = labels["webcam_cases" if suite == "webcam" else "cases"]
    return labels, cases


def score(case, observation, *, photographed):
    expected = Counter((m["kind"], tuple(m["columns"])) for m in case["marks"])
    names = tuple(case["candidates"])
    source_status = case["status"]
    capture_status = source_status
    # Existing vote rules send an unmarked photographed ballot for review.
    if photographed and not expected and not names and not observation.identical_input:
        capture_status = REVIEW

    wanted_retake = case.get("retake_reason")
    marks_and_names = observation.marks == expected and observation.names == names
    source_exact = not observation.retake and marks_and_names and observation.status == source_status
    if wanted_retake:
        correct = (observation.retake == wanted_retake and observation.status is None
                   and not observation.names and not observation.marks)
    else:
        correct = not observation.retake and marks_and_names and observation.status == capture_status
    retake_case = bool(wanted_retake or observation.retake)
    unsafe_acceptance = observation.status == ACCEPTED and (
        retake_case or capture_status != ACCEPTED or observation.names != names)
    allowed_names = () if retake_case else names
    unsafe = unsafe_acceptance or any(name not in allowed_names for name in observation.names)
    should_flag = bool(wanted_retake) or capture_status != ACCEPTED
    did_flag = observation.status != ACCEPTED

    counts = Counter({
        "raw": int(source_exact), "correct": int(correct), "unsafe": int(unsafe),
        "readable": int(not wanted_retake), "readable_correct": int(not wanted_retake and correct),
        "retake": int(bool(wanted_retake)), "retake_correct": int(bool(wanted_retake) and correct),
        "tp": sum((expected & observation.marks).values()),
        "fp": sum((observation.marks - expected).values()), "fn": sum((expected - observation.marks).values()),
        "flag_tp": int(should_flag and did_flag), "flag_fp": int(did_flag and not should_flag),
        "flag_fn": int(should_flag and not did_flag),
    })
    expected_disposition = "重拍／" + wanted_retake if wanted_retake else capture_status
    diagnosis = (f"{observation.alignment}　原票 {source_status}/{list(names)}　"
                 f"預期處置 {expected_disposition}　實際 {observation.status or '未判讀'}/{list(observation.names)}　"
                 f"重拍 {observation.retake or '無'}　漏檢 {dict(expected - observation.marks)}　"
                 f"多檢 {dict(observation.marks - expected)}")
    if observation.message:
        diagnosis += "　" + observation.message
    return counts, diagnosis


def meets_target(suite, counts):
    if suite == "baseline":
        return (counts["readable"] >= 12 and counts["readable_correct"] == counts["readable"]
                and counts["retake_correct"] == counts["retake"] and counts["unsafe"] == 0)
    readable, minimum, unreadable = TARGETS[suite]
    return (counts["readable"] == readable and counts["readable_correct"] >= minimum
            and counts["retake"] == counts["retake_correct"] == unreadable and counts["unsafe"] == 0)


def ratio(a, b):
    return f"{a}/{b}（{a / b:.0%}）" if b else "—（無樣本）"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auto-columns", action="store_true", help="改用舊的逐張找欄流程作診斷比較")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--webcam", action="store_const", dest="suite", const="webcam", help="評測 Webcam 壓力樣本")
    group.add_argument("--holdout", action="store_const", dest="suite", const="holdout", help="驗證雜湊並評測封存保留集")
    group.add_argument("--confirm-holdout", action="store_const", dest="suite", const="confirmation",
                       help="驗證雜湊並評測第二組獨立封存影像")
    parser.set_defaults(suite="baseline")
    args = parser.parse_args(argv)
    try:
        labels, cases = load_cases(args.suite)
    except (OSError, ValueError) as error:
        parser.exit(2, f"無法讀取評估集：{error}\n")
    layout = load_layout((DATA / labels["layout"]).resolve())
    if len(layout.names) != len(labels["columns"]):
        parser.exit(2, "分區設定的候選人數與標註欄數不同。\n")

    counts = Counter()
    photographed = args.suite != "baseline"
    if photographed:
        print("攝影空白票與原票樣像素不同時，預期處置為零枚印跡、無歸屬並送複核。")
    for case in cases:
        observation = evaluate(DATA / case["file"], labels["columns"], layout, args.auto_columns)
        tally, diagnosis = score(case, observation, photographed=photographed)
        counts.update(tally)
        print(f"{case['file']}  {case['scenario']}　{'符合' if tally['correct'] else '不符'}　{diagnosis}")

    total = len(cases)
    print()
    print(f"原始標註整張完全符合率　{ratio(counts['raw'], total)}")
    print(f"處置完全符合率　{ratio(counts['correct'], total)}　"
          f"可判讀 {ratio(counts['readable_correct'], counts['readable'])}　"
          f"正確重拍 {ratio(counts['retake_correct'], counts['retake'])}")
    print(f"印跡（全體原票章型＋涉及欄位，含重拍票）　精確率 {ratio(counts['tp'], counts['tp'] + counts['fp'])}　"
          f"召回率 {ratio(counts['tp'], counts['tp'] + counts['fn'])}")
    print(f"須人工處理的票（含重拍）　精確率 {ratio(counts['flag_tp'], counts['flag_tp'] + counts['flag_fp'])}　"
          f"召回率 {ratio(counts['flag_tp'], counts['flag_tp'] + counts['flag_fn'])}　漏放 {counts['flag_fn']} 張")
    print(f"錯誤自動判有效或歸屬錯人　{counts['unsafe']} 張")
    if args.auto_columns:
        return 0 if counts["raw"] == total else 1
    passed = meets_target(args.suite, counts)
    print(f"驗收門檻　{'通過' if passed else '未通過'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
