"""逐張比對固定票樣與人工標註。從命令列執行即可重測。

    python evaluate_samples.py                 # 對齊空白票樣後套用分區遮罩（預設）
    python evaluate_samples.py --auto-columns  # 舊流程：每張自動找欄，供比較
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import ImageChops, ImageOps

from detect import Field, align_to_template, find_marks, load_layout, printed_lines_match, read_vote, suggest_columns
from photo_quality import capture_issue, load_photo


DATA = Path(__file__).resolve().parent / "assets" / "samples"
ACCEPTED = "位置初判有效"


def evaluate(case, columns, layout, auto_columns):
    """回傳 (差異清單, 預期印跡 Counter, 實際印跡 Counter, 實際判讀狀態)。"""
    expected = Counter((m["kind"], tuple(m["columns"])) for m in case["marks"])
    image = load_photo(DATA / case["file"])
    reference = layout.template
    zones = None
    if auto_columns:
        boxes = suggest_columns(image, expected_count=len(columns))
        if len(boxes) != len(columns):
            return [f"預期 {len(columns)} 欄，偵測到 {len(boxes)} 欄"], expected, Counter(), None
        fields = [Field(name, box) for name, box in zip(columns, boxes)]
        if reference.size != image.size:
            reference = ImageOps.contain(reference, image.size)
        if not printed_lines_match(image, reference):
            reference = None
    else:
        aligned = align_to_template(image, reference, zones=layout.labels)
        issue = capture_issue(aligned, layout)
        if issue:
            return [issue.message], expected, Counter(), None
        image = aligned.image
        # 設定檔中的候選人名稱依序換成標註用的代號。
        fields = [Field(name, f.box) for name, f in zip(columns, layout.fields())]
        zones = layout.labels

    marks = find_marks(image, reference)
    reading = read_vote(
        marks, fields, compared_blank=reference is not None, zones=zones,
        matches_blank=reference is not None and ImageChops.difference(image, reference).getbbox() is None,
    )
    # 同欄的兩枚印跡要分別計數，偵測順序則不影響得分。
    actual = Counter((m.kind, hits) for m, hits in zip(marks, reading.assignments))
    differences = []
    if actual != expected:
        differences.append(f"印跡缺少 {dict(expected - actual)}，多出 {dict(actual - expected)}")
    if list(reading.names) != case["candidates"]:
        differences.append(f"預期歸屬 {case['candidates']}，實際 {list(reading.names)}")
    if reading.status != case["status"]:
        differences.append(f"預期「{case['status']}」，實際「{reading.status}」")
    return differences, expected, actual, reading.status


def ratio(a, b):
    return f"{a}/{b}（{a / b:.0%}）" if b else "—（無樣本）"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auto-columns", action="store_true", help="改用舊的逐張自動找欄流程")
    args = parser.parse_args()

    labels = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    layout = load_layout((DATA / labels["layout"]).resolve())
    if len(layout.names) != len(labels["columns"]):
        raise SystemExit("分區設定的候選人數與標註欄數不同。")

    passed = tp = fp = fn = 0
    flagged_tp = flagged_fp = flagged_fn = 0
    for case in labels["cases"]:
        differences, expected, actual, status = evaluate(case, labels["columns"], layout, args.auto_columns)
        print(f"{case['file']}  {case['scenario']}　{'、'.join(differences) if differences else '符合'}")
        passed += int(not differences)
        tp += sum((expected & actual).values())
        fp += sum((actual - expected).values())
        fn += sum((expected - actual).values())
        # 票別層級：「不可自動通過」（疑似無效或需複核）視為正類。
        should_flag, did_flag = case["status"] != ACCEPTED, status != ACCEPTED
        flagged_tp += should_flag and did_flag
        flagged_fp += did_flag and not should_flag
        flagged_fn += should_flag and not did_flag

    total = len(labels["cases"])
    print()
    print(f"整張完全符合率　{ratio(passed, total)}")
    print(f"印跡（章型＋涉及欄位）　精確率 {ratio(tp, tp + fp)}　召回率 {ratio(tp, tp + fn)}")
    print(f"須人工處理的票　精確率 {ratio(flagged_tp, flagged_tp + flagged_fp)}　"
          f"召回率 {ratio(flagged_tp, flagged_tp + flagged_fn)}　漏放 {flagged_fn} 張")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
