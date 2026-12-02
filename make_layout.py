"""從空白票樣產生分區遮罩初稿與設定檔。

    python make_layout.py assets/ballot-blank.png assets/ballot-layout.json "1 林甲辰" "2 陳乙安" "3 吳丙禾"

會自動找出直式候選人欄，依序塗成紅、藍、綠……其餘為黑色，並寫出
設定檔（記錄空白票樣、遮罩檔名與「顏色 → 候選人」對照）。欄位形狀
不是矩形時，可用影像編輯軟體開啟遮罩修改，但須關閉反鋸齒並存成 PNG。
"""
import argparse
from pathlib import Path

from PIL import Image

from detect import load_layout, save_layout, suggest_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("template", type=Path, help="空白票樣影像")
    parser.add_argument("layout", type=Path, help="要寫出的設定檔（.json），須和空白票樣在同一資料夾")
    parser.add_argument("names", nargs="+", help="由左至右的候選人號次或姓名")
    args = parser.parse_args()

    if args.template.resolve().parent != args.layout.resolve().parent:
        parser.error("設定檔須和空白票樣放在同一資料夾。")
    with Image.open(args.template) as source:
        boxes = suggest_columns(source.convert("RGB"), expected_count=len(args.names))
    if len(boxes) != len(args.names):
        parser.error(f"在票樣上找到 {len(boxes)} 欄，與名單的 {len(args.names)} 人不符。請手動繪製遮罩。")
    try:
        mask = save_layout(args.layout, args.names, boxes, args.template.name)
    except ValueError as error:
        parser.error(str(error))
    layout = load_layout(args.layout)
    for f in layout.fields():
        print(f"{f.name}\t{f.box}")
    print(f"已寫出 {args.layout} 與 {mask}")


if __name__ == "__main__":
    main()
