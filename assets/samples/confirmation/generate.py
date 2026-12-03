"""Reproduce the independent confirmation set from the shared blank ballot.

Run python generate.py EMPTY_DIRECTORY. The output directory gets cases.json and
24 JPEGs. Reference the original checkout for the template and seal source.
The manifest records the package versions and seeds used for this release.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

SAMPLES = Path(__file__).resolve().parents[1]
BLANK = SAMPLES.parent / "ballot-blank.png"
PRIVATE_SEAL = SAMPLES / "09.png"
SEED = 90610391
VALID, INVALID, REVIEW = "位置初判有效", "疑似無效", "需複核"
ROUND, SQUARE = "圈選章", "疑似方框私章"


def stamp(x, y, radius, angle, opacity, *columns, kind=ROUND):
    return kind, x, y, radius, angle, opacity, columns


# Scenario, capture treatment, complete-ballot status, candidate IDs, mark geometry.
CASES = [
    ("明亮空白票，印刷邊線完整", "bright", INVALID, [], []),
    ("側向暖光與第三欄偏右圈印", "warm", VALID, [3], [stamp(886, 149, 28, 34, .90, 3)]),
    ("下方第一二欄交界的圈印", "shade", REVIEW, [], [stamp(622, 635, 32, -59, .92, 1, 2)]),
    ("第二欄紅圈印與藍色方章", "cool", INVALID, [2], [
        stamp(664, 160, 24, 108, .92, 2), stamp(733, 151, 22, 7, .92, 2, kind=SQUARE)]),
    ("第二欄淡圈印與格線被反光抹去", "glare2", VALID, [2], [stamp(711, 160, 24, 28, .55, 2)]),
    ("高增益彩噪下的空白票", "gain", INVALID, [], []),
    ("高增益陰影下的淡紅圈印", "gain", VALID, [1], [stamp(552, 151, 26, 57, .40, 1)]),
    ("第二欄的上、下兩印與輕微失焦", "focus", VALID, [2], [
        stamp(686, 165, 27, -67, .91, 2), stamp(721, 631, 25, 96, .85, 2)]),
    ("斜側混光下的第一三欄複選", "mixed", INVALID, [1, 3], [
        stamp(562, 143, 27, 23, .87, 1), stamp(846, 169, 24, -18, .92, 3)]),
    ("下緣截掉同欄雙印中的一枚", "crop_down", VALID, [2], [
        stamp(682, 144, 24, 48, .88, 2), stamp(711, 658, 24, -58, .89, 2)]),
    ("大角度側拍第三欄圈印", "oblique", VALID, [3], [stamp(848, 145, 28, -98, .91, 3)]),
    ("串流壓縮下靠近第二欄右界的圈印", "stream", VALID, [2], [stamp(739, 160, 23, 49, .90, 2)]),
    ("亮白紙面上的第一欄淡印", "bright", VALID, [1], [stamp(539, 174, 25, 123, .43, 1)]),
    ("空票第三欄及格線受局部反光遮蔽", "glare3", INVALID, [], []),
    ("偏冷光源下的同欄兩枚小圈印", "cool", VALID, [3], [
        stamp(821, 165, 22, -17, .94, 3), stamp(893, 138, 24, 57, .87, 3)]),
    ("斜拍下橫跨第二三欄的圈印", "oblique", REVIEW, [], [stamp(780, 166, 33, 84, .86, 2, 3)]),
    ("暗室側光照在第一欄圈印", "shade", VALID, [1], [stamp(575, 154, 23, -77, .89, 1)]),
    ("左側未完整入鏡，第三欄圈印仍清楚", "crop_left", VALID, [3], [stamp(868, 160, 27, -8, .89, 3)]),
    ("偏暖票面上僅有藍色方章", "warm", INVALID, [], [stamp(546, 154, 24, -6, .90, 1, kind=SQUARE)]),
    ("低解析度底列圈印", "stream", VALID, [3], [stamp(838, 644, 27, -32, .89, 3)]),
    ("下半部反光遮蔽第一欄圈印與邊線", "glare1", INVALID, [1, 2], [
        stamp(554, 631, 28, 74, .88, 1), stamp(717, 156, 24, 105, .87, 2)]),
    ("上、下位置不同的第二三欄圈印", "mixed", INVALID, [2, 3], [
        stamp(694, 638, 27, 23, .91, 2), stamp(856, 164, 24, 37, .87, 3)]),
    ("右緣裁掉部分第三欄的空票", "crop_right", INVALID, [], []),
    ("輕微失焦的第二欄偏左圈印", "focus", VALID, [2], [stamp(670, 145, 25, -149, .81, 2)]),
]


def seal_mask(mark, seal):
    kind, _, _, radius, angle, _, _ = mark
    size, scale = 111, 3
    mask = np.zeros((size*scale, size*scale), np.uint8)
    center = size*scale//2
    r = radius*scale
    if kind == ROUND:
        pen = max(2, round(.153*r))
        cv2.circle(mask, (center, center), r-pen//2, 255, pen, cv2.LINE_AA)
        cv2.line(mask, (center-r+pen, center), (center+r-pen, center), 255, pen, cv2.LINE_AA)
        cv2.line(mask, (center, center), (center-round(.53*(r-pen)), center-round(.85*(r-pen))),
                 255, pen, cv2.LINE_AA)
    else:
        # Recover only the blue ink from an example by chroma, discarding its paper.
        ink = cv2.resize(seal, (2*r+1, round(3.25*r)|1), interpolation=cv2.INTER_CUBIC)
        y, x = center - ink.shape[0]//2, center - ink.shape[1]//2
        mask[y:y+ink.shape[0], x:x+ink.shape[1]] = ink
    rot = cv2.getRotationMatrix2D((center, center), angle, 1)
    spun = cv2.warpAffine(mask, rot, mask.shape[::-1], flags=cv2.INTER_LINEAR)
    return cv2.resize(spun, (size,size), interpolation=cv2.INTER_AREA).astype(np.float32)[:,:,None]/255


def render(index, variant, marks, template, seal):
    rng = np.random.default_rng(SEED + index*4831)
    img = template.astype(np.float32)
    h, w = img.shape[:2]
    Y, X = np.mgrid[:h,:w].astype(np.float32)
    nx, ny = X/w, Y/h
    for mark in marks:
        kind, x, y, _, _, opacity, _ = mark
        alpha = seal_mask(mark, seal) * opacity
        alpha *= rng.uniform(.93,1,(111,111,1)).astype(np.float32)
        color = [54,38,185] if kind == ROUND else [142,48,35]  # BGR
        area = img[y-55:y+56,x-55:x+56]
        area[:] = (1-alpha)*area + alpha*np.float32(color)
    gain = .91 + .036*(nx-.5) + .017*np.sin(4*ny)
    cast = np.ones(3,np.float32)
    if variant == "bright":
        gain = .991 + .017*nx
    elif variant == "warm":
        cast = np.float32([.875,.955,1.04]); gain = .94-.055*ny
    elif variant == "cool":
        cast = np.float32([1.025,.965,.89]); gain = .91-.041*nx
    elif variant == "shade":
        gain = .72+.18*np.cos(nx*1.4-ny*.8)
    elif variant == "gain":
        gain = .788+.062*nx-.025*ny
    elif variant == "mixed":
        cast = np.stack((.91+.14*ny,1.+0*ny,1.045-.14*ny),axis=2)
        gain = .90-.067*nx
    elif variant.startswith("glare"):
        gain = .84 + .051*nx
    img = img*cast*gain[:,:,None]
    if variant.startswith("glare"):
        x,y,rx,ry = {"glare1":(554,630,115,108), "glare2":(709,163,108,109),
                     "glare3":(859,150,119,106)}[variant]
        distance = np.sqrt(((X-x)/rx)**2+((Y-y)/ry)**2)
        alpha = np.clip((1.17-distance)/.30,0,1)[:,:,None]
        img = img*(1-alpha)+261*alpha
    img = np.uint8(np.clip(img,0,255))
    src = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    dst = np.float32([[64,81],[1243,48],[1279,806],[102,811]])
    dst += rng.uniform(-34,34,(4,2)).astype(np.float32)
    if variant == "oblique":
        dst += np.float32([[83,23],[-32,-5],[19,-35],[-75,-39]])
    matrix = cv2.getPerspectiveTransform(src,dst)
    desk = tuple(map(int,rng.integers(60,120,3)))
    img = cv2.warpPerspective(img,matrix,(1352,884),flags=cv2.INTER_LINEAR,borderValue=desk)
    if variant.startswith("crop"):
        point = {"crop_left":(541,170), "crop_right":(851,155), "crop_down":(707,612)}[variant]
        x,y = cv2.perspectiveTransform(np.float32([[point]]),matrix)[0,0].round().astype(int)
        if variant == "crop_left": img = img[:,x:]
        if variant == "crop_right": img = img[:,:x]
        if variant == "crop_down": img = img[:y,:]
    if variant == "stream": img = cv2.resize(img,None,fx=.66,fy=.66,interpolation=cv2.INTER_AREA)
    if variant == "focus": img = cv2.GaussianBlur(img,(7,7),1.22)
    if not variant.startswith("glare"):
        noise = 10.4 if variant == "gain" else 1.68
        img = np.uint8(np.clip(img.astype(np.float32) + rng.normal(0,noise,img.shape),0,255))
    quality = {"stream":64,"gain":92}.get(variant,89)
    return cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,quality])[1].tobytes()


def build(output):
    output.mkdir(parents=True,exist_ok=True)
    if any(output.glob("*.jpg")) or (output/"cases.json").exists():
        raise ValueError("Use an output directory without existing JPEGs or a manifest")
    cv2.setNumThreads(1)
    blank = cv2.imread(str(BLANK))
    cropped = cv2.imread(str(PRIVATE_SEAL))[107:198,709:762].astype(np.float32)
    seal = np.uint8(np.clip((cropped[:,:,0]-cropped[:,:,2])/96,0,1)*255)
    records = []
    for index,(scenario,variant,status,candidates,marks) in enumerate(CASES,1):
        file = f"{index:02d}.jpg"
        content = render(index,variant,marks,blank,seal)
        (output/file).write_bytes(content)
        record = {"file":f"confirmation/{file}", "scenario":scenario, "status":status,
                  "candidates":list(map(str,candidates)),
                  "marks":[{"kind":m[0],"columns":list(map(str,m[-1]))} for m in marks]}
        if variant.startswith("glare"): record["retake_reason"] = "局部過曝"
        if variant.startswith("crop"): record["retake_reason"] = "範圍不全"
        record["sha256"] = hashlib.sha256(content).hexdigest()
        records.append(record)
    manifest = {"columns":["1","2","3"], "layout":"../ballot-layout.json", "path_base":"assets/samples",
                "seed":SEED, "opencv":cv2.__version__, "numpy":np.__version__, "cases":records}
    (output/"cases.json").write_bytes((json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    build(parser.parse_args().output)
