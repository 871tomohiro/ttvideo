"""動画の中から 1 ラリーの区間を見つける.

中継映像では、1 ラリーは選手 2 人が映る引きのカメラで途切れずに映され、終わると選手のアップや
観客、リプレイに切り替わる。そこで次の手順で区間を決める。

1. カメラの切り替わり（カット）を、隣り合うフレームの色ヒストグラムの差で検出して区間に分ける。
2. 各区間について、全身が映る選手らしい人物が 2 人以上いるフレームの割合を求め、
   引きの映像（ラリーの候補）かどうかを判定する。
3. 人気の時刻（ヒートマップのピーク）を含む候補区間を選ぶ。ピークがアップやリプレイに
   当たった場合は、その直前の候補区間（＝元のラリー）を選ぶ。
"""
from __future__ import annotations

import cv2
import numpy as np

CUT_THRESH = 0.25  # ヒストグラム差（Bhattacharyya 距離）がこれを超えたらカット
MIN_PLAYER_H, MAX_PLAYER_H = 0.12, 0.7  # 選手とみなす人物の高さ（画面の高さに対する割合）
WIDE_RATIO = 0.7  # 選手 2 人が映るフレームがこの割合以上なら引きの映像
MIN_LEN, MAX_LEN = 3.0, 90.0  # ラリー区間の長さ（秒）


def detect_cuts(video: str) -> tuple[list[int], float, int]:
    """カットの直後のフレーム番号の一覧と fps、総フレーム数を返す。"""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cuts, prev, i = [], None, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(h, h)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > CUT_THRESH:
            cuts.append(i)
        prev, i = h, i + 1
    cap.release()
    return cuts, fps, i


def _full_body(p: dict) -> bool:
    """引きの映像に映る選手らしい人物か。アップの人物（大きすぎる）や観客（足首が見えない）を除く。"""
    h = p["b"][3] - p["b"][1]
    k = p["k"]
    conf = lambda i: k[i * 3 + 2]  # noqa: E731
    return (MIN_PLAYER_H <= h <= MAX_PLAYER_H and max(conf(15), conf(16)) >= 0.5
            and min(conf(5), conf(6)) >= 0.5)


def _players_in_frame(frame: dict) -> int:
    return sum(1 for p in frame["p"][:4] if _full_body(p))


def segments(video: str, pose: dict) -> list[dict]:
    cuts, fps, total = detect_cuts(video)
    frames = pose["frames"]
    bounds = [0] + cuts + [total]
    segs = []
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        fr = frames[a:min(b, len(frames))]
        wide = sum(_players_in_frame(f) >= 2 for f in fr) / max(len(fr), 1)
        segs.append({"start": a / fps, "end": b / fps, "wide": round(wide, 2)})
    return segs


def find_rally(video: str, pose: dict, peak: float) -> dict | None:
    """peak（動画内の秒）に対応するラリー区間 {start, end, wide} を返す。見つからなければ None。"""
    segs = segments(video, pose)
    cands = [s for s in segs if s["wide"] >= WIDE_RATIO and MIN_LEN <= s["end"] - s["start"] <= MAX_LEN]
    if not cands:
        return None
    for s in cands:
        if s["start"] <= peak < s["end"]:
            return s
    before = [s for s in cands if s["end"] <= peak]
    if before:
        return max(before, key=lambda s: s["end"])
    return min(cands, key=lambda s: abs(s["start"] - peak))


if __name__ == "__main__":
    import gzip
    import json
    import sys

    video, posefile, peak = sys.argv[1], sys.argv[2], float(sys.argv[3])
    with gzip.open(posefile, "rt") as f:
        pose = json.load(f)
    for s in segments(video, pose):
        print(s)
    print("rally:", find_rally(video, pose, peak))
