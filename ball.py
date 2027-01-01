"""卓球ボールの検出と追跡.

学習済みの物体検出モデルは卓球ボールのように小さく速い物体を苦手とする（看板のボール型ロゴを
誤検出し、本物のボールは信頼度が低い）。そこで画像処理で候補を拾い、軌跡の連続性で絞り込む。

1. 候補検出: 前後のフレームとの差分がどちらも大きい（＝このフレームで動いている）かつ
   白い（明るく彩度が低い）小さな塊を探す。選手の体の内側（服・靴）は除外する。
2. 追跡: 予測位置に近い候補をつないで軌跡を作り、一定以上の長さで実際に移動している軌跡だけを残す。
3. 各フレームで最も長い軌跡の点をボール位置とし、軌跡内の取りこぼしは線形補間する。

処理は縦横半分に縮小した画像で行う（速度のため）。座標は元動画に対して 0〜1 に正規化して返す。
"""
from __future__ import annotations

import cv2
import numpy as np

SCALE = 0.5
DIFF_THRESH = 20  # 差分の閾値（輝度 0〜255）
MIN_V, MAX_S = 160, 70  # 白とみなす明度の下限と彩度の上限（HSV）
# 1080p を半分にした画像でのボール候補の大きさ（ぼけて伸びた分も含む）
MIN_AREA, MAX_AREA, MAX_SIDE = 2, 120, 24
MAX_CANDS = 10
PERSON_MARGIN = 0.02  # 人物の枠を少し広げて、腕や靴の端の誤検出も除く


class CandidateDetector:
    """フレームを順に受け取り、1 つ前のフレームのボール候補を返す（前後差分のため 1 フレーム遅れる）。"""

    def __init__(self):
        self.buf: list[tuple] = []  # (縮小カラー, 縮小グレー, 人物の枠)

    def push(self, img: np.ndarray, boxes: list[list[float]]) -> list[tuple[float, float]] | None:
        small = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        self.buf.append((small, gray, boxes))
        if len(self.buf) < 3:
            return None
        (_, g0, _), (cur, g1, cur_boxes), (_, g2, _) = self.buf[-3:]
        self.buf = self.buf[-2:]
        return detect(cur, g0, g1, g2, cur_boxes)


def detect(cur, g_prev, g_cur, g_next, boxes) -> list[tuple[float, float]]:
    motion = cv2.min(cv2.absdiff(g_cur, g_prev), cv2.absdiff(g_cur, g_next)) > DIFF_THRESH
    hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 2] > MIN_V) & (hsv[..., 1] < MAX_S)
    mask = (motion & white).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    h, w = mask.shape
    out = []
    for j in range(1, n):
        _, _, bw, bh, area = stats[j]
        if not (MIN_AREA <= area <= MAX_AREA) or max(bw, bh) > MAX_SIDE:
            continue
        x, y = cents[j][0] / w, cents[j][1] / h
        if any(b[0] - PERSON_MARGIN < x < b[2] + PERSON_MARGIN and b[1] - PERSON_MARGIN < y < b[3] + PERSON_MARGIN
               for b in boxes):
            continue
        out.append((round(float(x), 4), round(float(y), 4)))
    return out[:MAX_CANDS]


def track(cands: list[list[tuple[float, float]]], width: int, height: int, fps: float,
          min_len: int = 6) -> list[list[float] | None]:
    """フレームごとの候補から、ボールの位置（無ければ None）をフレームごとに返す。"""
    # 距離は 1080p 相当のピクセルで測る。fps が高いほど 1 フレームの移動量は小さい
    sx, sy = width / max(width, height) * 1920, height / max(width, height) * 1920
    step = 50.0 / max(fps, 1.0)
    gate0 = 90 * step  # 速度が分からない新しい軌跡の探索半径
    max_miss = 3

    tracks: list[dict] = []
    active: list[dict] = []
    for i, cs in enumerate(cands):
        pts = [(x * sx, y * sy) for x, y in cs]
        pairs = []
        for ti, t in enumerate(active):
            (fi, x, y) = t["pts"][-1]
            gap = i - fi
            vx, vy = t["v"]
            px, py = x + vx * gap, y + vy * gap
            gate = (gate0 if len(t["pts"]) < 2 else 40 * step + 0.6 * np.hypot(vx, vy)) * gap
            for ci, (cx, cy) in enumerate(pts):
                d = np.hypot(cx - px, cy - py)
                if d < gate:
                    pairs.append((d, ti, ci))
        pairs.sort()
        used_t, used_c = set(), set()
        for d, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            t = active[ti]
            fi, x, y = t["pts"][-1]
            cx, cy = pts[ci]
            t["v"] = ((cx - x) / (i - fi), (cy - y) / (i - fi))
            t["pts"].append((i, cx, cy))
        for ci, (cx, cy) in enumerate(pts):
            if ci not in used_c:
                t = {"pts": [(i, cx, cy)], "v": (0.0, 0.0)}
                active.append(t)
                tracks.append(t)
        active = [t for t in active if i - t["pts"][-1][0] <= max_miss]

    def valid(t):
        p = t["pts"]
        if len(p) < min_len:
            return False
        path = sum(np.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(p, p[1:]))
        net = np.hypot(p[-1][1] - p[0][1], p[-1][2] - p[0][2])
        # 実際に移動していて、その場で震えているだけ（ノイズ）ではないもの
        return path / len(p) > 3 * step and net > 40

    good = sorted((t for t in tracks if valid(t)), key=lambda t: len(t["pts"]), reverse=True)
    result: list[list[float] | None] = [None] * len(cands)
    for t in good:  # 長い軌跡を優先して埋める
        p = t["pts"]
        for (f0, x0, y0), (f1, x1, y1) in zip(p, p[1:]):
            for f in range(f0, f1 + 1):
                if result[f] is None:
                    r = (f - f0) / (f1 - f0)
                    result[f] = [round((x0 + (x1 - x0) * r) / sx, 4), round((y0 + (y1 - y0) * r) / sy, 4)]
    return result
