"""クイズからショート動画（縦 1080x1920）を作る.

構成（参考: 問題を 2 回流してから答え合わせをする形式の卓球クイズショート）:
  1. 問題 1 回目: タイトルと説明文、マネキンのラリー、ヒント（大会名）
  2. 問題 2 回目: 同じラリーに「答えまで N」のカウントダウンとバー
  3. 答え: 選手名と大会名、元の映像（上）とマネキン（下）を同期して再生、引用元

マネキンの描き方はブラウザ（static/app.js の drawMannequin）と同じ。選手が小さく映る中継映像でも
見やすいよう、ラリー中に選手とボールが動く範囲を切り出して拡大する。
"""
from __future__ import annotations

import gzip
import json
import math
import re
import threading
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pose import ball_path, pose_path

W, H = 1080, 1920
VIEW_W, VIEW_H = 1080, 720  # マネキンを描く枠（3:2）
BG = (0, 0, 0)
MANNEQUIN_COLORS = [(238, 240, 244), (63, 123, 224)]  # 1 人目: 白、2 人目: 青（ブラウザと同じ）
OUTLINE = (26, 31, 43)
KP_MIN = 0.3
BALL_TRAIL = 8

FONT_DIRS = [Path(__file__).parent / "fonts", Path("/mnt/c/Windows/Fonts"), Path("/usr/share/fonts")]
FONT_BOLD = ["NotoSansJP-Bold.otf", "NotoSansJP-Black.otf", "YuGothB.ttc", "meiryob.ttc"]
FONT_REG = ["NotoSansJP-Medium.otf", "NotoSansJP-Regular.otf", "YuGothM.ttc", "meiryo.ttc"]


def _font(names: list[str], size: int) -> ImageFont.FreeTypeFont:
    for d in FONT_DIRS:
        for n in names:
            hits = list(d.rglob(n)) if d.exists() else []
            if hits:
                return ImageFont.truetype(str(hits[0]), size)
    raise RuntimeError("日本語フォントが見つかりません。fonts/ に NotoSansJP-Bold.otf などを置いてください")


def split_title(title: str) -> tuple[str, str]:
    """「【ハイライト】A vs B｜大会名 種目」→ ("A VS B", "大会名 種目")"""
    t = re.sub(r"^【[^】]*】\s*", "", title)
    parts = re.split(r"\s*[｜|]\s*", t, maxsplit=1)
    players = re.sub(r"\s+(vs|VS|ｖｓ)\s+", " VS ", parts[0]).strip()
    event = parts[1].strip() if len(parts) > 1 else ""
    return players, event


# ---------- 文字（RGBA の画像を作って合成する） ----------
class TextLayer:
    def __init__(self):
        self.img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.img)

    def text(self, y: int, s: str, font, fill=(255, 255, 255), anchor="mt", x: int | None = None):
        self.draw.text((W // 2 if x is None else x, y), s, font=font, fill=fill, anchor=anchor)
        return self

    def wrapped(self, y: int, s: str, font, max_w: int = W - 80, fill=(255, 255, 255), gap: int = 10):
        """幅に収まるよう空白の位置で折り返して中央揃えで描く（1 語が長すぎるときだけ文字の途中で折る）。
        最後の行の下端を返す。"""
        fits = lambda t: self.draw.textlength(t, font=font) <= max_w  # noqa: E731
        lines, cur = [], ""
        for word in s.split():
            cand = f"{cur} {word}" if cur else word
            if fits(cand):
                cur = cand
                continue
            if cur:
                lines.append(cur)
            cur = ""
            for ch in word:
                if not fits(cur + ch) and cur:
                    lines.append(cur)
                    cur = ch
                else:
                    cur += ch
        if cur:
            lines.append(cur)
        for line in lines:
            self.text(y, line, font, fill)
            y += font.size + gap
        return y

    def array(self) -> np.ndarray:
        return np.asarray(self.img)


def composite(frame: np.ndarray, layer: np.ndarray):
    a = layer[..., 3:4].astype(np.float32) / 255.0
    if not a.any():
        return
    ys, xs = np.nonzero(layer[..., 3])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    region = frame[y0:y1, x0:x1].astype(np.float32)
    aa = a[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = (region * (1 - aa) + layer[y0:y1, x0:x1, :3] * aa).astype(np.uint8)


# ---------- マネキン ----------
def _mix(c, other, t):
    return tuple(int(a * (1 - t) + b * t) for a, b in zip(c, other))


def _pt(p):
    return (int(round(p[0] * 16)), int(round(p[1] * 16)))  # cv2 の shift=4（1/16 ピクセル精度）


def draw_limb(img, a, b, wd, color):
    wd = max(wd, 2)
    cv2.line(img, _pt(a), _pt(b), OUTLINE, int(wd + 3), cv2.LINE_AA, 4)
    cv2.line(img, _pt(a), _pt(b), color, int(wd), cv2.LINE_AA, 4)
    # 左上からの光を想定したハイライト
    dx, dy = b[0] - a[0], b[1] - a[1]
    ln = math.hypot(dx, dy) or 1
    nx, ny = -dy / ln, dx / ln
    if nx + ny > 0:
        nx, ny = -nx, -ny
    off = wd * 0.22
    hl = _mix(color, (255, 255, 255), 0.28)
    cv2.line(img, _pt((a[0] + nx * off, a[1] + ny * off)), _pt((b[0] + nx * off, b[1] + ny * off)),
             hl, max(1, int(wd * 0.3)), cv2.LINE_AA, 4)


def draw_mannequin(img, k, color, to_px):
    """k: [(x, y, c)] * 17（正規化座標）。to_px で出力画像のピクセル座標に変換する。"""
    P = [(*to_px(x, y), c) for x, y, c in k]

    def mid(a, b):
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2]))

    def ext(a, b, r):
        return (b[0] + (b[0] - a[0]) * r, b[1] + (b[1] - a[1]) * r, b[2])

    ls, rs, lh, rh = P[5], P[6], P[11], P[12]
    if min(ls[2], rs[2], lh[2], rh[2]) < 0.2:
        return
    ms, mh = mid(ls, rs), mid(lh, rh)
    T = math.hypot(ms[0] - mh[0], ms[1] - mh[1]) or 1
    if P[3][2] > KP_MIN and P[4][2] > KP_MIN:
        head = mid(P[3], P[4])
    elif P[0][2] > KP_MIN:
        head = P[0]
    else:
        head = ext(mh, ms, 0.45)
    facing = (1 if P[0][0] >= mh[0] else -1) if P[0][2] > KP_MIN else 1

    def side(right: bool):
        idx = [6, 8, 10, 12, 14, 16] if right else [5, 7, 9, 11, 13, 15]
        sh, el, wr, hp, kn, an = (P[i] for i in idx)
        parts = []
        if el[2] > 0.2:
            parts.append((sh, el, 0.17))
            if wr[2] > 0.2:
                parts.append((el, wr, 0.13))
                parts.append((wr, ext(el, wr, 0.3), 0.12))
        if kn[2] > 0.2:
            parts.append((hp, kn, 0.24))
            if an[2] > 0.2:
                parts.append((kn, an, 0.18))
                parts.append((an, (an[0] + facing * 0.2 * T, an[1] + 0.03 * T, an[2]), 0.11))
        conf = sum(k[i][2] for i in idx) / len(idx)
        return parts, conf

    # 奥行きが無いので、信頼度の低い側（隠れている側）を胴体の奥に描く
    sides = sorted([side(False), side(True)], key=lambda s: s[1])
    for a, b, r in sides[0][0]:
        draw_limb(img, a, b, r * T, color)
    poly = np.array([_pt(ls), _pt(rs), _pt(rh), _pt(lh)], np.int32)
    cv2.polylines(img, [poly], True, OUTLINE, int(0.22 * T + 3), cv2.LINE_AA, 4)
    cv2.polylines(img, [poly], True, color, max(1, int(0.22 * T)), cv2.LINE_AA, 4)
    cv2.fillPoly(img, [poly], color, cv2.LINE_AA, 4)
    draw_limb(img, ms, head, 0.13 * T, color)
    for a, b, r in sides[1][0]:
        draw_limb(img, a, b, r * T, color)
    ang = math.degrees(math.atan2(head[1] - ms[1], head[0] - ms[0]) + math.pi / 2)
    c = (int(head[0]), int(head[1]))
    axes = (max(2, int(0.18 * T)), max(2, int(0.24 * T)))
    cv2.ellipse(img, c, axes, ang, 0, 360, color, -1, cv2.LINE_AA)
    cv2.ellipse(img, c, axes, ang, 0, 360, OUTLINE, 2, cv2.LINE_AA)
    hc = (int(head[0] - 0.06 * T), int(head[1] - 0.08 * T))
    cv2.ellipse(img, hc, (max(1, int(0.07 * T)), max(1, int(0.09 * T))), ang, 0, 360,
                _mix(color, (255, 255, 255), 0.25), -1, cv2.LINE_AA)


def select_players(people: list[dict], n: int = 2) -> list[list[tuple]]:
    """ブラウザと同じ選び方: 大きく映っている n 人を選び、左から順に並べる。"""
    def kp(p):
        return [(p["k"][j * 3], p["k"][j * 3 + 1], p["k"][j * 3 + 2]) for j in range(17)]

    ok = [p for p in people if sum(p["k"][j * 3 + 2] >= KP_MIN for j in range(17)) >= 6]
    ok.sort(key=lambda p: (p["b"][2] - p["b"][0]) * (p["b"][3] - p["b"][1]), reverse=True)
    ok = sorted(ok[:n], key=lambda p: p["b"][0] + p["b"][2])
    return [kp(p) for p in ok]


def crop_box(frames, balls, i0, i1, aspect, src_w, src_h):
    """ラリー中に選手とボールが動く範囲を、元動画の正規化座標 (x0, y0, x1, y1) で返す。"""
    xs, ys = [], []
    for i in range(i0, i1):
        for k in select_players(frames[i]["p"]):
            for x, y, c in k:
                if c >= KP_MIN:
                    xs.append(x)
                    ys.append(y)
        if balls and balls[i]:
            xs.append(balls[i][0])
            ys.append(balls[i][1])
    if not xs:
        return 0.0, 0.0, 1.0, 1.0
    x0, x1 = np.percentile(xs, [1, 99])
    y0, y1 = np.percentile(ys, [1, 99])
    # 余白をとり、ピクセル上で枠の縦横比に合わせる
    cx, cy = (x0 + x1) / 2 * src_w, (y0 + y1) / 2 * src_h
    bw = max((x1 - x0) * src_w * 1.12, 0.35 * src_w)
    bh = max((y1 - y0) * src_h * 1.2, bw / aspect)
    bw = max(bw, bh * aspect)
    bh = bw / aspect
    return ((cx - bw / 2) / src_w, (cy - bh / 2) / src_h, (cx + bw / 2) / src_w, (cy + bh / 2) / src_h)


def render_view(people_k, ball_trail, crop, size) -> np.ndarray:
    vw, vh = size
    img = np.zeros((vh, vw, 3), np.uint8)
    img[:] = BG
    x0, y0, x1, y1 = crop

    def to_px(x, y):
        return ((x - x0) / (x1 - x0) * vw, (y - y0) / (y1 - y0) * vh)

    for i, k in enumerate(people_k):
        draw_mannequin(img, k, MANNEQUIN_COLORS[i % len(MANNEQUIN_COLORS)], to_px)
    r = max(4, int(vh * 0.011))
    for j, b in reversed(list(enumerate(ball_trail))):
        if not b:
            continue
        px = tuple(int(v) for v in to_px(*b))
        if j == 0:
            cv2.circle(img, px, r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, px, r, OUTLINE, 2, cv2.LINE_AA)
        else:
            cv2.circle(img, px, max(2, int(r * 0.7)), _mix(BG, (255, 255, 255), 0.5 * (1 - j / BALL_TRAIL)), -1,
                       cv2.LINE_AA)
    return img


# ---------- 動画の組み立て ----------
def render_short(quiz: dict, video_dir: Path, out: Path, channel: str, progress=lambda p: None):
    clip = video_dir / quiz["clip"]
    with gzip.open(pose_path(clip), "rt", encoding="utf-8") as f:
        pose = json.load(f)
    balls = None
    if ball_path(clip).exists():
        with gzip.open(ball_path(clip), "rt", encoding="utf-8") as f:
            balls = json.load(f)["balls"]
    fps = pose["fps"]
    frames = pose["frames"]
    i0 = max(0, int(round(quiz["start"] * fps)))
    i1 = min(len(frames), int(round(quiz["end"] * fps)))
    n = i1 - i0
    crop = crop_box(frames, balls, i0, i1, VIEW_W / VIEW_H, pose["width"], pose["height"])

    # 元動画のラリー部分を読み込む（答えの場面で使う）
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    src = []
    for _ in range(n):
        ok, img = cap.read()
        if not ok:
            break
        src.append(cv2.cvtColor(cv2.resize(img, (W, W * 9 // 16), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release()
    n = min(n, len(src))

    views = []
    for i in range(i0, i0 + n):
        trail = [balls[i - j] if balls and i - j >= 0 else None for j in range(BALL_TRAIL)]
        views.append(render_view(select_players(frames[i]["p"]), trail, crop, (VIEW_W, VIEW_H)))

    players, event = split_title(quiz["title"])
    f_title, f_big = _font(FONT_BOLD, 84), _font(FONT_BOLD, 96)
    f_sub, f_name = _font(FONT_REG, 46), _font(FONT_BOLD, 56)
    f_hint, f_small = _font(FONT_BOLD, 58), _font(FONT_REG, 30)

    q_y = 640  # 問題の場面でマネキンを置く位置
    q_text = TextLayer().text(110, "Table Tennis Quiz", f_title)
    y = 270
    for line in ["誰のラリーでしょう？", "問題は2回再生します", "Whose rally is this?", "The question plays twice."]:
        q_text.text(y, line, f_sub)
        y += 64
    q_text = q_text.array()
    hint = TextLayer()
    hint.wrapped(q_y + VIEW_H + 90, event or "人気のラリー", f_hint)
    hint = hint.array()
    count_layers = {}

    a_text = TextLayer().text(60, "答え", f_big)
    y = a_text.wrapped(190, players, f_name, gap=6)
    if event:
        a_text.wrapped(y + 4, event, _font(FONT_REG, 40), gap=4)
    vid_y = 440
    vid_h = W * 9 // 16
    a_text.text(vid_y + vid_h + 14, f"引用元: {channel}", f_small, anchor="rt", x=W - 24)
    a_text = a_text.array()
    a_view_y = vid_y + vid_h + 70

    size = (W, H)
    writer = imageio_ffmpeg.write_frames(
        str(out), size, fps=fps, quality=None, macro_block_size=8,
        output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    total = n * 3 + int(fps * 1.5)
    done = 0

    def emit(frame):
        nonlocal done
        writer.send(np.ascontiguousarray(frame))
        done += 1
        if done % 20 == 0:
            progress(done / total)

    try:
        base = np.zeros((H, W, 3), np.uint8)
        # 冒頭 0.5 秒: 説明文だけ
        for _ in range(int(fps * 0.5)):
            f = base.copy()
            composite(f, q_text)
            emit(f)
        # 問題 1 回目（ヒントつき）、2 回目（カウントダウンつき）
        for rep in range(2):
            for i in range(n):
                f = base.copy()
                f[q_y:q_y + VIEW_H] = views[i]
                composite(f, q_text)
                if rep == 0:
                    composite(f, hint)
                else:
                    remain = (n - i) / fps
                    sec = max(1, math.ceil(remain))
                    if sec not in count_layers:
                        count_layers[sec] = (TextLayer()
                                             .text(q_y + VIEW_H + 100, "答えまで", f_sub, anchor="rm", x=W // 2 + 10)
                                             .text(q_y + VIEW_H + 100, str(sec), f_big, anchor="lm", x=W // 2 + 40)
                                             .array())
                    composite(f, count_layers[sec])
                    ratio = remain / (n / fps)
                    color = (40, 200, 40) if ratio > 0.6 else (255, 140, 30) if ratio > 0.25 else (230, 40, 40)
                    by = q_y + VIEW_H + 180
                    cv2.rectangle(f, (120, by), (120 + int((W - 240) * ratio), by + 44), color, -1)
                emit(f)
        # 答え: 元の映像（上）とマネキン（下）を同期して再生し、最後のフレームで 1 秒止める
        for i in list(range(n)) + [n - 1] * int(fps * 1.0):
            f = base.copy()
            f[vid_y:vid_y + vid_h] = src[i]
            cv2.rectangle(f, (0, vid_y - 2), (W - 1, vid_y + vid_h + 1), (160, 160, 160), 2)
            f[a_view_y:a_view_y + VIEW_H] = views[i][: H - a_view_y] if a_view_y + VIEW_H > H else views[i]
            composite(f, a_text)
            emit(f)
    finally:
        writer.close()
    progress(1.0)


class ShortRenderer:
    """クイズ ID ごとにショート動画の作成ジョブを管理する（CPU で動くので GPU のキューとは別）。"""

    def __init__(self, video_dir: Path):
        self.video_dir = video_dir
        self.out_dir = video_dir / "shorts"
        self.out_dir.mkdir(exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def out_path(self, qid: str) -> Path:
        return self.out_dir / f"{qid}.mp4"

    def status(self, qid: str) -> dict:
        with self.lock:
            job = self.jobs.get(qid)
        if job:
            return job
        if self.out_path(qid).exists():
            return {"state": "done", "progress": 1.0, "url": f"/videos/shorts/{qid}.mp4"}
        return {"state": "none", "progress": 0.0}

    def start(self, quiz: dict, channel_lookup) -> dict:
        qid = quiz["id"]
        with self.lock:
            job = self.jobs.get(qid)
            if job and job["state"] == "running":
                return job
            job = {"state": "running", "progress": 0.0}
            self.jobs[qid] = job

        def run():
            out = self.out_path(qid)
            tmp = out.with_name(out.stem + ".tmp.mp4")
            try:
                channel = quiz.get("channel") or channel_lookup(quiz["video_id"])
                render_short(quiz, self.video_dir, tmp, channel,
                             progress=lambda p: job.__setitem__("progress", round(p, 3)))
                tmp.replace(out)
                job.update(state="done", progress=1.0, url=f"/videos/shorts/{qid}.mp4")
            except Exception as e:
                job.update(state="error", error=f"{type(e).__name__}: {e}")
                tmp.unlink(missing_ok=True)

        threading.Thread(target=run, daemon=True).start()
        return job
