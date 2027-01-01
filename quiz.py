"""YouTube チャンネルの人気ラリーからクイズを自動で作る.

1. チャンネルの動画一覧を取得し、試合の動画（タイトルに「vs」を含むもの）を再生数の多い順に並べる。
2. 各動画の「最も再生された部分」（ヒートマップ）のピークを人気の場面とみなす。
3. ピークの前後だけをダウンロードし（ffmpeg で部分取得）、姿勢推定とボール検出を行う。
4. rally.py でピークを含む 1 ラリーの区間を見つけ、クイズとして videos/quizzes.json に保存する。

サーバーからは QuizBuilder をバックグラウンドで動かす。コマンドラインからも実行できる:
    .venv/bin/python quiz.py --count 3
"""
from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func

from pose import PoseAnalyzer, pose_path
from rally import find_rally

BASE = Path(__file__).parent
CHANNEL_URL = "https://www.youtube.com/@tabletennis/videos"
SCAN_LIMIT = 100  # チャンネルの新しい順にこの本数まで調べる
MIN_DURATION = 120  # 短すぎる動画（舞台裏の切り抜きなど）は除く
BEFORE, AFTER = 30, 12  # ピーク区間の前後に余分に取る秒数（ラリーの始まりを含めるため前を長めに）
MAX_WINDOW = 120
# YouTube の JavaScript の仕掛けを Node.js で解く（yt-dlp-ejs）。これが無いと取得できる形式が限られ、
# 部分ダウンロードで 403 になることがある
YDL_BASE = {"quiet": True, "js_runtimes": {"node": {}}}
FORMAT = "bv*[ext=mp4][vcodec^=avc1][height<=1080][protocol^=https]/bv*[ext=mp4][vcodec^=avc1][height<=1080]"


def _ensure_ffmpeg():
    """imageio-ffmpeg の実行ファイルを "ffmpeg" という名前で PATH に置く。
    yt-dlp の部分ダウンロードは PATH 上の "ffmpeg" しか探さないため。"""
    import imageio_ffmpeg

    bindir = BASE / "bin"
    bindir.mkdir(exist_ok=True)
    link = bindir / "ffmpeg"
    if not link.exists():
        link.symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    if str(bindir) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"


# yt-dlp は ffmpeg の有無を最初に調べた結果を使い回すので、yt-dlp を使う前（読み込み時）に設定する
_ensure_ffmpeg()


def is_match(title: str) -> bool:
    t = title.lower().replace("ｖｓ", "vs")
    return bool(re.search(r"\bvs\b", t)) and "舞台裏" not in title


def list_channel(limit: int = SCAN_LIMIT) -> list[dict]:
    """チャンネルの試合動画を再生数の多い順に返す（情報のみ、ダウンロードしない）。"""
    opts = {**YDL_BASE, "extract_flat": "in_playlist", "playlistend": limit, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(CHANNEL_URL, download=False)
    vids = [e for e in info.get("entries") or []
            if e.get("title") and is_match(e["title"]) and (e.get("duration") or 0) >= MIN_DURATION]
    return sorted(vids, key=lambda e: e.get("view_count") or 0, reverse=True)


def heatmap_peak(video_id: str) -> dict | None:
    """ヒートマップで最も再生された区間を返す。ヒートマップが無い動画は None。"""
    with yt_dlp.YoutubeDL({**YDL_BASE, "skip_download": True}) as y:
        info = y.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    hm = [h for h in info.get("heatmap") or [] if h["start_time"] >= 5]  # 冒頭は再生開始で高くなりがち
    if not hm:
        return None
    top = max(hm, key=lambda h: h["value"])
    return {"start": top["start_time"], "end": top["end_time"], "value": top["value"],
            "duration": info.get("duration"), "title": info.get("title"), "views": info.get("view_count"),
            "channel": info.get("channel")}


def channel_name(video_id: str) -> str:
    with yt_dlp.YoutubeDL({**YDL_BASE, "skip_download": True}) as y:
        info = y.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    return info.get("channel") or info.get("uploader") or "YouTube"


def download_section(video_id: str, a: float, b: float, video_dir: Path) -> Path:
    _ensure_ffmpeg()
    name = f"{video_id}_{int(a)}-{int(b)}"
    opts = {
        **YDL_BASE,
        "noprogress": True,
        "format": FORMAT,
        "outtmpl": str(video_dir / f"{name}.%(ext)s"),
        "download_ranges": download_range_func(None, [(a, b)]),
        # 切り出し位置で再エンコードし、クリップの 0 秒が元動画の a 秒に正確に対応するようにする
        "force_keyframes_at_cuts": True,
    }
    with yt_dlp.YoutubeDL(opts) as y:
        y.download([f"https://www.youtube.com/watch?v={video_id}"])
    path = video_dir / f"{name}.mp4"
    if not path.exists():
        raise RuntimeError("切り出した動画が見つかりません")
    return path


class QuizStore:
    def __init__(self, video_dir: Path):
        self.path = video_dir / "quizzes.json"
        self.lock = threading.Lock()

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, quiz: dict):
        with self.lock:
            quizzes = self.load()
            quizzes.append(quiz)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(quizzes, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)


class QuizBuilder:
    def __init__(self, video_dir: Path, analyzer: PoseAnalyzer):
        self.video_dir = video_dir
        self.analyzer = analyzer
        self.store = QuizStore(video_dir)
        self.status = {"state": "idle", "message": "", "made": 0, "target": 0, "log": []}
        self._thread: threading.Thread | None = None

    def start(self, count: int) -> dict:
        if self._thread and self._thread.is_alive():
            return self.status
        self.status = {"state": "running", "message": "チャンネルの動画一覧を取得中…", "made": 0,
                       "target": count, "log": []}
        self._thread = threading.Thread(target=self._run_safe, args=(count,), daemon=True)
        self._thread.start()
        return self.status

    def _log(self, msg: str):
        self.status["message"] = msg
        self.status["log"] = (self.status["log"] + [msg])[-20:]
        print("[quiz]", msg, flush=True)

    def _run_safe(self, count: int):
        try:
            self.run(count)
            self.status["state"] = "done"
            self._log(f"{self.status['made']} 問のクイズを作成しました")
        except Exception as e:
            self.status["state"] = "error"
            self._log(f"エラー: {type(e).__name__}: {e}")

    def _wait_analysis(self, name: str):
        job = self.analyzer.submit(name)
        while job.state not in ("done", "error"):
            stage = "姿勢推定" if job.stage == "pose" else "ボール検出"
            self.status["message"] = f"{name}: {stage}中 {round(job.progress * 100)}%"
            time.sleep(2)
            job = self.analyzer.status(name)
        if job.state == "error":
            raise RuntimeError(f"解析に失敗: {job.error}")

    def run(self, count: int):
        done_ids = {q["video_id"] for q in self.store.load()}
        vids = list_channel()
        self._log(f"試合動画 {len(vids)} 本を再生数順に調べます")
        for v in vids:
            if self.status["made"] >= count:
                break
            if v["id"] in done_ids:
                continue
            title = v["title"]
            peak = heatmap_peak(v["id"])
            if not peak:
                self._log(f"スキップ（ヒートマップなし）: {title}")
                continue
            a = max(0.0, peak["start"] - BEFORE)
            b = min(float(peak["duration"] or peak["end"] + AFTER), peak["end"] + AFTER, a + MAX_WINDOW)
            self._log(f"{title}: {int(peak['start'])}〜{int(peak['end'])} 秒が人気。前後を取得中…")
            clip = download_section(v["id"], a, b, self.video_dir)
            self._wait_analysis(clip.name)
            with gzip.open(pose_path(clip), "rt", encoding="utf-8") as f:
                pose = json.load(f)
            center = (peak["start"] + peak["end"]) / 2 - a
            rally = find_rally(str(clip), pose, center)
            if not rally:
                self._log(f"スキップ（ラリーの区間が見つからない）: {title}")
                continue
            quiz = {
                "id": f"{v['id']}-{int(a + rally['start'])}",
                "video_id": v["id"],
                "title": title,
                "url": f"https://www.youtube.com/watch?v={v['id']}&t={int(a + rally['start'])}s",
                "views": peak["views"] or v.get("view_count"),
                "channel": peak["channel"],
                "heat": round(peak["value"], 3),
                "clip": clip.name,
                "clip_offset": a,
                "start": round(rally["start"], 2),
                "end": round(rally["end"], 2),
                "fps": pose["fps"],
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self.store.add(quiz)
            done_ids.add(v["id"])
            self.status["made"] += 1
            self._log(f"作成: {title}（{quiz['end'] - quiz['start']:.1f} 秒のラリー）")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="人気ラリーのクイズを作る")
    ap.add_argument("--count", type=int, default=3)
    args = ap.parse_args()
    vdir = BASE / "videos"
    vdir.mkdir(exist_ok=True)
    builder = QuizBuilder(vdir, PoseAnalyzer(vdir))
    builder._run_safe(args.count)
