"""卓球動画解析アプリのバックエンド.

YouTube の動画を yt-dlp でローカルに取得し、ブラウザへ配信する。
姿勢推定はブラウザ側 (MediaPipe Pose Landmarker) で行う。
"""
import re
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).parent
VIDEO_DIR = BASE / "videos"
VIDEO_DIR.mkdir(exist_ok=True)

ALLOWED_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"}

app = FastAPI(title="TT Video Analyzer")


@app.middleware("http")
async def no_cache_static(request, call_next):
    # 更新した HTML/JS/CSS がブラウザの古いキャッシュと混ざらないよう、毎回サーバーに確認させる
    response = await call_next(request)
    if not request.url.path.startswith("/videos/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


class DownloadRequest(BaseModel):
    url: str


def _check_url(url: str) -> None:
    host = (urlparse(url).hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise HTTPException(400, "YouTube の URL を指定してください")


def _find_cached(video_id: str) -> Path | None:
    for p in VIDEO_DIR.glob(f"{video_id}.*"):
        if p.suffix in {".mp4", ".webm", ".mkv"}:
            return p
    return None


@app.post("/api/download")
def download(req: DownloadRequest):
    _check_url(req.url)
    opts = {
        "quiet": True,
        "noplaylist": True,
        # 姿勢推定に音声は不要。ffmpeg なしでブラウザ再生できる H.264 の映像のみ mp4 を優先する
        "format": (
            "bv*[ext=mp4][vcodec^=avc1][height<=1080][protocol^=https]"
            "/b[ext=mp4][vcodec^=avc1]/bv*[ext=mp4][protocol^=https]/b[ext=mp4]"
        ),
        "outtmpl": str(VIDEO_DIR / "%(id)s.%(ext)s"),
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(req.url, download=False)
            vid = info["id"]
            if not re.fullmatch(r"[\w-]+", vid):
                raise HTTPException(400, "不正な動画 ID")
            path = _find_cached(vid)
            if path is None:
                ydl.download([req.url])
                path = _find_cached(vid)
    except yt_dlp.utils.DownloadError as e:
        raise HTTPException(502, f"ダウンロードに失敗しました: {e}") from e
    if path is None:
        raise HTTPException(500, "動画ファイルが見つかりません")
    return {
        "id": vid,
        "title": info.get("title"),
        "duration": info.get("duration"),
        "fps": info.get("fps"),
        "video_url": f"/videos/{path.name}",
    }


@app.get("/api/videos")
def list_videos():
    return [{"name": p.name, "video_url": f"/videos/{p.name}"} for p in sorted(VIDEO_DIR.glob("*.mp4"))]


app.mount("/videos", StaticFiles(directory=VIDEO_DIR), name="videos")
app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
