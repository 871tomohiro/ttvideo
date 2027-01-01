"""卓球動画解析アプリのバックエンド.

YouTube の動画を yt-dlp でローカルに取得し、ブラウザへ配信する。
姿勢推定はサーバー側の YOLO で動画全体を先に解析する（pose.py）。
ブラウザ側の MediaPipe による即時推定も選べる。
"""
import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pose import PoseAnalyzer, ball_path, pose_path
from quiz import QuizBuilder, channel_name
from shorts import ShortRenderer

BASE = Path(__file__).parent
VIDEO_DIR = BASE / "videos"
VIDEO_DIR.mkdir(exist_ok=True)

ALLOWED_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"}

app = FastAPI(title="TT Video Analyzer")
analyzer = PoseAnalyzer(VIDEO_DIR)
quiz_builder = QuizBuilder(VIDEO_DIR, analyzer)
short_renderer = ShortRenderer(VIDEO_DIR)
VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".m4v"}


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
        if p.suffix in VIDEO_EXTS:
            return p
    return None


@app.post("/api/download")
def download(req: DownloadRequest):
    _check_url(req.url)
    opts = {
        "quiet": True,
        "js_runtimes": {"node": {}},  # YouTube の JavaScript の仕掛けを Node.js で解く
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
        "name": path.name,
        "video_url": f"/videos/{path.name}",
    }


def _video_file(name: str) -> Path:
    if not re.fullmatch(r"[\w-]+\.\w+", name):
        raise HTTPException(400, "不正なファイル名")
    path = VIDEO_DIR / name
    if path.suffix not in VIDEO_EXTS or not path.is_file():
        raise HTTPException(404, "動画が見つかりません")
    return path


@app.post("/api/upload")
async def upload(request: Request, filename: str = "video.mp4"):
    """ローカル動画を受け取って保存する（YOLO 解析はサーバー上のファイルが必要なため）。"""
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, "対応していない動画形式です")
    tmp = VIDEO_DIR / f".upload-{id(request)}.tmp"
    h = hashlib.sha256()
    with tmp.open("wb") as f:
        async for chunk in request.stream():
            h.update(chunk)
            f.write(chunk)
    path = VIDEO_DIR / f"up-{h.hexdigest()[:16]}{ext}"
    if path.exists():
        tmp.unlink()
    else:
        tmp.replace(path)
    return {"name": path.name, "title": filename, "video_url": f"/videos/{path.name}"}


def _job_json(job):
    return {"state": job.state, "stage": job.stage, "progress": job.progress, "error": job.error,
            "speed": round(job.fps_proc, 1)}


@app.post("/api/analyze/{name}")
def analyze(name: str):
    _video_file(name)
    return _job_json(analyzer.submit(name))


@app.get("/api/analyze/{name}")
def analyze_status(name: str):
    _video_file(name)
    return _job_json(analyzer.status(name))


def _gz_json(path: Path):
    if not path.exists():
        raise HTTPException(404, "まだ解析されていません")
    # 事前に gzip 済みのファイルをそのまま返し、ブラウザに展開させる
    return FileResponse(path, media_type="application/json", headers={"Content-Encoding": "gzip"})


@app.get("/api/pose/{name}")
def pose(name: str):
    return _gz_json(pose_path(_video_file(name)))


@app.get("/api/ball/{name}")
def ball(name: str):
    return _gz_json(ball_path(_video_file(name)))


@app.get("/api/videos")
def list_videos():
    return [{"name": p.name, "video_url": f"/videos/{p.name}"} for p in sorted(VIDEO_DIR.glob("*.mp4"))]


@app.get("/api/quizzes")
def quizzes():
    return quiz_builder.store.load()


@app.post("/api/quizzes/build")
def build_quizzes(count: int = 3):
    if not 1 <= count <= 10:
        raise HTTPException(400, "count は 1〜10 にしてください")
    return quiz_builder.start(count)


@app.get("/api/quizzes/build")
def build_status():
    return quiz_builder.status


def _quiz(qid: str) -> dict:
    for q in quiz_builder.store.load():
        if q["id"] == qid:
            return q
    raise HTTPException(404, "クイズが見つかりません")


@app.post("/api/quizzes/{qid}/short")
def make_short(qid: str):
    """クイズからショート動画（問題 2 回 → 答え）を作る。"""
    return short_renderer.start(_quiz(qid), channel_name)


@app.get("/api/quizzes/{qid}/short")
def short_status(qid: str):
    _quiz(qid)
    return short_renderer.status(qid)


app.mount("/videos", StaticFiles(directory=VIDEO_DIR), name="videos")
app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
