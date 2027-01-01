"""YOLO による動画全体の姿勢推定.

動画を 1 フレームずつ読み、YOLO pose で全員のキーポイント（COCO 17 点）を推定して
gzip 圧縮した JSON に保存する。解析は GPU を 1 つ使う前提で、ジョブは 1 本ずつ順番に処理する。

出力形式 (videos/<name>.pose.json.gz):
{
  "version": 1, "model": "yolo11m-pose.pt", "fps": 29.97, "width": 1920, "height": 1080,
  "frames": [
    {"t": 0.033, "p": [{"id": 3, "b": [x1, y1, x2, y2], "k": [x, y, c, x, y, c, ...]}]}
  ]
}
座標は 0〜1 に正規化し、小数 4 桁に丸める。c はキーポイントの信頼度。

続けてボールの位置を ball.py で求め、videos/<name>.ball.json.gz に保存する:
{"version": 1, "balls": [[x, y] または null, ...]}  （pose の frames と同じ並び）
姿勢推定が済んでいる動画は、ボールの解析だけを行う。
"""
from __future__ import annotations

import gzip
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

MODEL_NAME = "yolo11m-pose.pt"
IMG_SIZE = 1280  # 引きの映像で小さく映る選手を拾うため、既定の 640 より大きくする
MAX_PEOPLE = 6  # 1 フレームに保存する人数（大きい順）。観客などで JSON が膨らむのを防ぐ
MIN_CONF = 0.25


@dataclass
class Job:
    name: str
    state: str = "queued"  # queued / running / done / error
    progress: float = 0.0
    stage: str = "pose"  # pose（姿勢推定）/ ball（ボール検出）
    error: str | None = None
    started: float | None = None
    fps_proc: float = 0.0  # 解析速度（フレーム/秒）


def pose_path(video: Path) -> Path:
    return video.with_name(video.stem + ".pose.json.gz")


def ball_path(video: Path) -> Path:
    return video.with_name(video.stem + ".ball.json.gz")


def is_done(video: Path) -> bool:
    return pose_path(video).exists() and ball_path(video).exists()


def _write_gz(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    tmp.replace(path)


class PoseAnalyzer:
    def __init__(self, video_dir: Path):
        self.video_dir = video_dir
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self._model = None
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- 公開 API ----
    def status(self, name: str) -> Job:
        video = self.video_dir / name
        with self.lock:
            job = self.jobs.get(name)
        if job:
            return job
        if is_done(video):
            return Job(name, state="done", progress=1.0)
        return Job(name, state="none")

    def submit(self, name: str) -> Job:
        with self.lock:
            job = self.jobs.get(name)
            if job and job.state in ("queued", "running"):
                return job
            if is_done(self.video_dir / name):
                return Job(name, state="done", progress=1.0)
            job = Job(name)
            self.jobs[name] = job
        self.q.put(name)
        return job

    # ---- 内部処理 ----
    def _load_model(self):
        if self._model is None:
            from ultralytics import YOLO
            from ultralytics.utils.downloads import attempt_download_asset

            path = self.video_dir.parent / "models" / MODEL_NAME
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                attempt_download_asset(str(path))
            self._model = YOLO(str(path))
        return self._model

    def _worker(self):
        while True:
            name = self.q.get()
            job = self.jobs[name]
            job.state = "running"
            job.started = time.time()
            try:
                video = self.video_dir / name
                if not pose_path(video).exists():
                    self._analyze(video, job)
                job.stage, job.progress, job.fps_proc = "ball", 0.0, 0.0
                self._analyze_ball(video, job)
                job.state = "done"
                job.progress = 1.0
            except Exception as e:  # 解析失敗はジョブの状態として返す
                job.state = "error"
                job.error = f"{type(e).__name__}: {e}"

    def _analyze(self, video: Path, job: Job):
        import cv2
        import torch

        model = self._load_model()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError("動画を開けません")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        use_gpu = torch.cuda.is_available()

        frames = []
        idx = 0
        t0 = time.time()
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                # ブラウザの video.currentTime と合わせやすいよう、フレーム番号から表示時刻を求める
                t = idx / fps
                res = model.track(
                    img,
                    persist=True,
                    imgsz=IMG_SIZE,
                    conf=MIN_CONF,
                    half=use_gpu,
                    device=0 if use_gpu else "cpu",
                    tracker="bytetrack.yaml",
                    verbose=False,
                )[0]
                frames.append({"t": round(t, 4), "p": _people(res, width, height)})
                idx += 1
                if idx % 10 == 0:
                    job.progress = min(idx / total, 0.999)
                    job.fps_proc = idx / (time.time() - t0)
        finally:
            cap.release()
            # 次の動画でトラッキング ID を引き継がないようにリセット
            if getattr(model, "predictor", None) is not None:
                model.predictor = None

        data = {
            "version": 1,
            "model": MODEL_NAME,
            "fps": fps,
            "width": width,
            "height": height,
            "frames": frames,
        }
        _write_gz(pose_path(video), data)

    def _analyze_ball(self, video: Path, job: Job):
        import cv2

        from ball import CandidateDetector, track

        with gzip.open(pose_path(video), "rt", encoding="utf-8") as f:
            pose = json.load(f)
        frames = pose["frames"]
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError("動画を開けません")
        det = CandidateDetector()
        # 候補は前後差分のため 1 フレーム遅れて出てくる。先頭と末尾のフレームは候補なし
        cands: list = [[]]
        t0 = time.time()
        try:
            for idx, fr in enumerate(frames):
                ok, img = cap.read()
                if not ok:
                    break
                # 選手の体の内側は除外する（大きく映っている 4 人まで）
                c = det.push(img, [p["b"] for p in fr["p"][:4]])
                if c is not None:
                    cands.append(c)
                if idx % 50 == 0:
                    job.progress = min(idx / len(frames), 0.999)
                    job.fps_proc = idx / max(time.time() - t0, 1e-6)
        finally:
            cap.release()
        cands = (cands + [[]] * len(frames))[: len(frames)]
        balls = track(cands, pose["width"], pose["height"], pose["fps"])
        _write_gz(ball_path(video), {"version": 1, "balls": balls})


def _people(res, width: int, height: int) -> list[dict]:
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return []
    boxes = res.boxes.xyxy.cpu().numpy()
    ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [-1] * len(boxes)
    kxy = res.keypoints.xy.cpu().numpy()
    kconf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None

    people = []
    for i, b in enumerate(boxes):
        area = (b[2] - b[0]) * (b[3] - b[1])
        k = []
        for j in range(kxy.shape[1]):
            c = float(kconf[i, j]) if kconf is not None else 1.0
            k += [round(float(kxy[i, j, 0]) / width, 4), round(float(kxy[i, j, 1]) / height, 4), round(c, 2)]
        people.append(
            {
                "id": int(ids[i]),
                "b": [round(float(b[0]) / width, 4), round(float(b[1]) / height, 4),
                      round(float(b[2]) / width, 4), round(float(b[3]) / height, 4)],
                "k": k,
                "_area": area,
            }
        )
    people.sort(key=lambda p: p["_area"], reverse=True)
    for p in people:
        del p["_area"]
    return people[:MAX_PEOPLE]
