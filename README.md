# 卓球フォーム解析

YouTube の卓球動画に姿勢推定（MediaPipe Pose Landmarker）の骨格を重ねて表示する Web アプリ。

## 起動

```bash
uv sync
.venv/bin/uvicorn server:app --port 8000
```

ブラウザで http://localhost:8000 を開き、YouTube の URL を貼って「読み込み」。

## 構成

- `server.py` — FastAPI。yt-dlp で動画を `videos/` に保存して配信（同じ動画はキャッシュを再利用）
- `static/` — フロントエンド。姿勢推定はブラウザ内（WebGPU/WebGL、使えなければ CPU）で実行

## 機能

- 最大 4 人の骨格表示（選手 2 人を同時に追跡）
- 肘・肩・膝の関節角度（画面上の 2D 角度）
- 手首の軌跡（スイング軌道の確認用）
- 0.1x〜1x スロー再生、1 フレーム送り（`,` / `.`）、Space で再生/停止
- ローカル動画ファイルの読み込み

## 注意

- ffmpeg がない場合、音声なしの映像のみ（H.264 mp4）を取得する。姿勢推定には影響しない
- YouTube の利用規約と著作権に従い、個人の解析用途の範囲で使うこと
