// 卓球フォーム解析 フロントエンド
// 姿勢は COCO 17 点の形式に統一して扱う:
//   0 鼻, 1 左目, 2 右目, 3 左耳, 4 右耳, 5 左肩, 6 右肩, 7 左肘, 8 右肘, 9 左手首, 10 右手首,
//   11 左腰, 12 右腰, 13 左膝, 14 右膝, 15 左足首, 16 右足首
// YOLO（サーバーで事前解析）と MediaPipe（ブラウザで即時推定）のどちらの結果もこの形式に変換する。

const MP_VERSION = "0.10.14";
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MP_MODEL = (name) =>
  `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${name}/float16/1/pose_landmarker_${name}.task`;
// MediaPipe 33 点 → COCO 17 点
const MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

const COLORS = ["#ff4d4f", "#36cfc9", "#ffc53d", "#9254de"];
const CONNECTIONS = [
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [0, 1], [0, 2], [1, 3], [2, 4],
];
// [表示名, a, 頂点, c]  頂点での角度 ∠abc
const ANGLES = [
  ["右肘", 6, 8, 10], ["左肘", 5, 7, 9],
  ["右肩", 12, 6, 8], ["左肩", 11, 5, 7],
  ["右膝", 12, 14, 16], ["左膝", 11, 13, 15],
];
const WRISTS = [9, 10];
const KP_MIN = 0.3; // これ未満の信頼度の点は描かない

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const mCanvas = $("mannequin");
const mctx = mCanvas.getContext("2d");

const setStatus = (t) => ($("status").textContent = t);
const engine = () => $("engine").value;

let currentName = null; // サーバー上の動画ファイル名
let poseData = null; // YOLO 解析結果
let ballData = null; // ボール位置 { balls: [[x,y]|null, ...] }（pose のフレームと同じ並び）
let ballTrail = []; // 現在フレームから遡ったボール位置（新しい順）
const BALL_TRAIL = 8;
let people = []; // 現在フレームで表示している人物
let history = new Map(); // 手首の軌跡: key → [[x,y]|null, [x,y]|null][]
let perfSamples = [];
let revealing = false;
let rallyRange = null; // クイズのラリー区間 { start, end }（この区間を繰り返し再生する）

// ---------- 姿勢の取得 ----------
// 表示時刻に最も近い解析フレームの番号
function frameIndexAt(time) {
  const frames = poseData.frames;
  let lo = 0, hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t < time) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(frames[lo - 1].t - time) < Math.abs(frames[lo].t - time)) lo--;
  return lo;
}

function framePeopleYolo(idx) {
  return poseData.frames[idx].p.map((p) => {
    const k = [];
    for (let j = 0; j < 17; j++) k.push({ x: p.k[j * 3], y: p.k[j * 3 + 1], c: p.k[j * 3 + 2] });
    return { id: p.id, box: p.b, k };
  });
}

let mp = null; // { landmarker, lastTs }
async function ensureMediaPipe() {
  if (mp) return mp;
  setStatus("MediaPipe モデル読み込み中…");
  const { PoseLandmarker, FilesetResolver } = await import(`${MP_BASE}/vision_bundle.mjs`);
  const vision = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MP_MODEL($("model").value), delegate },
    runningMode: "VIDEO",
    numPoses: 4,
  });
  let landmarker;
  try {
    landmarker = await PoseLandmarker.createFromOptions(vision, opts("GPU"));
  } catch {
    landmarker = await PoseLandmarker.createFromOptions(vision, opts("CPU"));
  }
  mp = { landmarker, lastTs: -1 };
  setStatus("MediaPipe 準備完了");
  return mp;
}

function framePeopleMediaPipe() {
  if (!mp || video.readyState < 2) return [];
  // VIDEO モードはタイムスタンプが単調増加である必要があるため、実時間を使う
  const ts = Math.max(performance.now(), mp.lastTs + 1);
  mp.lastTs = ts;
  const t0 = performance.now();
  const res = mp.landmarker.detectForVideo(video, ts);
  perfSamples.push(performance.now() - t0);
  if (perfSamples.length > 30) perfSamples.shift();
  return res.landmarks.map((lm, i) => {
    const k = MP_TO_COCO.map((idx) => ({ x: lm[idx].x, y: lm[idx].y, c: lm[idx].visibility ?? 1 }));
    const xs = k.map((p) => p.x), ys = k.map((p) => p.y);
    return { id: i, box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], k };
  });
}

// 映り込んだ審判・観客より、大きく映っている人を選手とみなす。色は左から順に固定
function selectPlayers(all) {
  const n = Number($("num-poses").value);
  const area = (p) => (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]);
  return all
    .filter((p) => p.k.filter((q) => q.c >= KP_MIN).length >= 6)
    .sort((a, b) => area(b) - area(a))
    .slice(0, n)
    .sort((a, b) => a.box[0] + a.box[2] - (b.box[0] + b.box[2]));
}

function update(time = video.currentTime) {
  if (!video.videoWidth) return redraw();
  let all = [];
  ballTrail = [];
  if (engine() === "yolo" && poseData?.frames.length) {
    const idx = frameIndexAt(time);
    all = framePeopleYolo(idx);
    if (ballData) {
      for (let j = 0; j < BALL_TRAIL && idx - j >= 0; j++) ballTrail.push(ballData.balls[idx - j]);
    }
  } else if (engine() === "mediapipe") all = framePeopleMediaPipe();
  people = selectPlayers(all);
  updateTrails();
  redraw();
  renderAngles();
  updateTime();
}

function updateTrails() {
  const maxLen = Number($("trail-len").value);
  const seen = new Set();
  people.forEach((p, i) => {
    // YOLO はトラッキング ID、MediaPipe は並び順で同一人物を判定
    const key = engine() === "yolo" ? `id${p.id}` : `i${i}`;
    seen.add(key);
    const h = history.get(key) ?? [];
    h.push(WRISTS.map((w) => (p.k[w].c >= 0.5 ? [p.k[w].x, p.k[w].y] : null)));
    while (h.length > maxLen) h.shift();
    history.set(key, h);
    p.trailKey = key;
  });
  for (const k of history.keys()) if (!seen.has(k)) history.delete(k);
}

// ---------- 描画（元動画の上の骨格） ----------
function fitOverlay() {
  const r = video.getBoundingClientRect();
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return null;
  // video 要素内で実際に映像が表示されている矩形（レターボックス考慮）
  const scale = Math.min(r.width / vw, r.height / vh);
  const w = vw * scale, h = vh * scale;
  const dpr = window.devicePixelRatio || 1;
  canvas.style.left = `${(r.width - w) / 2}px`;
  canvas.style.top = `${(r.height - h) / 2}px`;
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr);
  if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h };
}

function drawOverlay() {
  const size = fitOverlay();
  if (!size) return;
  const { w, h } = size;
  ctx.clearRect(0, 0, w, h);
  const showSkel = $("show-skeleton").checked;
  const showAng = $("show-angles").checked;
  const showTrail = $("show-trail").checked;

  people.forEach((p, i) => {
    const color = COLORS[i % COLORS.length];
    const P = (j) => ({ x: p.k[j].x * w, y: p.k[j].y * h, c: p.k[j].c });

    if (showTrail) {
      const h2 = history.get(p.trailKey) ?? [];
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      for (let wi = 0; wi < 2; wi++) {
        for (let j = 1; j < h2.length; j++) {
          const a = h2[j - 1][wi], b = h2[j][wi];
          if (!a || !b) continue;
          ctx.globalAlpha = j / h2.length;
          ctx.beginPath();
          ctx.moveTo(a[0] * w, a[1] * h);
          ctx.lineTo(b[0] * w, b[1] * h);
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
    }

    if (showSkel) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = color;
      for (const [a, b] of CONNECTIONS) {
        const pa = P(a), pb = P(b);
        if (pa.c < KP_MIN || pb.c < KP_MIN) continue;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
      ctx.fillStyle = "#fff";
      for (let j = 0; j < 17; j++) {
        const q = P(j);
        if (q.c < KP_MIN) continue;
        ctx.beginPath();
        ctx.arc(q.x, q.y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (showAng) {
      ctx.font = "bold 12px system-ui, sans-serif";
      for (const [, a, b, c] of ANGLES) {
        const deg = angleAt(p.k, a, b, c);
        if (deg == null) continue;
        const q = P(b);
        const text = `${Math.round(deg)}°`;
        ctx.fillStyle = "rgba(0,0,0,.6)";
        ctx.fillRect(q.x + 6, q.y - 16, ctx.measureText(text).width + 6, 16);
        ctx.fillStyle = "#fff";
        ctx.fillText(text, q.x + 9, q.y - 4);
      }
    }
  });
  // 元動画ではボールそのものが見えているので、黄色の輪で囲んで示す
  drawBall(ctx, w, h, null, "#ffd60a", Math.max(6, h * 0.012));
}

// ボールと直前の軌跡を描く。trail[0] が現在フレーム
function drawBall(c, w, h, fill, stroke, r) {
  if (!$("show-ball").checked) return;
  ballTrail.forEach((b, j) => {
    if (!b) return;
    c.globalAlpha = j === 0 ? 1 : 0.5 * (1 - j / BALL_TRAIL);
    c.beginPath();
    c.arc(b[0] * w, b[1] * h, j === 0 ? r : r * 0.7, 0, Math.PI * 2);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = 2; c.stroke(); }
  });
  c.globalAlpha = 1;
}

// 画面上の 2D 角度。正規化座標に動画サイズを掛けて縦横比を補正する
function angleAt(k, a, b, c) {
  const A = k[a], B = k[b], C = k[c];
  if ([A, B, C].some((p) => p.c < 0.5)) return null;
  const sx = video.videoWidth, sy = video.videoHeight;
  const v1 = [(A.x - B.x) * sx, (A.y - B.y) * sy];
  const v2 = [(C.x - B.x) * sx, (C.y - B.y) * sy];
  const n = Math.hypot(...v1) * Math.hypot(...v2);
  if (!n) return null;
  const cos = (v1[0] * v2[0] + v1[1] * v2[1]) / n;
  return (Math.acos(Math.min(1, Math.max(-1, cos))) * 180) / Math.PI;
}

// ---------- マネキン描画 ----------
const MANNEQUIN_COLORS = ["#eef0f4", "#3f7be0", "#e3a33a", "#8e62d9"];
const OUTLINE = "#1a1f2b";

// マネキン用キャンバスを元動画と同じ縦横比でペイン幅に合わせる
function fitMannequin() {
  const vw = video.videoWidth || 16, vh = video.videoHeight || 9;
  // 上下表示では箱が中身の幅に縮むため、外側のペインの幅を基準にする
  let w = $("mannequin-pane").clientWidth;
  let h = (w * vh) / vw;
  const maxH = window.innerHeight * ($("layout").value === "vertical" ? 0.38 : 0.7);
  if (h > maxH) { h = maxH; w = (h * vw) / vh; }
  const dpr = window.devicePixelRatio || 1;
  mCanvas.style.width = `${w}px`;
  mCanvas.style.height = `${h}px`;
  mCanvas.style.aspectRatio = "auto";
  if (mCanvas.width !== Math.round(w * dpr)) mCanvas.width = Math.round(w * dpr);
  if (mCanvas.height !== Math.round(h * dpr)) mCanvas.height = Math.round(h * dpr);
  mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h };
}

function drawBackground(w, h) {
  if ($("bg-mode").value === "blur" && video.videoWidth) {
    mctx.filter = "blur(28px)";
    mctx.drawImage(video, -40, -40, w + 80, h + 80);
    mctx.filter = "none";
    mctx.fillStyle = "rgba(0,0,0,.35)";
    mctx.fillRect(0, 0, w, h);
  } else {
    mctx.fillStyle = $("bg-color").value;
    mctx.fillRect(0, 0, w, h);
  }
}

function drawMessage(w, h, text) {
  mctx.fillStyle = "rgba(255,255,255,.75)";
  mctx.font = "16px system-ui, sans-serif";
  mctx.textAlign = "center";
  mctx.fillText(text, w / 2, h / 2);
  mctx.textAlign = "start";
}

function drawLimb(a, b, wd, color) {
  mctx.lineCap = "round";
  mctx.strokeStyle = OUTLINE;
  mctx.lineWidth = wd + 3;
  mctx.beginPath(); mctx.moveTo(a.x, a.y); mctx.lineTo(b.x, b.y); mctx.stroke();
  mctx.strokeStyle = color;
  mctx.lineWidth = wd;
  mctx.beginPath(); mctx.moveTo(a.x, a.y); mctx.lineTo(b.x, b.y); mctx.stroke();
  // 左上からの光を想定したハイライトで立体感を出す
  const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
  let nx = -(b.y - a.y) / len, ny = (b.x - a.x) / len;
  if (ny + nx > 0) { nx = -nx; ny = -ny; }
  const off = wd * 0.22;
  mctx.strokeStyle = "rgba(255,255,255,.28)";
  mctx.lineWidth = wd * 0.3;
  mctx.beginPath();
  mctx.moveTo(a.x + nx * off, a.y + ny * off);
  mctx.lineTo(b.x + nx * off, b.y + ny * off);
  mctx.stroke();
}

function drawMannequin(k, color, w, h) {
  const P = (i) => ({ x: k[i].x * w, y: k[i].y * h, c: k[i].c });
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, c: Math.min(a.c, b.c) });
  const ext = (a, b, r) => ({ x: b.x + (b.x - a.x) * r, y: b.y + (b.y - a.y) * r, c: b.c });
  const ls = P(5), rs = P(6), lh = P(11), rh = P(12);
  if (Math.min(ls.c, rs.c, lh.c, rh.c) < 0.2) return; // 胴体が取れていない人は描かない
  const ms = mid(ls, rs), mh = mid(lh, rh);
  const T = Math.hypot(ms.x - mh.x, ms.y - mh.y) || 1; // 胴の長さを体格の基準にする

  // 頭の位置: 両耳の中点、取れなければ鼻。どちらも無ければ首の延長上
  let head;
  if (k[3].c > KP_MIN && k[4].c > KP_MIN) head = mid(P(3), P(4));
  else if (k[0].c > KP_MIN) head = P(0);
  else head = ext(mh, ms, 0.45);
  // 顔の向き（足先の向きに使う）: 鼻が腰の中心より右なら右向き
  const facing = k[0].c > KP_MIN ? Math.sign(P(0).x - mh.x) || 1 : 1;

  const side = (isRight) => {
    const s = isRight ? [6, 8, 10, 12, 14, 16] : [5, 7, 9, 11, 13, 15];
    const [sh, el, wr, hp, kn, an] = s.map(P);
    const parts = [];
    if (el.c > 0.2) {
      parts.push([sh, el, 0.17]);
      if (wr.c > 0.2) {
        parts.push([el, wr, 0.13]);
        parts.push([wr, ext(el, wr, 0.3), 0.12]); // 手
      }
    }
    if (kn.c > 0.2) {
      parts.push([hp, kn, 0.24]);
      if (an.c > 0.2) {
        parts.push([kn, an, 0.18]);
        parts.push([an, { x: an.x + facing * 0.2 * T, y: an.y + 0.03 * T }, 0.11]); // 足先
      }
    }
    const conf = s.reduce((sum, i) => sum + k[i].c, 0) / s.length;
    return { parts, conf };
  };
  // 奥行きが無いので、信頼度の低い側（隠れている側）を胴体の奥に描く
  const sides = [side(false), side(true)].sort((a, b) => a.conf - b.conf);
  const limbs = (sd) => sd.parts.forEach(([a, b, r]) => drawLimb(a, b, r * T, color));

  limbs(sides[0]);
  // 胴体
  mctx.lineJoin = "round";
  const path = () => {
    mctx.beginPath();
    mctx.moveTo(ls.x, ls.y); mctx.lineTo(rs.x, rs.y);
    mctx.lineTo(rh.x, rh.y); mctx.lineTo(lh.x, lh.y);
    mctx.closePath();
  };
  mctx.strokeStyle = OUTLINE; mctx.lineWidth = 0.22 * T + 3; path(); mctx.stroke();
  mctx.strokeStyle = color; mctx.fillStyle = color; mctx.lineWidth = 0.22 * T; path();
  mctx.stroke(); mctx.fill();
  drawLimb(ms, head, 0.13 * T, color); // 首
  limbs(sides[1]);
  // 頭（顔は描かない）
  const ang = Math.atan2(head.y - ms.y, head.x - ms.x) + Math.PI / 2;
  mctx.beginPath();
  mctx.ellipse(head.x, head.y, 0.18 * T, 0.24 * T, ang, 0, Math.PI * 2);
  mctx.fillStyle = color; mctx.fill();
  mctx.strokeStyle = OUTLINE; mctx.lineWidth = 1.5; mctx.stroke();
  mctx.beginPath();
  mctx.ellipse(head.x - 0.06 * T, head.y - 0.08 * T, 0.07 * T, 0.09 * T, ang, 0, Math.PI * 2);
  mctx.fillStyle = "rgba(255,255,255,.25)"; mctx.fill();
}

let analysisMessage = "";
function drawMannequinView() {
  if ($("layout").value === "original") return;
  const { w, h } = fitMannequin();
  mctx.clearRect(0, 0, w, h);
  drawBackground(w, h);
  if (!video.videoWidth) return drawMessage(w, h, "動画を読み込んでください");
  if (engine() === "yolo" && !poseData) return drawMessage(w, h, analysisMessage || "解析待ち");
  people.forEach((p, i) => drawMannequin(p.k, MANNEQUIN_COLORS[i % MANNEQUIN_COLORS.length], w, h));
  drawBall(mctx, w, h, "#ffffff", OUTLINE, Math.max(3, h * 0.007));
}

function redraw() {
  drawOverlay();
  drawMannequinView();
}

function renderAngles() {
  const el = $("angles");
  if (!people.length) {
    el.innerHTML = '<p class="muted">人物が検出されていません</p>';
  } else {
    const head = people
      .map((_, i) => `<th><span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>${i + 1}</th>`)
      .join("");
    const rows = ANGLES.map(([name, a, b, c]) => {
      const cells = people
        .map((p) => {
          const d = angleAt(p.k, a, b, c);
          return `<td>${d == null ? "–" : Math.round(d) + "°"}</td>`;
        })
        .join("");
      return `<tr><td>${name}</td>${cells}</tr>`;
    }).join("");
    el.innerHTML = `<table><tr><th>関節</th>${head}</tr>${rows}</table>`;
  }
  if (engine() === "mediapipe" && perfSamples.length) {
    const avg = perfSamples.reduce((s, x) => s + x, 0) / perfSamples.length;
    $("perf").textContent = `推論 ${avg.toFixed(1)} ms/frame`;
  } else {
    $("perf").textContent = poseData ? `YOLO 解析済み（${poseData.frames.length} フレーム）` : "";
  }
}

function updateTime() {
  $("time").textContent = `${video.currentTime.toFixed(2)}s`;
  if (video.duration) $("seek").value = Math.round((video.currentTime / video.duration) * 1000);
}

// ---------- 再生ループ ----------
function loop(_now, meta) {
  // mediaTime は表示中フレームの正確な時刻
  if (!video.paused && !video.ended) {
    if (rallyRange && video.currentTime >= rallyRange.end) video.currentTime = rallyRange.start;
    update(meta?.mediaTime ?? video.currentTime);
  }
  video.requestVideoFrameCallback(loop);
}
video.requestVideoFrameCallback(loop);

video.addEventListener("loadeddata", () => {
  history.clear();
  if (rallyRange) video.currentTime = rallyRange.start;
  update();
});
video.addEventListener("seeked", () => {
  history.clear();
  if (video.paused) update();
});
video.addEventListener("timeupdate", updateTime);
video.addEventListener("play", () => ($("play").textContent = "停止"));
video.addEventListener("pause", () => ($("play").textContent = "再生"));
window.addEventListener("resize", redraw);

// ---------- YOLO 解析 ----------
let pollTimer = null;
function showAnalysis(job) {
  $("analysis").hidden = engine() !== "yolo" || job.state === "done";
  $("analysis-bar").value = job.progress;
  const pct = Math.round(job.progress * 100);
  $("analysis-text").textContent = {
    queued: "YOLO 解析の順番待ち…",
    running: `${job.stage === "ball" ? "ボール検出中" : "YOLO 姿勢推定中"} ${pct}%${job.speed ? `（${job.speed} フレーム/秒）` : ""}`,
    error: `解析エラー: ${job.error}`,
    done: "解析完了",
  }[job.state] ?? "";
  analysisMessage = job.state === "error" ? "解析に失敗しました"
    : `${job.stage === "ball" ? "ボール検出中" : "姿勢推定中"}… ${pct}%`;
}

async function startYolo(name) {
  clearTimeout(pollTimer);
  poseData = null;
  ballData = null;
  const api = `/api/analyze/${encodeURIComponent(name)}`;
  let job = await (await fetch(api)).json();
  if (job.state !== "done") job = await (await fetch(api, { method: "POST" })).json();
  while (name === currentName && engine() === "yolo") {
    showAnalysis(job);
    redraw();
    if (job.state === "error") return;
    if (job.state === "done") {
      const [pres, bres] = await Promise.all(
        ["pose", "ball"].map((kind) => fetch(`/api/${kind}/${encodeURIComponent(name)}`))
      );
      if (!pres.ok || !bres.ok) throw new Error("解析結果を取得できません");
      const [pdata, bdata] = await Promise.all([pres.json(), bres.json()]);
      if (name !== currentName || engine() !== "yolo") return;
      poseData = pdata;
      ballData = bdata;
      history.clear();
      update();
      return;
    }
    await new Promise((r) => (pollTimer = setTimeout(r, 1500)));
    job = await (await fetch(api)).json();
  }
}

async function applyEngine() {
  const yolo = engine() === "yolo";
  $("model-row").hidden = yolo;
  $("analysis").hidden = true;
  history.clear();
  perfSamples = [];
  people = [];
  if (yolo) {
    if (currentName) await startYolo(currentName);
  } else {
    clearTimeout(pollTimer);
    await ensureMediaPipe();
    showLoaded();
  }
  update();
}
$("engine").addEventListener("change", () =>
  applyEngine().catch((e) => setStatus(`エラー: ${e.message}`))
);
$("model").addEventListener("change", async () => {
  mp?.landmarker.close();
  mp = null;
  if (engine() === "mediapipe") await ensureMediaPipe();
});

// ---------- 操作 ----------
let fps = 30;
function step(n) {
  video.pause();
  video.currentTime = Math.max(0, Math.min(video.duration || 0, video.currentTime + n / fps));
}
document.querySelectorAll("[data-step]").forEach((b) =>
  b.addEventListener("click", () => step(Number(b.dataset.step)))
);
$("play").addEventListener("click", () => (video.paused ? video.play() : video.pause()));
$("rate").addEventListener("change", (e) => (video.playbackRate = Number(e.target.value)));
$("num-poses").addEventListener("change", () => update());
["show-skeleton", "show-angles", "show-trail", "show-ball"].forEach((id) => $(id).addEventListener("change", redraw));
$("seek").addEventListener("input", (e) => {
  if (video.duration) video.currentTime = (Number(e.target.value) / 1000) * video.duration;
});

// ---------- レイアウトとクイズ ----------
function applyLayout() {
  $("views").className = `layout-${$("layout").value}`;
  $("bg-row").hidden = $("bg-mode").value !== "solid";
  redraw();
}
$("layout").addEventListener("change", applyLayout);
$("bg-mode").addEventListener("change", applyLayout);
$("bg-color").addEventListener("input", redraw);

let loadedLabel = "";
function showLoaded() {
  if (!loadedLabel) return;
  const hide = $("quiz").checked && !revealing;
  setStatus(hide ? "読み込み完了（タイトルは非表示）" : `読み込み完了: ${loadedLabel}`);
}
function applyQuiz() {
  const on = $("quiz").checked;
  const hidden = on && !revealing;
  $("cover").hidden = !hidden;
  // 隠している間は元動画の標準コントロール（時間表示などの手がかり）も使わせない
  video.controls = !hidden;
  $("url").type = on ? "password" : "url";
  $("reveal").hidden = !on;
  showLoaded();
}
$("quiz").addEventListener("change", () => {
  if ($("quiz").checked && $("layout").value === "original") {
    $("layout").value = "vertical";
    applyLayout();
  }
  applyQuiz();
});
const setReveal = (on) => {
  revealing = on;
  applyQuiz();
};
$("reveal").addEventListener("pointerdown", () => setReveal(true));
["pointerup", "pointerleave", "pointercancel"].forEach((ev) =>
  $("reveal").addEventListener(ev, () => revealing && setReveal(false))
);

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target.type !== "range") return;
  if (e.key === ",") step(-1);
  else if (e.key === ".") step(1);
  else if (e.key === " ") {
    e.preventDefault();
    video.paused ? video.play() : video.pause();
  }
});

// ---------- 動画の読み込み ----------
function loadVideo(data) {
  currentName = data.name;
  poseData = null;
  ballData = null;
  people = [];
  fps = data.fps || 30;
  rallyRange = data.range || null;
  document.querySelectorAll("#quiz-list button").forEach((b) => b.classList.toggle("active", b.dataset.clip === data.name));
  video.src = data.video_url;
  video.playbackRate = Number($("rate").value);
  loadedLabel = data.title || data.name;
  showLoaded();
  if (engine() === "yolo") startYolo(currentName).catch((e) => setStatus(`エラー: ${e.message}`));
}

async function withBusy(label, fn) {
  const btn = $("dl-btn");
  btn.disabled = true;
  setStatus(label);
  try {
    await fn();
  } catch (err) {
    setStatus(`エラー: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

$("url-form").addEventListener("submit", (e) => {
  e.preventDefault();
  withBusy("YouTube から取得中…（数十秒かかることがあります）", async () => {
    const res = await fetch("/api/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: $("url").value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    loadVideo(data);
  });
});

// YOLO はサーバー上の動画を解析するため、ローカル動画もいったんアップロードする
$("file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (!f) return;
  withBusy("動画をアップロード中…", async () => {
    const res = await fetch(`/api/upload?filename=${encodeURIComponent(f.name)}`, { method: "POST", body: f });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    loadVideo(data);
  });
});

// ---------- クイズ一覧と自動作成 ----------
let quizzes = [];
async function loadQuizzes() {
  quizzes = await (await fetch("/api/quizzes")).json();
  const list = $("quiz-list");
  list.innerHTML = "";
  quizzes.forEach((q, i) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.clip = q.clip;
    // 一覧では答え（タイトル）を出さない
    const views = q.views ? `${(q.views / 10000).toFixed(1)}万回再生` : "";
    btn.innerHTML = `<span>Q${i + 1}</span><small>${(q.end - q.start).toFixed(0)} 秒 · ${views}</small>`;
    btn.addEventListener("click", () => startQuiz(q));
    li.append(btn);
    list.append(li);
  });
}

let currentQuiz = null;
function startQuiz(q) {
  currentQuiz = q;
  $("short-box").hidden = false;
  pollShort();
  if (engine() !== "yolo") {
    $("engine").value = "yolo";
    $("model-row").hidden = true;
  }
  if (!$("quiz").checked) {
    $("quiz").checked = true;
    $("quiz").dispatchEvent(new Event("change"));
  }
  loadVideo({ name: q.clip, video_url: `/videos/${q.clip}`, title: q.title, fps: q.fps, range: { start: q.start, end: q.end } });
  video.play().catch(() => {});
}

// ---------- ショート動画の作成 ----------
let shortTimer = null;
async function pollShort() {
  clearTimeout(shortTimer);
  const q = currentQuiz;
  if (!q) return;
  const st = await (await fetch(`/api/quizzes/${encodeURIComponent(q.id)}/short`)).json();
  if (q !== currentQuiz) return;
  const el = $("short-status");
  $("make-short").disabled = st.state === "running";
  $("make-short").textContent = st.state === "done" ? "ショート動画を作り直す" : "この問題のショート動画を作成";
  if (st.state === "running") {
    el.textContent = `作成中… ${Math.round(st.progress * 100)}%`;
    shortTimer = setTimeout(pollShort, 1500);
  } else if (st.state === "done") {
    el.innerHTML = `<a href="${st.url}?v=${Date.now()}" target="_blank" rel="noopener">ショート動画を開く</a> · <a href="${st.url}" download>ダウンロード</a>`;
  } else if (st.state === "error") {
    el.textContent = `作成に失敗しました: ${st.error}`;
  } else {
    el.textContent = "";
  }
}
$("make-short").addEventListener("click", async () => {
  if (!currentQuiz) return;
  await fetch(`/api/quizzes/${encodeURIComponent(currentQuiz.id)}/short`, { method: "POST" });
  pollShort();
});

let buildTimer = null;
let lastMade = 0;
async function pollBuild() {
  clearTimeout(buildTimer);
  const st = await (await fetch("/api/quizzes/build")).json();
  const running = st.state === "running";
  $("build-quiz").disabled = running;
  // 作成中のメッセージには動画タイトル（＝答え）が含まれるので、クイズモード中は伏せる
  const msg = $("quiz").checked && running ? `作成中… ${st.made}/${st.target} 問` : st.message;
  $("build-status").textContent = st.state === "idle" ? "" : msg;
  if (st.made !== lastMade) {
    lastMade = st.made;
    await loadQuizzes();
  }
  if (running) buildTimer = setTimeout(pollBuild, 2000);
  else await loadQuizzes();
}
$("build-quiz").addEventListener("click", async () => {
  const res = await fetch(`/api/quizzes/build?count=${$("build-count").value}`, { method: "POST" });
  if (!res.ok) return setStatus("クイズの作成を開始できません");
  pollBuild();
});

applyLayout();
applyQuiz();
loadQuizzes().then(pollBuild).catch(() => {});
applyEngine().catch((e) => setStatus(`エラー: ${e.message}`));
