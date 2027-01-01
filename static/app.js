import {
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL = (name) =>
  `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${name}/float16/1/pose_landmarker_${name}.task`;

const COLORS = ["#ff4d4f", "#36cfc9", "#ffc53d", "#9254de"];
// 顔の細かい点は省き、体幹と四肢だけ結ぶ
const CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 31], [24, 26], [26, 28], [28, 32],
  [15, 19], [16, 20], [0, 11], [0, 12],
];
const BODY_POINTS = [0, 11, 12, 13, 14, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28, 31, 32];
// [表示名, a, 頂点, c]  頂点での角度 ∠abc
const ANGLES = [
  ["右肘", 12, 14, 16], ["左肘", 11, 13, 15],
  ["右肩", 24, 12, 14], ["左肩", 23, 11, 13],
  ["右膝", 24, 26, 28], ["左膝", 23, 25, 27],
];
const WRISTS = [15, 16];

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const mCanvas = $("mannequin");
const mctx = mCanvas.getContext("2d");
const statusEl = $("status");

let vision = null;
let landmarker = null;
let lastTs = -1;
let trails = []; // trails[person][wrist] = [{x,y}]
let lastResult = null;
let perfSamples = [];

const setStatus = (t) => (statusEl.textContent = t);

async function createLandmarker() {
  setStatus("モデル読み込み中…");
  vision ??= await FilesetResolver.forVisionTasks(WASM);
  landmarker?.close();
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL($("model").value), delegate },
    runningMode: "VIDEO",
    numPoses: Number($("num-poses").value),
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  try {
    landmarker = await PoseLandmarker.createFromOptions(vision, opts("GPU"));
  } catch {
    landmarker = await PoseLandmarker.createFromOptions(vision, opts("CPU"));
  }
  lastTs = -1;
  trails = [];
  setStatus("準備完了");
  if (video.readyState >= 2) detectAndDraw();
}

// ---------- 推論と描画 ----------
function detectAndDraw() {
  if (!landmarker || video.readyState < 2) return;
  // VIDEO モードはタイムスタンプが単調増加である必要があるため、実時間を使う
  const ts = Math.max(performance.now(), lastTs + 1);
  lastTs = ts;
  const t0 = performance.now();
  lastResult = landmarker.detectForVideo(video, ts);
  perfSamples.push(performance.now() - t0);
  if (perfSamples.length > 30) perfSamples.shift();
  updateTrails(lastResult);
  draw(lastResult);
  renderAngles(lastResult);
  updateTime();
}

function updateTime() {
  $("time").textContent = `${video.currentTime.toFixed(2)}s`;
  if (video.duration) $("seek").value = Math.round((video.currentTime / video.duration) * 1000);
}

function fitCanvas() {
  const r = video.getBoundingClientRect();
  // video 要素内で実際に映像が表示されている矩形（レターボックス考慮）
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return null;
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

function updateTrails(result) {
  const maxLen = Number($("trail-len").value);
  result.landmarks.forEach((lm, i) => {
    trails[i] ??= [[], []];
    WRISTS.forEach((idx, k) => {
      const p = lm[idx];
      const tr = trails[i][k];
      if ((p.visibility ?? 1) > 0.5) tr.push({ x: p.x, y: p.y });
      while (tr.length > maxLen) tr.shift();
    });
  });
}

// ---------- マネキン描画 ----------
const MANNEQUIN_COLORS = ["#eef0f4", "#3f7be0", "#e3a33a", "#8e62d9"];
const OUTLINE = "#1a1f2b";
let revealing = false;

// マネキン用キャンバスを元動画と同じ縦横比でペイン幅に合わせる
function fitMannequin() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return null;
  let w = $("mannequin-box").clientWidth;
  let h = (w * vh) / vw;
  const maxH = window.innerHeight * 0.7;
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

function drawMannequinView(result) {
  if ($("layout").value === "original") return;
  const size = fitMannequin();
  if (!size) return;
  const { w, h } = size;
  mctx.clearRect(0, 0, w, h);
  drawBackground(w, h);
  result.landmarks.forEach((lm, i) =>
    drawMannequin(lm, MANNEQUIN_COLORS[i % MANNEQUIN_COLORS.length], w, h)
  );
}

function drawBackground(w, h) {
  if ($("bg-mode").value === "blur") {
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

function drawMannequin(lm, color, w, h) {
  const P = (i) => ({ x: lm[i].x * w, y: lm[i].y * h, z: lm[i].z });
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 });
  const ls = P(11), rs = P(12), lh = P(23), rh = P(24);
  const ms = mid(ls, rs), mh = mid(lh, rh);
  const T = Math.hypot(ms.x - mh.x, ms.y - mh.y) || 1; // 胴の長さを体格の基準にする
  const vis = (i) => (lm[i].visibility ?? 1) > 0.1;
  const earsOk = vis(7) && vis(8);
  const head = earsOk ? mid(P(7), P(8)) : P(0);

  const parts = [];
  const limb = (a, b, k) => parts.push({ kind: "limb", a, b, wd: k * T, z: (a.z + b.z) / 2 });
  limb(P(11), P(13), 0.24); limb(P(13), P(15), 0.19);
  limb(P(12), P(14), 0.24); limb(P(14), P(16), 0.19);
  limb(P(15), mid(P(17), P(19)), 0.15); limb(P(16), mid(P(18), P(20)), 0.15);
  limb(P(23), P(25), 0.34); limb(P(25), P(27), 0.26);
  limb(P(24), P(26), 0.34); limb(P(26), P(28), 0.26);
  limb(P(29), P(31), 0.16); limb(P(30), P(32), 0.16);
  limb(ms, head, 0.18);
  parts.push({ kind: "torso", z: (ls.z + rs.z + lh.z + rh.z) / 4 });
  parts.push({ kind: "head", z: head.z });

  // z が大きい（カメラから遠い）順に描いて前後関係を表現する
  parts.sort((p, q) => q.z - p.z);
  for (const part of parts) {
    if (part.kind === "limb") {
      drawLimb(part.a, part.b, part.wd, color);
    } else if (part.kind === "torso") {
      mctx.lineJoin = "round";
      const path = () => {
        mctx.beginPath();
        mctx.moveTo(ls.x, ls.y); mctx.lineTo(rs.x, rs.y);
        mctx.lineTo(rh.x, rh.y); mctx.lineTo(lh.x, lh.y);
        mctx.closePath();
      };
      mctx.strokeStyle = OUTLINE; mctx.lineWidth = 0.36 * T + 3; path(); mctx.stroke();
      mctx.strokeStyle = color; mctx.fillStyle = color; mctx.lineWidth = 0.36 * T; path();
      mctx.stroke(); mctx.fill();
    } else {
      const ang = Math.atan2(head.y - ms.y, head.x - ms.x) + Math.PI / 2;
      mctx.beginPath();
      mctx.ellipse(head.x, head.y, 0.2 * T, 0.26 * T, ang, 0, Math.PI * 2);
      mctx.fillStyle = color; mctx.fill();
      mctx.strokeStyle = OUTLINE; mctx.lineWidth = 1.5; mctx.stroke();
      mctx.beginPath();
      mctx.ellipse(head.x - 0.06 * T, head.y - 0.08 * T, 0.07 * T, 0.09 * T, ang, 0, Math.PI * 2);
      mctx.fillStyle = "rgba(255,255,255,.25)"; mctx.fill();
    }
  }
}

function draw(result) {
  const size = fitCanvas();
  if (!size) return;
  const { w, h } = size;
  ctx.clearRect(0, 0, w, h);
  const showSkel = $("show-skeleton").checked;
  const showAng = $("show-angles").checked;
  const showTrail = $("show-trail").checked;

  drawMannequinView(result);

  result.landmarks.forEach((lm, i) => {
    const color = COLORS[i % COLORS.length];
    const P = (idx) => ({ x: lm[idx].x * w, y: lm[idx].y * h, v: lm[idx].visibility ?? 1 });

    if (showTrail && trails[i]) {
      trails[i].forEach((tr) => {
        for (let j = 1; j < tr.length; j++) {
          ctx.strokeStyle = color;
          ctx.globalAlpha = j / tr.length;
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(tr[j - 1].x * w, tr[j - 1].y * h);
          ctx.lineTo(tr[j].x * w, tr[j].y * h);
          ctx.stroke();
        }
      });
      ctx.globalAlpha = 1;
    }

    if (showSkel) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = color;
      for (const [a, b] of CONNECTIONS) {
        const pa = P(a), pb = P(b);
        if (pa.v < 0.3 || pb.v < 0.3) continue;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
      ctx.fillStyle = "#fff";
      for (const idx of BODY_POINTS) {
        const p = P(idx);
        if (p.v < 0.3) continue;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (showAng) {
      ctx.font = "bold 12px system-ui, sans-serif";
      for (const [, a, b, c] of ANGLES) {
        const deg = angleAt(lm, a, b, c);
        if (deg == null) continue;
        const p = P(b);
        const text = `${Math.round(deg)}°`;
        ctx.fillStyle = "rgba(0,0,0,.6)";
        ctx.fillRect(p.x + 6, p.y - 16, ctx.measureText(text).width + 6, 16);
        ctx.fillStyle = "#fff";
        ctx.fillText(text, p.x + 9, p.y - 4);
      }
    }
  });
}

// 2D 画像座標での角度（x,y を使用）。縦横比を考慮するため正規化座標に動画サイズを掛ける
function angleAt(lm, a, b, c) {
  const A = lm[a], B = lm[b], C = lm[c];
  if ([A, B, C].some((p) => (p.visibility ?? 1) < 0.5)) return null;
  const sx = video.videoWidth, sy = video.videoHeight;
  const v1 = [(A.x - B.x) * sx, (A.y - B.y) * sy];
  const v2 = [(C.x - B.x) * sx, (C.y - B.y) * sy];
  const dot = v1[0] * v2[0] + v1[1] * v2[1];
  const n = Math.hypot(...v1) * Math.hypot(...v2);
  if (!n) return null;
  return (Math.acos(Math.min(1, Math.max(-1, dot / n))) * 180) / Math.PI;
}

function renderAngles(result) {
  const el = $("angles");
  if (!result.landmarks.length) {
    el.innerHTML = '<p class="muted">人物が検出されていません</p>';
  } else {
    const head = result.landmarks
      .map((_, i) => `<th><span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>${i + 1}</th>`)
      .join("");
    const rows = ANGLES.map(([name, a, b, c]) => {
      const cells = result.landmarks
        .map((lm) => {
          const d = angleAt(lm, a, b, c);
          return `<td>${d == null ? "–" : Math.round(d) + "°"}</td>`;
        })
        .join("");
      return `<tr><td>${name}</td>${cells}</tr>`;
    }).join("");
    el.innerHTML = `<table><tr><th>関節</th>${head}</tr>${rows}</table>`;
  }
  const avg = perfSamples.reduce((s, x) => s + x, 0) / perfSamples.length;
  $("perf").textContent = `推論 ${avg.toFixed(1)} ms/frame`;
}

// ---------- 再生ループ ----------
function loop() {
  if (!video.paused && !video.ended) detectAndDraw();
  video.requestVideoFrameCallback(loop);
}

video.addEventListener("loadeddata", () => {
  trails = [];
  // モデル準備前でもマネキン側の背景を先に描いておく
  if (!landmarker) draw({ landmarks: [] });
  detectAndDraw();
});
video.addEventListener("seeked", () => {
  if (video.paused) detectAndDraw();
});
video.addEventListener("timeupdate", updateTime);
video.addEventListener("play", () => ($("play").textContent = "停止"));
video.addEventListener("pause", () => ($("play").textContent = "再生"));
window.addEventListener("resize", () => redraw());
video.requestVideoFrameCallback(loop);

// ---------- 操作 ----------
let fps = 30;
function step(n) {
  const FRAME = 1 / fps;
  video.pause();
  video.currentTime = Math.max(0, Math.min(video.duration || 0, video.currentTime + n * FRAME));
}
document.querySelectorAll("[data-step]").forEach((b) =>
  b.addEventListener("click", () => step(Number(b.dataset.step)))
);
$("play").addEventListener("click", () => (video.paused ? video.play() : video.pause()));
$("rate").addEventListener("change", (e) => (video.playbackRate = Number(e.target.value)));
$("model").addEventListener("change", createLandmarker);
$("num-poses").addEventListener("change", createLandmarker);
["show-skeleton", "show-angles", "show-trail"].forEach((id) =>
  $(id).addEventListener("change", () => lastResult && draw(lastResult))
);
$("seek").addEventListener("input", (e) => {
  if (video.duration) video.currentTime = (Number(e.target.value) / 1000) * video.duration;
});

// ---------- レイアウトとクイズ ----------
const redraw = () => lastResult ? draw(lastResult) : draw({ landmarks: [] });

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
  // 隠している間は元動画の標準コントロール（タイトル等の手がかり）も使わせない
  video.controls = !hidden;
  $("url").type = on ? "password" : "url";
  $("reveal").hidden = !on;
  showLoaded();
}
$("quiz").addEventListener("change", () => {
  if ($("quiz").checked && $("layout").value === "original") {
    $("layout").value = "both";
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

function loadSrc(src, srcFps = 30) {
  fps = srcFps || 30;
  video.src = src;
  video.playbackRate = Number($("rate").value);
}

$("url-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("dl-btn");
  btn.disabled = true;
  setStatus("YouTube から取得中…（数十秒かかることがあります）");
  try {
    const res = await fetch("/api/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: $("url").value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    loadSrc(data.video_url, data.fps);
    loadedLabel = data.title;
    showLoaded();
  } catch (err) {
    setStatus(`エラー: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

$("file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (!f) return;
  loadSrc(URL.createObjectURL(f));
  loadedLabel = f.name;
  showLoaded();
});

applyLayout();
applyQuiz();
createLandmarker().catch((err) => setStatus(`モデル読み込み失敗: ${err.message}`));
