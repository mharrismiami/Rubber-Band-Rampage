(() => {
'use strict';

const VISION = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const SEG_MODEL  = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.task";
const FACE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// Face-gesture sensitivity. Lower a number to make that gesture easier to trigger.
// Smile/wink/frown come from face-mesh landmark POSITIONS (same 468 points as ml5 faceMesh),
// compared to your own relaxed face, which is learned automatically. Press D in-game to see live values.
const FACE_TUNING = {
  smileLift: 0.022,   // mouth corners rise this much (fraction of face height) above your neutral
  smileWidth: 0.07,   // ...or mouth gets this much wider (fraction) than your neutral
  wink: 0.4,          // one eye this much more closed than the other (0 = open, 1 = shut)
  winkOpenMax: 0.3,   // ...while the other eye stays at least this open (stops normal blinks counting)
  frownDrop: 0.012,   // mouth corners drop this much (fraction of face height) below your neutral
  frown: 0.28,        // backup: avg mouthFrown blendshape
  smile: 0.55,        // backup: avg mouthSmile blendshape
  winkBlend: 0.45,    // backup: eyeBlinkLeft/Right blendshape difference
  tongue: 0.30,       // tongueOut blendshape (MediaPipe's is weak, so we also check mouth pixels)
  tonguePixels: 0.45, // fraction of tongue-colored pixels inside an open mouth
  hold: 0.3,          // seconds a gesture must be held to arm a power-up
};

// ---------- setup ----------
const W = 1280, H = 720, TAU = Math.PI * 2;
const GAME_TIME = 60;
const ROW_BONUS_TIME = 2;   // seconds added for each cleared row
const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');
const video = document.getElementById('video');
const $ = id => document.getElementById(id);

function fit() {
  const s = Math.min(innerWidth / W, innerHeight / H);
  canvas.style.width = W * s + 'px';
  canvas.style.height = H * s + 'px';
}
addEventListener('resize', fit); fit();

const rand = (a, b) => a + Math.random() * (b - a);
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// ---------- background (pre-rendered) ----------
const bg = document.createElement('canvas'); bg.width = W; bg.height = H;
(function paintBackground() {
  const g = bg.getContext('2d');
  const sky = g.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, '#4fa9ff'); sky.addColorStop(.6, '#9fd6ff'); sky.addColorStop(1, '#ffe2b3');
  g.fillStyle = sky; g.fillRect(0, 0, W, H);
  // sun
  const sun = g.createRadialGradient(1060, 130, 10, 1060, 130, 140);
  sun.addColorStop(0, 'rgba(255,250,210,1)'); sun.addColorStop(.35, 'rgba(255,230,140,.9)'); sun.addColorStop(1, 'rgba(255,230,140,0)');
  g.fillStyle = sun; g.fillRect(900, 0, 320, 300);
  // clouds
  g.fillStyle = 'rgba(255,255,255,.85)';
  for (const [cx, cy, s] of [[180, 110, 1], [520, 70, .7], [820, 160, .85], [1180, 300, .6]]) {
    for (const [ox, oy, r] of [[0, 0, 34], [35, -14, 40], [72, 0, 32], [36, 10, 30]]) {
      g.beginPath(); g.arc(cx + ox * s, cy + oy * s, r * s, 0, TAU); g.fill();
    }
  }
  // hills
  g.fillStyle = '#7cc46a';
  g.beginPath(); g.moveTo(0, 520);
  for (let x = 0; x <= W; x += 20) g.lineTo(x, 500 - Math.sin(x / 210) * 40 - Math.sin(x / 90) * 10);
  g.lineTo(W, H); g.lineTo(0, H); g.fill();
  g.fillStyle = '#5aa84d';
  g.beginPath(); g.moveTo(0, 600);
  for (let x = 0; x <= W; x += 20) g.lineTo(x, 590 - Math.sin(x / 160 + 2) * 25);
  g.lineTo(W, H); g.lineTo(0, H); g.fill();
  // fence
  g.fillStyle = '#c99a62'; g.strokeStyle = '#8a6237'; g.lineWidth = 2;
  g.fillRect(0, 618, W, 12); g.strokeRect(0, 618, W, 12);
  g.fillRect(0, 652, W, 12); g.strokeRect(0, 652, W, 12);
  for (let x = 10; x < W; x += 64) {
    g.beginPath(); g.moveTo(x, 690); g.lineTo(x, 604); g.lineTo(x + 12, 594); g.lineTo(x + 24, 604); g.lineTo(x + 24, 690); g.closePath();
    g.fill(); g.stroke();
  }
  g.fillStyle = '#4e8f42'; g.fillRect(0, 686, W, H - 686);
})();

// ---------- camera + segmentation ("green screen") ----------
let camReady = false, handLandmarker = null, segmenter = null, faceLandmarker = null;
const cover = { dx: 0, dy: 0, dw: W, dh: H };
function computeCover() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return;
  const s = Math.max(W / vw, H / vh);
  cover.dw = vw * s; cover.dh = vh * s; cover.dx = (W - cover.dw) / 2; cover.dy = (H - cover.dh) / 2;
}
// normalized video coords -> mirrored canvas coords
const mapPt = (nx, ny) => ({ x: cover.dx + (1 - nx) * cover.dw, y: cover.dy + ny * cover.dh });

const personCanvas = document.createElement('canvas');
const personCtx = personCanvas.getContext('2d');
const maskCanvas = document.createElement('canvas');
const maskCtx = maskCanvas.getContext('2d');
let maskData = null, maskImg = null, mw = 0, mh = 0, haveMask = false;

function ensureMask(w, h) {
  if (w === mw && h === mh) return;
  mw = w; mh = h; maskCanvas.width = w; maskCanvas.height = h;
  maskData = new Float32Array(w * h);
  maskImg = maskCtx.createImageData(w, h);
  maskImg.data.fill(255);
}
function buildMaskImage() {
  const px = maskImg.data;
  for (let i = 0, j = 3; i < maskData.length; i++, j += 4) {
    let c = (maskData[i] - 0.35) / 0.3;
    px[j] = (c < 0 ? 0 : c > 1 ? 1 : c) * 255;
  }
  maskCtx.putImageData(maskImg, 0, 0);
}
// is there a person at this canvas point? (used so bands can land on you)
function personAt(x, y) {
  if (!haveMask) return false;
  const nx = 1 - (x - cover.dx) / cover.dw, ny = (y - cover.dy) / cover.dh;
  if (nx < 0 || nx >= 1 || ny < 0 || ny >= 1) return false;
  return maskData[Math.floor(ny * mh) * mw + Math.floor(nx * mw)] > 0.6;
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false });
  video.srcObject = stream;
  await video.play();
  computeCover();
  personCanvas.width = video.videoWidth; personCanvas.height = video.videoHeight;
  camReady = true;
}

async function createTask(Task, fileset, opts) {
  try { return await Task.createFromOptions(fileset, { ...opts, baseOptions: { ...opts.baseOptions, delegate: 'GPU' } }); }
  catch { return await Task.createFromOptions(fileset, { ...opts, baseOptions: { ...opts.baseOptions, delegate: 'CPU' } }); }
}
async function loadModels() {
  // Loaded here (not with a top-level import) so the game also runs by double-clicking index.html.
  const { FilesetResolver, HandLandmarker, ImageSegmenter, FaceLandmarker } = await import(VISION);
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  handLandmarker = await createTask(HandLandmarker, fileset, {
    baseOptions: { modelAssetPath: HAND_MODEL }, runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: .5, minHandPresenceConfidence: .5, minTrackingConfidence: .5 });
  try {
    segmenter = await createTask(ImageSegmenter, fileset, {
      baseOptions: { modelAssetPath: SEG_MODEL }, runningMode: 'VIDEO',
      outputCategoryMask: false, outputConfidenceMasks: true });
  } catch (e) { console.warn('Segmenter failed, showing raw camera', e); }
  try {
    faceLandmarker = await createTask(FaceLandmarker, fileset, {
      baseOptions: { modelAssetPath: FACE_MODEL }, runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true });
  } catch (e) { console.warn('Face tracking failed, use keys 1/2/3 for power-ups', e); }
}

let lastVideoTime = -1;
function processVideo(now) {
  if (!camReady || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  computeCover();
  if (segmenter) {
    segmenter.segmentForVideo(video, now, res => {
      const ms = res.confidenceMasks;
      if (!ms || !ms.length) return;
      const m = ms[ms.length - 1];           // person confidence
      ensureMask(m.width, m.height);
      maskData.set(m.getAsFloat32Array());
      buildMaskImage();
      haveMask = true;
    });
    if (haveMask) {
      const pw = personCanvas.width, ph = personCanvas.height;
      personCtx.globalCompositeOperation = 'copy';
      personCtx.drawImage(video, 0, 0, pw, ph);
      personCtx.globalCompositeOperation = 'destination-in';
      personCtx.drawImage(maskCanvas, 0, 0, pw, ph);
      personCtx.globalCompositeOperation = 'source-over';
    }
  }
  if (handLandmarker) updateHandsFromResult(handLandmarker.detectForVideo(video, now));
  // faces change slowly, so every other frame is plenty
  if (faceLandmarker && (faceFrame++ & 1) === 0) updateFacesFromResult(faceLandmarker.detectForVideo(video, now));
}

// ---------- face gestures ----------
let faceFrame = 0;
const faces = [];   // tracked faces, matched frame to frame by nose position
const mouthCanvas = document.createElement('canvas'); mouthCanvas.width = mouthCanvas.height = 12;
const mouthCtx = mouthCanvas.getContext('2d', { willReadFrequently: true });

// MediaPipe's tongueOut score is unreliable, so also look inside the open mouth:
// a tongue fills the lip gap with pink; an open mouth without one is dark or shows teeth.
function tongueFromPixels(lm) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const up = lm[13], lo = lm[14], l = lm[78], r = lm[308];
  const faceH = Math.abs(lm[152].y - lm[10].y) * vh;
  const gap = (lo.y - up.y) * vh;
  if (gap < faceH * 0.05) return 0;
  const cx = (l.x + r.x) / 2 * vw, w = Math.abs(r.x - l.x) * vw * 0.5;
  mouthCtx.drawImage(video, cx - w / 2, up.y * vh + gap * 0.15, w, gap * 0.75, 0, 0, 12, 12);
  const d = mouthCtx.getImageData(0, 0, 12, 12).data;
  let pink = 0;
  for (let i = 0; i < d.length; i += 4) {
    const R = d[i], G = d[i + 1], B = d[i + 2];
    if (R > 80 && R - G > 35 && R - B > 15 && (R + G + B) / 3 > 55) pink++;
  }
  return pink / 144;
}

// Face shape from landmark positions, measured in the face's own frame so head tilt doesn't matter.
//   lift  = how far the mouth corners (61, 291) sit ABOVE the lip centre (13, 14), / face height
//   width = corner-to-corner distance / face width (cheeks 234, 454)
//   earL/earR = eye openness: lid gap / eye width (159-145 & 33-133, 386-374 & 362-263)
function faceGeometry(lm) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const P = i => ({ x: lm[i].x * vw, y: lm[i].y * vh });
  const top = P(10), chin = P(152);
  const faceH = dist(top, chin), faceW = dist(P(234), P(454));
  const dn = { x: (chin.x - top.x) / faceH, y: (chin.y - top.y) / faceH };   // "down" along the face
  const down = p => (p.x - top.x) * dn.x + (p.y - top.y) * dn.y;
  const L = P(61), R = P(291);
  const mid = (down(P(13)) + down(P(14))) / 2;
  const corners = (down(L) + down(R)) / 2;
  return {
    lift: (mid - corners) / faceH, width: dist(L, R) / faceW,
    earR: dist(P(159), P(145)) / dist(P(33), P(133)),
    earL: dist(P(386), P(374)) / dist(P(362), P(263)),
  };
}

const GEO_KEYS = ['lift', 'width', 'earL', 'earR'];
function newFace() {
  return { x: 0, y: 0, seen: 0, smile: 0, wink: 0, frown: 0, tongue: 0, gesture: null, holdT: 0, latched: false, base: null, calib: null, geo: null };
}

function updateFacesFromResult(r) {
  const t = performance.now();
  const all = r.faceLandmarks || [], used = new Set();
  all.forEach((lm, i) => {
    const nose = lm[1];
    let f = null, bd = 0.15;
    for (const c of faces) {
      if (used.has(c) || t - c.seen > 1500) continue;
      const d = Math.hypot(c.x - nose.x, c.y - nose.y);
      if (d < bd) { bd = d; f = c; }
    }
    if (!f) { f = newFace(); faces.push(f); }
    used.add(f);
    f.x = nose.x; f.y = nose.y;
    analyzeFace(f, lm, r.faceBlendshapes?.[i]?.categories || [], t);
  });
  for (let i = faces.length - 1; i >= 0; i--) if (t - faces[i].seen > 3000) faces.splice(i, 1);
}

function analyzeFace(f, lm, cats, t) {
  const dt = Math.min((t - (f.seen || t)) / 1000, .2);
  const s = {};
  for (const c of cats) s[c.categoryName] = c.score;

  // smooth the raw geometry a little to kill jitter
  const g = faceGeometry(lm);
  if (!f.geo || t - f.seen > 1000) f.geo = { ...g };
  for (const k of GEO_KEYS) f.geo[k] += (g[k] - f.geo[k]) * .5;

  // learn this player's neutral face: average the first ~1s, then slowly follow it while relaxed
  if (!f.base) {
    f.calib = f.calib || [];
    f.calib.push({ ...f.geo });
    if (f.calib.length >= 15) {
      f.base = {};
      for (const k of GEO_KEYS) f.base[k] = f.calib.reduce((a, c) => a + c[k], 0) / f.calib.length;
      f.calib = null;
    }
  }
  const b = f.base;
  if (b) {
    const dLift = f.geo.lift - b.lift, dWidth = f.geo.width / b.width - 1;
    f.dLift = dLift; f.dWidth = dWidth;
    f.smile = Math.max(dLift / FACE_TUNING.smileLift, dWidth / FACE_TUNING.smileWidth,
      ((s.mouthSmileLeft || 0) + (s.mouthSmileRight || 0)) / 2 / FACE_TUNING.smile);

    // wink = one eye much more closed than the other (a normal blink closes both, so it doesn't count)
    const cL = clamp(1 - f.geo.earL / b.earL, 0, 1), cR = clamp(1 - f.geo.earR / b.earR, 0, 1);
    f.cL = cL; f.cR = cR;
    const geoWink = Math.min(cL, cR) < FACE_TUNING.winkOpenMax ? Math.abs(cL - cR) / FACE_TUNING.wink : 0;
    const bL = s.eyeBlinkLeft || 0, bR = s.eyeBlinkRight || 0;
    const bsWink = Math.min(bL, bR) < .35 ? Math.abs(bL - bR) / FACE_TUNING.winkBlend : 0;
    f.wink = Math.max(geoWink, bsWink);
    f.frown = Math.max(-dLift / FACE_TUNING.frownDrop,
      ((s.mouthFrownLeft || 0) + (s.mouthFrownRight || 0)) / 2 / FACE_TUNING.frown);

    // only adapt the baseline while the face is clearly relaxed
    if (f.smile < .5 && f.wink < .5 && f.frown < .5 && Math.max(cL, cR) < .3) {
      const k = Math.min(1, dt / 4);
      for (const key of GEO_KEYS) b[key] += (f.geo[key] - b[key]) * k;
    }
  } else { f.smile = f.wink = f.frown = 0; }

  let tp = 0;
  try { tp = tongueFromPixels(lm); } catch {}
  f.tongue = Math.max((s.tongueOut || 0) / FACE_TUNING.tongue, tp / FACE_TUNING.tonguePixels);
  f.seen = t;
}

function recalibrateFace() { for (const f of faces) { f.base = null; f.calib = null; } }
const liveFaces = now => faces.filter(f => now - f.seen < 500);

// all scores are normalised: 1 = threshold reached
function currentGesture(f, now) {
  if (now - f.seen > 500 || !f.base) return null;
  if (f.tongue >= 1) return 'triple';
  if (f.wink >= 1 || f.frown >= 1) return 'sniper';
  if (f.smile >= 1) return 'bomb';
  return null;
}

// ---------- hands (camera + mouse share one model) ----------
const hands = new Map(); // id -> { id, x, y, ax, ay, pinch, prevPinch, seen, holding }
function updateHandsFromResult(r) {
  const t = performance.now();
  const labels = r.handedness || r.handednesses || [];
  const used = new Set();
  r.landmarks.forEach((lm, i) => {
    let id = labels[i]?.[0]?.categoryName || 'h' + i;
    if (used.has(id)) id += i; used.add(id);
    const P = k => mapPt(lm[k].x, lm[k].y);
    const th = P(4), ix = P(8), wr = P(0), mcp = P(5);
    const size = Math.max(dist(wr, mcp), 20);
    const ratio = dist(th, ix) / size;
    const px = (th.x + ix.x) / 2, py = (th.y + ix.y) / 2;
    let h = hands.get(id);
    if (!h) { h = { id, x: px, y: py, ax: ix.x, ay: ix.y, pinch: false, prevPinch: false, holding: null }; hands.set(id, h); }
    const k = 0.6;
    h.x += (px - h.x) * k; h.y += (py - h.y) * k;
    h.ax += (ix.x - h.ax) * k; h.ay += (ix.y - h.ay) * k;
    h.seen = t;
    if (h.pinch) { if (ratio > 0.62) h.pinch = false; }
    else if (ratio < 0.4) h.pinch = true;
  });
}

function toCanvas(e) {
  const r = canvas.getBoundingClientRect();
  return { x: (e.clientX - r.left) * W / r.width, y: (e.clientY - r.top) * H / r.height };
}
function mouseHand() {
  let h = hands.get('mouse');
  if (!h) { h = { id: 'mouse', x: 0, y: 0, ax: 0, ay: 0, pinch: false, prevPinch: false, holding: null, seen: Infinity, isMouse: true }; hands.set('mouse', h); }
  return h;
}
canvas.addEventListener('pointerdown', e => {
  const p = toCanvas(e), h = mouseHand();
  h.x = h.ax = p.x; h.y = h.ay = p.y; h.pinch = true;
  canvas.setPointerCapture(e.pointerId); unlockAudio();
});
canvas.addEventListener('pointermove', e => { const p = toCanvas(e), h = mouseHand(); h.x = h.ax = p.x; h.y = h.ay = p.y; });
addEventListener('pointerup', () => { const h = hands.get('mouse'); if (h) h.pinch = false; });

// ---------- audio ----------
let actx = null, noiseBuf = null;
function unlockAudio() {
  if (!actx) {
    actx = new (window.AudioContext || window.webkitAudioContext)();
    const len = actx.sampleRate * 0.5;
    noiseBuf = actx.createBuffer(1, len, actx.sampleRate);
    const d = noiseBuf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3);
  }
  if (actx.state === 'suspended') actx.resume();
}
function twang(power) {
  if (!actx) return;
  const t = actx.currentTime, o = actx.createOscillator(), g = actx.createGain(), f = actx.createBiquadFilter();
  o.type = 'sawtooth'; f.type = 'lowpass'; f.frequency.value = 1400;
  o.frequency.setValueAtTime(160 + power * 220, t); o.frequency.exponentialRampToValueAtTime(60, t + .25);
  g.gain.setValueAtTime(.22, t); g.gain.exponentialRampToValueAtTime(.001, t + .3);
  o.connect(f).connect(g).connect(actx.destination); o.start(t); o.stop(t + .32);
}
function glassSound() {
  if (!actx) return;
  const t = actx.currentTime;
  const s = actx.createBufferSource(), hp = actx.createBiquadFilter(), g = actx.createGain();
  s.buffer = noiseBuf; hp.type = 'highpass'; hp.frequency.value = 2200; g.gain.value = .55;
  s.playbackRate.value = rand(.85, 1.2);
  s.connect(hp).connect(g).connect(actx.destination); s.start(t);
  for (let i = 0; i < 4; i++) {
    const o = actx.createOscillator(), og = actx.createGain(), st = t + rand(0, .08);
    o.type = 'sine'; o.frequency.value = rand(2400, 6200);
    og.gain.setValueAtTime(.07, st); og.gain.exponentialRampToValueAtTime(.0005, st + rand(.25, .6));
    o.connect(og).connect(actx.destination); o.start(st); o.stop(st + .7);
  }
}
function tone(freq, when, dur = .15, vol = .15, type = 'triangle') {
  if (!actx) return;
  const t = actx.currentTime + when, o = actx.createOscillator(), g = actx.createGain();
  o.type = type; o.frequency.value = freq;
  g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(.001, t + dur);
  o.connect(g).connect(actx.destination); o.start(t); o.stop(t + dur + .02);
}
const chime = () => [523, 659, 784, 1047].forEach((f, i) => tone(f, i * .08, .25));
function boomSound() {
  if (!actx) return;
  const t = actx.currentTime;
  const s = actx.createBufferSource(), lp = actx.createBiquadFilter(), g = actx.createGain();
  s.buffer = noiseBuf; s.playbackRate.value = .5; lp.type = 'lowpass'; lp.frequency.value = 700; g.gain.value = 1.1;
  s.connect(lp).connect(g).connect(actx.destination); s.start(t);
  const o = actx.createOscillator(), og = actx.createGain();
  o.type = 'sine'; o.frequency.setValueAtTime(140, t); o.frequency.exponentialRampToValueAtTime(35, t + .4);
  og.gain.setValueAtTime(.5, t); og.gain.exponentialRampToValueAtTime(.001, t + .5);
  o.connect(og).connect(actx.destination); o.start(t); o.stop(t + .52);
}

// ---------- game state ----------
const BAND_COLORS = ['#e8b04a', '#e5484d', '#3b82f6', '#22c55e', '#f97316', '#a855f7', '#ec4899'];
const BAND_SCALE = 1.8;   // change this to make rubber bands bigger or smaller
const GRAB_RADIUS = 85 + 30 * (BAND_SCALE - 1);
const BAND_HIT = 10 * BAND_SCALE;
const GLASS = ['#2e9e4f', '#8a4b1c', '#2a6fd6', '#7fc8dc', '#3a8f7a'];
let state = 'loading';     // loading | ready | countdown | playing | over
let timeLeft = GAME_TIME, countdown = 0, spawnT = 0;
let rows = 0, broken = 0, shots = 0, hits = 0;
let bands = [], shards = [], popups = [], booms = [], shake = 0;

// ---------- power-ups ----------
const POWERS = {
  bomb:   { name: 'BOMB BAND',    cue: 'SMILE',      face: '😄', color: '#ff6a3d', desc: 'Explodes on contact!' },
  triple: { name: 'TRIPLE SPLIT', cue: 'TONGUE OUT', face: '😛', color: '#3be37a', desc: 'Splits into 3 bands!' },
  sniper: { name: 'SNIPER SHOT',  cue: 'WINK or FROWN', short: 'WINK/FROWN', face: '😉', color: '#5ad8ff', desc: 'Flies dead straight!' },
};
const POWER_KEYS = ['bomb', 'triple', 'sniper'];
const BOMB_RADIUS = 170;
const inventory = { bomb: 0, triple: 0, sniper: 0 };
let armed = null, banner = null, faceDebug = false;

function awardPowerUp() {
  const type = POWER_KEYS[(Math.random() * 3) | 0];
  inventory[type]++;
  banner = { type, t: 0, dur: 2.8 };
  [784, 988, 1175, 1568].forEach((f, i) => tone(f, .35 + i * .07, .2, .13, 'square'));
}

function tryArm(type) {
  if (state !== 'playing' || !inventory[type] || armed === type) return;
  armed = type;
  const P = POWERS[type];
  popups.push({ x: W / 2, y: 400, text: `${P.name} READY!`, life: 1.1, size: 44, color: P.color });
  tone(type === 'bomb' ? 220 : type === 'triple' ? 660 : 1200, 0, .18, .16, 'square');
  tone(type === 'bomb' ? 330 : type === 'triple' ? 880 : 1600, .09, .22, .16, 'square');
}

addEventListener('keydown', e => {
  const i = ['1', '2', '3'].indexOf(e.key);
  if (i >= 0) tryArm(POWER_KEYS[i]);
  if (e.key === 'd' || e.key === 'D') faceDebug = !faceDebug;
  if (e.key === 'c' || e.key === 'C') recalibrateFace();
});

function explode(x, y, p) {
  booms.push({ x, y, t: 0 });
  shake = .35; boomSound();
  const by = shelf.y + shelf.dropY;
  for (const bt of shelf.bottles) {
    if (bt.broken) continue;
    const bx = bt.x + shelf.off;
    if (Math.hypot(bx - x, by - bt.h / 2 - y) < BOMB_RADIUS) breakBottle(bt, bx, by, p);
  }
  for (let i = 0; i < 40; i++) {
    const a = rand(0, TAU), sp = rand(150, 600);
    shards.push({ x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 120, rot: rand(0, TAU), vr: rand(-12, 12),
      s: rand(4, 9), color: ['#ffd23f', '#ff6a3d', '#ff3b2f'][i % 3], life: rand(.4, .9) });
  }
}

const shelf = { y: 210, dropY: 0, off: 0, amp: 0, speed: 0, phase: 0, left: 0, right: 0, bottles: [], nextRowT: 0 };

function newRow(level) {
  const n = Math.min(5 + level, 9), spacing = 92;
  const start = W / 2 - (n - 1) * spacing / 2;
  shelf.bottles = [];
  for (let i = 0; i < n; i++) {
    const h = rand(78, 98);
    shelf.bottles.push({ x: start + i * spacing, w: rand(30, 38), h, color: GLASS[(Math.random() * GLASS.length) | 0], broken: false, wob: 0 });
  }
  shelf.left = start - 55; shelf.right = start + (n - 1) * spacing + 55;
  const maxAmp = Math.max(0, (W - (shelf.right - shelf.left)) / 2 - 30);
  shelf.amp = level >= 2 ? Math.min(60 + (level - 2) * 45, maxAmp) : 0;
  shelf.speed = 0.7 + level * 0.18;
  shelf.phase = 0;
  shelf.dropY = -260;   // slides down from the sky
}

function resetGame() {
  timeLeft = GAME_TIME; rows = broken = shots = hits = 0; spawnT = 0;
  bands = []; shards = []; popups = []; booms = []; shake = 0;
  inventory.bomb = inventory.triple = inventory.sniper = 0; armed = null; banner = null;
  for (const f of faces) { f.holdT = 0; f.latched = false; f.gesture = null; }
  recalibrateFace();   // learns your neutral face during the 3-2-1 countdown
  for (const h of hands.values()) h.holding = null;
  newRow(0);
}

function spawnBand() {
  bands.push({
    state: 'falling', x: rand(90, W - 90), y: -50, vx: rand(-20, 20), vy: rand(40, 90),
    term: rand(140, 220), rot: rand(0, TAU), vr: rand(-2, 2), wf: rand(1.5, 3), ph: rand(0, TAU),
    color: BAND_COLORS[(Math.random() * BAND_COLORS.length) | 0], life: 3, restT: 0, noLand: 0,
  });
}

function breakBottle(b, bx, by, p) {
  b.broken = true; broken++;
  const shot = p.shot || p;   // split bands share one shot for accuracy
  if (!shot.hit) { shot.hit = true; hits++; }
  glassSound();
  for (let i = 0; i < 22; i++) {
    const a = rand(0, TAU), sp = rand(80, 420);
    shards.push({ x: bx + rand(-b.w / 2, b.w / 2), y: by - rand(0, b.h), vx: Math.cos(a) * sp + p.vx * .15, vy: Math.sin(a) * sp - 150 + p.vy * .1,
      rot: rand(0, TAU), vr: rand(-12, 12), s: rand(4, 11), color: b.color, life: rand(.8, 1.5) });
  }
  popups.push({ x: bx, y: by - b.h - 10, text: '+1', life: .8, size: 28 });
}

function grabBandFor(h) {
  let best = null, bd = GRAB_RADIUS;
  for (const b of bands) {
    if (b.state !== 'falling' && b.state !== 'resting' && b.state !== 'ground') continue;
    const d = Math.hypot(b.x - h.x, b.y - h.y);
    if (d < bd) { bd = d; best = b; }
  }
  if (!best) return;
  best.state = 'held'; best.hand = h.id;
  best.anchor = { x: h.x, y: h.y }; best.anchorHand = null;
  // hook it on the other hand's index finger if it's right there
  for (const o of hands.values()) {
    if (o.id !== h.id && !o.isMouse && !o.holding && Math.hypot(o.ax - h.x, o.ay - h.y) < 150) { best.anchorHand = o.id; break; }
  }
  best.pull = { x: h.x, y: h.y };
  h.holding = best;
  tone(900, 0, .05, .08, 'square');
}

function releaseBand(h, fire) {
  const b = h.holding; h.holding = null;
  if (!b || b.state !== 'held') return;
  const L = dist(b.anchor, b.pull);
  if (fire && L > 35 && state === 'playing') {
    const power = clamp(L, 0, 320) / 320;
    const pw = armed;
    const sp = pw === 'sniper' ? 1400 + power * 1200 : 350 + power * 1500;
    const ux = (b.anchor.x - b.pull.x) / L, uy = (b.anchor.y - b.pull.y) / L;
    b.state = 'flying'; b.vx = ux * sp; b.vy = uy * sp;
    b.x = b.anchor.x; b.y = b.anchor.y;
    b.shot = { hit: false }; b.power = pw; b.scale = 1; b.trail = [];
    if (pw) { inventory[pw]--; armed = null; b.color = POWERS[pw].color; }
    if (pw === 'triple') {
      b.scale = .7;
      for (const a of [-.2, .2]) {
        const c = Math.cos(a), s = Math.sin(a);
        bands.push({ ...b, vx: (ux * c - uy * s) * sp, vy: (ux * s + uy * c) * sp, rot: b.rot + a, trail: [] });
      }
    }
    shots++; twang(power);
    if (pw === 'sniper') tone(2200, 0, .12, .12, 'square');
  } else {
    b.state = 'falling'; b.x = b.pull.x; b.y = b.pull.y; b.vy = 0; b.noLand = .6;
  }
}

function anchorOf(b) {
  if (b.anchorHand) {
    const o = hands.get(b.anchorHand);
    if (o) { b.anchor.x = o.ax; b.anchor.y = o.ay; }
  }
  return b.anchor;
}

// ---------- update ----------
function update(dt, now) {
  // stale camera hands
  for (const [id, h] of hands) {
    if (now - h.seen > 300) { if (h.holding) releaseBand(h, false); hands.delete(id); }
  }
  // hand input
  for (const h of hands.values()) {
    if (state === 'playing') {
      if (h.pinch && !h.prevPinch && !h.holding) grabBandFor(h);
      if (h.holding) {
        h.holding.pull.x = h.x; h.holding.pull.y = h.y;
        anchorOf(h.holding);
        if (!h.pinch) releaseBand(h, true);
      }
    } else if (h.holding) releaseBand(h, false);
    h.prevPinch = h.pinch;
  }

  if (state === 'countdown') {
    const before = Math.ceil(countdown);
    countdown -= dt;
    if (Math.ceil(countdown) !== before && countdown > 0) tone(660, 0, .12, .15);
    if (countdown <= 0) { state = 'playing'; tone(1320, 0, .25, .18); }
  }
  if (state === 'playing') {
    timeLeft -= dt;
    if (timeLeft <= 10 && Math.ceil(timeLeft) !== Math.ceil(timeLeft + dt) && timeLeft > 0) tone(880, 0, .06, .08, 'square');
    if (timeLeft <= 0) { timeLeft = 0; endGame(); }
    spawnT -= dt;
    const loose = bands.filter(b => b.state !== 'flying' && b.state !== 'held').length;
    if (spawnT <= 0 && loose < 9) { spawnBand(); spawnT = rand(.45, .8); }
  }

  // shelf motion
  shelf.dropY += (0 - shelf.dropY) * Math.min(1, dt * 7);
  if (state === 'playing') shelf.phase += dt * shelf.speed;
  shelf.off = Math.sin(shelf.phase) * shelf.amp;

  // row cleared?
  if (shelf.nextRowT > 0) {
    shelf.nextRowT -= dt;
    if (shelf.nextRowT <= 0) newRow(rows);
  } else if (shelf.bottles.length && shelf.bottles.every(b => b.broken) && state === 'playing') {
    rows++; chime();
    popups.push({ x: W / 2, y: 330, text: rows === 1 ? 'ROW CLEARED!' : `ROW ${rows} CLEARED!`, life: 1.3, size: 56 });
    shelf.nextRowT = .8;
    timeLeft += ROW_BONUS_TIME;
    popups.push({ x: W / 2, y: 70, text: `+${ROW_BONUS_TIME}s`, life: 1.4, size: 40, color: '#3be37a' });
    awardPowerUp();
  }

  // face gestures -> arm a power-up (hold it briefly; must relax your face before it fires again)
  for (const f of faces) {
    const g = currentGesture(f, now);
    if (g && g === f.gesture) f.holdT += dt; else { f.gesture = g; f.holdT = 0; f.latched = false; }
    if (g && !f.latched && f.holdT >= FACE_TUNING.hold) { f.latched = true; tryArm(g); }
  }

  if (banner && (banner.t += dt) > banner.dur) banner = null;
  for (const bm of booms) bm.t += dt;
  booms = booms.filter(bm => bm.t < .6);
  shake = Math.max(0, shake - dt);

  // bands
  const t = now / 1000;
  for (const b of bands) {
    if (b.state === 'falling') {
      b.noLand -= dt;
      b.vy = Math.min(b.vy + 300 * dt, b.term);
      b.x += (b.vx + Math.sin(t * b.wf + b.ph) * 30) * dt; b.y += b.vy * dt; b.rot += b.vr * dt;
      if (b.noLand <= 0 && personAt(b.x, b.y + 8)) { b.state = 'resting'; b.restT = 0; b.vy = 0; }
      if (b.y > H - 42) { b.state = 'ground'; b.y = H - 42; b.life = 3; }
    } else if (b.state === 'resting') {
      b.restT += dt;
      if (personAt(b.x, b.y - 4)) b.y -= 90 * dt;          // you moved up into it
      if (!personAt(b.x, b.y + 10) || b.restT > 5) { b.state = 'falling'; b.vy = 20; b.noLand = b.restT > 5 ? 1.5 : 0; }
    } else if (b.state === 'ground') {
      b.life -= dt; if (b.life <= 0) b.state = 'dead';
    } else if (b.state === 'flying') {
      if (b.power !== 'sniper') b.vy += 520 * dt;
      b.x += b.vx * dt; b.y += b.vy * dt; b.rot += 14 * dt;
      if (b.power) { b.trail.push({ x: b.x, y: b.y }); if (b.trail.length > 10) b.trail.shift(); }
      const by = shelf.y + shelf.dropY, hit = BAND_HIT * (b.scale || 1);
      for (const bt of shelf.bottles) {
        if (bt.broken) continue;
        const bx = bt.x + shelf.off;
        if (b.x > bx - bt.w / 2 - hit && b.x < bx + bt.w / 2 + hit && b.y > by - bt.h - hit && b.y < by + 6) {
          if (b.power === 'bomb') { explode(b.x, b.y, b); b.state = 'dead'; break; }
          breakBottle(bt, bx, by, b);
          if (b.power !== 'sniper') { b.vx *= .75; b.vy *= .75; }   // sniper pierces straight through
        }
      }
      if (b.y > H + 60 || b.x < -80 || b.x > W + 80 || b.y < -400) b.state = 'dead';
    }
  }
  bands = bands.filter(b => b.state !== 'dead');

  for (const s of shards) { s.vy += 900 * dt; s.x += s.vx * dt; s.y += s.vy * dt; s.rot += s.vr * dt; s.life -= dt; }
  shards = shards.filter(s => s.life > 0 && s.y < H + 40);
  for (const p of popups) { p.y -= 40 * dt; p.life -= dt; }
  popups = popups.filter(p => p.life > 0);
}

// ---------- drawing ----------
function drawBottle(x, base, b) {
  const w = b.w, h = b.h, neckW = w * .36, neckH = h * .3, sh = h * .18, bodyH = h - neckH - sh;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(x - w / 2, base - 6);
  ctx.quadraticCurveTo(x - w / 2, base, x - w / 2 + 6, base);
  ctx.lineTo(x + w / 2 - 6, base);
  ctx.quadraticCurveTo(x + w / 2, base, x + w / 2, base - 6);
  ctx.lineTo(x + w / 2, base - bodyH);
  ctx.quadraticCurveTo(x + w / 2, base - bodyH - sh, x + neckW / 2, base - bodyH - sh);
  ctx.lineTo(x + neckW / 2, base - h + 5);
  ctx.lineTo(x + neckW / 2 + 2, base - h);
  ctx.lineTo(x - neckW / 2 - 2, base - h);
  ctx.lineTo(x - neckW / 2, base - h + 5);
  ctx.lineTo(x - neckW / 2, base - bodyH - sh);
  ctx.quadraticCurveTo(x - w / 2, base - bodyH - sh, x - w / 2, base - bodyH);
  ctx.closePath();
  const g = ctx.createLinearGradient(x - w / 2, 0, x + w / 2, 0);
  g.addColorStop(0, shade(b.color, -.35)); g.addColorStop(.35, shade(b.color, .25)); g.addColorStop(1, shade(b.color, -.45));
  ctx.globalAlpha = .9; ctx.fillStyle = g; ctx.fill();
  ctx.globalAlpha = 1; ctx.lineWidth = 1.5; ctx.strokeStyle = shade(b.color, -.55); ctx.stroke();
  // glint + label
  ctx.strokeStyle = 'rgba(255,255,255,.65)'; ctx.lineWidth = 3; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(x - w / 2 + 7, base - 10); ctx.lineTo(x - w / 2 + 7, base - bodyH + 4); ctx.stroke();
  ctx.fillStyle = 'rgba(255,245,220,.85)'; ctx.fillRect(x - w / 2 + 3, base - bodyH * .62, w - 6, bodyH * .3);
  ctx.restore();
}
function shade(hex, amt) {
  const n = parseInt(hex.slice(1), 16);
  let r = n >> 16, g = (n >> 8) & 255, b = n & 255;
  const f = v => Math.round(amt < 0 ? v * (1 + amt) : v + (255 - v) * amt);
  return `rgb(${f(r)},${f(g)},${f(b)})`;
}

function drawShelf() {
  const y = shelf.y + shelf.dropY, l = shelf.left + shelf.off, r = shelf.right + shelf.off;
  ctx.strokeStyle = '#6b4b2a'; ctx.lineWidth = 3;
  for (const rx of [l + 18, r - 18]) { ctx.beginPath(); ctx.moveTo(rx, -10); ctx.lineTo(rx, y + 4); ctx.stroke(); }
  for (const b of shelf.bottles) if (!b.broken) drawBottle(b.x + shelf.off, y, b);
  const g = ctx.createLinearGradient(0, y, 0, y + 18);
  g.addColorStop(0, '#d9a669'); g.addColorStop(1, '#8f6034');
  ctx.fillStyle = g; ctx.fillRect(l, y, r - l, 18);
  ctx.strokeStyle = '#5e3d1d'; ctx.lineWidth = 2; ctx.strokeRect(l, y, r - l, 18);
}

function strokeBand(color, width, path) {
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  path(); ctx.strokeStyle = 'rgba(0,0,0,.35)'; ctx.lineWidth = width + 3; ctx.stroke();
  path(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
}

function drawLooseBand(b, glow) {
  if (b.trail && b.trail.length > 1) {
    ctx.save(); ctx.lineCap = 'round';
    for (let i = 1; i < b.trail.length; i++) {
      ctx.globalAlpha = i / b.trail.length * .6; ctx.strokeStyle = b.color; ctx.lineWidth = (b.power === 'sniper' ? 6 : 4) * i / b.trail.length;
      ctx.beginPath(); ctx.moveTo(b.trail[i - 1].x, b.trail[i - 1].y); ctx.lineTo(b.trail[i].x, b.trail[i].y); ctx.stroke();
    }
    ctx.restore();
  }
  ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(b.rot);
  if (b.state === 'ground') ctx.globalAlpha = clamp(b.life, 0, 1);
  if (glow) { ctx.shadowColor = '#fff7b0'; ctx.shadowBlur = 18; }
  if (b.power) { ctx.shadowColor = b.color; ctx.shadowBlur = 22; }
  const k = BAND_SCALE * (b.scale || 1);
  const ry = (b.state === 'flying' ? 5 : 9) * k;
  const rx = (b.state === 'flying' ? 15 : 22) * k;
  strokeBand(b.color, 4.5 * k, () => { ctx.beginPath(); ctx.ellipse(0, 0, rx, ry, 0, 0, TAU); });
  if (b.power === 'bomb') {  // little sparking fuse
    ctx.shadowBlur = 0; ctx.fillStyle = Math.random() < .5 ? '#ffd23f' : '#fff';
    ctx.beginPath(); ctx.arc(rx, 0, rand(3, 6), 0, TAU); ctx.fill();
  }
  ctx.restore();
}

function previewPath(x, y, vx, vy, grav, n, color) {
  ctx.fillStyle = color;
  for (let i = 1; i <= n; i++) {
    const st = 0.035; vy += grav * st; x += vx * st; y += vy * st;
    ctx.globalAlpha = 1 - i / (n + 1);
    ctx.beginPath(); ctx.arc(x, y, 4, 0, TAU); ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function drawHeldBand(b) {
  const A = b.anchor, P = b.pull, L = Math.max(dist(A, P), 1);
  const dx = (P.x - A.x) / L, dy = (P.y - A.y) / L, nx = -dy, ny = dx, r = 13 * BAND_SCALE;
  const th = Math.atan2(dy, dx);
  const width = Math.max(1.6, 5 - L / 90) * BAND_SCALE;
  const pc = armed ? POWERS[armed].color : null;
  // aim preview
  if (L > 35) {
    const power = clamp(L, 0, 320) / 320;
    if (armed === 'sniper') previewPath(A.x, A.y, -dx * 1000, -dy * 1000, 0, 22, pc);
    else {
      const sp = 350 + power * 1500;
      const angles = armed === 'triple' ? [-.2, 0, .2] : [0];
      for (const a of angles) {
        const c = Math.cos(a), s = Math.sin(a);
        previewPath(A.x, A.y, (-dx * c + dy * s) * sp, (-dx * s - dy * c) * sp, 520, 10, pc || 'rgba(255,255,255,.75)');
      }
    }
  }
  if (pc) { ctx.save(); ctx.shadowColor = pc; ctx.shadowBlur = 20; }
  strokeBand(pc || b.color, width, () => {
    ctx.beginPath();
    ctx.moveTo(A.x + nx * r, A.y + ny * r); ctx.lineTo(P.x, P.y); ctx.lineTo(A.x - nx * r, A.y - ny * r);
    ctx.arc(A.x, A.y, r, th + Math.PI * 1.5, th + Math.PI * .5, true);
  });
  if (pc) ctx.restore();
  // anchor finger marker
  ctx.fillStyle = 'rgba(255,255,255,.9)';
  ctx.beginPath(); ctx.arc(A.x, A.y, 5, 0, TAU); ctx.fill();
}

function drawHands() {
  for (const h of hands.values()) {
    if (h.isMouse && !h.pinch && !h.holding) continue;
    ctx.lineWidth = 3;
    ctx.strokeStyle = h.pinch ? '#ffd23f' : 'rgba(255,255,255,.9)';
    ctx.fillStyle = h.pinch ? 'rgba(255,210,63,.35)' : 'rgba(255,255,255,.12)';
    ctx.beginPath(); ctx.arc(h.x, h.y, h.pinch ? 14 : 22, 0, TAU); ctx.fill(); ctx.stroke();
    if (!h.isMouse) { ctx.fillStyle = '#7ef0ff'; ctx.beginPath(); ctx.arc(h.ax, h.ay, 5, 0, TAU); ctx.fill(); }
  }
}

function nearestGrabbable() {
  const set = new Set();
  if (state !== 'playing') return set;
  for (const h of hands.values()) {
    if (h.holding) continue;
    let best = null, bd = GRAB_RADIUS;
    for (const b of bands) {
      if (b.state === 'held' || b.state === 'flying') continue;
      const d = Math.hypot(b.x - h.x, b.y - h.y);
      if (d < bd) { bd = d; best = b; }
    }
    if (best) set.add(best);
  }
  return set;
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function text(str, x, y, size, color = '#fff', align = 'center') {
  ctx.font = `800 ${size}px system-ui, "Segoe UI", sans-serif`; ctx.textAlign = align; ctx.textBaseline = 'middle';
  ctx.lineWidth = Math.max(3, size / 8); ctx.strokeStyle = 'rgba(0,0,0,.55)'; ctx.strokeText(str, x, y);
  ctx.fillStyle = color; ctx.fillText(str, x, y);
}

function drawHUD() {
  // timer bar
  const frac = Math.min(timeLeft / GAME_TIME, 1), bw = 420, bx = W / 2 - bw / 2;
  ctx.fillStyle = 'rgba(10,14,35,.6)'; roundRect(bx - 6, 14, bw + 12, 34, 17); ctx.fill();
  ctx.fillStyle = timeLeft <= 10 ? '#ff5a4f' : '#ffb732';
  roundRect(bx, 20, Math.max(bw * frac, 0.01), 22, 11); ctx.fill();
  const secs = Math.ceil(timeLeft);
  text(`${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}`, W / 2, 31, 20);
  ctx.fillStyle = 'rgba(10,14,35,.6)';
  roundRect(18, 12, 170, 40, 14); ctx.fill(); roundRect(W - 218, 12, 200, 40, 14); ctx.fill();
  text(`ROWS ${rows}`, 103, 33, 24, '#ffd23f');
  text(`BOTTLES ${broken}`, W - 118, 33, 22);
  if (state === 'playing' && timeLeft <= 5 && timeLeft > 0) {
    ctx.globalAlpha = .35 + .4 * (timeLeft % 1); text(String(Math.ceil(timeLeft)), W / 2, H / 2, 180, '#ff5a4f'); ctx.globalAlpha = 1;
  }
  if (state === 'countdown') text(String(Math.ceil(countdown)), W / 2, H / 2, 200, '#ffd23f');
}

function drawPowerIcon(type, x, y, s) {
  ctx.save(); ctx.translate(x, y); ctx.lineCap = 'round';
  if (type === 'bomb') {
    ctx.fillStyle = '#26262e'; ctx.beginPath(); ctx.arc(0, 4 * s, 13 * s, 0, TAU); ctx.fill();
    ctx.fillStyle = 'rgba(255,255,255,.35)'; ctx.beginPath(); ctx.arc(-4 * s, 0, 4 * s, 0, TAU); ctx.fill();
    ctx.strokeStyle = '#c99a62'; ctx.lineWidth = 3 * s;
    ctx.beginPath(); ctx.moveTo(6 * s, -7 * s); ctx.quadraticCurveTo(10 * s, -16 * s, 16 * s, -14 * s); ctx.stroke();
    ctx.fillStyle = '#ffd23f'; ctx.beginPath(); ctx.arc(17 * s, -15 * s, 4 * s, 0, TAU); ctx.fill();
  } else if (type === 'triple') {
    ctx.strokeStyle = POWERS.triple.color; ctx.lineWidth = 3.5 * s;
    for (const a of [-.45, 0, .45]) {
      ctx.save(); ctx.rotate(a); ctx.beginPath(); ctx.ellipse(0, -9 * s, 5 * s, 9 * s, 0, 0, TAU); ctx.stroke(); ctx.restore();
    }
  } else {
    ctx.strokeStyle = POWERS.sniper.color; ctx.lineWidth = 3 * s;
    ctx.beginPath(); ctx.arc(0, 0, 13 * s, 0, TAU); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(-19 * s, 0); ctx.lineTo(-6 * s, 0); ctx.moveTo(6 * s, 0); ctx.lineTo(19 * s, 0);
    ctx.moveTo(0, -19 * s); ctx.lineTo(0, -6 * s); ctx.moveTo(0, 6 * s); ctx.lineTo(0, 19 * s); ctx.stroke();
    ctx.fillStyle = '#ff5a4f'; ctx.beginPath(); ctx.arc(0, 0, 3 * s, 0, TAU); ctx.fill();
  }
  ctx.restore();
}

function emoji(str, x, y, size) {
  ctx.font = `${size}px "Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji", sans-serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#fff'; ctx.fillText(str, x, y);
}

// inventory on the far left
function drawPowerPanel(now) {
  const x = 14, w = 96, h = 104, gap = 10, y0 = 66;
  const holdFor = type => faces.reduce((m, f) => f.gesture === type && !f.latched ? Math.max(m, clamp(f.holdT / FACE_TUNING.hold, 0, 1)) : m, 0);
  POWER_KEYS.forEach((type, i) => {
    const P = POWERS[type], y = y0 + i * (h + gap), n = inventory[type], on = armed === type;
    ctx.save();
    ctx.globalAlpha = n ? 1 : .45;
    if (on) { ctx.shadowColor = P.color; ctx.shadowBlur = 14 + 10 * Math.sin(now / 120); }
    ctx.fillStyle = 'rgba(10,14,35,.7)'; roundRect(x, y, w, h, 14); ctx.fill();
    ctx.shadowBlur = 0;
    ctx.lineWidth = on ? 4 : 2; ctx.strokeStyle = n ? P.color : 'rgba(255,255,255,.25)'; roundRect(x, y, w, h, 14); ctx.stroke();
    drawPowerIcon(type, x + w / 2, y + 30, 1);
    const label = P.short || (P.cue === 'TONGUE OUT' ? 'TONGUE' : P.cue);
    emoji(P.face, x + 18, y + 72, 18);
    text(label, x + 60, y + 72, label.length > 7 ? 10 : 12);
    text(on ? 'ARMED!' : `×${n}`, x + w / 2, y + 93, on ? 14 : 15, on ? P.color : '#fff');
    const holding = holdFor(type);
    if (n && !on && holding > 0) {   // gesture being held
      ctx.fillStyle = P.color; roundRect(x + 8, y + h - 5, (w - 16) * holding, 4, 2); ctx.fill();
    }
    ctx.restore();
  });
  const fy = y0 + 3 * (h + gap) + 8;
  if (faceLandmarker) {
    const live = liveFaces(now), ok = live.length > 0, calib = live.some(f => !f.base);
    ctx.fillStyle = !ok ? '#ff5a4f' : !calib ? '#3be37a' : '#ffd23f';
    ctx.beginPath(); ctx.arc(x + 12, fy, 5, 0, TAU); ctx.fill();
    text(!ok ? 'NO FACE' : calib ? 'CALIBRATING' : 'FACE OK', x + 22, fy, 12, '#fff', 'left');
    if (calib) text('keep a straight face', x + 4, fy + 18, 11, '#ffd23f', 'left');
  } else text('KEYS 1 2 3', x + w / 2, fy, 12);

  if (faceDebug && faceLandmarker) {   // press D: live meters, 1.0 = triggers
    const dy = fy + 40;
    ctx.fillStyle = 'rgba(10,14,35,.75)'; roundRect(x, dy - 14, 190, 134, 10); ctx.fill();
    const live = liveFaces(now), top = k => live.reduce((m, f) => Math.max(m, f[k] || 0), 0), f0 = live[0] || {};
    [['SMILE', top('smile'), POWERS.bomb.color], ['TONGUE', top('tongue'), POWERS.triple.color], ['WINK', top('wink'), POWERS.sniper.color], ['FROWN', top('frown'), POWERS.sniper.color]]
      .forEach(([label, v, c], i) => {
        const yy = dy + i * 22;
        text(label, x + 8, yy, 11, '#fff', 'left');
        ctx.fillStyle = 'rgba(255,255,255,.15)'; ctx.fillRect(x + 64, yy - 6, 110, 12);
        ctx.fillStyle = v >= 1 ? c : 'rgba(255,255,255,.6)'; ctx.fillRect(x + 64, yy - 6, 110 * clamp(v / 1.5, 0, 1), 12);
        ctx.fillStyle = '#fff'; ctx.fillRect(x + 64 + 110 / 1.5, yy - 8, 2, 16);   // trigger line
      });
    text(`eyes L ${Math.round((f0.cL || 0) * 100)}%  R ${Math.round((f0.cR || 0) * 100)}%`, x + 8, dy + 92, 11, '#aab2d8', 'left');
    text('C = recalibrate', x + 8, dy + 110, 11, '#aab2d8', 'left');
  }
}

// "you got a power-up" pop-up
function drawBanner() {
  if (!banner) return;
  const P = POWERS[banner.type], t = banner.t;
  const pop = t < .3 ? 1 + 2.7 * Math.pow(t / .3 - 1, 3) + 1.7 * Math.pow(t / .3 - 1, 2) : 1;  // ease-out-back
  const alpha = clamp((banner.dur - t) / .4, 0, 1);
  const bw = 680, bh = 128, cx = W / 2, cy = 480;
  ctx.save(); ctx.globalAlpha = alpha; ctx.translate(cx, cy); ctx.scale(pop, pop);
  ctx.shadowColor = P.color; ctx.shadowBlur = 25;
  ctx.fillStyle = 'rgba(10,14,35,.88)'; roundRect(-bw / 2, -bh / 2, bw, bh, 22); ctx.fill();
  ctx.shadowBlur = 0; ctx.lineWidth = 4; ctx.strokeStyle = P.color; roundRect(-bw / 2, -bh / 2, bw, bh, 22); ctx.stroke();
  drawPowerIcon(banner.type, -bw / 2 + 95, 2, 1.9);
  text('NEW POWER-UP!', -140, -38, 18, '#ffd23f', 'left');
  text(P.name, -140, -6, 40, P.color, 'left');
  emoji(P.face, -124, 36, 26);
  text(`${P.cue} to use it  ·  ${P.desc}`, -100, 36, 19, '#fff', 'left');
  ctx.restore();
}

function render(now) {
  ctx.drawImage(bg, 0, 0);
  ctx.save();
  if (shake > 0) ctx.translate(rand(-1, 1) * shake * 30, rand(-1, 1) * shake * 30);
  // the "green-screened" player
  if (camReady) {
    ctx.save();
    ctx.translate(cover.dx + cover.dw, cover.dy); ctx.scale(-1, 1);
    if (haveMask) ctx.drawImage(personCanvas, 0, 0, cover.dw, cover.dh);
    else { ctx.globalAlpha = segmenter ? .0 : 1; ctx.drawImage(video, 0, 0, cover.dw, cover.dh); }
    ctx.restore();
  }
  drawShelf();
  for (const s of shards) {
    ctx.save(); ctx.translate(s.x, s.y); ctx.rotate(s.rot); ctx.globalAlpha = clamp(s.life, 0, 1) * .9;
    ctx.fillStyle = shade(s.color, .2); ctx.strokeStyle = 'rgba(255,255,255,.7)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(-s.s, -s.s * .4); ctx.lineTo(s.s, -s.s * .2); ctx.lineTo(0, s.s); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.restore();
  }
  const glow = nearestGrabbable();
  for (const b of bands) {
    if (b.state === 'held') drawHeldBand(b); else drawLooseBand(b, glow.has(b));
  }
  for (const bm of booms) {
    const k = bm.t / .6, r = BOMB_RADIUS * (.3 + .9 * Math.sqrt(k));
    const g = ctx.createRadialGradient(bm.x, bm.y, 0, bm.x, bm.y, r);
    g.addColorStop(0, `rgba(255,255,220,${1 - k})`); g.addColorStop(.4, `rgba(255,170,40,${.9 * (1 - k)})`); g.addColorStop(1, 'rgba(255,60,20,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(bm.x, bm.y, r, 0, TAU); ctx.fill();
  }
  drawHands();
  ctx.restore();   // end screen shake; HUD stays steady
  for (const p of popups) { ctx.globalAlpha = clamp(p.life * 2, 0, 1); text(p.text, p.x, p.y, p.size, p.color || '#ffd23f'); }
  ctx.globalAlpha = 1;
  drawBanner();
  if (state !== 'loading') { drawHUD(); drawPowerPanel(now); }
}

// ---------- flow ----------
let best = 0;
try { best = +localStorage.getItem('rbr-best') || 0; } catch {}

function startGame() {
  unlockAudio();
  resetGame();
  $('menu').classList.add('hidden'); $('over').classList.add('hidden');
  state = 'countdown'; countdown = 3; tone(660, 0, .12, .15);
}
function endGame() {
  state = 'over';
  for (const h of hands.values()) if (h.holding) releaseBand(h, false);
  if (rows > best) { best = rows; try { localStorage.setItem('rbr-best', best); } catch {} }
  $('overTitle').textContent = rows > 0 && rows === best ? "Time's up! New best!" : "Time's up!";
  $('sRows').textContent = rows; $('sBottles').textContent = broken;
  $('sAcc').textContent = shots ? Math.round(hits / shots * 100) + '%' : '—';
  $('sBest').textContent = best;
  [330, 262, 196].forEach((f, i) => tone(f, i * .15, .3, .15));
  setTimeout(() => $('over').classList.remove('hidden'), 700);
}
$('startBtn').onclick = startGame;
$('againBtn').onclick = startGame;

let last = performance.now();
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min((now - last) / 1000, 0.05); last = now;
  try { processVideo(now); } catch (e) { console.error(e); }
  update(dt, now);
  render(now);
}

async function init() {
  newRow(0);
  requestAnimationFrame(loop);
  const status = $('status'), btn = $('startBtn');
  try { await startCamera(); }
  catch (e) {
    console.warn(e);
    status.textContent = 'Camera unavailable — you can still play with the mouse.';
    state = 'ready'; btn.disabled = false; return;
  }
  status.textContent = 'Loading hand tracking + green screen (first load can take a few seconds)…';
  try { await loadModels(); status.textContent = 'Ready! Step back so your upper body and hands are in view.'; }
  catch (e) { console.warn(e); status.textContent = 'Hand tracking failed to load — mouse mode only.'; }
  state = 'ready'; btn.disabled = false;
}
init();
})();
