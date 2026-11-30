(() => {
'use strict';

const VISION = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const SEG_MODEL  = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.task";

// ---------- setup ----------
const W = 1280, H = 720, TAU = Math.PI * 2;
const GAME_TIME = 60;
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
let camReady = false, handLandmarker = null, segmenter = null;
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
  const { FilesetResolver, HandLandmarker, ImageSegmenter } = await import(VISION);
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  handLandmarker = await createTask(HandLandmarker, fileset, {
    baseOptions: { modelAssetPath: HAND_MODEL }, runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: .5, minHandPresenceConfidence: .5, minTrackingConfidence: .5 });
  try {
    segmenter = await createTask(ImageSegmenter, fileset, {
      baseOptions: { modelAssetPath: SEG_MODEL }, runningMode: 'VIDEO',
      outputCategoryMask: false, outputConfidenceMasks: true });
  } catch (e) { console.warn('Segmenter failed, showing raw camera', e); }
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

// ---------- game state ----------
const BAND_COLORS = ['#e8b04a', '#e5484d', '#3b82f6', '#22c55e', '#f97316', '#a855f7', '#ec4899'];
const BAND_SCALE = 1.8;   // change this to make rubber bands bigger or smaller
const GRAB_RADIUS = 85 + 30 * (BAND_SCALE - 1);
const BAND_HIT = 10 * BAND_SCALE;
const GLASS = ['#2e9e4f', '#8a4b1c', '#2a6fd6', '#7fc8dc', '#3a8f7a'];
let state = 'loading';     // loading | ready | countdown | playing | over
let timeLeft = GAME_TIME, countdown = 0, spawnT = 0;
let rows = 0, broken = 0, shots = 0, hits = 0;
let bands = [], shards = [], popups = [];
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
  bands = []; shards = []; popups = [];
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
  if (!p.hit) { p.hit = true; hits++; }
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
    const sp = 350 + power * 1500;
    b.state = 'flying'; b.vx = (b.anchor.x - b.pull.x) / L * sp; b.vy = (b.anchor.y - b.pull.y) / L * sp;
    b.x = b.anchor.x; b.y = b.anchor.y; b.hit = false;
    shots++; twang(power);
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
  }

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
      b.vy += 520 * dt; b.x += b.vx * dt; b.y += b.vy * dt; b.rot += 14 * dt;
      const by = shelf.y + shelf.dropY;
      for (const bt of shelf.bottles) {
        if (bt.broken) continue;
        const bx = bt.x + shelf.off;
        if (b.x > bx - bt.w / 2 - BAND_HIT && b.x < bx + bt.w / 2 + BAND_HIT && b.y > by - bt.h - BAND_HIT && b.y < by + 6) {
          breakBottle(bt, bx, by, b); b.vx *= .75; b.vy *= .75;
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
  ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(b.rot);
  if (b.state === 'ground') ctx.globalAlpha = clamp(b.life, 0, 1);
  if (glow) { ctx.shadowColor = '#fff7b0'; ctx.shadowBlur = 18; }
  const ry = (b.state === 'flying' ? 5 : 9) * BAND_SCALE;
  const rx = (b.state === 'flying' ? 15 : 22) * BAND_SCALE;
  strokeBand(b.color, 4.5 * BAND_SCALE, () => { ctx.beginPath(); ctx.ellipse(0, 0, rx, ry, 0, 0, TAU); });
  ctx.restore();
}

function drawHeldBand(b) {
  const A = b.anchor, P = b.pull, L = Math.max(dist(A, P), 1);
  const dx = (P.x - A.x) / L, dy = (P.y - A.y) / L, nx = -dy, ny = dx, r = 13 * BAND_SCALE;
  const th = Math.atan2(dy, dx);
  const width = Math.max(1.6, 5 - L / 90) * BAND_SCALE;
  // aim preview
  if (L > 35) {
    const power = clamp(L, 0, 320) / 320, sp = 350 + power * 1500;
    let x = A.x, y = A.y, vx = -dx * sp, vy = -dy * sp;
    ctx.fillStyle = 'rgba(255,255,255,.75)';
    for (let i = 1; i <= 10; i++) {
      const st = 0.035; vy += 520 * st; x += vx * st; y += vy * st;
      ctx.globalAlpha = 1 - i / 11;
      ctx.beginPath(); ctx.arc(x, y, 4, 0, TAU); ctx.fill();
    }
    ctx.globalAlpha = 1;
  }
  strokeBand(b.color, width, () => {
    ctx.beginPath();
    ctx.moveTo(A.x + nx * r, A.y + ny * r); ctx.lineTo(P.x, P.y); ctx.lineTo(A.x - nx * r, A.y - ny * r);
    ctx.arc(A.x, A.y, r, th + Math.PI * 1.5, th + Math.PI * .5, true);
  });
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
  const frac = timeLeft / GAME_TIME, bw = 420, bx = W / 2 - bw / 2;
  ctx.fillStyle = 'rgba(10,14,35,.6)'; roundRect(bx - 6, 14, bw + 12, 34, 17); ctx.fill();
  ctx.fillStyle = timeLeft <= 10 ? '#ff5a4f' : '#ffb732';
  roundRect(bx, 20, Math.max(bw * frac, 0.01), 22, 11); ctx.fill();
  text(`0:${String(Math.ceil(timeLeft)).padStart(2, '0')}`, W / 2, 31, 20);
  ctx.fillStyle = 'rgba(10,14,35,.6)';
  roundRect(18, 12, 170, 40, 14); ctx.fill(); roundRect(W - 218, 12, 200, 40, 14); ctx.fill();
  text(`ROWS ${rows}`, 103, 33, 24, '#ffd23f');
  text(`BOTTLES ${broken}`, W - 118, 33, 22);
  if (state === 'playing' && timeLeft <= 5 && timeLeft > 0) {
    ctx.globalAlpha = .35 + .4 * (timeLeft % 1); text(String(Math.ceil(timeLeft)), W / 2, H / 2, 180, '#ff5a4f'); ctx.globalAlpha = 1;
  }
  if (state === 'countdown') text(String(Math.ceil(countdown)), W / 2, H / 2, 200, '#ffd23f');
}

function render(now) {
  ctx.drawImage(bg, 0, 0);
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
  drawHands();
  for (const p of popups) { ctx.globalAlpha = clamp(p.life * 2, 0, 1); text(p.text, p.x, p.y, p.size, '#ffd23f'); }
  ctx.globalAlpha = 1;
  if (state !== 'loading') drawHUD();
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
