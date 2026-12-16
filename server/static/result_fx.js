/* result_fx.js — Self-contained 3D/2D visualizer for roughcv API responses (ES2018) */
(function () {
"use strict";

const PAL = {
bg: "#0b0d10",
panel: "#12161c",
border: "#21262d",
text: "#e6edf3",
muted: "#8b949e",
accent: "#58a6ff",
green: "#3fb950",
red: "#f85149",
amber: "#d29922",
purple: "#a371f7",
white: "#ffffff"
};

const FONT = "ui-monospace, SFMono-Regular, Menlo, monospace";
const smileCache = new Map();
let activeCleanup = null;

/* ---------- Utilities ---------- */

function isNum(v) {
return typeof v === "number" && Number.isFinite(v);
}

function clamp(v, lo, hi) {
return v < lo ? lo : v > hi ? hi : v;
}

function easeOutCubic(t) {
const u = 1 - clamp(t, 0, 1);
return 1 - u * u * u;
}

/* Continuous motion after the intro (Maheep: "we should see them growing or moving, not just rotating").
   A pulse travels along the axis (pos in [0,1]) every few seconds; it lifts geometry by a small visual amount
   and brightens it. Returns 0..1. Data values are unchanged; only the drawing breathes. */
function travelWave(elapsed, pos, start) {
if (reducedMotion() || elapsed < start) return 0;
const period = 3.2;
const ph = ((elapsed - start) % period) / period * 1.5 - 0.25;
const d = (pos - ph) / 0.11;
return Math.exp(-d * d);
}
function easeOutBack(t) {
const x = clamp(t, 0, 1) - 1;
const c = 1.9;
return 1 + (c + 1) * x * x * x + c * x * x;
}

function reducedMotion() {
return !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function clearEl(el) {
while (el && el.firstChild) el.removeChild(el.firstChild);
}

function el(tag, cls, text) {
const node = document.createElement(tag);
if (cls) node.className = cls;
if (text !== undefined && text !== null) node.textContent = String(text);
return node;
}

function hexToRgb(hex) {
const h = hex.replace("#", "");
const n = parseInt(h.length === 3 ? h.replace(/(.)/g, "$1$1") : h, 16);
return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function lerpColor(hexA, hexB, t, alpha) {
const a = hexToRgb(hexA);
const b = hexToRgb(hexB);
const k = clamp(t, 0, 1);
const r = Math.round(a[0] + (b[0] - a[0]) * k);
const g = Math.round(a[1] + (b[1] - a[1]) * k);
const bl = Math.round(a[2] + (b[2] - a[2]) * k);
return alpha === undefined ? "rgb(" + r + "," + g + "," + bl + ")" : "rgba(" + r + "," + g + "," + bl + "," + alpha + ")";
}

function shadeHex(hex, factor, alpha) {
const c = hexToRgb(hex);
const r = clamp(Math.round(c[0] * factor), 0, 255);
const g = clamp(Math.round(c[1] * factor), 0, 255);
const b = clamp(Math.round(c[2] * factor), 0, 255);
return alpha === undefined ? "rgb(" + r + "," + g + "," + b + ")" : "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
}

function fmtTick(v, isPct) {
if (!isNum(v)) return "";
if (isPct) return (v * 100).toFixed(1) + "%";
const av = Math.abs(v);
if (av === 0) return "0";
if (av >= 1000) return (v / 1000).toFixed(1) + "k";
if (av >= 10) return v.toFixed(1);
if (av >= 1) return v.toFixed(2);
return v.toFixed(3);
}

function fmtParam(v) {
if (!isNum(v)) return String(v);
const av = Math.abs(v);
const dec = av >= 10 ? 3 : 4;
return v.toFixed(dec).replace(/(\.\d{3})0$/, "$1");
}

function canonicalBodyKey(path, body) {
const src = body && typeof body === "object" ? body : {};
const keys = Object.keys(src).filter((k) => k !== "T").sort();
const out = {};
for (let i = 0; i < keys.length; i++) out[keys[i]] = src[keys[i]];
return path + "::" + JSON.stringify(out);
}

function extent(arr, padFrac) {
let lo = Infinity;
let hi = -Infinity;
for (let i = 0; i < arr.length; i++) {
if (isNum(arr[i])) {
if (arr[i] < lo) lo = arr[i];
if (arr[i] > hi) hi = arr[i];
}
}
if (!isNum(lo) || !isNum(hi)) return [0, 1];
if (lo === hi) {
const d = Math.abs(lo) * 0.1 || 0.1;
return [lo - d, hi + d];
}
const pad = (hi - lo) * (padFrac || 0);
return [lo - pad, hi + pad];
}

function linspace(lo, hi, n) {
const out = [];
for (let i = 0; i < n; i++) out.push(lo + ((hi - lo) * i) / Math.max(1, n - 1));
return out;
}

/* ---------- Shared Host & Lifecycle Shell ---------- */

function createShell(host, titleText, ariaLabel, canvasHeightFn, signal) {
clearEl(host);
const wrap = el("div", "rfx-wrap");
const head = el("div", "rfx-head");
const title = el("span", "rfx-title", titleText);
const btn = el("button", "rfx-btn", "Replay");
btn.type = "button";
btn.setAttribute("aria-label", "Replay animation");
head.appendChild(title);
head.appendChild(btn);

const canvas = el("canvas", "rfx-canvas");
canvas.setAttribute("role", "img");
canvas.setAttribute("aria-label", ariaLabel);
canvas.style.touchAction = "none";

const extra = el("div", "rfx-extra");
const caption = el("div", "rfx-caption");

wrap.appendChild(head);
wrap.appendChild(canvas);
wrap.appendChild(extra);
wrap.appendChild(caption);
host.appendChild(wrap);

const state = {
width: Math.max(280, host.clientWidth || 640),
height: canvasHeightFn(Math.max(280, host.clientWidth || 640)),
dpr: Math.min(window.devicePixelRatio || 1, 2.5),
visible: true,
rafId: 0,
introStart: performance.now(),
onFrame: null,
onReplay: null
};

function resize() {
const w = Math.max(240, wrap.clientWidth || host.clientWidth || 360);  /* measure the wrap, not the host: avoids a grid resize loop */
const h = canvasHeightFn(w);
const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
state.width = w;
state.height = h;
state.dpr = dpr;
canvas.style.width = "100%";
canvas.style.height = h + "px";
canvas.width = Math.round(w * dpr);
canvas.height = Math.round(h * dpr);
if (state.onFrame) state.onFrame(performance.now(), true);
}

const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
if (ro) ro.observe(wrap);

const io = typeof IntersectionObserver !== "undefined"
? new IntersectionObserver((entries) => {
state.visible = entries.some((e) => e.isIntersecting);
if (state.visible && !document.hidden) schedule();
}, { threshold: 0.05 })
: null;
if (io) io.observe(canvas);

function onVis() {
if (!document.hidden && state.visible) schedule();
}
document.addEventListener("visibilitychange", onVis);

function tick(now) {
state.rafId = 0;
if (signal.aborted || document.hidden || !state.visible) return;
const keepGoing = state.onFrame ? state.onFrame(now, false) : false;
if (keepGoing) schedule();
}

function schedule() {
if (!state.rafId && !signal.aborted && !document.hidden && state.visible) {
state.rafId = requestAnimationFrame(tick);
}
}

btn.addEventListener("click", () => {
state.introStart = performance.now();
if (state.onReplay) state.onReplay();
if (state.onFrame) state.onFrame(performance.now(), true);
schedule();
});

resize();

function cleanup() {
if (state.rafId) cancelAnimationFrame(state.rafId);
if (ro) ro.disconnect();
if (io) io.disconnect();
document.removeEventListener("visibilitychange", onVis);
clearEl(host);
}

return { canvas, extra, caption, title, state, schedule, cleanup };
}

/* ---------- Shared 3D Canvas Engine ---------- */

function createEngine3D(shell, opts) {
const { canvas, state, schedule } = shell;
const ctx = canvas.getContext("2d");
const noMotion = reducedMotion();

const cam = {
yaw: opts.yaw !== undefined ? opts.yaw : -0.62,
pitch: opts.pitch !== undefined ? opts.pitch : 0.42,
dragging: false,
lastX: 0,
lastY: 0,
resumeAt: 0,
lastTime: performance.now()
};

canvas.addEventListener("pointerdown", (e) => {
cam.dragging = true;
cam.lastX = e.clientX;
cam.lastY = e.clientY;
try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
schedule();
});

canvas.addEventListener("pointermove", (e) => {
if (!cam.dragging) return;
const dx = e.clientX - cam.lastX;
const dy = e.clientY - cam.lastY;
cam.lastX = e.clientX;
cam.lastY = e.clientY;
cam.yaw += dx * 0.0085;
cam.pitch = clamp(cam.pitch + dy * 0.0075, -1.25, 1.25);
if (state.onFrame) state.onFrame(performance.now(), true);
});

function endDrag() {
if (!cam.dragging) return;
cam.dragging = false;
cam.resumeAt = performance.now() + 3000;
schedule();
}
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);

function normBox(p, b) {
return [
(p[0] - b.x[0]) / (b.x[1] - b.x[0] || 1) - 0.5,
(p[1] - b.y[0]) / (b.y[1] - b.y[0] || 1) - 0.5,
(p[2] - b.z[0]) / (b.z[1] - b.z[0] || 1) - 0.5
];
}

function project(nPt, w, h) {
const cy = Math.cos(cam.yaw);
const sy = Math.sin(cam.yaw);
const cp = Math.cos(cam.pitch);
const sp = Math.sin(cam.pitch);
const rx = nPt[0] * cy - nPt[1] * sy;
const ry = nPt[0] * sy + nPt[1] * cy;
const rz = nPt[2];
const cx = rx;
const cy2 = -rz * cp - ry * sp;
const cz = ry * cp - rz * sp;
const dist = 2.65;
const fov = Math.min(w * 0.6, h * 0.86) * 1.48;
const denom = dist + cz;
return {
x: w * 0.5 + (cx * fov) / denom,
y: h * 0.51 + (cy2 * fov) / denom,
z: cz
};
}

function quadShade(n0, n1, n2) {
const ux = n2[0] - n0[0], uy = n2[1] - n0[1], uz = n2[2] - n0[2];
const vx = n1[0] - n0[0], vy = n1[1] - n0[1], vz = n1[2] - n0[2];
const nx = uy * vz - uz * vy;
const ny = uz * vx - ux * vz;
const nz = ux * vy - uy * vx;
const len = Math.hypot(nx, ny, nz) || 1;
const dot = Math.abs((nx * 0.38 - ny * 0.48 + nz * 0.79) / len);
return 0.76 + 0.34 * dot;
}

function buildAxisBox(prims, bounds, labels, w, h) {
const small = w < 440;
const tickFont = (small ? 9.5 : 10.5) + "px " + FONT;
const titleFont = "600 " + (small ? 10.5 : 11.5) + "px " + FONT;

// Determine back walls based on camera yaw so axes stay behind data
const cy = Math.cos(cam.yaw);
const sy = Math.sin(cam.yaw);
const backX = sy >= 0 ? 0.5 : -0.5;
const frontX = -backX;
const backY = cy >= 0 ? 0.5 : -0.5;
const frontY = -backY;
const botZ = -0.5;
const topZ = 0.5;

// Floor grid & back wall grid
const gridN = 4;
for (let i = 0; i <= gridN; i++) {
const t = -0.5 + i / gridN;
const isEdge = i === 0 || i === gridN;
const col = isEdge ? "rgba(139,148,158,0.34)" : "rgba(139,148,158,0.12)";
// Floor lines
prims.push({ type: "line", pts: [[-0.5, t, botZ], [0.5, t, botZ]], stroke: col, width: 1, bias: 0.4 });
prims.push({ type: "line", pts: [[t, -0.5, botZ], [t, 0.5, botZ]], stroke: col, width: 1, bias: 0.4 });
// Back walls
prims.push({ type: "line", pts: [[-0.5, backY, t], [0.5, backY, t]], stroke: "rgba(139,148,158,0.11)", width: 1, bias: 0.45 });
prims.push({ type: "line", pts: [[backX, -0.5, t], [backX, 0.5, t]], stroke: "rgba(139,148,158,0.11)", width: 1, bias: 0.45 });
}
// Vertical back corner pillar
prims.push({ type: "line", pts: [[backX, backY, botZ], [backX, backY, topZ]], stroke: "rgba(139,148,158,0.34)", width: 1, bias: 0.4 });

// X ticks along frontY bottom edge
const xTicks = labels.xTicks || linspace(bounds.x[0], bounds.x[1], 4).map((v) => ({ pos: v, text: fmtTick(v, false) }));
for (let i = 0; i < xTicks.length; i++) {
const nx = (xTicks[i].pos - bounds.x[0]) / (bounds.x[1] - bounds.x[0] || 1) - 0.5;
prims.push({
type: "text",
pt: [nx, frontY * 1.13, botZ - 0.04],
text: xTicks[i].text,
color: PAL.muted,
font: tickFont,
align: "center",
baseline: "top",
bias: -0.2
});
}
if (labels.xTitle) {
prims.push({
type: "text",
pt: [0, frontY * 1.34, botZ - 0.1],
text: labels.xTitle,
color: PAL.text,
font: titleFont,
align: "center",
baseline: "top",
bias: -0.25
});
}

// Y ticks along frontX bottom edge
const yTicks = labels.yTicks || linspace(bounds.y[0], bounds.y[1], 4).map((v) => ({ pos: v, text: fmtTick(v, false) }));
for (let i = 0; i < yTicks.length; i++) {
const ny = (yTicks[i].pos - bounds.y[0]) / (bounds.y[1] - bounds.y[0] || 1) - 0.5;
prims.push({
type: "text",
pt: [frontX * 1.13, ny, botZ - 0.04],
text: yTicks[i].text,
color: PAL.muted,
font: tickFont,
align: frontX > 0 ? "left" : "right",
baseline: "top",
bias: -0.2
});
}
if (labels.yTitle) {
prims.push({
type: "text",
pt: [frontX * 1.36, 0, botZ - 0.1],
text: labels.yTitle,
color: PAL.text,
font: titleFont,
align: frontX > 0 ? "left" : "right",
baseline: "top",
bias: -0.25
});
}

// Z ticks along backX, frontY vertical edge
const zAxisX = backX;
const zAxisY = frontY;
prims.push({ type: "line", pts: [[zAxisX, zAxisY, botZ], [zAxisX, zAxisY, topZ]], stroke: "rgba(139,148,158,0.34)", width: 1, bias: 0.35 });
const zTicks = labels.zTicks || linspace(bounds.z[0], bounds.z[1], 4).map((v) => ({ pos: v, text: fmtTick(v, !!labels.zPct) }));
for (let i = 0; i < zTicks.length; i++) {
const nz = (zTicks[i].pos - bounds.z[0]) / (bounds.z[1] - bounds.z[0] || 1) - 0.5;
prims.push({
type: "text",
pt: [zAxisX * 1.12, zAxisY * 1.12, nz],
text: zTicks[i].text,
color: PAL.muted,
font: tickFont,
align: zAxisX < 0 ? "right" : "left",
baseline: "middle",
bias: -0.2
});
}
if (labels.zTitle) {
prims.push({
type: "text",
pt: [zAxisX * 1.14, zAxisY * 1.14, topZ + 0.12],
text: labels.zTitle,
color: PAL.text,
font: titleFont,
align: zAxisX < 0 ? "right" : "left",
baseline: "bottom",
bias: -0.25
});
}
}

function renderScene(now, buildPrimitives) {
const w = state.width;
const h = state.height;
const dpr = state.dpr;
const dt = Math.min(0.1, Math.max(0, (now - cam.lastTime) / 1000));
cam.lastTime = now;

const autoActive = !noMotion && !cam.dragging && now >= cam.resumeAt;
if (autoActive) cam.yaw += 0.16 * dt;

const elapsed = noMotion ? 99 : Math.max(0, (now - state.introStart) / 1000);
const scene = buildPrimitives(elapsed, normBox, quadShade);
const prims = scene.prims;

if (scene.bounds && scene.labels) {
buildAxisBox(prims, scene.bounds, scene.labels, w, h);
}

// Project & painter's sort back-to-front
const projected = new Array(prims.length);
for (let i = 0; i < prims.length; i++) {
const p = prims[i];
const bias = p.bias || 0;
if (p.type === "quad") {
const s0 = project(p.pts[0], w, h);
const s1 = project(p.pts[1], w, h);
const s2 = project(p.pts[2], w, h);
const s3 = project(p.pts[3], w, h);
projected[i] = {
p: p,
s: [s0, s1, s2, s3],
z: (s0.z + s1.z + s2.z + s3.z) * 0.25 + bias
};
} else if (p.type === "line") {
const s0 = project(p.pts[0], w, h);
const s1 = project(p.pts[1], w, h);
projected[i] = {
p: p,
s: [s0, s1],
z: (s0.z + s1.z) * 0.5 + bias
};
} else {
const s0 = project(p.pt, w, h);
projected[i] = { p: p, s: [s0], z: s0.z + bias };
}
}

projected.sort((a, b) => b.z - a.z);

ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
ctx.fillStyle = PAL.panel;
ctx.fillRect(0, 0, w, h);

for (let i = 0; i < projected.length; i++) {
const item = projected[i];
const p = item.p;
const s = item.s;
if (p.type === "quad") {
ctx.beginPath();
ctx.moveTo(s[0].x, s[0].y);
ctx.lineTo(s[1].x, s[1].y);
ctx.lineTo(s[2].x, s[2].y);
ctx.lineTo(s[3].x, s[3].y);
ctx.closePath();
if (p.fill) {
ctx.fillStyle = p.fill;
ctx.fill();
}
if (p.stroke) {
ctx.strokeStyle = p.stroke;
ctx.lineWidth = p.width || 0.75;
ctx.stroke();
}
} else if (p.type === "line") {
ctx.beginPath();
ctx.moveTo(s[0].x, s[0].y);
ctx.lineTo(s[1].x, s[1].y);
ctx.strokeStyle = p.stroke;
ctx.lineWidth = p.width || 1.25;
if (p.dash) ctx.setLineDash(p.dash);
ctx.stroke();
if (p.dash) ctx.setLineDash([]);
} else if (p.type === "dot") {
ctx.beginPath();
ctx.arc(s[0].x, s[0].y, p.r || 3, 0, Math.PI * 2);
ctx.fillStyle = p.fill;
ctx.fill();
if (p.stroke) {
ctx.strokeStyle = p.stroke;
ctx.lineWidth = 1;
ctx.stroke();
}
} else if (p.type === "text") {
ctx.font = p.font || ("11px " + FONT);
ctx.fillStyle = p.color || PAL.text;
ctx.textAlign = p.align || "center";
ctx.textBaseline = p.baseline || "middle";
ctx.fillText(p.text, s[0].x, s[0].y + (p.dy || 0));
}
}

if (scene.overlay) scene.overlay(ctx, w, h);
return autoActive || (!noMotion && elapsed < (opts.introDur || 1.5)) || (!noMotion && cam.resumeAt > now);
}

return { renderScene };
}

/* ---------- View 1 & 2: 3D Ribbon & 3D Implied-Vol Surface ---------- */

function extractSlice(raw) {
if (!raw || !Array.isArray(raw.strikes) || !Array.isArray(raw.iv)) return null;
const n = Math.min(raw.strikes.length, raw.iv.length);
const hasLo = Array.isArray(raw.iv_low) && raw.iv_low.length >= n;
const hasHi = Array.isArray(raw.iv_high) && raw.iv_high.length >= n;
const pts = [];
for (let i = 0; i < n; i++) {
const k = raw.strikes[i];
const v = raw.iv[i];
if (!isNum(k) || !isNum(v)) continue;
const lo = hasLo && isNum(raw.iv_low[i]) ? raw.iv_low[i] : null;
const hi = hasHi && isNum(raw.iv_high[i]) ? raw.iv_high[i] : null;
pts.push({ k: k, iv: v, lo: lo, hi: hi });
}
pts.sort((a, b) => a.k - b.k);
return pts.length >= 2 ? pts : null;
}

function renderRibbonView(shell, engine, slice, titleLabel, matT) {
const allZ = [];
for (let i = 0; i < slice.length; i++) {
allZ.push(slice[i].iv);
if (isNum(slice[i].lo)) allZ.push(slice[i].lo);
if (isNum(slice[i].hi)) allZ.push(slice[i].hi);
}
const xB = extent(slice.map((p) => p.k), 0.03);
const yB = [-0.5, 0.5];
const zB = extent(allZ, 0.08);
const ivSpan = extent(slice.map((p) => p.iv), 0);
const halfW = 0.13;

shell.state.onFrame = function (now) {
return engine.renderScene(now, (elapsed, normBox, quadShade) => {
const prims = [];
const bounds = { x: xB, y: yB, z: zB };
const nS = slice.length;
const zSpan = zB[1] - zB[0];
// each strike rises out of the floor with a small overshoot, left to right, then a pulse keeps travelling
const grown = slice.map(function (p, i) {
const g = easeOutBack((elapsed - 0.5 * i / Math.max(1, nS - 1)) / 0.9);
const lift = 0.06 * zSpan * travelWave(elapsed, i / Math.max(1, nS - 1), 1.6);
const f = function (v) { return isNum(v) ? zB[0] + (v - zB[0]) * g + lift : v; };
return { k: p.k, iv: f(p.iv), lo: f(p.lo), hi: f(p.hi), glow: lift / (0.06 * zSpan || 1) };
});
const count = nS - 1;
for (let i = 0; i < count; i++) {
const a = grown[i];
const b = grown[i + 1];

const ivNorm = ((a.iv + b.iv) * 0.5 - ivSpan[0]) / (ivSpan[1] - ivSpan[0] || 1);
const colHex = ivNorm < 0.5 ? PAL.accent : PAL.amber;
const colRgb = lerpColor(PAL.accent, PAL.amber, ivNorm);

// Main IV strip extruded in y
const f0 = normBox([a.k, -halfW, a.iv], bounds);
const f1 = normBox([b.k, -halfW, b.iv], bounds);
const f2 = normBox([b.k, halfW, b.iv], bounds);
const f3 = normBox([a.k, halfW, a.iv], bounds);
const sh = quadShade(f0, f1, f2);
const glow = 0.5 * (a.glow + b.glow);
prims.push({
type: "quad",
pts: [f0, f1, f2, f3],
fill: glow > 0.05 ? lerpColor(PAL.amber, PAL.white, glow * 0.7, 0.92) : lerpColor(PAL.accent, PAL.amber, clamp(ivNorm * sh, 0, 1), 0.88),
stroke: "rgba(230,237,243,0.16)",
width: 0.6
});
prims.push({ type: "line", pts: [f0, f1], stroke: colRgb, width: 2 + 1.5 * glow, bias: -0.02 });
prims.push({ type: "line", pts: [f3, f2], stroke: colRgb, width: 1.5, bias: -0.02 });

// Translucent vertical 95% confidence band ribbon if iv_low & iv_high exist
if (isNum(a.lo) && isNum(a.hi) && isNum(b.lo) && isNum(b.hi)) {
const lf0 = normBox([a.k, -halfW, a.lo], bounds);
const lf1 = normBox([b.k, -halfW, b.lo], bounds);
const hf0 = normBox([a.k, -halfW, a.hi], bounds);
const hf1 = normBox([b.k, -halfW, b.hi], bounds);

const lb0 = normBox([a.k, halfW, a.lo], bounds);
const lb1 = normBox([b.k, halfW, b.lo], bounds);
const hb0 = normBox([a.k, halfW, a.hi], bounds);
const hb1 = normBox([b.k, halfW, b.hi], bounds);

const wallFill = shadeHex(PAL.purple, 1, 0.18);
const capFill = shadeHex(PAL.purple, 1.08, 0.24);
const edgeCol = shadeHex(PAL.purple, 1.1, 0.65);

// Front & back vertical walls
prims.push({ type: "quad", pts: [lf0, lf1, hf1, hf0], fill: wallFill });
prims.push({ type: "quad", pts: [lb0, lb1, hb1, hb0], fill: wallFill });
// Top & bottom ribbon caps
prims.push({ type: "quad", pts: [hf0, hf1, hb1, hb0], fill: capFill });
prims.push({ type: "quad", pts: [lf0, lf1, lb1, lb0], fill: capFill });
// Band edges
prims.push({ type: "line", pts: [hf0, hf1], stroke: edgeCol, width: 1.1, bias: -0.01 });
prims.push({ type: "line", pts: [lf0, lf1], stroke: edgeCol, width: 1.1, bias: -0.01 });
}
}

const yMid = isNum(matT) ? "T=" + fmtTick(matT, false) : "T";
return {
prims: prims,
bounds: bounds,
labels: {
xTitle: "Strike K",
yTitle: "Maturity",
zTitle: "Implied Vol",
zPct: true,
yTicks: [{ pos: 0, text: yMid }]
}
};
});
};

const atm = slice[Math.floor(slice.length / 2)];
const hasBand = isNum(atm.lo) && isNum(atm.hi);
shell.caption.textContent = titleLabel +
(isNum(matT) ? " · T = " + fmtTick(matT, false) : "") +
" · Mid IV " + fmtTick(atm.iv, true) +
(hasBand ? " (95% band " + fmtTick(atm.lo, true) + "–" + fmtTick(atm.hi, true) + ")" : "");
shell.schedule();
}

function handleSmileOrRibbon(path, body, data, host, signal) {
const cleanPath = path.replace(/\/+$/, "");
const isDemoSmile = cleanPath === "/v1/demo/instant-smile";
const baseSlice = extractSlice(data);
if (!baseSlice) {
clearEl(host);
return;
}

const userT = body && isNum(body.T) ? body.T : null;
const modelName = cleanPath.split("/").pop();
const shell = createShell(
host,
(["/v1/demo/instant-smile", "/v1/instant/rough-bergomi", "/v1/instant/rough-bergomi/curve"].indexOf(cleanPath) !== -1 ? "3D Implied-Vol Surface · " : "3D Implied-Vol Ribbon · ") + modelName,
"3D visualization of implied volatility smile",
(w) => (w < 560 ? 280 : 360),
signal
);

const engine = createEngine3D(shell, { yaw: -0.64, pitch: 0.4, introDur: isDemoSmile ? 1.3 : 1.1 });

// Rough Bergomi endpoints (and the curve model) build a full surface with a few extra instant calls
// (about 0.15% of the free monthly quota); other models keep the ribbon.
const surfacePaths = ["/v1/demo/instant-smile", "/v1/instant/rough-bergomi", "/v1/instant/rough-bergomi/curve"];
if (surfacePaths.indexOf(cleanPath) === -1) {
renderRibbonView(shell, engine, baseSlice, modelName, userT);
return;
}

// Demo endpoint: render initial slice immediately, then fetch/cache 7 maturities for full 3D surface
renderRibbonView(shell, engine, baseSlice, modelName + " (loading surface…)", userT);

const cacheKey = canonicalBodyKey(cleanPath, body);
const targetTs = [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2];
const S0 = body && isNum(body.S0) ? body.S0 : 1;
/* Strikes per maturity on a standardised-moneyness grid z = log(K/F)/sqrt(xi T) in [-2.5, 2.5]:
   the surrogate only accepts |log(K/F)| <= 3 sqrt(xi T). Claude fix. */
const xiS = body && isNum(body.xi) && body.xi > 0 ? body.xi :
  (body && Array.isArray(body.curve_xi) && body.curve_xi.length ? body.curve_xi.reduce((a, b) => a + Number(b), 0) / body.curve_xi.length : 0.04);
const rS = body && isNum(body.r) ? body.r : 0;
const zGrid = linspace(-2.5, 2.5, 21);
const fwdOf = (T) => S0 * Math.exp(rS * T);
const strikesFor = (T) => zGrid.map((z) => Number((fwdOf(T) * Math.exp(z * Math.sqrt(xiS * T))).toFixed(6)));
const toZ = (pts, T) => pts.map((p) => Object.assign({}, p, { k: Math.log(p.k / fwdOf(T)) / Math.sqrt(xiS * T) }));

function drawSurface(rows) {
if (signal.aborted) return;
const baseSliceZ = isNum(userT) && userT > 0 ? toZ(baseSlice, userT).filter((p) => Math.abs(p.k) <= 2.6) : baseSlice;
if (!rows || rows.length < 2) {
renderRibbonView(shell, engine, baseSlice, modelName, userT);
return;
}

const sortedRows = rows.slice().sort((a, b) => a.T - b.T);
const allK = [];
const allT = [];
const allZ = [];
for (let r = 0; r < sortedRows.length; r++) {
allT.push(sortedRows[r].T);
for (let i = 0; i < sortedRows[r].pts.length; i++) {
allK.push(sortedRows[r].pts[i].k);
allZ.push(sortedRows[r].pts[i].iv);
}
}
for (let i = 0; i < baseSliceZ.length; i++) {
allK.push(baseSliceZ[i].k);
allZ.push(baseSliceZ[i].iv);
if (isNum(baseSliceZ[i].lo)) allZ.push(baseSliceZ[i].lo);
if (isNum(baseSliceZ[i].hi)) allZ.push(baseSliceZ[i].hi);
}

const xB = extent(allK, 0.02);
const yB = extent(allT, 0.04);
const ivRange = extent(allZ, 0);
const zB = extent(allZ, 0.06);
const minIv = ivRange[0];

// Determine highlighted T (user's own maturity or closest row)
let highlightT = isNum(userT) ? userT : sortedRows[Math.floor(sortedRows.length / 2)].T;
if (isNum(userT)) {
for (let r = 0; r < sortedRows.length; r++) {
if (Math.abs(sortedRows[r].T - userT) < 1e-4) {
highlightT = sortedRows[r].T;
break;
}
}
}

shell.state.introStart = performance.now();
/* Surface view, redesigned after Maheep's reference reel: dense smooth mesh, rainbow (turbo) colours, iso-vol
   contour lines, and a surface that keeps GROWING: it builds out along maturity, holds, and rebuilds in a loop,
   with the leading edge rising out of the floor. */
const RF = 4;                                   // refinement factor along each axis (linear interpolation)
const fine = (function () {
const R0 = sortedRows.length, C0 = Math.min.apply(null, sortedRows.map((r) => r.pts.length));
const rows = [];
for (let r = 0; r < R0 - 1; r++) {
const A = sortedRows[r].pts, B = sortedRows[r + 1].pts;
for (let u = 0; u < (r === R0 - 2 ? RF + 1 : RF); u++) {
const t = u / RF;
const row = { T: sortedRows[r].T + (sortedRows[r + 1].T - sortedRows[r].T) * t, pts: [] };
for (let c = 0; c < C0 - 1; c++) {
for (let v = 0; v < (c === C0 - 2 ? RF + 1 : RF); v++) {
const q = v / RF;
const ka = A[c].k + (A[c + 1].k - A[c].k) * q, kb = B[c].k + (B[c + 1].k - B[c].k) * q;
const ia = A[c].iv + (A[c + 1].iv - A[c].iv) * q, ib = B[c].iv + (B[c + 1].iv - B[c].iv) * q;
row.pts.push({ k: ka + (kb - ka) * t, iv: ia + (ib - ia) * t });
}
}
rows.push(row);
}
}
return rows;
})();
function turbo(x, alpha) {                      // Google turbo colormap, polynomial fit
x = clamp(x, 0, 1);
const r = 0.1357 + x * (4.5974 - x * (42.3277 - x * (130.5887 - x * (150.5666 - x * 58.1375))));
const g = 0.0914 + x * (2.1856 + x * (4.8052 - x * (14.0195 - x * (4.2109 + x * 2.7747))));
const b = 0.1067 + x * (12.5925 - x * (60.1097 - x * (109.0745 - x * (88.5066 - x * 26.8183))));
return "rgba(" + Math.round(255 * clamp(r, 0, 1)) + "," + Math.round(255 * clamp(g, 0, 1)) + "," + Math.round(255 * clamp(b, 0, 1)) + "," + alpha.toFixed(3) + ")";
}
const levels = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9].map((f) => ivRange[0] + f * (ivRange[1] - ivRange[0]));
shell.state.onFrame = function (now) {
return engine.renderScene(now, (elapsed, normBox, quadShade) => {
const prims = [];
const bounds = { x: xB, y: yB, z: zB };
const FR = fine.length;
const CYCLE = 9, BUILD = 3.2;
const tc = reducedMotion() ? 99 : elapsed % CYCLE;
const front = reducedMotion() ? 2 : easeOutCubic(tc / BUILD) * 1.25;   // build front position in [0, 1.25]
const span = ivRange[1] - ivRange[0] || 1;
const H = fine.map(function (row, r) {
const pos = FR > 1 ? r / (FR - 1) : 0;
const g = clamp((front - pos) / 0.25, 0, 1);                  // 0 ahead of the front, 1 behind it
const e = easeOutBack(g);
return row.pts.map((p) => minIv + (p.iv - minIv) * e);
});
for (let r = 0; r < FR - 1; r++) {
const pos = r / Math.max(1, FR - 1);
if (front - pos <= 0) continue;
const a = fine[r], b = fine[r + 1];
const C = Math.min(a.pts.length, b.pts.length);
for (let c = 0; c < C - 1; c++) {
const z00 = H[r][c], z10 = H[r][c + 1], z11 = H[r + 1][c + 1], z01 = H[r + 1][c];
const n00 = normBox([a.pts[c].k, a.T, z00], bounds);
const n10 = normBox([a.pts[c + 1].k, a.T, z10], bounds);
const n11 = normBox([b.pts[c + 1].k, b.T, z11], bounds);
const n01 = normBox([b.pts[c].k, b.T, z01], bounds);
const raw = (a.pts[c].iv + a.pts[c + 1].iv + b.pts[c + 1].iv + b.pts[c].iv) * 0.25;
const sh = quadShade(n00, n10, n11);
const col = turbo(0.08 + 0.84 * (raw - ivRange[0]) / span, 0.93);
prims.push({ type: "quad", pts: [n00, n10, n11, n01], fill: turbo(0.08 + 0.84 * (raw - ivRange[0]) / span * (0.9 + 0.1 * sh), 0.93), stroke: col, width: 0.4 });
// iso-vol contours (marching squares on this cell, raw values)
const vals = [a.pts[c].iv, a.pts[c + 1].iv, b.pts[c + 1].iv, b.pts[c].iv];
const nodes = [n00, n10, n11, n01];
for (let L = 0; L < levels.length; L++) {
const lv = levels[L], cut = [];
for (let e2 = 0; e2 < 4; e2++) {
const v0 = vals[e2], v1 = vals[(e2 + 1) % 4];
if ((v0 - lv) * (v1 - lv) < 0) {
const f = (lv - v0) / (v1 - v0), P = nodes[e2], Q = nodes[(e2 + 1) % 4];
cut.push([P[0] + (Q[0] - P[0]) * f, P[1] + (Q[1] - P[1]) * f, P[2] + (Q[2] - P[2]) * f]);
}
}
if (cut.length >= 2) prims.push({ type: "line", pts: [cut[0], cut[1]], stroke: "rgba(255,255,255,0.45)", width: 0.8, bias: -0.004 });
}
}
}
// user's own maturity slice in white, with its 95% band
if (front > 1) {
for (let c = 0; c < baseSliceZ.length - 1; c++) {
const p0 = baseSliceZ[c], p1 = baseSliceZ[c + 1];
prims.push({ type: "line", pts: [normBox([p0.k, highlightT, p0.iv], bounds), normBox([p1.k, highlightT, p1.iv], bounds)], stroke: PAL.white, width: 2.4, bias: -0.03 });
if (isNum(p0.hi) && isNum(p1.hi)) prims.push({ type: "line", pts: [normBox([p0.k, highlightT, p0.hi], bounds), normBox([p1.k, highlightT, p1.hi], bounds)], stroke: "rgba(255,255,255,0.45)", width: 1, bias: -0.025 });
if (isNum(p0.lo) && isNum(p1.lo)) prims.push({ type: "line", pts: [normBox([p0.k, highlightT, p0.lo], bounds), normBox([p1.k, highlightT, p1.lo], bounds)], stroke: "rgba(255,255,255,0.45)", width: 1, bias: -0.025 });
}
}
return {
prims: prims,
bounds: bounds,
labels: { xTitle: "log(K/F) / sqrt(xi T)", yTitle: "Maturity T", zTitle: "Implied Vol", zPct: true }
};
});
};

shell.caption.textContent = "Implied-vol surface across " + sortedRows.length + " maturities (" +
fmtTick(sortedRows[0].T, false) + " to " + fmtTick(sortedRows[sortedRows.length - 1].T, false) + " years) · Highlighted slice: T = " +
fmtTick(highlightT, false) + " (white) with 95% CI (purple)";
shell.schedule();
}

if (smileCache.has(cacheKey)) {
drawSurface(smileCache.get(cacheKey));
return;
}

const baseReq = Object.assign({}, body && typeof body === "object" ? body : {});
Promise.all(
targetTs.map((T) => {
const reqBody = Object.assign({}, baseReq, { T: T, strikes: strikesFor(T) });
let key = null;
try { key = localStorage.getItem("roughcv_key"); } catch (_) {}
const hdr = { "Content-Type": "application/json" };
if (!isDemoSmile && key) hdr["X-API-Key"] = key;
return fetch(cleanPath, {
method: "POST",
headers: hdr,
body: JSON.stringify(reqBody),
signal: signal
})
.then((res) => (res.ok ? res.json() : null))
.then((json) => {
const pts = extractSlice(json);
return pts ? { T: T, pts: toZ(pts, T) } : null;
})
.catch(() => null);
})
).then((results) => {
if (signal.aborted) return;
const valid = results.filter(Boolean);
if (valid.length >= 2) {
smileCache.set(cacheKey, valid);
drawSurface(valid);
} else {
renderRibbonView(shell, engine, baseSlice, modelName, userT);
}
});
}

/* ---------- View 3: 3D Greeks Bar Chart ---------- */

function handleGreeks(path, data, host, signal) {
if (!data || !Array.isArray(data.strikes)) {
clearEl(host);
return;
}
const candidateKeys = ["delta", "gamma", "vega_xi", "dP_dH", "dP_deta", "dP_drho"];
let greekKeys = candidateKeys.filter((k) => Array.isArray(data[k]));
if (!greekKeys.length) {
greekKeys = Object.keys(data).filter((k) => k !== "strikes" && k !== "iv" && Array.isArray(data[k]));
}

const validStrikeIdx = [];
for (let i = 0; i < data.strikes.length; i++) {
if (isNum(data.strikes[i])) validStrikeIdx.push(i);
}
if (!greekKeys.length || !validStrikeIdx.length) {
clearEl(host);
return;
}

const strikes = validStrikeIdx.map((i) => data.strikes[i]);
const series = greekKeys.map((name, gIdx) => {
const vals = validStrikeIdx.map((i) => (isNum(data[name][i]) ? data[name][i] : 0));
let maxAbs = 0;
let peakIdx = 0;
for (let i = 0; i < vals.length; i++) {
const av = Math.abs(vals[i]);
if (av > maxAbs) {
maxAbs = av;
peakIdx = i;
}
}
return { name: name, gIdx: gIdx, vals: vals, maxAbs: maxAbs, peakIdx: peakIdx };
});

const shell = createShell(
host,
"3D Normalized Greeks · " + series.length + " sensitivities",
"3D bar chart of normalized option Greeks across strikes",
(w) => (w < 560 ? 280 : 360),
signal
);
const engine = createEngine3D(shell, { yaw: -0.68, pitch: 0.44, introDur: 1.25 });

const xB = extent(strikes, 0.08);
const yB = [-0.6, series.length - 0.4];
const zB = [-1.05, 1.05];
const dx = strikes.length > 1 ? Math.min(0.32 / strikes.length, 0.032) : 0.035;
const dy = Math.min(0.28 / series.length, 0.055);

shell.state.onFrame = function (now) {
return engine.renderScene(now, (elapsed, normBox, quadShade) => {
const prims = [];
const bounds = { x: xB, y: yB, z: zB };

// Zero-plane reference grid
const z0 = normBox([xB[0], yB[0], 0], bounds)[2];
prims.push({
type: "quad",
pts: [[-0.5, -0.5, z0], [0.5, -0.5, z0], [0.5, 0.5, z0], [-0.5, 0.5, z0]],
fill: "rgba(139,148,158,0.06)",
stroke: "rgba(139,148,158,0.22)",
width: 0.8,
bias: 0.15
});

for (let g = 0; g < series.length; g++) {
const s = series[g];
for (let i = 0; i < strikes.length; i++) {
const raw = s.vals[i];
const targetH = s.maxAbs > 0 ? raw / s.maxAbs : 0;
const stagger = 0.45 * ((g * strikes.length + i) / Math.max(1, series.length * strikes.length - 1));
const p = easeOutCubic((elapsed - stagger) / 0.75);
const h = targetH * p;

const c = normBox([strikes[i], g, 0], bounds);
const topN = normBox([strikes[i], g, h], bounds)[2];
const botN = c[2];
const zLo = Math.min(botN, topN);
const zHi = Math.max(botN, topN);

const x0 = c[0] - dx, x1 = c[0] + dx;
const y0 = c[1] - dy, y1 = c[1] + dy;
const hex = raw < 0 ? PAL.red : PAL.green;
const edge = "rgba(11,13,16,0.55)";

const v000 = [x0, y0, zLo], v100 = [x1, y0, zLo], v110 = [x1, y1, zLo], v010 = [x0, y1, zLo];
const v001 = [x0, y0, zHi], v101 = [x1, y0, zHi], v111 = [x1, y1, zHi], v011 = [x0, y1, zHi];

const faces = [
[v001, v101, v111, v011],
[v000, v100, v110, v010],
[v000, v100, v101, v001],
[v010, v110, v111, v011],
[v000, v010, v011, v001],
[v100, v110, v111, v101]
];
for (let f = 0; f < faces.length; f++) {
const fp = faces[f];
const sh = quadShade(fp[0], fp[1], fp[2]);
prims.push({
type: "quad",
pts: fp,
fill: shadeHex(hex, sh, 0.9),
stroke: edge,
width: 0.55
});
}

// Raw value label above tallest bar of each Greek only
if (i === s.peakIdx && s.maxAbs > 0 && p > 0.2) {
const labelZ = normBox([strikes[i], g, Math.max(0, h)], bounds)[2] + 0.045;
prims.push({
type: "text",
pt: [c[0], c[1], labelZ],
text: fmtParam(raw),
color: raw < 0 ? PAL.red : PAL.green,
font: "600 10.5px " + FONT,
align: "center",
baseline: "bottom",
bias: -0.35
});
}
}
}

return {
prims: prims,
bounds: bounds,
labels: {
xTitle: "Strike K",
yTitle: "Greek",
zTitle: "Norm. Value",
yTicks: series.map((s) => ({ pos: s.gIdx, text: s.name })),
zTicks: [
{ pos: -1, text: "-1.0" },
{ pos: 0, text: "0" },
{ pos: 1, text: "+1.0" }
]
}
};
});
};

shell.caption.textContent = "Each Greek normalized by max |value| (green > 0, red < 0) · Peak raw values labeled above tallest bars";
shell.schedule();
}

/* ---------- View 4: 3D Calibration Fit & Bayesian Intervals ---------- */

function parseSmileBand90(band, quotes) {
const segs = [];
if (!band) return segs;
if (Array.isArray(band)) {
for (let i = 0; i < band.length; i++) {
const b = band[i];
if (!b || typeof b !== "object") continue;
const T = isNum(b.T) ? b.T : (quotes[i] && isNum(quotes[i].T) ? quotes[i].T : null);
const K = isNum(b.K) ? b.K : (quotes[i] && isNum(quotes[i].K) ? quotes[i].K : null);
const lo = isNum(b.low) ? b.low : isNum(b.iv_low) ? b.iv_low : isNum(b.q05) ? b.q05 : (Array.isArray(b.band) ? b.band[0] : null);
const hi = isNum(b.high) ? b.high : isNum(b.iv_high) ? b.iv_high : isNum(b.q95) ? b.q95 : (Array.isArray(b.band) ? b.band[1] : null);
if (isNum(T) && isNum(K) && isNum(lo) && isNum(hi)) segs.push({ T: T, K: K, lo: lo, hi: hi });
}
} else if (typeof band === "object") {
if (Array.isArray(band.iv_low) && Array.isArray(band.iv_high)) {
const n = Math.min(quotes.length, band.iv_low.length, band.iv_high.length);
for (let i = 0; i < n; i++) {
if (isNum(band.iv_low[i]) && isNum(band.iv_high[i])) {
segs.push({ T: quotes[i].T, K: quotes[i].K, lo: band.iv_low[i], hi: band.iv_high[i] });
}
}
} else {
const tKeys = Object.keys(band);
for (let ti = 0; ti < tKeys.length; ti++) {
const T = parseFloat(tKeys[ti]);
const slice = band[tKeys[ti]];
if (!isNum(T) || !slice) continue;
if (Array.isArray(slice.K) && Array.isArray(slice.low) && Array.isArray(slice.high)) {
for (let i = 0; i < slice.K.length; i++) {
if (isNum(slice.K[i]) && isNum(slice.low[i]) && isNum(slice.high[i])) {
segs.push({ T: T, K: slice.K[i], lo: slice.low[i], hi: slice.high[i] });
}
}
}
}
}
}
return segs;
}

function renderBayesianIntervals(extraEl, params90, paramsMed) {
if (!params90 || typeof params90 !== "object") return [];
const entries = Object.keys(params90)
.map((name) => {
const arr = params90[name];
if (!Array.isArray(arr) || arr.length < 2 || !isNum(arr[0]) || !isNum(arr[1])) return null;
const lo = Math.min(arr[0], arr[1]);
const hi = Math.max(arr[0], arr[1]);
const med = paramsMed && isNum(paramsMed[name]) ? paramsMed[name] : (lo + hi) * 0.5;
return { name: name, lo: lo, hi: hi, med: med };
})
.filter(Boolean);

if (!entries.length) return [];
const grid = el("div", "rfx-intervals");
const animBars = [];

for (let i = 0; i < entries.length; i++) {
const it = entries[i];
const pad = (it.hi - it.lo) * 0.28 || Math.abs(it.med) * 0.15 || 0.05;
const domLo = Math.min(it.lo, it.med) - pad;
const domHi = Math.max(it.hi, it.med) + pad;
const span = domHi - domLo || 1;
const leftPct = clamp(((it.lo - domLo) / span) * 100, 0, 100);
const widthPct = clamp(((it.hi - it.lo) / span) * 100, 2, 100 - leftPct);
const medPct = clamp(((it.med - domLo) / span) * 100, 0, 100);

const card = el("div", "rfx-iv-card");
const top = el("div", "rfx-iv-head");
top.appendChild(el("span", "rfx-iv-name", it.name));
top.appendChild(el("span", "rfx-iv-val", fmtParam(it.med)));

const track = el("div", "rfx-iv-track");
const fill = el("div", "rfx-iv-fill");
fill.style.left = leftPct.toFixed(1) + "%";
fill.style.width = "0%";
const mark = el("div", "rfx-iv-mark");
mark.style.left = medPct.toFixed(1) + "%";
mark.style.opacity = "0";
track.appendChild(fill);
track.appendChild(mark);

const sub = el("div", "rfx-iv-sub", "[" + fmtParam(it.lo) + ", " + fmtParam(it.hi) + "]");
card.appendChild(top);
card.appendChild(track);
card.appendChild(sub);
grid.appendChild(card);
animBars.push({ fill: fill, mark: mark, targetW: widthPct.toFixed(1) + "%" });
}

extraEl.appendChild(grid);
return animBars;
}

function formatCalibrationCaption(data) {
const parts = [];
if (data.params && typeof data.params === "object") {
const keys = Object.keys(data.params);
for (let i = 0; i < keys.length; i++) {
const k = keys[i];
const v = data.params[k];
if (isNum(v)) {
parts.push(k + "=" + fmtParam(v));
} else if (v && typeof v === "object" && !Array.isArray(v)) {
const inner = Object.keys(v)
.filter((ik) => isNum(v[ik]))
.map((ik) => {
const numK = Number(ik);
const kLbl = isNum(numK) ? fmtTick(numK, false) : ik;
return kLbl + ":" + fmtParam(v[ik]);
})
.join(", ");
if (inner) parts.push(k + "={" + inner + "}");
} else if (Array.isArray(v)) {
const arrStr = v.filter(isNum).map(fmtParam).join(", ");
if (arrStr) parts.push(k + "=[" + arrStr + "]");
}
}
}
let text = parts.join(", ");
if (isNum(data.rmse_vol_pts)) {
text += (text ? " | " : "") + "RMSE: " + data.rmse_vol_pts.toFixed(3) + " vol pts";
}
return text || "Calibration surface fit";
}

function handleCalibration(data, host, signal) {
const rawQuotes = data.quotes;
const quotes = [];
for (let i = 0; i < rawQuotes.length; i++) {
const q = rawQuotes[i];
if (!q || typeof q !== "object") continue;
const mkt = isNum(q.market_iv) ? q.market_iv : q.iv;
if (!isNum(q.T) || !isNum(q.K) || !isNum(mkt)) continue;
const mod = isNum(q.model_iv) ? q.model_iv : null;
const resPts = isNum(q.residual_vol_pts) ? q.residual_vol_pts : (mod !== null ? (mod - mkt) * 100 : null);
quotes.push({ T: q.T, K: q.K, mkt: mkt, mod: mod, resPts: resPts, excluded: !!q.excluded });
}
if (!quotes.length) {
clearEl(host);
return;
}

const shell = createShell(
host,
data.params_90 ? "3D Bayesian Calibration Fit" : "3D Calibration Fit",
"3D calibration fit comparing market implied volatilities and model curves",
(w) => (w < 560 ? 280 : 360),
signal
);
const engine = createEngine3D(shell, { yaw: -0.62, pitch: 0.4, introDur: 1.75 });
const bayesianBars = renderBayesianIntervals(shell.extra, data.params_90, data.params_median);

const bandSegs = parseSmileBand90(data.smile_band90, quotes);
const allK = quotes.map((q) => q.K);
const allT = quotes.map((q) => q.T);
const allZ = [];
let mktSum = 0;
let mktCount = 0;
for (let i = 0; i < quotes.length; i++) {
allZ.push(quotes[i].mkt);
if (!quotes[i].excluded) {
mktSum += quotes[i].mkt;
mktCount++;
}
if (isNum(quotes[i].mod)) allZ.push(quotes[i].mod);
}
for (let i = 0; i < bandSegs.length; i++) {
allK.push(bandSegs[i].K);
allT.push(bandSegs[i].T);
allZ.push(bandSegs[i].lo, bandSegs[i].hi);
}
const meanMkt = mktCount > 0 ? mktSum / mktCount : allZ[0];

const xB = extent(allK, 0.04);
const yB = extent(allT, 0.06);
const zB = extent(allZ, 0.08);

// Group model curves by maturity T
const byT = new Map();
for (let i = 0; i < quotes.length; i++) {
if (!isNum(quotes[i].mod)) continue;
const key = quotes[i].T.toFixed(6);
if (!byT.has(key)) byT.set(key, { T: quotes[i].T, pts: [] });
byT.get(key).pts.push(quotes[i]);
}
const matGroups = Array.from(byT.values()).sort((a, b) => a.T - b.T);
for (let g = 0; g < matGroups.length; g++) matGroups[g].pts.sort((a, b) => a.K - b.K);

// Group Bayesian 90% band by maturity T
const bandByT = new Map();
for (let i = 0; i < bandSegs.length; i++) {
const key = bandSegs[i].T.toFixed(6);
if (!bandByT.has(key)) bandByT.set(key, []);
bandByT.get(key).push(bandSegs[i]);
}
bandByT.forEach((arr) => arr.sort((a, b) => a.K - b.K));

shell.state.onFrame = function (now) {
return engine.renderScene(now, (elapsed, normBox) => {
const morphP = easeOutCubic(elapsed / 1.4);
const resAlpha = clamp((elapsed - 1.15) / 0.45, 0, 1);
const barP = easeOutCubic(elapsed / 1.1);
const prims = [];
const bounds = { x: xB, y: yB, z: zB };

// Animate Bayesian interval bars under canvas
for (let i = 0; i < bayesianBars.length; i++) {
const b = bayesianBars[i];
if (barP >= 0.99) {
b.fill.style.width = b.targetW;
b.mark.style.opacity = "1";
} else {
b.fill.style.width = (parseFloat(b.targetW) * barP).toFixed(1) + "%";
b.mark.style.opacity = barP > 0.35 ? "1" : "0";
}
}

// Model lines per maturity
for (let g = 0; g < matGroups.length; g++) {
const grp = matGroups[g];
const tNorm = matGroups.length > 1 ? g / (matGroups.length - 1) : 0.3;
const col = lerpColor(PAL.accent, PAL.amber, tNorm);
for (let i = 0; i < grp.pts.length - 1; i++) {
const a = grp.pts[i];
const b = grp.pts[i + 1];
const za = meanMkt + (a.mod - meanMkt) * morphP;
const zb = meanMkt + (b.mod - meanMkt) * morphP;
prims.push({
type: "line",
pts: [normBox([a.K, grp.T, za], bounds), normBox([b.K, grp.T, zb], bounds)],
stroke: col,
width: 2.1,
bias: -0.01
});
}
}

// Bayesian 90% credible band as translucent purple segments
bandByT.forEach((arr, key) => {
const T = parseFloat(key);
for (let i = 0; i < arr.length; i++) {
const s = arr[i];
const loZ = meanMkt + (s.lo - meanMkt) * morphP;
const hiZ = meanMkt + (s.hi - meanMkt) * morphP;
prims.push({
type: "line",
pts: [normBox([s.K, T, loZ], bounds), normBox([s.K, T, hiZ], bounds)],
stroke: shadeHex(PAL.purple, 1.05, 0.48),
width: 2.2
});
if (i < arr.length - 1) {
const n = arr[i + 1];
const nLo = meanMkt + (n.lo - meanMkt) * morphP;
const nHi = meanMkt + (n.hi - meanMkt) * morphP;
prims.push({
type: "line",
pts: [normBox([s.K, T, loZ], bounds), normBox([n.K, T, nLo], bounds)],
stroke: shadeHex(PAL.purple, 1.05, 0.35),
width: 1
});
prims.push({
type: "line",
pts: [normBox([s.K, T, hiZ], bounds), normBox([n.K, T, nHi], bounds)],
stroke: shadeHex(PAL.purple, 1.05, 0.35),
width: 1
});
}
}
});

// Market quotes & residual sticks
for (let i = 0; i < quotes.length; i++) {
const q = quotes[i];
const pMkt = normBox([q.K, q.T, q.mkt], bounds);
prims.push({
type: "dot",
pt: pMkt,
r: q.excluded ? 2.6 : 3.3,
fill: q.excluded ? PAL.muted : PAL.white,
stroke: PAL.bg,
bias: -0.03
});

if (!q.excluded && isNum(q.mod) && resAlpha > 0.01) {
const zMod = meanMkt + (q.mod - meanMkt) * morphP;
const pMod = normBox([q.K, q.T, zMod], bounds);
const bad = isNum(q.resPts) && Math.abs(q.resPts) > 1;
prims.push({
type: "line",
pts: [pMkt, pMod],
stroke: shadeHex(bad ? PAL.red : PAL.green, 1, 0.88 * resAlpha),
width: 1.5,
bias: -0.02
});
}
}

return {
prims: prims,
bounds: bounds,
labels: {
xTitle: "Strike K",
yTitle: "Maturity T",
zTitle: "Implied Vol",
zPct: true
}
};
});
};

shell.caption.textContent = formatCalibrationCaption(data);
shell.schedule();
}

/* ---------- View 5: 2D Monte Carlo Convergence Race ---------- */

function makeRng(seedNum) {
let s = (Math.floor(Math.abs(seedNum) * 1e6) ^ 0x9e3779b9) >>> 0;
return function () {
s = (s + 0x6d2b79f5) >>> 0;
let t = Math.imul(s ^ (s >>> 15), 1 | s);
t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
}

function buildWalk(stepsN, price, se, N, rng) {
// Brownian bridge scaled so SD at step n is se * sqrt(N / n) and ends at price
const rawS = new Array(stepsN.length);
let acc = 0;
for (let i = 0; i < stepsN.length; i++) {
const dn = i === 0 ? stepsN[0] : Math.max(1, stepsN[i] - stepsN[i - 1]);
const u1 = Math.max(1e-7, rng());
const u2 = rng();
const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
acc += Math.sqrt(dn) * z;
rawS[i] = acc;
}
const endS = rawS[rawS.length - 1];
const pts = new Array(stepsN.length);
for (let i = 0; i < stepsN.length; i++) {
const n = stepsN[i];
const bridge = rawS[i] - (n / N) * endS;
const mean = price + se * Math.sqrt(N) * (bridge / n);
const funnel = 1.96 * se * Math.sqrt(N / n);
pts[i] = { n: n, mean: mean, lo: price - funnel, hi: price + funnel };
}
return pts;
}

function handleConvergence(body, data, host, signal) {
const roughSe = Math.abs(data.stderr);
const plainSe = Math.abs(data.plain_stderr);
const price = isNum(data.price) ? data.price : 0;
const N = body && isNum(body.n_test) && body.n_test > 1 ? Math.round(body.n_test) : 10000;
const speedup = isNum(data.speedup) && data.speedup > 0
? data.speedup
: (roughSe > 0 ? Math.pow(plainSe / roughSe, 2) : 1);

const hasAmRange = Array.isArray(data.price_range95) &&
data.price_range95.length >= 2 &&
isNum(data.price_range95[0]) &&
isNum(data.price_range95[1]);
const amLo = hasAmRange ? Math.min(data.price_range95[0], data.price_range95[1]) : null;
const amHi = hasAmRange ? Math.max(data.price_range95[0], data.price_range95[1]) : null;

// Generate 150 log-spaced steps from n=1 to n=N
const M = 150;
const stepsN = [];
const logMax = Math.log(N);
for (let i = 0; i < M; i++) {
const n = Math.max(1, Math.round(Math.exp((logMax * i) / (M - 1))));
if (!stepsN.length || stepsN[stepsN.length - 1] !== n) stepsN.push(n);
}
if (stepsN[stepsN.length - 1] !== N) stepsN.push(N);

const seed = price * 13.7 + roughSe * 97.3 + plainSe * 31.1 + N * 0.07;
const rng = makeRng(seed);
const plainPts = buildWalk(stepsN, price, plainSe, N, rng);
const roughPts = buildWalk(stepsN, price, roughSe, N, rng);

// Y-axis bounds anchored around 95% funnel from n >= 2% of N so early n=1 spike doesn't flatten the chart
const refIdx = Math.min(stepsN.length - 1, Math.floor(stepsN.length * 0.28));
const maxSe = Math.max(plainSe, roughSe);
let ySpread = Math.max(1.96 * maxSe * Math.sqrt(N / stepsN[refIdx]) * 1.35, 3.5 * maxSe, Math.abs(price) * 0.002 || 0.01);
let yLo = price - ySpread;
let yHi = price + ySpread;
if (hasAmRange) {
yLo = Math.min(yLo, amLo - (amHi - amLo) * 0.25);
yHi = Math.max(yHi, amHi + (amHi - amLo) * 0.25);
}

const shell = createShell(
host,
"Monte Carlo Convergence Race",
"2D convergence chart comparing plain Monte Carlo and roughcv running means",
() => 260,
signal
);
const ctx = shell.canvas.getContext("2d");
const noMotion = reducedMotion();

shell.state.onFrame = function (now) {
const w = shell.state.width;
const h = shell.state.height;
const dpr = shell.state.dpr;
const dur = 2.5;
const elapsed = noMotion ? dur : Math.max(0, (now - shell.state.introStart) / 1000);
const prog = clamp(elapsed / dur, 0, 1);

const small = w < 440;
const padL = small ? 48 : 60;
const padR = 16;
const padT = 30;
const padB = 34;
const pw = Math.max(60, w - padL - padR);
const ph = Math.max(60, h - padT - padB);

function toX(n) {
return padL + (Math.log(Math.max(1, n)) / (logMax || 1)) * pw;
}
function toY(val) {
const clamped = clamp(val, yLo, yHi);
return padT + (1 - (clamped - yLo) / (yHi - yLo || 1)) * ph;
}

ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
ctx.fillStyle = PAL.panel;
ctx.fillRect(0, 0, w, h);

// Grid & axes
ctx.font = (small ? 9.5 : 10.5) + "px " + FONT;
ctx.strokeStyle = "rgba(139,148,158,0.14)";
ctx.lineWidth = 1;
for (let i = 0; i <= 4; i++) {
const v = yLo + ((yHi - yLo) * i) / 4;
const y = toY(v);
ctx.beginPath();
ctx.moveTo(padL, y);
ctx.lineTo(padL + pw, y);
ctx.stroke();
ctx.fillStyle = PAL.muted;
ctx.textAlign = "right";
ctx.textBaseline = "middle";
ctx.fillText(fmtTick(v, false), padL - 6, y);
}

const maxPow = Math.max(1, Math.round(Math.log10(N)));
for (let p = 0; p <= maxPow; p++) {
const nTick = Math.min(N, Math.pow(10, p));
const x = toX(nTick);
ctx.beginPath();
ctx.moveTo(x, padT);
ctx.lineTo(x, padT + ph);
ctx.stroke();
ctx.fillStyle = PAL.muted;
ctx.textAlign = "center";
ctx.textBaseline = "top";
ctx.fillText(fmtTick(nTick, false), x, padT + ph + 6);
}
ctx.fillStyle = PAL.text;
ctx.textAlign = "center";
ctx.fillText("Samples n (log scale)", padL + pw * 0.5, h - 13);

// American option 95% price range band sliding in
if (hasAmRange) {
const slideP = easeOutCubic(elapsed / 0.9);
const bandW = pw * slideP;
const yTop = toY(amHi);
const yBot = toY(amLo);
ctx.fillStyle = shadeHex(PAL.purple, 1, 0.14);
ctx.fillRect(padL, yTop, bandW, Math.max(2, yBot - yTop));
ctx.strokeStyle = shadeHex(PAL.purple, 1.1, 0.8);
ctx.lineWidth = 1.25;
ctx.setLineDash([4, 3]);
ctx.beginPath();
ctx.moveTo(padL, yTop);
ctx.lineTo(padL + bandW, yTop);
ctx.moveTo(padL, yBot);
ctx.lineTo(padL + bandW, yBot);
ctx.stroke();
ctx.setLineDash([]);
}

// Target price dashed line
const yPrice = toY(price);
ctx.strokeStyle = "rgba(230,237,243,0.45)";
ctx.lineWidth = 1;
ctx.setLineDash([5, 4]);
ctx.beginPath();
ctx.moveTo(padL, yPrice);
ctx.lineTo(padL + pw, yPrice);
ctx.stroke();
ctx.setLineDash([]);

const visCount = Math.max(2, Math.round(2 + (stepsN.length - 2) * prog));

function drawFunnel(pts, fillCol) {
ctx.beginPath();
for (let i = 0; i < visCount; i++) {
const x = toX(pts[i].n);
const y = toY(pts[i].hi);
if (i === 0) ctx.moveTo(x, y);
else ctx.lineTo(x, y);
}
for (let i = visCount - 1; i >= 0; i--) ctx.lineTo(toX(pts[i].n), toY(pts[i].lo));
ctx.closePath();
ctx.fillStyle = fillCol;
ctx.fill();
}

function drawTrace(pts, strokeCol, width) {
ctx.beginPath();
for (let i = 0; i < visCount; i++) {
const x = toX(pts[i].n);
const y = toY(pts[i].mean);
if (i === 0) ctx.moveTo(x, y);
else ctx.lineTo(x, y);
}
ctx.strokeStyle = strokeCol;
ctx.lineWidth = width;
ctx.stroke();
}

drawFunnel(plainPts, "rgba(139,148,158,0.14)");
drawFunnel(roughPts, "rgba(88,166,255,0.22)");
drawTrace(plainPts, PAL.muted, 1.6);
drawTrace(roughPts, PAL.accent, 2.2);

const curSpeedup = 1 + (speedup - 1) * easeOutCubic(prog);
ctx.font = "700 " + (small ? 11.5 : 13) + "px " + FONT;
ctx.fillStyle = PAL.green;
ctx.textAlign = "left";
ctx.textBaseline = "middle";
ctx.fillText("speed-up " + curSpeedup.toFixed(1) + "x", padL, 15);

ctx.font = (small ? 9.5 : 10.5) + "px " + FONT;
ctx.textAlign = "right";
ctx.fillStyle = PAL.accent;
ctx.fillText("— roughcv", padL + pw - (small ? 68 : 82), 15);
ctx.fillStyle = PAL.muted;
ctx.fillText("— plain MC", padL + pw, 15);

return !noMotion && prog < 1;
};

shell.caption.textContent =
"Illustration: running means with the returned standard errors; not the actual simulated paths. " +
"(price " + price.toPrecision(5) + ", roughcv std. error " + roughSe.toPrecision(3) + ", plain std. error " + plainSe.toPrecision(3) +
(hasAmRange ? ", 95% range [" + fmtParam(amLo) + ", " + fmtParam(amHi) + "]" : "") + ")";
shell.schedule();
}

/* ---------- Event Router (simplified by Claude) ---------- */

document.addEventListener("roughcv:result", (e) => {
if (activeCleanup) {
activeCleanup();
activeCleanup = null;
}
const detail = e && e.detail ? e.detail : null;
if (!detail || !detail.host || typeof detail.path !== "string" || !detail.data || typeof detail.data !== "object") {
if (detail && detail.host) clearEl(detail.host);
return;
}
const cleanPath = detail.path.replace(/\/+$/, "");
const body = detail.body;
const data = detail.data;
const host = detail.host;
const ac = new AbortController();
const signal = ac.signal;
activeCleanup = function () {
ac.abort();
clearEl(host);
};
const ribbonPaths = ["/v1/demo/instant-smile", "/v1/instant/rough-bergomi", "/v1/instant/rough-bergomi/curve", "/v1/instant/rough-heston", "/v1/instant/heston", "/v1/instant/sabr"];
if (ribbonPaths.indexOf(cleanPath) !== -1) handleSmileOrRibbon(cleanPath, body, data, host, signal);
else if (cleanPath.indexOf("/greeks") !== -1) handleGreeks(cleanPath, data, host, signal);
else if (cleanPath.indexOf("/calibrate/") !== -1 && Array.isArray(data.quotes)) handleCalibration(data, host, signal);
else if (isNum(data.stderr) && isNum(data.plain_stderr)) handleConvergence(body, data, host, signal);
else clearEl(host);
});
})();
