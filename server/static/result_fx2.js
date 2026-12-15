/* result_fx2.js: animated views for the newer roughcv results (edge warning, MC audit, Bayesian posterior,
   calibration Jacobians, forward-variance curve). Drafted by Gemini (prompt G22), reviewed by Claude.
   Appends panels to the host after result_fx.js has rendered. */
(function () {
"use strict";
// Trained range of the instant rough Bergomi model (v3). Update when a wider model ships.
const TRAINED = { H: [0.04, 0.45], eta: [0.5, 3], rho: [-0.95, 0.5], xi: [0.01, 0.16], T: [0.02, 2] };
const C = { bg: "#0b0d10", panel: "#12161c", border: "#21262d", text: "#e6edf3", muted: "#8b949e", accent: "#58a6ff",
  green: "#3fb950", red: "#f85149", amber: "#d29922", purple: "#a371f7" };
const FONT = "ui-monospace, Menlo, monospace";
let cleanups = [];

function teardown() { for (let i = 0; i < cleanups.length; i++) { try { cleanups[i](); } catch (_) {} } cleanups = []; }
function num(v) {
  if (typeof v === "number") return Number.isFinite(v) ? v : NaN;
  if (typeof v === "string" && v.trim() !== "") { const n = Number(v); return Number.isFinite(n) ? n : NaN; }
  return NaN;
}
function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
function easeOut(t) { const u = 1 - clamp(t, 0, 1); return 1 - u * u * u; }
function easeBack(t) { const x = clamp(t, 0, 1) - 1, c = 1.70158; return 1 + (c + 1) * x * x * x + c * x * x; }
function fmt(v, d) { return Number.isFinite(v) ? v.toFixed(d === undefined ? 3 : d) : "-"; }
function el(tag, cls, txt) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt !== undefined && txt !== null) n.textContent = String(txt);
  return n;
}
function makePanel(title) {
  const panel = el("div", "rfx2"), head = el("div", "rfx2-head"), ctrls = el("div", "rfx2-ctrls");
  const btn = el("button", "rfx2-btn", "Replay");
  btn.type = "button";
  ctrls.appendChild(btn);
  head.append(el("div", "rfx2-title", title), ctrls);
  panel.appendChild(head);
  return { panel, head, ctrls, btn };
}

function mountCanvas(parent, height, drawFn, opts) {
  const o = opts || {};
  const cv = el("canvas", "rfx2-cv");
  cv.style.width = "100%";
  cv.style.height = height + "px";
  parent.appendChild(cv);
  const ctx = cv.getContext("2d");
  const reduced = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  let w = 300, dpr = 1, inView = true, vis = !document.hidden, start = performance.now(), raf = 0, dead = false;
  function measure() {
    const nw = Math.max(120, Math.round(cv.getBoundingClientRect().width || parent.clientWidth || 300));
    const nd = Math.min(window.devicePixelRatio || 1, 2.5);
    if (nw !== w || nd !== dpr || cv.width !== Math.round(nw * nd)) {
      w = nw; dpr = nd; cv.width = Math.round(w * dpr); cv.height = Math.round(height * dpr);
    }
  }
  function render(now) {
    if (dead) return;
    measure();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, height);
    const elapsed = reduced ? 999 : (now - start) / 1000;
    const keepGoing = drawFn(ctx, w, height, elapsed, now);
    raf = !reduced && inView && vis && (o.continuous || keepGoing) ? requestAnimationFrame(render) : 0;
  }
  function kick() { if (!dead && !raf) raf = requestAnimationFrame(render); }
  function replay() { start = performance.now(); if (raf) { cancelAnimationFrame(raf); raf = 0; } render(start); }
  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(function () { if (!raf) render(performance.now()); }) : null;
  if (ro) ro.observe(parent);
  const io = typeof IntersectionObserver !== "undefined" ? new IntersectionObserver(function (es) {
    for (let i = 0; i < es.length; i++) inView = es[i].isIntersecting;
    if (inView && vis) kick();
  }, { threshold: 0.05 }) : null;
  if (io) io.observe(parent);
  function onVis() { vis = !document.hidden; if (vis && inView) kick(); }
  document.addEventListener("visibilitychange", onVis);
  cleanups.push(function () {
    dead = true;
    if (raf) cancelAnimationFrame(raf);
    if (ro) ro.disconnect();
    if (io) io.disconnect();
    document.removeEventListener("visibilitychange", onVis);
  });
  requestAnimationFrame(function () { start = performance.now(); render(start); });
  return { cv, replay, redraw: function () { if (!raf) render(performance.now()); }, reduced: reduced };
}

function attach3D(ctrl) {
  const st = { yaw: -0.62, pitch: 0.42, drag: false, lx: 0, ly: 0, lastMove: 0, lastTick: performance.now() };
  const cv = ctrl.cv;
  cv.style.touchAction = "none";
  cv.style.cursor = "grab";
  function onDown(e) {
    st.drag = true; st.lx = e.clientX; st.ly = e.clientY; cv.style.cursor = "grabbing";
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
  }
  function onMove(e) {
    if (!st.drag) return;
    st.yaw += (e.clientX - st.lx) * 0.0085;
    st.pitch = clamp(st.pitch + (e.clientY - st.ly) * 0.0085, -1.35, 1.35);
    st.lx = e.clientX; st.ly = e.clientY; st.lastMove = performance.now();
    ctrl.redraw();
  }
  function onUp() { st.drag = false; cv.style.cursor = "grab"; }
  cv.addEventListener("pointerdown", onDown);
  cv.addEventListener("pointermove", onMove);
  cv.addEventListener("pointerup", onUp);
  cv.addEventListener("pointercancel", onUp);
  st.step = function (now) {
    const dt = Math.min(0.05, Math.max(0, (now - st.lastTick) / 1000));
    st.lastTick = now;
    if (!st.drag && !ctrl.reduced && now - st.lastMove > 1100) st.yaw += dt * 0.28;
  };
  st.proj = function (nx, ny, nz, w, h, sc) {
    const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
    const x1 = nx * cy - nz * sy, z1 = nx * sy + nz * cy, y2 = ny * cp - z1 * sp, z2 = ny * sp + z1 * cp;
    const f = 2.7 / (2.7 + z2);
    return { x: w * 0.5 + x1 * sc * f, y: h * 0.53 - y2 * sc * f, z: z2, f: f };
  };
  st.drawBox = function (ctx, w, h, sc, labels) {
    const cs = [[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5], [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]];
    const ed = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    const p = cs.map(function (c) { return st.proj(c[0], c[1], c[2], w, h, sc); });
    ctx.lineWidth = 1;
    ed.forEach(function (e) {
      const primary = e[0] === 0 && (e[1] === 1 || e[1] === 3 || e[1] === 4);
      ctx.strokeStyle = primary ? "rgba(139,148,158,0.55)" : "rgba(139,148,158,0.2)";
      ctx.beginPath(); ctx.moveTo(p[e[0]].x, p[e[0]].y); ctx.lineTo(p[e[1]].x, p[e[1]].y); ctx.stroke();
    });
    ctx.font = "10px " + FONT; ctx.fillStyle = C.muted; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const lx = st.proj(0.64, -0.5, -0.5, w, h, sc), ly = st.proj(-0.5, 0.64, -0.5, w, h, sc), lz = st.proj(-0.5, -0.5, 0.64, w, h, sc);
    ctx.fillText(labels[0], lx.x, lx.y); ctx.fillText(labels[1], ly.x, ly.y); ctx.fillText(labels[2], lz.x, lz.y);
  };
  return st;
}

function drawAxes2D(ctx, pad, w, h, xMin, xMax, yMin, yMax, xFmt, yFmt) {
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  ctx.strokeStyle = C.border; ctx.lineWidth = 1; ctx.font = "10px " + FONT; ctx.fillStyle = C.muted;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let i = 0; i <= 3; i++) {
    const y = pad.t + ph * (1 - i / 3);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
    ctx.fillText(yFmt(yMin + (yMax - yMin) * i / 3), pad.l - 5, y);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let i = 0; i <= 3; i++) ctx.fillText(xFmt(xMin + (xMax - xMin) * i / 3), pad.l + pw * i / 3, pad.t + ph + 5);
  return {
    x: function (v) { return pad.l + (xMax > xMin ? (v - xMin) / (xMax - xMin) : 0.5) * pw; },
    y: function (v) { return pad.t + ph - (yMax > yMin ? (v - yMin) / (yMax - yMin) : 0.5) * ph; },
    pw: pw, ph: ph
  };
}
function clipLine(ctx, ax, pts, xKey, yKey, frac, pad, h) {
  ctx.save(); ctx.beginPath(); ctx.rect(pad.l, 0, ax.pw * frac, h); ctx.clip(); ctx.beginPath();
  pts.forEach(function (p, i) { const x = ax.x(p[xKey]), y = ax.y(p[yKey]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
  ctx.stroke(); ctx.restore();
}

/* ---------- 1. Edge warning ---------- */
function renderEdgeWarning(host, body, data) {
  const b = body && typeof body === "object" ? body : {};
  const edge = {};
  data.near_edge.forEach(function (k) { edge[String(k)] = true; });
  const rows = ["H", "eta", "rho", "xi", "T"].filter(function (k) { return Number.isFinite(num(b[k])); })
    .map(function (k) { return { k: k, v: num(b[k]), lo: TRAINED[k][0], hi: TRAINED[k][1], edge: !!edge[k] }; });
  if (!rows.length) return;
  const ui = makePanel("Is this inside the AI model's training range?");
  const anyEdge = rows.some(function (r) { return r.edge; });
  const ctrl = mountCanvas(ui.panel, Math.max(140, Math.min(200, 24 + rows.length * 32)), function (ctx, w, ch, elapsed, now) {
    const anim = easeOut(elapsed / 0.65), pulse = 0.5 + 0.5 * Math.sin(now * 0.0065);
    const tx = 42, tw = Math.max(80, w - 36 - 54 - 14), rowH = (ch - 14) / rows.length;
    rows.forEach(function (r, i) {
      const cy = 7 + rowH * (i + 0.5), th = 9, ty = cy - th / 2;
      ctx.font = (r.edge ? "bold " : "") + "11px " + FONT; ctx.fillStyle = r.edge ? C.amber : C.text;
      ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(r.k, 8, cy);
      if (r.edge) { ctx.fillStyle = "rgba(210,153,34," + (0.12 + 0.2 * pulse).toFixed(3) + ")"; ctx.fillRect(tx - 3, ty - 3, tw + 6, th + 6); }
      ctx.fillStyle = "#161b22"; ctx.fillRect(tx, ty, tw, th);
      ctx.fillStyle = "rgba(210,153,34,0.32)"; ctx.fillRect(tx, ty, tw * 0.1, th); ctx.fillRect(tx + tw * 0.9, ty, tw * 0.1, th);
      ctx.strokeStyle = r.edge ? C.amber : C.border; ctx.lineWidth = 1; ctx.strokeRect(tx, ty, tw, th);
      const rawU = (r.v - r.lo) / (r.hi - r.lo), mx = tx + (0.5 + (clamp(rawU, 0, 1) - 0.5) * anim) * tw;
      const col = rawU < 0 || rawU > 1 ? C.red : r.edge ? C.amber : C.accent;
      if (r.edge) {
        ctx.beginPath(); ctx.arc(mx, cy, 6 + 4 * pulse, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(210,153,34," + (0.35 * (1 - pulse * 0.6)).toFixed(3) + ")"; ctx.fill();
      }
      ctx.beginPath(); ctx.arc(mx, cy, 5, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
      ctx.strokeStyle = C.bg; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.font = "11px " + FONT; ctx.fillStyle = r.edge ? C.amber : C.muted; ctx.textAlign = "right"; ctx.fillText(fmt(r.v, 3), w - 8, cy);
    });
    return elapsed < 0.7 || anyEdge;
  }, { continuous: anyEdge });
  ui.btn.addEventListener("click", ctrl.replay);
  const adv = typeof data.advice === "string" && data.advice.trim() ? data.advice.trim() + ". " : "";
  ui.panel.appendChild(el("div", "rfx2-cap", adv + "Run the audit (AI vs exact Monte Carlo) in the playground to check it."));
  host.appendChild(ui.panel);
}

/* ---------- 2. Audit: AI vs exact Monte Carlo ---------- */
function renderAudit(host, data) {
  const n = Math.min(data.strikes.length, data.iv_model.length, data.iv_mc.length);
  const pts = [];
  let maxDiff = 0;
  for (let i = 0; i < n; i++) {
    const k = num(data.strikes[i]), m = num(data.iv_model[i]), mc = num(data.iv_mc[i]);
    if (!Number.isFinite(k) || !Number.isFinite(m) || !Number.isFinite(mc)) continue;
    const se = Array.isArray(data.mc_stderr) && Number.isFinite(num(data.mc_stderr[i])) ? Math.abs(num(data.mc_stderr[i])) * 100 : 0;
    const d = Array.isArray(data.diff_vol_pts) && Number.isFinite(num(data.diff_vol_pts[i])) ? num(data.diff_vol_pts[i]) : (m - mc) * 100;
    maxDiff = Math.max(maxDiff, Math.abs(d));
    const ok = Array.isArray(data.within_band) && i < data.within_band.length ? Boolean(data.within_band[i]) : true;
    pts.push({ k: k, m: m * 100, mc: mc * 100, se: se, ok: ok });
  }
  if (!pts.length) return;
  pts.sort(function (a, b) { return a.k - b.k; });
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  pts.forEach(function (p) {
    xMin = Math.min(xMin, p.k); xMax = Math.max(xMax, p.k);
    yMin = Math.min(yMin, p.m, p.mc - 1.96 * p.se); yMax = Math.max(yMax, p.m, p.mc + 1.96 * p.se);
  });
  const xPad = (xMax - xMin || 0.1) * 0.08, yPad = (yMax - yMin || 1) * 0.18;
  xMin -= xPad; xMax += xPad; yMin -= yPad * 0.6; yMax += yPad * 1.4;
  const pass = String(data.verdict || "").toLowerCase() === "pass";
  const ui = makePanel("Audit: AI model vs exact Monte Carlo");
  const ctrl = mountCanvas(ui.panel, 300, function (ctx, w, h, elapsed) {
    const pad = { l: 44, r: 14, t: 18, b: 24 };
    const ax = drawAxes2D(ctx, pad, w, h, xMin, xMax, yMin, yMax, function (v) { return fmt(v, v >= 10 ? 1 : 2); }, function (v) { return fmt(v, 1) + "%"; });
    pts.forEach(function (p, i) {                       // Monte Carlo points with 95% bars, one by one
      const g = easeOut((elapsed - i / pts.length * 0.65) / 0.25);
      if (g <= 0) return;
      const x = ax.x(p.k), yHi = ax.y(p.mc + 1.96 * p.se * g), yLo = ax.y(p.mc - 1.96 * p.se * g);
      ctx.strokeStyle = C.muted; ctx.lineWidth = 1.4; ctx.beginPath();
      ctx.moveTo(x, yHi); ctx.lineTo(x, yLo); ctx.moveTo(x - 4, yHi); ctx.lineTo(x + 4, yHi); ctx.moveTo(x - 4, yLo); ctx.lineTo(x + 4, yLo);
      ctx.stroke();
      ctx.beginPath(); ctx.arc(x, ax.y(p.mc), 3.2 * g, 0, Math.PI * 2); ctx.fillStyle = C.text; ctx.fill();
    });
    const curveT = clamp((elapsed - 0.85) / 0.7, 0, 1);  // AI curve draws through them
    if (curveT > 0) { ctx.strokeStyle = C.accent; ctx.lineWidth = 2.2; clipLine(ctx, ax, pts, "k", "m", curveT, pad, h); }
    pts.forEach(function (p, i) {                       // check or cross per strike
      const s = easeBack((elapsed - 1.5 - i / pts.length * 0.35) / 0.22);
      if (s <= 0) return;
      const iy = Math.max(pad.t + 10, Math.min(ax.y(p.m), ax.y(p.mc + 1.96 * p.se)) - 13);
      ctx.save(); ctx.translate(ax.x(p.k), iy); ctx.scale(s, s); ctx.lineWidth = 2; ctx.lineCap = "round";
      ctx.strokeStyle = p.ok ? C.green : C.red; ctx.beginPath();
      if (p.ok) { ctx.moveTo(-4, 0); ctx.lineTo(-1, 3.5); ctx.lineTo(5, -4); }
      else { ctx.moveTo(-3.5, -3.5); ctx.lineTo(3.5, 3.5); ctx.moveTo(3.5, -3.5); ctx.lineTo(-3.5, 3.5); }
      ctx.stroke(); ctx.restore();
    });
    ctx.font = "10px " + FONT; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillStyle = C.text; ctx.fillRect(pad.l + 6, pad.t + 5, 7, 7); ctx.fillStyle = C.muted; ctx.fillText("Monte Carlo ±95%", pad.l + 17, pad.t + 9);
    ctx.fillStyle = C.accent; ctx.fillRect(pad.l + 130, pad.t + 7, 10, 3); ctx.fillStyle = C.muted; ctx.fillText("AI model", pad.l + 144, pad.t + 9);
    const bs = easeBack((elapsed - 2.0) / 0.38);       // verdict badge
    if (bs > 0) {
      const bw = 64, bh = 26;
      ctx.save(); ctx.translate(w - pad.r - bw / 2 - 4, pad.t + bh / 2 + 2); ctx.scale(bs, bs);
      ctx.fillStyle = pass ? "rgba(63,185,80,0.18)" : "rgba(248,81,73,0.18)"; ctx.strokeStyle = pass ? C.green : C.red; ctx.lineWidth = 1.6;
      ctx.fillRect(-bw / 2, -bh / 2, bw, bh); ctx.strokeRect(-bw / 2, -bh / 2, bw, bh);
      ctx.font = "bold 13px " + FONT; ctx.fillStyle = pass ? C.green : C.red; ctx.textAlign = "center";
      ctx.fillText(pass ? "PASS" : "FAIL", 0, 0.5); ctx.restore();
    }
    return elapsed < 2.45;
  });
  ui.btn.addEventListener("click", ctrl.replay);
  const parts = [];
  if (Number.isFinite(num(data.n_paths))) parts.push(Math.round(num(data.n_paths)).toLocaleString("en-US") + " exact Monte Carlo paths");
  if (Number.isFinite(num(data.seconds))) parts.push(fmt(num(data.seconds), 2) + " s");
  parts.push("largest gap " + fmt(maxDiff, 3) + " vol pts");
  ui.panel.appendChild(el("div", "rfx2-cap", parts.join(" · ")));
  host.appendChild(ui.panel);
}

/* ---------- 3. Bayesian posterior ---------- */
function renderBayes(host, data) {
  const medRaw = data.params_median || {}, p90 = data.params_90 || {}, draws = [];
  let xiMin = Infinity, xiMax = -Infinity;
  data.draws.forEach(function (d) {
    if (!d) return;
    const H = num(d.H), eta = num(d.eta), rho = num(d.rho), xi = num(d.xi);
    if (!Number.isFinite(H) || !Number.isFinite(eta) || !Number.isFinite(rho)) return;
    draws.push({ H: H, eta: eta, rho: rho, xi: xi });
    if (Number.isFinite(xi)) { xiMin = Math.min(xiMin, xi); xiMax = Math.max(xiMax, xi); }
  });
  if (!draws.length) return;
  const med = {};
  ["H", "eta", "rho"].forEach(function (k) { med[k] = Number.isFinite(num(medRaw[k])) ? num(medRaw[k]) : draws[0][k]; });
  med.xi = Number.isFinite(num(medRaw.xi)) ? num(medRaw.xi) : 0.04;
  const dom = {};
  ["H", "eta", "rho"].forEach(function (k) {
    let lo = med[k], hi = med[k];
    draws.forEach(function (d) { lo = Math.min(lo, d[k]); hi = Math.max(hi, d[k]); });
    if (Array.isArray(p90[k]) && Number.isFinite(num(p90[k][0])) && Number.isFinite(num(p90[k][1]))) { lo = Math.min(lo, num(p90[k][0])); hi = Math.max(hi, num(p90[k][1])); }
    const pad = (hi - lo || 0.1) * 0.1;
    dom[k] = [lo - pad, hi + pad];
  });
  function norm3(H, eta, rho) {
    return [(H - dom.H[0]) / (dom.H[1] - dom.H[0]) - 0.5, (eta - dom.eta[0]) / (dom.eta[1] - dom.eta[0]) - 0.5, (rho - dom.rho[0]) / (dom.rho[1] - dom.rho[0]) - 0.5];
  }
  function xiCol(xi) {
    const u = Number.isFinite(xi) && xiMax > xiMin ? clamp((xi - xiMin) / (xiMax - xiMin), 0, 1) : 0.5;
    return "rgb(" + Math.round(88 + 122 * u) + "," + Math.round(166 - 13 * u) + "," + Math.round(255 - 221 * u) + ")";
  }
  const ui = makePanel("Bayesian calibration: what the data allow");
  const replays = [];
  let cam = null;
  const c3d = mountCanvas(ui.panel, 260, function (ctx, w, h, elapsed, now) {   // a) 3D posterior cloud
    if (!cam) return true;
    cam.step(now);
    const sc = Math.min(w * 0.5, h * 0.56);
    cam.drawBox(ctx, w, h, sc, ["H", "eta", "rho"]);
    const fly = easeOut(elapsed / 1.2), boxA = clamp((elapsed - 0.35) / 0.85, 0, 0.8);
    if (boxA > 0 && Array.isArray(p90.H) && Array.isArray(p90.eta) && Array.isArray(p90.rho)) {
      const v = [num(p90.H[0]), num(p90.H[1]), num(p90.eta[0]), num(p90.eta[1]), num(p90.rho[0]), num(p90.rho[1])];
      if (v.every(Number.isFinite)) {
        const p8 = [[0, 2, 4], [1, 2, 4], [1, 3, 4], [0, 3, 4], [0, 2, 5], [1, 2, 5], [1, 3, 5], [0, 3, 5]].map(function (ix) {
          const q = norm3(v[ix[0]], v[ix[1]], v[ix[2]]); return cam.proj(q[0], q[1], q[2], w, h, sc);
        });
        ctx.save(); ctx.globalAlpha = boxA; ctx.strokeStyle = C.purple; ctx.lineWidth = 1.3; ctx.setLineDash([4, 3]);
        [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(function (e) {
          ctx.beginPath(); ctx.moveTo(p8[e[0]].x, p8[e[0]].y); ctx.lineTo(p8[e[1]].x, p8[e[1]].y); ctx.stroke();
        });
        ctx.restore();
      }
    }
    const items = draws.map(function (d) {
      const n3 = norm3(med.H + (d.H - med.H) * fly, med.eta + (d.eta - med.eta) * fly, med.rho + (d.rho - med.rho) * fly);
      const pr = cam.proj(n3[0], n3[1], n3[2], w, h, sc);
      return { x: pr.x, y: pr.y, z: pr.z, f: pr.f, col: xiCol(d.xi), med: false };
    });
    const m3 = norm3(med.H, med.eta, med.rho), mp = cam.proj(m3[0], m3[1], m3[2], w, h, sc);
    items.push({ x: mp.x, y: mp.y, z: mp.z, f: mp.f, med: true });
    items.sort(function (a, b) { return b.z - a.z; });
    items.forEach(function (it) {
      ctx.beginPath();
      if (it.med) { ctx.arc(it.x, it.y, 5.5 * it.f, 0, Math.PI * 2); ctx.fillStyle = "#fff"; ctx.fill(); ctx.strokeStyle = C.bg; ctx.lineWidth = 1.6; ctx.stroke(); }
      else { ctx.arc(it.x, it.y, 2.5 * it.f, 0, Math.PI * 2); ctx.fillStyle = it.col; ctx.globalAlpha = 0.84; ctx.fill(); ctx.globalAlpha = 1; }
    });
    const grad = ctx.createLinearGradient(12, 0, 72, 0);
    grad.addColorStop(0, C.accent); grad.addColorStop(1, C.amber);
    ctx.fillStyle = grad; ctx.fillRect(12, 12, 60, 6);
    ctx.font = "9px " + FONT; ctx.fillStyle = C.muted; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText("xi low to high", 12, 21);
    return true;
  }, { continuous: true });
  cam = attach3D(c3d);
  replays.push(c3d.replay);

  if (Array.isArray(data.smile_band90) && data.smile_band90.length) {          // b) smile fan per maturity
    const byT = {};
    data.smile_band90.forEach(function (s) {
      if (!s) return;
      const T = num(s.T), K = num(s.K), i05 = num(s.iv_05), i50 = num(s.iv_50), i95 = num(s.iv_95), iv = num(s.iv);
      if (![T, K, i05, i50, i95].every(Number.isFinite)) return;
      const key = T.toFixed(6);
      (byT[key] = byT[key] || { T: T, pts: [] }).pts.push({ K: K, i05: i05 * 100, i50: i50 * 100, i95: i95 * 100, iv: Number.isFinite(iv) ? iv * 100 : NaN });
    });
    const groups = Object.keys(byT).map(function (k) { return byT[k]; }).sort(function (a, b) { return a.T - b.T; });
    if (groups.length) {
      const row = el("div", "rfx2-row");
      ui.panel.appendChild(row);
      groups.forEach(function (grp) {
        grp.pts.sort(function (a, b) { return a.K - b.K; });
        const sub = el("div", "rfx2-sub");
        row.appendChild(sub);
        let kMin = Infinity, kMax = -Infinity, vMin = Infinity, vMax = -Infinity;
        grp.pts.forEach(function (p) {
          kMin = Math.min(kMin, p.K); kMax = Math.max(kMax, p.K);
          vMin = Math.min(vMin, p.i05, Number.isFinite(p.iv) ? p.iv : Infinity); vMax = Math.max(vMax, p.i95, Number.isFinite(p.iv) ? p.iv : -Infinity);
        });
        const kp = (kMax - kMin || 0.1) * 0.06, vp = (vMax - vMin || 1) * 0.14;
        kMin -= kp; kMax += kp; vMin -= vp; vMax += vp;
        const sc2 = mountCanvas(sub, 150, function (ctx, w, h, elapsed) {
          const pad = { l: 36, r: 8, t: 18, b: 20 };
          const ax = drawAxes2D(ctx, pad, w, h, kMin, kMax, vMin, vMax, function (v) { return fmt(v, v >= 10 ? 0 : 2); }, function (v) { return fmt(v, 1); });
          ctx.font = "bold 10px " + FONT; ctx.fillStyle = C.text; ctx.textAlign = "left"; ctx.textBaseline = "top";
          ctx.fillText("T = " + fmt(grp.T, 2) + " y, vol %", pad.l, 3);
          const bandT = clamp(elapsed / 0.75, 0, 1);
          if (bandT > 0 && grp.pts.length > 1) {
            ctx.save(); ctx.beginPath(); ctx.rect(pad.l, 0, ax.pw * bandT, h); ctx.clip(); ctx.beginPath();
            grp.pts.forEach(function (p, j) { if (j) ctx.lineTo(ax.x(p.K), ax.y(p.i95)); else ctx.moveTo(ax.x(p.K), ax.y(p.i95)); });
            for (let j = grp.pts.length - 1; j >= 0; j--) ctx.lineTo(ax.x(grp.pts[j].K), ax.y(grp.pts[j].i05));
            ctx.closePath(); ctx.fillStyle = "rgba(88,166,255,0.22)"; ctx.fill(); ctx.restore();
          }
          const lineT = clamp((elapsed - 0.25) / 0.65, 0, 1);
          if (lineT > 0) { ctx.strokeStyle = C.accent; ctx.lineWidth = 1.8; clipLine(ctx, ax, grp.pts, "K", "i50", lineT, pad, h); }
          const dotT = easeBack((elapsed - 0.8) / 0.35);
          if (dotT > 0) grp.pts.forEach(function (p) {
            if (!Number.isFinite(p.iv)) return;
            ctx.beginPath(); ctx.arc(ax.x(p.K), ax.y(p.iv), 2.8 * dotT, 0, Math.PI * 2);
            ctx.fillStyle = C.text; ctx.fill(); ctx.strokeStyle = C.bg; ctx.lineWidth = 1; ctx.stroke();
          });
          return elapsed < 1.25;
        });
        replays.push(sc2.replay);
      });
    }
  }

  const pKeys = ["H", "eta", "rho", "xi"].filter(function (k) {                // c) 90% interval bars
    return Array.isArray(p90[k]) && Number.isFinite(num(p90[k][0])) && Number.isFinite(num(p90[k][1]));
  });
  if (pKeys.length) {
    const medAll = { H: med.H, eta: med.eta, rho: med.rho, xi: med.xi };
    const bc = mountCanvas(ui.panel, 22 + pKeys.length * 28, function (ctx, w, h, elapsed) {
      const sw = easeOut(elapsed / 0.8), tx = 38, tw = Math.max(60, w - 34 - 150 - 10), rh = (h - 10) / pKeys.length;
      pKeys.forEach(function (k, i) {
        const lo = num(p90[k][0]), hi = num(p90[k][1]), mv = medAll[k];
        const dLo = Math.min(TRAINED[k][0], lo, mv), dHi = Math.max(TRAINED[k][1], hi, mv), cy = 5 + rh * (i + 0.5);
        ctx.font = "11px " + FONT; ctx.fillStyle = C.text; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(k, 6, cy);
        ctx.fillStyle = "#161b22"; ctx.fillRect(tx, cy - 3, tw, 6);
        const uLo = (lo - dLo) / (dHi - dLo), uHi = (hi - dLo) / (dHi - dLo), uM = clamp((mv - dLo) / (dHi - dLo), uLo, uHi);
        const cLo = uM + (uLo - uM) * sw, cHi = uM + (uHi - uM) * sw;
        ctx.fillStyle = C.purple; ctx.fillRect(tx + cLo * tw, cy - 4, Math.max(2, (cHi - cLo) * tw), 8);
        ctx.fillStyle = "#fff"; ctx.fillRect(tx + uM * tw - 1.2, cy - 6, 2.4, 12);
        ctx.font = "10px " + FONT; ctx.fillStyle = C.muted; ctx.textAlign = "right";
        ctx.fillText(fmt(mv, 3) + " [" + fmt(lo, 3) + ", " + fmt(hi, 3) + "]", w - 6, cy);
      });
      return elapsed < 0.85;
    });
    replays.push(bc.replay);
  }
  ui.btn.addEventListener("click", function () { replays.forEach(function (r) { r(); }); });
  const cap = ["200 posterior draws (dots), median in white, 90% box in purple"];
  if (Number.isFinite(num(data.acceptance))) cap.push("acceptance " + fmt(num(data.acceptance) * 100, 1) + "%");
  if (Number.isFinite(num(data.ess_H))) cap.push("effective samples for H " + Math.round(num(data.ess_H)));
  ui.panel.appendChild(el("div", "rfx2-cap", cap.join(" · ")));
  host.appendChild(ui.panel);
}

/* ---------- 4. Which quotes drive the fit (Jacobian) ---------- */
function renderJacobian(host, data) {
  const keyMap = {};
  data.quotes.forEach(function (q) {
    if (!q || !q.sensitivity_per_vol_pt || typeof q.sensitivity_per_vol_pt !== "object") return;
    Object.keys(q.sensitivity_per_vol_pt).forEach(function (k) { if (Number.isFinite(num(q.sensitivity_per_vol_pt[k]))) keyMap[k] = true; });
  });
  const pref = ["H", "eta", "rho", "xi"];
  const keys = Object.keys(keyMap).sort(function (a, b) {
    const ia = pref.indexOf(a), ib = pref.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
  });
  if (!keys.length) return;
  let active = keys.indexOf("H") !== -1 ? "H" : keys[0];
  const ui = makePanel("Which quotes drive the fit");
  const cap = el("div", "rfx2-cap", ""), tabs = [];
  function getBars(param) {
    const out = [];
    let kMin = Infinity, kMax = -Infinity, tMin = Infinity, tMax = -Infinity, maxAbs = 0, best = null;
    data.quotes.forEach(function (q) {
      if (!q || !q.sensitivity_per_vol_pt || typeof q.sensitivity_per_vol_pt !== "object") return;
      const K = num(q.K), T = num(q.T), s = num(q.sensitivity_per_vol_pt[param]);
      if (![K, T, s].every(Number.isFinite)) return;
      kMin = Math.min(kMin, K); kMax = Math.max(kMax, K); tMin = Math.min(tMin, T); tMax = Math.max(tMax, T);
      const it = { K: K, T: T, s: s, a: Math.abs(s) };
      if (it.a >= maxAbs) { maxAbs = it.a; best = it; }
      out.push(it);
    });
    const kp = (kMax - kMin || Math.abs(kMin) * 0.2 || 0.1) * 0.12, tp = (tMax - tMin || Math.abs(tMin) * 0.2 || 0.1) * 0.12;
    return { bars: out, kMin: kMin - kp, kMax: kMax + kp, tMin: tMin - tp, tMax: tMax + tp, maxAbs: maxAbs || 1, best: best };
  }
  function updateCaption(best) {
    cap.textContent = best ? "A 1 vol pt move in the highlighted quote (K " + fmt(best.K, best.K >= 10 ? 1 : 3) + ", T " + fmt(best.T, 2) +
      ") shifts " + active + " by " + (best.s >= 0 ? "+" : "") + fmt(best.s, 4) + ". Green: pushes it up, red: down." : "No sensitivities for " + active + ".";
  }
  let state = getBars(active);
  updateCaption(state.best);
  let cam = null;
  const ctrl = mountCanvas(ui.panel, 285, function (ctx, w, h, elapsed, now) {
    if (!cam) return true;
    cam.step(now);
    const sc = Math.min(w * 0.5, h * 0.56);
    cam.drawBox(ctx, w, h, sc, ["strike K", "|sensitivity|", "maturity T"]);
    const grow = easeOut(elapsed / 0.7);
    const pb = state.bars.map(function (b) {
      const nx = (b.K - state.kMin) / (state.kMax - state.kMin) - 0.5, nz = (b.T - state.tMin) / (state.tMax - state.tMin) - 0.5;
      const bh = b.a / state.maxAbs * 0.92 * grow;
      return { b: b, nx: nx, nz: nz, bh: bh, z: cam.proj(nx, -0.5 + bh * 0.5, nz, w, h, sc).z, isMax: b === state.best };
    }).sort(function (a, b) { return b.z - a.z; });
    const hw = 0.032;
    pb.forEach(function (it) {
      const y1 = -0.5 + Math.max(0.015, it.bh), x0 = it.nx - hw, x1 = it.nx + hw, z0 = it.nz - hw, z1 = it.nz + hw;
      const bot = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]].map(function (c) { return cam.proj(c[0], -0.5, c[1], w, h, sc); });
      const top = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]].map(function (c) { return cam.proj(c[0], y1, c[1], w, h, sc); });
      const pos = it.b.s >= 0;
      ctx.strokeStyle = C.bg; ctx.lineWidth = 0.8;
      const faces = [0, 1, 2, 3].map(function (f) { const c = (f + 1) % 4; return { a: f, c: c, z: bot[f].z + bot[c].z + top[f].z + top[c].z }; })
        .sort(function (p, q) { return q.z - p.z; });
      for (let i = 0; i < 4; i++) {
        const a = faces[i].a, c = faces[i].c;
        ctx.beginPath(); ctx.moveTo(bot[a].x, bot[a].y); ctx.lineTo(bot[c].x, bot[c].y); ctx.lineTo(top[c].x, top[c].y); ctx.lineTo(top[a].x, top[a].y);
        ctx.closePath(); ctx.fillStyle = pos ? "rgba(63,185,80,0.72)" : "rgba(248,81,73,0.72)"; ctx.fill(); ctx.stroke();
      }
      ctx.beginPath(); top.forEach(function (p, i) { if (i) ctx.lineTo(p.x, p.y); else ctx.moveTo(p.x, p.y); });
      ctx.closePath(); ctx.fillStyle = pos ? C.green : C.red; ctx.fill(); ctx.stroke();
      if (it.isMax) {
        const tc = cam.proj(it.nx, y1, it.nz, w, h, sc), rp = (now % 1400) / 1400;
        ctx.beginPath(); ctx.arc(tc.x, tc.y, 5 + 16 * rp, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(230,237,243," + (0.9 * (1 - rp)).toFixed(3) + ")"; ctx.lineWidth = 1.8; ctx.stroke();
      }
    });
    return true;
  }, { continuous: true });
  cam = attach3D(ctrl);
  keys.forEach(function (k) {
    const t = el("button", "rfx2-tab" + (k === active ? " active" : ""), k);
    t.type = "button";
    t.addEventListener("click", function () {
      active = k;
      tabs.forEach(function (x) { x.classList.toggle("active", x.textContent === k); });
      state = getBars(active); updateCaption(state.best); ctrl.replay();
    });
    tabs.push(t);
    ui.ctrls.insertBefore(t, ui.btn);
  });
  ui.btn.addEventListener("click", ctrl.replay);
  if (Array.isArray(data.H_driven_by) && data.H_driven_by.length) {
    const top3 = data.H_driven_by.slice(0, 3).map(function (d) {
      return "T " + fmt(num(d.T), 2) + ", K " + fmt(num(d.K), 2) + " (" + fmt(num(d.dH_per_vol_pt), 4) + " H per vol pt)";
    });
    ui.panel.appendChild(el("div", "rfx2-list", "H is set mostly by: " + top3.join("; ")));
  }
  ui.panel.appendChild(cap);
  host.appendChild(ui.panel);
}

/* ---------- 5. Forward-variance curve ---------- */
function renderCurve(host, data) {
  function toPts(c) {
    if (!c || !Array.isArray(c.T) || !Array.isArray(c.xi)) return [];
    const out = [];
    for (let i = 0; i < Math.min(c.T.length, c.xi.length); i++) {
      const T = num(c.T[i]), xi = num(c.xi[i]);
      if (Number.isFinite(T) && Number.isFinite(xi) && xi >= 0) out.push({ T: T, y: Math.sqrt(xi) * 100 });
    }
    return out.sort(function (a, b) { return a.T - b.T; });
  }
  const cal = toPts(data.forward_variance_curve), mf = toPts(data.model_free_curve);
  if (!cal.length) return;
  let xMax = 0, yMax = 0;
  cal.concat(mf).forEach(function (p) { xMax = Math.max(xMax, p.T); yMax = Math.max(yMax, p.y); });
  xMax = (xMax || 1) * 1.05; yMax = (yMax || 20) * 1.18;
  const ui = makePanel("Forward-variance curve: sqrt(xi0(t))");
  const ctrl = mountCanvas(ui.panel, 260, function (ctx, w, h, elapsed) {
    const pad = { l: 44, r: 14, t: 16, b: 24 };
    const ax = drawAxes2D(ctx, pad, w, h, 0, xMax, 0, yMax, function (v) { return fmt(v, 2) + "y"; }, function (v) { return fmt(v, 1) + "%"; });
    const baseY = ax.y(0);
    ctx.strokeStyle = C.accent; ctx.lineWidth = 2.2;
    let prevX = ax.x(0), prevY = baseY;
    cal.forEach(function (c, i) {                       // calibrated step curve, steps rise with a stagger
      const p = easeOut((elapsed - i * 0.08) / 0.45);
      const x0 = i === 0 ? ax.x(0) : ax.x(cal[i - 1].T), x1 = ax.x(c.T), y = ax.y(c.y * p);
      if (p > 0) {
        ctx.fillStyle = "rgba(88,166,255,0.14)"; ctx.fillRect(x0, y, Math.max(0, x1 - x0), baseY - y);
        ctx.beginPath();
        if (i > 0) { ctx.moveTo(prevX, prevY); ctx.lineTo(x0, y); } else ctx.moveTo(x0, y);
        ctx.lineTo(x1, y); ctx.stroke();
      }
      prevX = x1; prevY = y;
    });
    const mfT = clamp((elapsed - 0.35) / 0.8, 0, 1);   // model-free curve, dashed
    if (mf.length && mfT > 0) {
      ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
      clipLine(ctx, ax, mf, "T", "y", mfT, pad, h); ctx.setLineDash([]);
      ctx.fillStyle = C.purple;
      mf.forEach(function (p) { if (ax.x(p.T) <= pad.l + ax.pw * mfT) { ctx.beginPath(); ctx.arc(ax.x(p.T), ax.y(p.y), 2.8, 0, Math.PI * 2); ctx.fill(); } });
    }
    ctx.font = "10px " + FONT; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    const lx = w - pad.r - 130;
    ctx.strokeStyle = C.accent; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(lx, pad.t + 7); ctx.lineTo(lx + 16, pad.t + 7); ctx.stroke();
    ctx.fillStyle = C.muted; ctx.fillText("calibrated", lx + 22, pad.t + 7);
    if (mf.length) {
      ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(lx, pad.t + 21); ctx.lineTo(lx + 16, pad.t + 21); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillText("model-free", lx + 22, pad.t + 21);
    }
    return elapsed < Math.max(1.2, cal.length * 0.08 + 0.5);
  });
  ui.btn.addEventListener("click", ctrl.replay);
  const p = data.params || {}, parts = [];
  if (Number.isFinite(num(p.H))) parts.push("H " + fmt(num(p.H), 3));
  if (Number.isFinite(num(p.eta))) parts.push("eta " + fmt(num(p.eta), 2));
  if (Number.isFinite(num(p.rho))) parts.push("rho " + fmt(num(p.rho), 2));
  if (Number.isFinite(num(data.rmse_vol_pts))) parts.push("fit RMSE " + fmt(num(data.rmse_vol_pts), 3) + " vol pts");
  if (Number.isFinite(num(data.max_curve_correction_vol_pts))) parts.push("largest Monte Carlo correction " + fmt(num(data.max_curve_correction_vol_pts), 3) + " vol pts");
  ui.panel.appendChild(el("div", "rfx2-cap", parts.join(" · ")));
  host.appendChild(ui.panel);
}

function onResult(ev) {
  teardown();
  const d = ev && ev.detail ? ev.detail : {};
  const path = typeof d.path === "string" ? d.path.replace(/\/+$/, "") : "", body = d.body, data = d.data, host = d.host;
  if (!host || !data || typeof data !== "object") return;
  if ((path.indexOf("/v1/instant/") === 0 || path === "/v1/demo/instant-smile") && Array.isArray(data.near_edge) && data.near_edge.length) renderEdgeWarning(host, body, data);
  if (path === "/v1/audit/rough-bergomi" && Array.isArray(data.strikes) && Array.isArray(data.iv_model) && Array.isArray(data.iv_mc)) renderAudit(host, data);
  if (/\/bayes$/.test(path) && data.params_median && Array.isArray(data.draws)) renderBayes(host, data);
  if (path.indexOf("/calibrate/") !== -1 && Array.isArray(data.quotes) &&
      data.quotes.some(function (q) { return q && q.sensitivity_per_vol_pt && typeof q.sensitivity_per_vol_pt === "object"; })) renderJacobian(host, data);
  if (/\/curve$/.test(path) && data.forward_variance_curve) renderCurve(host, data);
}
document.addEventListener("roughcv:result", onResult);
})();
