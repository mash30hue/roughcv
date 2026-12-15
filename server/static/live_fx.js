/* live_fx.js: live, animated market graphics for the roughcv site (vanilla ES2018, no dependencies).
   Drafted by Gemini (prompt G20), reviewed and adjusted by Claude.
   1. ticker tape (#fx-tape)  2. live Deribit order flow (#fx-flow)
   3. smile draw-in on #live-svg  4. rotating implied-vol surface (#fx-surface) */
(function () {
  "use strict";

  var SYMS = ["spx", "ndx", "efa", "eem", "gld", "slv", "uso", "btc", "eth"];
  var DATA_URL = "https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/";
  var SHORT = { spx: "S&P 500", ndx: "Nasdaq 100", efa: "MSCI EAFE", eem: "MSCI EM", gld: "Gold", slv: "Silver", uso: "Crude oil", btc: "Bitcoin", eth: "Ether" };
  var WS_URL = "wss://www.deribit.com/ws/api/v2";
  var MONO = "ui-monospace, SFMono-Regular, Menlo, monospace";
  var COL = { bg: "#0b0d10", panel: "#12161c", border: "#21262d", text: "#e6edf3", muted: "#8b949e",
              accent: "#58a6ff", green: "#3fb950", red: "#f85149", amber: "#d29922" };

  var reducedMql = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  function reducedMotion() { return !!(reducedMql && reducedMql.matches); }
  function isNum(v) { return typeof v === "number" && Number.isFinite(v); }
  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function svgEl(tag, attrs) {
    var n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, String(attrs[k])); });
    return n;
  }
  function fmtSpot(val, cur) {
    if (!isNum(val)) return "--";
    var prefix = cur === "USD" || !cur ? "$" : cur + " ";
    var dec = val >= 1000 ? 1 : 2;
    return prefix + val.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }

  /* Shared JSON cache (promises) */
  var dataCache = Object.create(null);
  function fetchMarket(sym) {
    var key = String(sym || "").toLowerCase();
    if (SYMS.indexOf(key) < 0) return Promise.resolve(null);
    if (!dataCache[key]) {
      dataCache[key] = fetch(DATA_URL + key + ".json", { cache: "no-cache" })
        .then(function (r) { return r.ok ? r.json() : null; })
        .catch(function () { return null; });
    }
    return dataCache[key];
  }

  /* Live crypto prices: order flow (2) -> ticker tape (1) */
  var livePrices = {
    btc: null, eth: null, listeners: [],
    update: function (sym, price) {
      if (!isNum(price)) return;
      var prev = this[sym];
      this[sym] = price;
      for (var i = 0; i < this.listeners.length; i++) this.listeners[i](sym, price, prev);
    },
    subscribe: function (fn) { this.listeners.push(fn); }
  };

  /* DPR-aware canvas; pauses off-screen and in hidden tabs */
  function createCanvasLoop(host, cssHeight, renderFn, initialLabel) {
    var canvas = el("canvas", "fx-canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", initialLabel || "Market visualization");
    canvas.style.height = cssHeight + "px";
    host.appendChild(canvas);
    var ctx = canvas.getContext("2d");
    var st = { canvas: canvas, width: 320, height: cssHeight, dpr: 1, visible: true, rafId: 0, running: false, lastTime: 0 };

    function drawOnce(now) {
      if (!ctx) return;
      var dt = st.lastTime ? Math.min(0.1, (now - st.lastTime) / 1000) : 0.016;
      st.lastTime = now;
      ctx.save();
      ctx.setTransform(st.dpr, 0, 0, st.dpr, 0, 0);
      renderFn(ctx, st.width, st.height, now, dt);
      ctx.restore();
    }
    function resize() {
      var w = Math.max(240, Math.floor(host.getBoundingClientRect().width || host.clientWidth || 320));
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      st.width = w; st.dpr = dpr;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(cssHeight * dpr);
      canvas.style.width = w + "px";
      drawOnce(performance.now());
    }
    function tick(now) {
      st.rafId = 0;
      if (!st.running || !st.visible || document.hidden) return;
      drawOnce(now);
      if (!reducedMotion()) st.rafId = requestAnimationFrame(tick);
    }
    function syncLoop() {
      if (st.running && st.visible && !document.hidden) {
        if (reducedMotion()) drawOnce(performance.now());
        else if (!st.rafId) { st.lastTime = performance.now(); st.rafId = requestAnimationFrame(tick); }
      } else if (st.rafId) { cancelAnimationFrame(st.rafId); st.rafId = 0; }
    }
    if (typeof ResizeObserver === "function") new ResizeObserver(resize).observe(host);
    else window.addEventListener("resize", resize);
    if (typeof IntersectionObserver === "function") {
      new IntersectionObserver(function (es) {
        for (var i = 0; i < es.length; i++) st.visible = es[i].isIntersecting;
        syncLoop();
      }, { threshold: 0.01 }).observe(canvas);
    }
    document.addEventListener("visibilitychange", syncLoop);
    if (reducedMql && reducedMql.addEventListener) reducedMql.addEventListener("change", syncLoop);
    resize();
    st.start = function () { st.running = true; syncLoop(); };
    st.requestDraw = function () { if (st.visible && !document.hidden) drawOnce(performance.now()); };
    return st;
  }

  /* ===================================================== 1. TICKER TAPE */
  function initTickerTape() {
    var container = document.getElementById("fx-tape");
    if (!container) return;
    var spotRefs = { btc: [], eth: [] };

    function nearestAtmVol(mat) {
      if (!mat || !mat.market) return null;
      var ms = mat.market.moneyness, ivs = mat.market.iv;
      if (!Array.isArray(ms) || !Array.isArray(ivs)) return null;
      var best = Infinity, iv = null;
      for (var i = 0; i < Math.min(ms.length, ivs.length); i++) {
        if (isNum(ms[i]) && isNum(ivs[i]) && Math.abs(ms[i] - 1) < best) { best = Math.abs(ms[i] - 1); iv = ivs[i]; }
      }
      return iv;
    }
    function buildSparkline(mat) {
      var svg = svgEl("svg", { width: 60, height: 18, viewBox: "0 0 60 18", "class": "fx-spark", "aria-hidden": "true" });
      if (!mat || !mat.model || !Array.isArray(mat.model.moneyness) || !Array.isArray(mat.model.iv)) return svg;
      var pts = [];
      for (var i = 0; i < Math.min(mat.model.moneyness.length, mat.model.iv.length); i++) {
        if (isNum(mat.model.moneyness[i]) && isNum(mat.model.iv[i])) pts.push([mat.model.moneyness[i], mat.model.iv[i]]);
      }
      if (pts.length < 2) return svg;
      pts.sort(function (a, b) { return a[0] - b[0]; });
      var xMin = pts[0][0], xSpan = pts[pts.length - 1][0] - xMin || 1;
      var ys = pts.map(function (p) { return p[1]; });
      var yMin = Math.min.apply(null, ys), ySpan = Math.max.apply(null, ys) - yMin || 0.01;
      svg.appendChild(svgEl("polyline", {
        fill: "none", stroke: COL.accent, "stroke-width": "1.4", "stroke-linecap": "round", "stroke-linejoin": "round",
        points: pts.map(function (p) {
          return (2 + (p[0] - xMin) / xSpan * 56).toFixed(1) + "," + (16 - (p[1] - yMin) / ySpan * 14).toFixed(1);
        }).join(" ")
      }));
      return svg;
    }
    function buildItem(sym, d) {
      var item = el("div", "fx-tape-item");
      var first = Array.isArray(d.maturities) && d.maturities.length ? d.maturities[0] : null;
      var atm = nearestAtmVol(first);
      var H = d.params && isNum(d.params.H) ? d.params.H : null;
      item.appendChild(el("span", "fx-tape-name", SHORT[sym] || d.name || sym.toUpperCase()));
      var spotEl = el("span", "fx-tape-spot", fmtSpot(d.spot, d.currency));
      item.appendChild(spotEl);
      if (spotRefs[sym]) spotRefs[sym].push({ el: spotEl, cur: d.currency || "USD", timer: 0 });
      item.appendChild(el("span", "fx-tape-vol", isNum(atm) ? "ATM vol " + (atm * 100).toFixed(1) + "%" : "ATM vol --"));
      item.appendChild(el("span", "fx-tape-h", isNum(H) ? "H " + H.toFixed(3) : "H --"));
      item.appendChild(buildSparkline(first));
      return item;
    }

    Promise.all(SYMS.map(function (s) {
      return fetchMarket(s).then(function (d) { return d ? { sym: s, data: d } : null; });
    })).then(function (rows) {
      var valid = rows.filter(Boolean);
      if (!valid.length) return;
      var track = el("div", "fx-tape-track");
      for (var copy = 0; copy < 2; copy++) {
        var group = el("div", "fx-tape-group");
        if (copy === 1) group.setAttribute("aria-hidden", "true");
        for (var i = 0; i < valid.length; i++) group.appendChild(buildItem(valid[i].sym, valid[i].data));
        track.appendChild(group);
      }
      container.replaceChildren(track);

      livePrices.subscribe(function (sym, price, prev) {
        var list = spotRefs[sym];
        if (!list || !list.length) return;
        var cls = isNum(prev) && price !== prev ? (price > prev ? "fx-up" : "fx-down") : "";
        list.forEach(function (ref) {
          ref.el.textContent = fmtSpot(price, ref.cur);
          if (!cls || reducedMotion()) return;
          ref.el.classList.remove("fx-up", "fx-down");
          void ref.el.offsetWidth;
          ref.el.classList.add(cls);
          clearTimeout(ref.timer);
          ref.timer = setTimeout(function () { ref.el.classList.remove("fx-up", "fx-down"); }, 650);
        });
      });
    });
  }

  /* ===================================================== 2. LIVE CRYPTO ORDER FLOW */
  function initOrderFlow() {
    var container = document.getElementById("fx-flow");
    if (!container) return;
    var MAX_TRADES = 3000, WINDOW_MS = 180000;
    var activeSym = "btc", connectedOnce = false, unavailable = false;
    var ws = null, backoff = 1000, rpcId = 1, lastAria = 0, lastHud = 0;
    var books = {
      btc: { label: "BTC-PERPETUAL", trades: [], lastPrice: null, dvol: null, p98: Infinity },
      eth: { label: "ETH-PERPETUAL", trades: [], lastPrice: null, dvol: null, p98: Infinity }
    };

    var bar = el("div", "fx-flow-bar"), toggles = el("div", "fx-flow-toggles");
    var btnBtc = el("button", "fx-btn", "BTC"), btnEth = el("button", "fx-btn", "ETH");
    btnBtc.type = btnEth.type = "button";
    btnBtc.setAttribute("aria-pressed", "true");
    btnEth.setAttribute("aria-pressed", "false");
    toggles.append(btnBtc, btnEth);
    var hud = el("div", "fx-flow-hud");
    var hudInst = el("span", "fx-hud-inst", books.btc.label), hudPrice = el("span", "fx-hud-price", "--");
    var hudRate = el("span", "fx-hud-muted", "0 trades/min");
    var volWrap = el("span", "fx-vol-bar"), volBuy = el("span", "fx-vol-buy"), volSell = el("span", "fx-vol-sell");
    volWrap.title = "Buy vs sell volume, last 60 s";
    volWrap.append(volBuy, volSell);
    var dvolWrap = el("span", "fx-dvol"), hudDvol = el("span", "fx-hud-dvol", "DVOL --");
    dvolWrap.title = "Deribit implied volatility index (30-day)";
    dvolWrap.append(el("span", "fx-pulse-dot"), hudDvol);
    hud.append(hudInst, hudPrice, hudRate, volWrap, dvolWrap);
    bar.append(toggles, hud);
    var canvasHost = el("div", "fx-flow-canvas-wrap");
    container.replaceChildren(bar, canvasHost);

    function recomputeP98(book) {
      var list = book.trades, n = list.length;
      if (n < 25) { book.p98 = Infinity; return; }
      var step = Math.max(1, Math.floor(n / 400)), sample = [];
      for (var i = 0; i < n; i += step) sample.push(list[i].amount);
      sample.sort(function (a, b) { return a - b; });
      book.p98 = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.98))];
    }
    function updateHud(nowMs) {
      var book = books[activeSym];
      hudInst.textContent = book.label;
      hudPrice.textContent = isNum(book.lastPrice) ? fmtSpot(book.lastPrice, "USD") : "--";
      hudDvol.textContent = isNum(book.dvol) ? "DVOL " + book.dvol.toFixed(2) : "DVOL --";
      var cutoff = nowMs - 60000, count = 0, buy = 0, sell = 0, list = book.trades;
      for (var i = list.length - 1; i >= 0 && list[i].ts >= cutoff; i--) {
        count++;
        if (list[i].dir === "buy") buy += list[i].amount; else sell += list[i].amount;
      }
      hudRate.textContent = count + " trades/min";
      var buyPct = buy + sell > 0 ? buy / (buy + sell) * 100 : 50;
      volBuy.style.width = buyPct.toFixed(1) + "%";
      volSell.style.width = (100 - buyPct).toFixed(1) + "%";
      if (loop && nowMs - lastAria > 2000) {
        lastAria = nowMs;
        loop.canvas.setAttribute("aria-label", "Live " + book.label + " order flow: last price " +
          (isNum(book.lastPrice) ? fmtSpot(book.lastPrice, "USD") : "awaiting data") + ", " + count + " trades per minute" +
          (isNum(book.dvol) ? ", DVOL " + book.dvol.toFixed(1) : ""));
      }
    }
    function setSym(sym) {
      activeSym = sym;
      btnBtc.setAttribute("aria-pressed", String(sym === "btc"));
      btnEth.setAttribute("aria-pressed", String(sym === "eth"));
      lastAria = 0;
      updateHud(Date.now());
      loop && loop.requestDraw();
    }
    btnBtc.addEventListener("click", function () { setSym("btc"); });
    btnEth.addEventListener("click", function () { setSym("eth"); });

    function sendRpc(method, params) {
      if (!ws || ws.readyState !== 1) return;
      try { ws.send(JSON.stringify({ jsonrpc: "2.0", id: rpcId++, method: method, params: params || {} })); } catch (_) {}
    }
    var unavailTimer = setTimeout(function () {
      if (!connectedOnce) { unavailable = true; loop && loop.requestDraw(); }
    }, 10000);

    function onTrades(sym, data) {
      if (!Array.isArray(data) || !data.length) return;
      var book = books[sym], born = performance.now();
      for (var i = 0; i < data.length; i++) {
        var t = data[i];
        if (!t || !isNum(t.price) || !isNum(t.amount) || !isNum(t.timestamp)) continue;
        book.trades.push({ price: t.price, amount: t.amount, dir: t.direction === "buy" ? "buy" : "sell",
                           ts: t.timestamp, born: born, big: t.amount >= book.p98 });
        book.lastPrice = t.price;
      }
      if (book.trades.length > MAX_TRADES) book.trades.splice(0, book.trades.length - MAX_TRADES);
      recomputeP98(book);
      livePrices.update(sym, book.lastPrice);
      if (sym === activeSym && reducedMotion()) { updateHud(Date.now()); loop && loop.requestDraw(); }
    }
    function connect() {
      try { ws = new WebSocket(WS_URL); } catch (_) { scheduleReconnect(); return; }
      ws.onopen = function () {
        connectedOnce = true; unavailable = false; backoff = 1000;
        clearTimeout(unavailTimer);
        sendRpc("public/set_heartbeat", { interval: 30 });
        sendRpc("public/subscribe", { channels: ["trades.BTC-PERPETUAL.100ms", "trades.ETH-PERPETUAL.100ms",
                                                 "deribit_volatility_index.btc_usd", "deribit_volatility_index.eth_usd"] });
      };
      ws.onmessage = function (ev) {
        var msg;
        try { msg = JSON.parse(ev.data); } catch (_) { return; }
        if (msg.method === "heartbeat" && msg.params && msg.params.type === "test_request") { sendRpc("public/test", {}); return; }
        if (msg.method !== "subscription" || !msg.params) return;
        var ch = msg.params.channel, data = msg.params.data;
        if (ch === "trades.BTC-PERPETUAL.100ms") onTrades("btc", data);
        else if (ch === "trades.ETH-PERPETUAL.100ms") onTrades("eth", data);
        else if ((ch === "deribit_volatility_index.btc_usd" || ch === "deribit_volatility_index.eth_usd") && data && isNum(data.volatility)) {
          var s = ch.indexOf("btc") !== -1 ? "btc" : "eth";
          books[s].dvol = data.volatility;
          if (s === activeSym && reducedMotion()) updateHud(Date.now());
        }
      };
      ws.onerror = function () { try { ws.close(); } catch (_) {} };
      ws.onclose = function () { ws = null; scheduleReconnect(); };
    }
    function scheduleReconnect() {
      var delay = backoff;
      backoff = Math.min(30000, backoff * 2);
      setTimeout(connect, delay);
    }

    function centerText(ctx, w, h, txt, sz) {
      ctx.fillStyle = COL.muted; ctx.font = sz + "px " + MONO;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(txt, w / 2, h / 2);
    }
    function drawFlow(ctx, w, h, perfNow) {
      var nowMs = Date.now();
      if (nowMs - lastHud > 250) { lastHud = nowMs; updateHud(nowMs); }
      ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, w, h);
      var book = books[activeSym], trades = book.trades, compact = w < 480, fs = compact ? 10 : 11;
      if (!trades.length) {
        centerText(ctx, w, h, unavailable ? "Live crypto feed unavailable in your network" : "Connecting to Deribit order flow…", fs);
        return;
      }
      var tEnd = Math.max(nowMs, trades[trades.length - 1].ts);
      var win = clamp(tEnd - trades[0].ts, 30000, WINDOW_MS), tStart = tEnd - win;   /* grows to 3 min as history builds */
      var vis = [], pMin = Infinity, pMax = -Infinity;
      for (var i = trades.length - 1; i >= 0 && trades[i].ts >= tStart; i--) {
        vis.push(trades[i]);
        pMin = Math.min(pMin, trades[i].price); pMax = Math.max(pMax, trades[i].price);
      }
      vis.reverse();
      if (!vis.length) { centerText(ctx, w, h, "Waiting for trades…", fs); return; }

      var padL = 8, padR = compact ? 54 : 68, padT = 14, padB = 20;
      var plotW = Math.max(40, w - padL - padR), plotH = Math.max(40, h - padT - padB);
      var span = pMax - pMin, margin = span > 0 ? span * 0.14 : Math.max(1, pMax * 0.0005);
      var yLo = pMin - margin, yHi = pMax + margin, ySpan = yHi - yLo || 1;
      function xOf(ts) { return padL + (ts - tStart) / win * plotW; }
      function yOf(p) { return padT + (1 - (p - yLo) / ySpan) * plotH; }

      ctx.strokeStyle = COL.border; ctx.lineWidth = 1; ctx.fillStyle = COL.muted;
      ctx.font = fs + "px " + MONO; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      for (var g = 0; g <= 3; g++) {
        var gy = padT + g / 3 * plotH, gp = yHi - g / 3 * ySpan;
        ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy); ctx.stroke();
        ctx.fillText(gp.toFixed(gp >= 1000 ? 1 : 2), padL + plotW + 6, gy);
      }
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      [3, 2, 1, 0].forEach(function (j, k) { var sec = Math.round(win / 1000 * j / 3); ctx.fillText(j ? "-" + (sec >= 60 && sec % 60 === 0 ? sec / 60 + "m" : sec + "s") : "now", padL + k / 3 * plotW, padT + plotH + 5); });

      /* glowing price line, bucketed to ~2 px */
      var line = [], lastB = -999;
      for (var p = 0; p < vis.length; p++) {
        var px = xOf(vis[p].ts), py = yOf(vis[p].price), b = Math.floor(px / 2);
        if (b !== lastB) { line.push([px, py]); lastB = b; } else line[line.length - 1][1] = py;
      }
      if (line.length >= 2) {
        ctx.save();
        ctx.beginPath(); ctx.moveTo(line[0][0], line[0][1]);
        for (var q = 1; q < line.length - 1; q++) {
          ctx.quadraticCurveTo(line[q][0], line[q][1], (line[q][0] + line[q + 1][0]) / 2, (line[q][1] + line[q + 1][1]) / 2);
        }
        ctx.lineTo(line[line.length - 1][0], line[line.length - 1][1]);
        ctx.strokeStyle = COL.accent; ctx.lineWidth = 1.8; ctx.shadowColor = COL.accent; ctx.shadowBlur = 9;
        ctx.stroke();
        ctx.restore();
      }

      /* trade bubbles and big-trade ripples */
      var scale = compact ? 0.72 : 1, rm = reducedMotion();
      for (var k = 0; k < vis.length; k++) {
        var tr = vis[k], bx = xOf(tr.ts), by = yOf(tr.price);
        var baseR = clamp(2 + 3 * Math.log10(1 + tr.amount / 1000), 2, 22) * scale;   /* amount is USD notional */
        var winAge = clamp((tEnd - tr.ts) / win, 0, 1);
        var rgb = tr.dir === "buy" ? "63,185,80" : "248,81,73";
        var r = baseR, alpha = 0.55 * (1 - winAge * 0.75);
        if (!rm) {
          var age = Math.max(0, (perfNow - tr.born) / 1000);
          var pop = age < 0.25 ? age / 0.25 * 1.2 : age < 0.4 ? 1.2 - (age - 0.25) / 0.15 * 0.2 : 1;
          r = baseR * pop;
          alpha = Math.min(1, age / 0.12) * 0.82 * (1 - winAge * 0.8);
          if (tr.big && age < 1.4) {
            var rp = age / 1.4;
            ctx.beginPath(); ctx.arc(bx, by, baseR + rp * 26 * scale, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(" + rgb + "," + ((1 - rp) * 0.85).toFixed(3) + ")"; ctx.lineWidth = 1.5;
            ctx.stroke();
          }
        }
        if (alpha > 0.02) {
          ctx.beginPath(); ctx.arc(bx, by, Math.max(1.2, r), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(" + rgb + "," + alpha.toFixed(3) + ")"; ctx.fill();
        }
      }
    }

    var loop = createCanvasLoop(canvasHost, 260, drawFlow, "Live crypto order flow chart");
    loop.start();
    connect();
  }

  /* ===================================================== 3. SMILE DRAW-IN */
  function initSmileAnimation() {
    var svg = document.getElementById("live-svg");
    if (!svg) return;
    function animateSmile() {
      if (reducedMotion()) return;
      var paths = svg.querySelectorAll("path");
      for (var i = 0; i < paths.length; i++) {
        var p = paths[i], len;
        if (typeof p.getTotalLength !== "function" || typeof p.animate !== "function") continue;
        try { len = p.getTotalLength(); } catch (_) { continue; }
        if (!isNum(len) || len <= 0) continue;
        p.animate([{ strokeDasharray: len + " " + len, strokeDashoffset: len },
                   { strokeDasharray: len + " " + len, strokeDashoffset: 0 }],
                  { duration: 900, delay: i * 120, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "backwards" });
      }
      var circles = svg.querySelectorAll("circle");
      if (!circles.length) return;
      var xs = [], xMin = Infinity, xMax = -Infinity;
      for (var j = 0; j < circles.length; j++) {
        var cx = parseFloat(circles[j].getAttribute("cx"));
        xs.push(isNum(cx) ? cx : 0);
        xMin = Math.min(xMin, xs[j]); xMax = Math.max(xMax, xs[j]);
      }
      var xSpan = xMax - xMin || 1;
      for (var k = 0; k < circles.length; k++) {
        var c = circles[k];
        if (typeof c.animate !== "function") continue;
        c.style.transformBox = "fill-box";
        c.style.transformOrigin = "center";
        c.animate([{ transform: "scale(0)", opacity: 0 }, { transform: "scale(1.25)", opacity: 1, offset: 0.7 },
                   { transform: "scale(1)", opacity: 1 }],
                  { duration: 360, delay: Math.round(140 + (xs[k] - xMin) / xSpan * 420), easing: "ease-out", fill: "backwards" });
      }
    }
    if (typeof MutationObserver === "function") {
      new MutationObserver(function (muts) {
        for (var i = 0; i < muts.length; i++) if (muts[i].addedNodes.length) { animateSmile(); break; }
      }).observe(svg, { childList: true });
    }
    if (svg.childNodes.length) animateSmile();
  }

  /* ===================================================== 4. ROTATING IV SURFACE */
  function initVolSurface() {
    var container = document.getElementById("fx-surface");
    if (!container) return;
    var NX = 25, MORPH_MS = 700;
    var canvasHost = el("div", "fx-surface-canvas-wrap"), caption = el("p", "fx-surface-cap", "");
    container.replaceChildren(canvasHost, caption);
    var yaw = 0.65, pitch = 0.48, dragging = false, dragX = 0, dragY = 0;
    var currentSurf = null, morphFrom = null, morphStart = 0, wantSym = "spx";

    function interpSorted(pairs, x) {
      var n = pairs.length;
      if (x <= pairs[0][0]) return pairs[0][1];
      if (x >= pairs[n - 1][0]) return pairs[n - 1][1];
      for (var i = 0; i < n - 1; i++) {
        var x0 = pairs[i][0], x1 = pairs[i + 1][0];
        if (x >= x0 && x <= x1) return pairs[i][1] + (x1 === x0 ? 0 : (x - x0) / (x1 - x0)) * (pairs[i + 1][1] - pairs[i][1]);
      }
      return pairs[n - 1][1];
    }
    function buildSurface(data) {
      if (!data || !Array.isArray(data.maturities)) return null;
      var mats = [];
      data.maturities.forEach(function (m) {
        if (!m || !isNum(m.T) || !m.model || !Array.isArray(m.model.moneyness) || !Array.isArray(m.model.iv)) return;
        var pairs = [];
        for (var j = 0; j < Math.min(m.model.moneyness.length, m.model.iv.length); j++) {
          var k = m.model.moneyness[j], v = m.model.iv[j];
          if (isNum(k) && k > 0 && isNum(v) && v > 0) pairs.push([Math.log(k), v]);
        }
        if (pairs.length < 2) return;
        pairs.sort(function (a, b) { return a[0] - b[0]; });
        mats.push({ T: m.T, pairs: pairs, market: m.market });
      });
      if (mats.length < 2) return null;
      mats.sort(function (a, b) { return a.T - b.T; });
      var kMin = -Infinity, kMax = Infinity;
      mats.forEach(function (m) { kMin = Math.max(kMin, m.pairs[0][0]); kMax = Math.min(kMax, m.pairs[m.pairs.length - 1][0]); });
      if (!(kMin < kMax)) { kMin = mats[0].pairs[0][0]; kMax = mats[0].pairs[mats[0].pairs.length - 1][0]; }
      var ks = [];
      for (var ix = 0; ix < NX; ix++) ks.push(kMin + ix / (NX - 1) * (kMax - kMin));
      var zMin = Infinity, zMax = -Infinity, grid = [], ts = [], quotes = [];
      mats.forEach(function (m) {
        ts.push(m.T);
        grid.push(ks.map(function (k) { var z = interpSorted(m.pairs, k); zMin = Math.min(zMin, z); zMax = Math.max(zMax, z); return z; }));
        var mk = m.market;
        if (!mk || !Array.isArray(mk.moneyness) || !Array.isArray(mk.iv)) return;
        for (var qi = 0; qi < Math.min(mk.moneyness.length, mk.iv.length); qi++) {
          var qm = mk.moneyness[qi], qv = mk.iv[qi];
          if (!isNum(qm) || qm <= 0 || !isNum(qv) || qv <= 0) continue;
          var lk = Math.log(qm);
          if (lk < kMin || lk > kMax) continue;
          quotes.push({ k: lk, T: m.T, iv: qv });
          zMin = Math.min(zMin, qv); zMax = Math.max(zMax, qv);
        }
      });
      return { name: data.name || "", H: data.params && isNum(data.params.H) ? data.params.H : null, asOf: data.as_of_utc || "",
               ks: ks, ts: ts, grid: grid, quotes: quotes, kMin: kMin, kMax: kMax, tMin: ts[0], tMax: ts[ts.length - 1],
               zMin: zMin, zMax: zMax > zMin ? zMax : zMin + 0.05 };
    }
    function resampleGrid(old, ny) {
      if (old.length === ny) return old;
      var out = [];
      for (var iy = 0; iy < ny; iy++) {
        var pos = ny > 1 ? iy / (ny - 1) * (old.length - 1) : 0, i0 = Math.floor(pos), i1 = Math.min(old.length - 1, i0 + 1), f = pos - i0;
        var row = [];
        for (var ix = 0; ix < NX; ix++) row.push(old[i0][ix] * (1 - f) + old[i1][ix] * f);
        out.push(row);
      }
      return out;
    }
    function ivColor(t) {
      var u = clamp(t, 0, 1), s, r, g, b;
      if (u < 0.5) { s = u * 2; r = 88 + (63 - 88) * s; g = 166 + (205 - 166) * s; b = 255 + (190 - 255) * s; }
      else { s = (u - 0.5) * 2; r = 63 + (210 - 63) * s; g = 205 + (153 - 205) * s; b = 190 + (34 - 190) * s; }
      return "rgb(" + Math.round(r) + "," + Math.round(g) + "," + Math.round(b) + ")";
    }
    function loadSym(sym) {
      wantSym = sym;
      fetchMarket(sym).then(function (data) {
        if (sym !== wantSym) return;               /* a later click won the race */
        var surf = buildSurface(data);
        if (!surf) return;
        if (currentSurf && !reducedMotion()) {
          morphFrom = { grid: resampleGrid(currentSurf.grid, surf.grid.length), zMin: currentSurf.zMin, zMax: currentSurf.zMax };
          morphStart = performance.now();
        } else morphFrom = null;
        currentSurf = surf;
        var nm = surf.name || sym.toUpperCase(), hs = isNum(surf.H) ? surf.H.toFixed(3) : "--";
        caption.textContent = nm + ": rough Bergomi fit, H = " + hs + (surf.asOf ? ", fitted " + surf.asOf : "") + ". Drag to rotate.";
        if (loop) loop.canvas.setAttribute("aria-label", "Implied volatility surface for " + nm + ", H = " + hs + ", implied vol " +
          (surf.zMin * 100).toFixed(1) + "% to " + (surf.zMax * 100).toFixed(1) + "%");
        loop && loop.requestDraw();
      });
    }

    function drawSurface(ctx, w, h, now, dt) {
      ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, w, h);
      if (!currentSurf) {
        ctx.fillStyle = COL.muted; ctx.font = "11px " + MONO; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("Loading implied-vol surface…", w / 2, h / 2);
        return;
      }
      if (!dragging && !reducedMotion()) yaw += dt * 0.22;
      var surf = currentSurf, ny = surf.grid.length, m = 1;
      if (morphFrom) {
        var raw = clamp((now - morphStart) / MORPH_MS, 0, 1);
        m = raw < 0.5 ? 4 * raw * raw * raw : 1 - Math.pow(-2 * raw + 2, 3) / 2;
        if (raw >= 1) morphFrom = null;
      }
      var zMin = morphFrom ? morphFrom.zMin + (surf.zMin - morphFrom.zMin) * m : surf.zMin;
      var zMax = morphFrom ? morphFrom.zMax + (surf.zMax - morphFrom.zMax) * m : surf.zMax;
      var zSpan = zMax - zMin || 0.05, kSpan = surf.kMax - surf.kMin || 0.1, tSpan = surf.tMax - surf.tMin || 0.1;
      var cosY = Math.cos(yaw), sinY = Math.sin(yaw), cosP = Math.cos(pitch), sinP = Math.sin(pitch);
      var fov = Math.min(w * 1.1, h * 2.1), cx = w / 2, cy = h * 0.5;
      function proj(nx, ny3, nz) {
        var rx = nx * cosY - ny3 * sinY, ry = nx * sinY + ny3 * cosY;
        var depth = ry * cosP - nz * sinP, pz = ry * sinP + nz * cosP, s = fov / (3.6 - depth);
        return { x: cx + rx * s, y: cy - pz * s, d: depth };
      }
      var c00 = proj(-1, -1, -0.65), c10 = proj(1, -1, -0.65), c01 = proj(-1, 1, -0.65), c11 = proj(1, 1, -0.65), c00t = proj(-1, -1, 0.95);
      ctx.strokeStyle = COL.border; ctx.lineWidth = 1; ctx.beginPath();
      ctx.moveTo(c00.x, c00.y); ctx.lineTo(c10.x, c10.y); ctx.lineTo(c11.x, c11.y); ctx.lineTo(c01.x, c01.y); ctx.closePath();
      ctx.moveTo(c00.x, c00.y); ctx.lineTo(c00t.x, c00t.y); ctx.stroke();

      var pts = [];
      for (var iy = 0; iy < ny; iy++) {
        var v = ny > 1 ? -1 + 2 * (surf.ts[iy] - surf.tMin) / tSpan : 0, row = [];
        for (var ix = 0; ix < NX; ix++) {
          var u = -1 + 2 * (surf.ks[ix] - surf.kMin) / kSpan;
          var zv = morphFrom ? morphFrom.grid[iy][ix] + (surf.grid[iy][ix] - morphFrom.grid[iy][ix]) * m : surf.grid[iy][ix];
          var pt = proj(u, v, -0.65 + 1.6 * (zv - zMin) / zSpan);
          pt.iv = zv; row.push(pt);
        }
        pts.push(row);
      }
      var prims = [];
      function seg(a, b) {
        prims.push({ type: 0, d: (a.d + b.d) / 2, x1: a.x, y1: a.y, x2: b.x, y2: b.y, c: ivColor(((a.iv + b.iv) / 2 - zMin) / zSpan) });
      }
      for (var sy = 0; sy < ny; sy++) for (var sx = 0; sx < NX; sx++) {
        if (sx + 1 < NX) seg(pts[sy][sx], pts[sy][sx + 1]);
        if (sy + 1 < ny) seg(pts[sy][sx], pts[sy + 1][sx]);
      }
      if (!morphFrom) {
        surf.quotes.forEach(function (q) {
          var qp = proj(-1 + 2 * (q.k - surf.kMin) / kSpan, -1 + 2 * (q.T - surf.tMin) / tSpan, -0.65 + 1.6 * (q.iv - zMin) / zSpan);
          prims.push({ type: 1, d: qp.d + 0.02, x: qp.x, y: qp.y });
        });
      }
      prims.sort(function (a, b) { return a.d - b.d; });
      var dotR = w < 480 ? 2 : 2.5;
      ctx.lineWidth = w < 480 ? 1.05 : 1.25;
      for (var k = 0; k < prims.length; k++) {
        var pr = prims[k];
        if (pr.type === 0) { ctx.strokeStyle = pr.c; ctx.beginPath(); ctx.moveTo(pr.x1, pr.y1); ctx.lineTo(pr.x2, pr.y2); ctx.stroke(); }
        else { ctx.fillStyle = COL.text; ctx.beginPath(); ctx.arc(pr.x, pr.y, dotR, 0, Math.PI * 2); ctx.fill(); }
      }
      ctx.font = (w < 480 ? 10 : 11) + "px " + MONO; ctx.fillStyle = COL.muted; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      var lx = proj(0, -1.22, -0.72), ly = proj(1.22, 0, -0.72), lz = proj(-1.15, -1.15, 1.05);
      ctx.fillText("strike / fwd", lx.x, lx.y);
      ctx.fillText("maturity", ly.x, ly.y);
      ctx.fillText("implied vol", lz.x, lz.y);
    }

    var loop = createCanvasLoop(canvasHost, 340, drawSurface, "Rotating implied volatility surface");
    var cv = loop.canvas;
    cv.classList.add("fx-surface-canvas");
    cv.addEventListener("pointerdown", function (e) {
      dragging = true; dragX = e.clientX; dragY = e.clientY;
      try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    });
    cv.addEventListener("pointermove", function (e) {
      if (!dragging) return;
      yaw += (e.clientX - dragX) * 0.008;
      pitch = clamp(pitch + (e.clientY - dragY) * 0.007, 0.14, 1.25);
      dragX = e.clientX; dragY = e.clientY;
      loop && loop.requestDraw();
    });
    cv.addEventListener("pointerup", function () { dragging = false; });
    cv.addEventListener("pointercancel", function () { dragging = false; });
    document.addEventListener("click", function (e) {
      var tab = e.target && e.target.closest ? e.target.closest(".mkt-tab") : null;
      if (tab && tab.getAttribute("data-sym")) loadSym(tab.getAttribute("data-sym"));
    });
    loop.start();
    loadSym("spx");
  }

  function boot() { initTickerTape(); initOrderFlow(); initSmileAnimation(); initVolSurface(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
