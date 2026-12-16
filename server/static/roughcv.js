// roughcv JavaScript client. Works in browsers, Deno, Bun and Node 18+ (uses fetch).
// Usage:
//   import { RoughCV } from "https://roughcv.onrender.com/roughcv.js";
//   const rc = new RoughCV({ apiKey: "YOUR_KEY" });
//   const smile = await rc.instantRoughBergomi({ H: 0.1, eta: 1.9, rho: -0.9, xi: 0.04, T: 0.5, strikes: [0.9, 1.0, 1.1] });
// Licence: Apache-2.0.

const ROUTES = {
  priceRoughBergomi: "/v1/price/rough-bergomi",
  priceHeston: "/v1/price/heston",
  priceAmerican: "/v1/price/american",
  estimateHawkes: "/v1/estimate/hawkes",
  instantRoughBergomi: "/v1/instant/rough-bergomi",
  instantRoughBergomiCurve: "/v1/instant/rough-bergomi/curve",
  instantRoughBergomiGreeks: "/v1/instant/rough-bergomi/greeks",
  instantRoughHeston: "/v1/instant/rough-heston",
  instantHeston: "/v1/instant/heston",
  instantSabr: "/v1/instant/sabr",
  instantAmerican: "/v1/instant/american",
  calibrateRoughBergomi: "/v1/calibrate/rough-bergomi",
  calibrateRoughBergomiBayes: "/v1/calibrate/rough-bergomi/bayes",
  calibrateRoughBergomiCurve: "/v1/calibrate/rough-bergomi/curve",
  calibrateRoughHeston: "/v1/calibrate/rough-heston",
  calibrateHeston: "/v1/calibrate/heston",
  calibrateSabr: "/v1/calibrate/sabr",
  auditRoughBergomi: "/v1/audit/rough-bergomi",
  demoInstantSmile: "/v1/demo/instant-smile", // no key needed, rate limited
};

export class RoughCVError extends Error {
  constructor(status, detail) {
    super(`roughcv API error ${status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
    this.status = status;
    this.detail = detail;
  }
}

export class RoughCV {
  constructor({ apiKey = null, baseUrl = "https://roughcv.onrender.com", timeoutMs = 120000 } = {}) {
    this.apiKey = apiKey;
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.timeoutMs = timeoutMs;
    for (const [name, path] of Object.entries(ROUTES)) {
      this[name] = (body = {}) => this.post(path, body);
    }
  }

  async request(method, path, body) {
    const headers = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (this.apiKey) headers["X-API-Key"] = this.apiKey;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
    try {
      const r = await fetch(this.baseUrl + path, {
        method, headers, signal: ctrl.signal,
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      const text = await r.text();
      let data; try { data = text ? JSON.parse(text) : null; } catch { data = text; }
      if (!r.ok) throw new RoughCVError(r.status, data && data.detail !== undefined ? data.detail : data);
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  post(path, body) { return this.request("POST", path, body); }
  get(path) { return this.request("GET", path); }
  health() { return this.get("/health"); }
  usage() { return this.get("/v1/usage"); }
}

export default RoughCV;
