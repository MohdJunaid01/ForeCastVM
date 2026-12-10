#!/usr/bin/env node
"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const resultsDir = path.resolve(process.argv[2] || "results");
const dashboardPath = path.join(resultsDir, "dashboard.html");
const forecastJsonPath = path.join(resultsDir, "forecast.json");
const naturalMetricsPath = path.join(resultsDir, "natural", "metrics.csv");
const stressMetricsPath = path.join(resultsDir, "stress", "metrics.csv");

const html = fs.readFileSync(dashboardPath, "utf8");
const forecastJson = JSON.parse(fs.readFileSync(forecastJsonPath, "utf8"));

// 1. Offline check: zero external URLs or CDN script/link tags
assert(!/https?:\/\//i.test(html), "dashboard.html must not contain external http(s) URLs");
assert(!html.includes("/*__FORECASTVM_DATA__*/null"), "dashboard.html data placeholder was not injected");

// 2. Extract inline script and run against a minimal DOM harness
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
assert(scriptMatch, "Expected inline <script> in dashboard.html");

const elements = new Map();
function makeEl(id) {
  return {
    id,
    innerHTML: "",
    attributes: {},
    listeners: {},
    setAttribute(k, v) { this.attributes[k] = String(v); },
    getAttribute(k) { return this.attributes[k] ?? null; },
    addEventListener(evt, fn) {
      this.listeners[evt] = this.listeners[evt] || [];
      this.listeners[evt].push(fn);
    },
    click() {
      (this.listeners.click || []).forEach(fn => fn());
    }
  };
}

["header-badges", "app-root", "dl-forecast", "dl-metrics", "dl-decisions"].forEach(id => {
  elements.set(id, makeEl(id));
});

const createdLinks = [];
const sandbox = {
  window: {},
  document: {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    },
    querySelectorAll(selector) {
      if (selector === ".scen-btn") {
        const appHtml = elements.get("app-root").innerHTML;
        const matches = [...appHtml.matchAll(/data-scenario="([^"]+)"/g)];
        return matches.map(m => {
          const btn = makeEl(`scen-${m[1]}`);
          btn.setAttribute("data-scenario", m[1]);
          return btn;
        });
      }
      return [];
    },
    createElement(tag) {
      const el = makeEl(tag);
      if (tag === "a") createdLinks.push(el);
      return el;
    },
    body: {
      appendChild() {},
      removeChild() {}
    }
  },
  Blob: class MockBlob {
    constructor(parts, opts) {
      this.parts = parts;
      this.opts = opts;
    }
  },
  URL: {
    createObjectURL() { return "blob:mock-local"; },
    revokeObjectURL() {}
  },
  setTimeout(fn) { return 0; }
};
sandbox.window = sandbox;

vm.runInNewContext(scriptMatch[1], sandbox);

assert(sandbox.ForeCastVM && sandbox.ForeCastVM.data, "ForeCastVM payload failed to initialize");
const payload = sandbox.ForeCastVM.data;

// 3. Reconcile embedded data with forecast.json and CSV metrics
assert.strictEqual(
  payload.forecast.evaluation.lstm.mae_pct_points,
  forecastJson.evaluation.lstm.mae_pct_points,
  "LSTM MAE mismatch between dashboard.html and forecast.json"
);
assert.strictEqual(
  payload.forecast.evaluation.persistence.mae_pct_points,
  forecastJson.evaluation.persistence.mae_pct_points,
  "Persistence MAE mismatch between dashboard.html and forecast.json"
);

function parseMetricsCsv(csvPath) {
  const lines = fs.readFileSync(csvPath, "utf8").trim().split(/\r?\n/);
  const headers = lines[0].split(",");
  return lines.slice(1).map(line => {
    const cols = line.split(",");
    const obj = {};
    headers.forEach((h, i) => { obj[h] = cols[i]; });
    return obj;
  });
}

for (const [scen, csvPath] of [["natural", naturalMetricsPath], ["stress", stressMetricsPath]]) {
  const csvRows = parseMetricsCsv(csvPath);
  const dashRows = payload.scenarios[scen].metrics;
  assert.strictEqual(dashRows.length, csvRows.length, `${scen} policy count mismatch`);
  csvRows.forEach((cr, idx) => {
    const dr = dashRows[idx];
    assert.strictEqual(dr.policy, cr.policy);
    assert(Math.abs(dr.modeled_energy_kwh - Number(cr.modeled_energy_kwh)) < 1e-6);
    assert(Math.abs(dr.sla_miss_rate_pct - Number(cr.sla_miss_rate_pct)) < 1e-6);
    assert.strictEqual(dr.logical_migrations, Number(cr.logical_migrations));
  });
}

// 4. Test rendering, scenario switching, and offline CSV downloads
const naturalAppHtml = elements.get("app-root").innerHTML;
assert(naturalAppHtml.includes("<svg class=\"chart\""), "Expected inline SVG charts in rendered dashboard");
assert(naturalAppHtml.includes("NATURAL (1×)"), "Expected natural scenario active initially");

sandbox.ForeCastVM.setScenario("stress");
assert.strictEqual(sandbox.ForeCastVM.getScenario(), "stress");
const stressAppHtml = elements.get("app-root").innerHTML;
assert(stressAppHtml.includes("STRESS (4×)"), "Scenario switch failed to update UI to stress");

for (const kind of ["forecast", "metrics", "decisions"]) {
  const p = sandbox.ForeCastVM.getDownloadPayload(kind, "stress");
  assert(p.filename.endsWith(".csv"), `Expected .csv filename for ${kind}`);
  assert(p.csv.split(/\r?\n/).length > 4, `Expected non-empty CSV lines for ${kind}`);
}

elements.get("dl-forecast").click();
elements.get("dl-metrics").click();
elements.get("dl-decisions").click();
assert.strictEqual(createdLinks.length, 3, "Expected 3 offline download link triggers");

console.log(
  `DASHBOARD SMOKE TEST PASSED: ${dashboardPath} (offline=true, scenarios=2, downloads=3)`
);
