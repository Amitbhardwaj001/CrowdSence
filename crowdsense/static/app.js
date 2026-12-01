const $ = (id) => document.getElementById(id);
const TICK_MS = [3000, 1500, 800, 400];
const COLORS = { LOW: "#0fb89f", ELEVATED: "#f59e0b", HIGH: "#fb7a3c", CRITICAL: "#f43f5e" };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let timer = null, chart = null, demandChart = null, busy = false;

async function api(url, body) {
  const opts = body === undefined ? {} : body instanceof FormData ? { method: "POST", body }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}
window.api = api; window.esc = esc;

function render(s) {
  window.latestState = s;
  if (window.venue && window.venue.key !== s.venue && !window._loadingVenue) loadVenue();
  $("status-text").textContent = s.status;
  $("status-badge").className = `badge ${s.status}`;
  $("status-big").textContent = s.status;
  $("risk-card").className = `card ${s.status}`;
  const phaseName = { in: "arrival phase", out: "dispersal phase", wait: "waiting for train", change: "platform change", boarding: "boarding", board16: "boarding P16" }[s.phase] || s.phase;
  $("clock").textContent = `${s.clock ? s.clock + " · " : ""}t = ${s.t.toFixed(0)} min · ${phaseName}`;
  $("phase").textContent = s.surge_active ? "crowd surge active" : phaseName;
  $("inside").textContent = s.inside.toLocaleString();
  $("evac").textContent = `${s.evacuated.toLocaleString()} left / boarded`;

  const worst = s.zones.reduce((a, b) => (b.density > a.density ? b : a));
  $("maxd").textContent = worst.density.toFixed(1);
  $("maxd-zone").textContent = `people per m² · ${worst.name}`;
  const withTtc = s.zones.filter((z) => z.forecast.time_to_critical)
    .sort((a, b) => a.forecast.time_to_critical.p50 - b.forecast.time_to_critical.p50)[0];
  if (withTtc) {
    const t = withTtc.forecast.time_to_critical;
    $("ttc").textContent = t.p50 === 0 ? "now" : `~${Math.round(t.p50)} min`;
    $("ttc-hint").textContent = `${withTtc.name}: ${Math.round(withTtc.forecast.prob_critical * 100)}% chance, range ${t.p10}–${t.p90} min`;
  } else {
    $("ttc").textContent = "none";
    $("ttc-hint").textContent = "no critical density forecast in 15 min";
  }
  renderGateCard(s);
  renderPre(s);
  renderZones(s);
  renderEdges(s);
  renderReco(s);
  renderEvents(s);
  renderChart(s);
  renderGate(s);
  if (window.Scene3D) Scene3D.update(s);
}

function renderGateCard(s) {
  const g = s.gate;
  $("gate-card").hidden = !g;
  $("gate-panel").hidden = !g;
  if (!g) return;
  $("gate-q").textContent = g.queue_now.toLocaleString();
  $("gate-hint").textContent = `wait ~${g.wait_now_min} min · ${g.lanes} lanes${g.throttle < 1 ? ` · entry held at ${Math.round(g.throttle * 100)}%` : ""}`;
}

function renderPre(s) {
  $("pre").hidden = !s.precursors.length;
  $("pre-list").innerHTML = s.precursors.map((p) => `<li class="${p.severity}"><b>${esc(p.kind)}</b>: ${esc(p.text)}</li>`).join("");
}

function renderZones(s) {
  $("zones").innerHTML = "<tr><th>Zone</th><th>People</th><th>People / m²</th><th></th><th>Level</th><th>Trend</th><th>Chance of crush in 15 min</th><th>Data</th></tr>" +
    s.zones.map((z) => {
      const pct = Math.min(100, (z.density / s.critical_density) * 100);
      const arrow = z.trend > 0.05 ? "▲" : z.trend < -0.05 ? "▼" : "■";
      return `<tr><td><b>${esc(z.name)}</b></td><td>${z.count}</td><td>${z.density.toFixed(2)}</td>` +
        `<td><div class="bar"><span style="width:${pct}%;background:${COLORS[z.level]}"></span></div></td>` +
        `<td><span class="lvl ${z.level}">${z.level}</span></td><td>${arrow} ${z.trend.toFixed(2)}</td>` +
        `<td>${Math.round(z.forecast.prob_critical * 100)}%</td>` +
        `<td><span class="src ${z.source}">${z.source === "camera" ? "📷 camera" : "model"}</span></td></tr>`;
    }).join("");
}

function renderEdges(s) {
  $("edges").innerHTML = s.edges.map((e) => {
    const pct = Math.min(100, e.util * 100);
    const col = e.util > 0.9 ? COLORS.CRITICAL : e.util > 0.6 ? COLORS.HIGH : COLORS.LOW;
    const idle = !e.active && !e.closed;
    return `<div class="edge ${e.closed ? "closed" : ""} ${idle ? "idle" : ""}"><b>${esc(e.label || e.id)}${e.calibrated ? '<span class="cal">measured</span>' : ""}</b>` +
      `<span>${e.closed ? "closed" : idle ? "not in use now" : `${e.flow} / ${e.cap} per min`}</span>` +
      `<div class="bar"><span style="width:${pct}%;background:${col}"></span></div></div>`;
  }).join("");
}

function renderReco(s) {
  $("reco").hidden = !s.recommendations.length;
  $("reco-list").innerHTML = s.recommendations.map((r, i) =>
    `<div class="reco-item"><div><b>${esc(r.text)}</b><span>cuts modelled risk by ${r.reduction_pct}% (${r.risk_before} → ${r.risk_after})</span></div>` +
    `<button data-i="${i}">Apply</button></div>`).join("");
  $("reco-list").querySelectorAll("button").forEach((b) => (b.onclick = async () => {
    const r = s.recommendations[+b.dataset.i];
    render(await api("/api/actions", { type: r.type, target: r.target, value: r.value }));
  }));
}

function renderEvents(s) {
  $("events").innerHTML = s.events.length ? s.events.map((e) =>
    `<li class="${esc(e.kind)}"><b>t=${Number(e.t).toFixed(0)} min</b> · ${esc(e.message)}</li>`).join("")
    : '<li class="muted">Nothing yet.</li>';
}

function renderChart(s) {
  const f = s.focus.fan;
  const past = s.focus.history.filter((h) => h.t <= s.t && h.t >= s.t - 15).map((h) => ({ x: h.t - s.t, y: h.d }));
  const series = (arr) => f.t.map((t, i) => ({ x: t, y: arr[i] }));
  $("focus-name").textContent = s.focus.name;
  const datasets = [
    { label: "Measured / simulated so far", data: past, borderColor: "#2563eb", backgroundColor: "rgba(37,99,235,.12)", fill: true, pointRadius: 0, tension: .25 },
    { label: "Best case (10%)", data: series(f.p10), borderColor: "transparent", pointRadius: 0 },
    { label: "Likely range (80%)", data: series(f.p90), borderColor: "transparent", backgroundColor: "rgba(124,58,237,.18)", fill: "-1", pointRadius: 0 },
    { label: "Forecast (median)", data: series(f.p50), borderColor: "#7c3aed", borderDash: [6, 4], pointRadius: 0, tension: .2 },
    { label: "Critical (5 / m²)", data: [{ x: -15, y: s.critical_density }, { x: 15, y: s.critical_density }],
      borderColor: "#dc2626", borderDash: [3, 3], borderWidth: 1.5, pointRadius: 0 },
  ];
  if (!chart) {
    chart = new Chart($("chart"), {
      type: "line", data: { datasets },
      options: {
        animation: false, maintainAspectRatio: false, parsing: false, interaction: { mode: "nearest", intersect: false },
        scales: {
          x: { type: "linear", min: -15, max: 15, title: { display: true, text: "minutes (0 = now)" },
               ticks: { callback: (v) => (v === 0 ? "now" : v > 0 ? `+${v}` : v) } },
          y: { beginAtZero: true, suggestedMax: 6.5, title: { display: true, text: "people per m²" } },
        },
        plugins: { legend: { position: "bottom", labels: { filter: (i) => i.text !== "Best case (10%)" } } },
      },
    });
  } else {
    chart.data.datasets.forEach((d, i) => (d.data = datasets[i].data));
    chart.update();
  }
}

function renderGate(s) {
  const g = s.gate;
  if (!g) return;
  $("demand-backend").textContent = `arrival forecast: ${g.backend}`;
  const past = g.arrivals.map((a) => ({ x: a.t, y: a.demand }));
  const admitted = g.arrivals.map((a) => ({ x: a.t, y: a.admitted }));
  const fc = g.demand_forecast.map((v, i) => ({ x: i + 1, y: v }));
  const cap = [{ x: -20, y: g.capacity }, { x: 15, y: g.capacity }];
  const datasets = [
    { label: "People arriving (per min)", data: past, borderColor: "#2563eb", pointRadius: 0, tension: .2 },
    { label: "Let in through the gate", data: admitted, borderColor: "#0fb89f", pointRadius: 0, tension: .2 },
    { label: "XGBoost forecast", data: fc, borderColor: "#7c3aed", borderDash: [6, 4], pointRadius: 0 },
    { label: "Gate capacity", data: cap, borderColor: "#dc2626", borderDash: [3, 3], borderWidth: 1.5, pointRadius: 0 },
  ];
  if (!demandChart) {
    demandChart = new Chart($("demand-chart"), {
      type: "line", data: { datasets },
      options: { animation: false, maintainAspectRatio: false, parsing: false,
        scales: { x: { type: "linear", min: -20, max: 15, title: { display: true, text: "minutes (0 = now)" } },
                  y: { beginAtZero: true, title: { display: true, text: "people per minute" } } },
        plugins: { legend: { position: "bottom" } } },
    });
  } else {
    demandChart.data.datasets.forEach((d, i) => (d.data = datasets[i].data));
    demandChart.update();
  }
  const ttl = g.time_to_long_wait;
  $("gate-note").textContent = `Chance the outside wait passes ${g.critical_wait_min} min in the next 15 min: ${Math.round(g.prob_long_wait * 100)}%` +
    (ttl ? ` (in about ${ttl.p50} min)` : "") + `. Holding the entry protects the inside but grows this queue: the table shows the trade-off.`;
  $("gate-table").innerHTML = "<tr><th>Lanes</th><th>Chance of long wait</th><th>Bad-case wait</th><th></th></tr>" +
    g.what_if.map((r) => `<tr class="${r.lanes === g.lanes ? "current" : ""} ${r.lanes === g.safe_lanes ? "safe" : ""}">` +
      `<td>${r.lanes}</td><td>${Math.round(r.prob_long_wait * 100)}%</td><td>${r.p90_wait_min} min</td>` +
      `<td>${r.lanes === g.lanes ? "open now" : `<button data-l="${r.lanes}">Set</button>`}</td></tr>`).join("");
  $("gate-table").querySelectorAll("button").forEach((b) => (b.onclick = async () => render(await api("/api/gate", { lanes: +b.dataset.l }))));
}

async function renderProof() {
  const m = await api("/api/models").catch(() => null);
  if (!m || !m.early_warning) return;
  const ew = m.early_warning, cs = ew.policies.crowdsense, ra = ew.policies.reactive_alarm, iv = ew.intervention;
  const h = m.demand && m.demand.horizons["10"];
  $("study-note").textContent = `${ew.episodes} randomised episodes on the crowd model, ${cs.events} became crushes`;
  $("proof").innerHTML = `
    <div class="stat"><span>Mean warning before crush</span><b class="big">${cs.mean_lead_min} min</b><span class="vs">density alarm (4/m²): ${ra.mean_lead_min} min</span></div>
    <div class="stat"><span>Crushes warned in advance</span><b class="big">${cs.warned_early}/${cs.events}</b><span class="vs">density alarm: ${ra.warned_early}/${ra.events}</span></div>
    <div class="stat"><span>False alarms (safe episodes)</span><b class="big">${cs.false_alarm_episodes}/${cs.safe_episodes}</b><span class="vs">density alarm: ${ra.false_alarm_episodes}/${ra.safe_episodes}</span></div>
    <div class="stat"><span>Crushes prevented by the advice</span><b class="big">${iv.prevented}/${iv.crush_episodes}</b><span class="vs">mean peak ${iv.mean_peak_without} → ${iv.mean_peak_with} people/m²</span></div>
    ${h ? `<div class="stat"><span>Arrival forecast error (6-10 min)</span><b class="big">${h.mae}/min</b><span class="vs">"no change" guess: ${h.naive_mae}/min</span></div>` : ""}`;
}

async function tick() {
  if (busy) return;
  busy = true;
  try { render(await api("/api/tick", { minutes: 1 })); } catch (e) { console.error(e); stop(); }
  busy = false;
}
function start() { $("play").textContent = "Pause"; tick(); timer = setInterval(tick, TICK_MS[+$("speed").value - 1]); }
function stop() { clearInterval(timer); timer = null; $("play").textContent = "Start"; }

async function loadVenue() {
  window._loadingVenue = true;
  try { window.venue = await api("/api/venue"); } finally { window._loadingVenue = false; }
  window.dispatchEvent(new Event("venue-ready"));
  if (window.Camera) Camera.loadCameras();
}

async function switchScenario() {
  stop();
  $("scenario-about").textContent = window.scenarios.find((s) => s.key === $("scenario").value).about;
  const s = await api("/api/reset", { scenario: $("scenario").value });
  await loadVenue();
  render(s);
}

$("play").onclick = () => (timer ? stop() : start());
$("speed").oninput = () => { if (timer) { stop(); start(); } };
$("surge").onclick = async () => render(await api("/api/surge", {}));
$("reset").onclick = switchScenario;
$("scenario").onchange = switchScenario;

/* alert settings dialog */
$("open-alerts").onclick = async () => {
  const s = await api("/api/alerts/settings");
  const form = $("alerts-form");
  form.min_level.value = s.min_level;
  for (const el of form.elements) {
    if (!el.name || !el.name.includes(".")) continue;
    const [ch, f] = el.name.split(".");
    if (el.type === "checkbox") el.checked = !!s[ch][f]; else el.value = s[ch][f] ?? "";
  }
  $("alerts-result").textContent = "";
  $("alerts-dialog").showModal();
};
function alertForm() {
  const out = { min_level: $("alerts-form").min_level.value };
  for (const el of $("alerts-form").elements) {
    if (!el.name || !el.name.includes(".")) continue;
    const [ch, f] = el.name.split(".");
    out[ch] = out[ch] || {};
    out[ch][f] = el.type === "checkbox" ? el.checked : el.value;
  }
  return out;
}
$("alerts-save").onclick = async () => { await api("/api/alerts/settings", alertForm()); $("alerts-result").textContent = "Saved."; };
$("alerts-test").onclick = async () => {
  await api("/api/alerts/settings", alertForm());
  const r = await api("/api/alerts/test", {});
  $("alerts-result").textContent = Object.entries(r.results).map(([k, v]) => `${k}: ${v}`).join(" · ");
};
$("alerts-close").onclick = () => $("alerts-dialog").close();

(async function init() {
  window.scenarios = await api("/api/scenarios");
  const groups = { station: "Railway station", festival: "Festival ground" };
  $("scenario").innerHTML = Object.entries(groups).map(([v, label]) =>
    `<optgroup label="${label}">${window.scenarios.filter((s) => s.venue === v).map((s) => `<option value="${s.key}">${esc(s.name)}</option>`).join("")}</optgroup>`).join("");
  const first = await api("/api/state");
  $("scenario").value = first.scenario;
  $("scenario-about").textContent = window.scenarios.find((s) => s.key === first.scenario).about;
  await loadVenue();
  render(first);
  renderProof();
})();
window.render = render;
