/* Camera panel: upload footage, calibrate to metres, feed measured density into the live model. */
(function () {
  const $ = (id) => document.getElementById(id);
  let cameras = [], last = null, camChart = null, clicks = [];

  const current = () => cameras.find((c) => c.id === $("cam-select").value);

  async function loadCameras() {
    cameras = await api("/api/cameras");
    const keep = $("cam-select").value;
    $("cam-select").innerHTML = cameras.map((c) =>
      `<option value="${c.id}">${esc(c.name)} → ${esc(c.zone)}${c.calibrated ? " ✓ calibrated" : ""}</option>`).join("");
    if (cameras.some((c) => c.id === keep)) $("cam-select").value = keep;
    last = current() && current().last;
    show();
  }

  function stat(label, value, bad) {
    return `<div class="stat ${bad ? "bad" : ""}"><b>${value}</b><span>${label}</span></div>`;
  }

  function show() {
    const cam = current();
    if (!cam) return;
    $("cam-note").textContent = cam.calibrated
      ? `Calibrated: the camera's floor area is ${cam.area_m2} m², so counts become real people per m².`
      : "Not calibrated yet: density assumes the frame shows the whole zone. Calibrate for real people per m², speed and flows.";
    if (!last) {
      $("cam-stats").innerHTML = "";
      $("cam-view").innerHTML = '<div class="placeholder">Upload a photo or a short video from this camera.<br>Record from high up, looking down along the crowd.</div>';
      if (camChart) { camChart.destroy(); camChart = null; }
      return;
    }
    $("cam-view").innerHTML = `<img id="cam-img" src="/results/${last.image}" alt="Analysed camera frame">`;
    const m = last.motion || {}, l = last.line;
    $("cam-stats").innerHTML =
      stat("people in zone", Math.round(last.count)) +
      stat("people per m²", last.density.toFixed(2), last.density >= 4) +
      stat("counting method", `<small>${esc(last.method)}</small>`) +
      (last.people_tracked !== undefined ? stat("people tracked", last.people_tracked) : "") +
      (last.motion ? stat("mean speed", `${m.mean_speed} m/s`) +
        stat("stop-and-go", m.stop_and_go, m.stop_and_go >= 0.6) +
        stat("against the stream", `${Math.round(m.counterflow * 100)}%`, m.counterflow >= 0.25) : "") +
      (l ? stat("across line →", `${l.forward_per_min}/min`) + stat("across line ←", `${l.backward_per_min}/min`) : "");
    const data = last.samples.map((s) => ({ x: s.t, y: s.density }));
    if (camChart) camChart.destroy();
    camChart = new Chart($("cam-chart"), {
      type: "line",
      data: { datasets: [{ label: "measured people per m²", data, borderColor: "#0fb89f", backgroundColor: "rgba(15,184,159,.15)", fill: true, pointRadius: 2 }] },
      options: { animation: false, maintainAspectRatio: false, parsing: false,
        scales: { x: { type: "linear", title: { display: true, text: "seconds into the clip" } }, y: { beginAtZero: true } },
        plugins: { legend: { display: false } } },
    });
  }

  $("cam-select").onchange = () => { last = current().last; show(); };

  $("cam-run").onclick = async () => {
    const file = $("cam-file").files[0];
    if (!file) { $("cam-busy").textContent = "Choose a file first."; return; }
    const fd = new FormData();
    fd.append("file", file);
    fd.append("feed", $("cam-feed").checked ? "1" : "0");
    $("cam-run").disabled = true;
    $("cam-busy").textContent = file.type.startsWith("video") ? "Tracking people in the video… (about a minute)" : "Counting people…";
    try {
      last = await api(`/api/cameras/${current().id}/upload`, fd);
      $("cam-busy").textContent = $("cam-feed").checked ? "Done: fed into the live model." : "Done.";
      await loadCameras();
      render(await api("/api/state"));
    } catch (e) {
      $("cam-busy").textContent = e.message;
    }
    $("cam-run").disabled = false;
  };

  $("cam-feed-now").onclick = async () => {
    try { render(await api(`/api/cameras/${current().id}/feed`, {})); $("cam-busy").textContent = "Fed into the live model."; }
    catch (e) { $("cam-busy").textContent = e.message; }
  };

  $("cam-flow").onclick = async () => {
    try {
      const r = await api(`/api/cameras/${current().id}/use-flow`, {});
      $("cam-busy").textContent = "Capacity updated: " + r.calibrated.map((c) => `${c.edge} = ${c.capacity}/min`).join(", ");
      render(r.state);
    } catch (e) { $("cam-busy").textContent = e.message; }
  };

  /* calibration: click four floor corners on the raw frame */
  $("cam-calibrate").onclick = () => {
    if (!last) { $("cam-busy").textContent = "Analyse a photo or video from this camera first."; return; }
    clicks = [];
    $("cam-view").innerHTML = `<img id="cam-raw" src="/results/${last.frame}" alt="Camera frame"><canvas id="cam-overlay"></canvas>`;
    $("calib-box").hidden = false;
    $("calib-save").disabled = true;
    const img = $("cam-raw"), cv = $("cam-overlay");
    const draw = () => {
      cv.width = img.clientWidth; cv.height = img.clientHeight;
      cv.style.width = img.clientWidth + "px"; cv.style.height = img.clientHeight + "px";
      cv.style.left = img.offsetLeft + "px"; cv.style.top = img.offsetTop + "px";
      const g = cv.getContext("2d"), sx = cv.width / last.size[0], sy = cv.height / last.size[1];
      g.clearRect(0, 0, cv.width, cv.height);
      g.strokeStyle = "#ffb000"; g.fillStyle = "#ffb000"; g.lineWidth = 3;
      g.beginPath();
      clicks.forEach(([x, y], i) => { i ? g.lineTo(x * sx, y * sy) : g.moveTo(x * sx, y * sy); });
      if (clicks.length === 4) g.closePath();
      g.stroke();
      clicks.forEach(([x, y], i) => { g.beginPath(); g.arc(x * sx, y * sy, 6, 0, 7); g.fill(); g.fillText(i + 1, x * sx + 8, y * sy - 8); });
    };
    img.onload = draw;
    cv.onclick = (e) => {
      if (clicks.length >= 4) clicks = [];
      const r = cv.getBoundingClientRect();
      clicks.push([(e.clientX - r.left) * last.size[0] / r.width, (e.clientY - r.top) * last.size[1] / r.height]);
      $("calib-save").disabled = clicks.length !== 4;
      draw();
    };
  };
  $("calib-cancel").onclick = () => { $("calib-box").hidden = true; show(); };
  $("calib-save").onclick = async () => {
    try {
      const r = await api(`/api/cameras/${current().id}/calibrate`,
        { points: clicks, width_m: +$("calib-w").value, length_m: +$("calib-l").value });
      $("calib-box").hidden = true;
      $("cam-busy").textContent = `Calibrated (${r.area_m2} m²). Analyse the footage again to get real densities.`;
      await loadCameras();
    } catch (e) { $("cam-busy").textContent = e.message; }
  };

  window.Camera = { loadCameras };
})();
