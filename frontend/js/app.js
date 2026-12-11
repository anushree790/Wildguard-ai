import { api } from "./api.js";
import { drawSpeciesChart, drawSpectrum, drawWaveform } from "./charts.js";
import { ReserveMap } from "./map.js";

const TAB_TITLES = {
  overview: ["Conservation Command Overview", "Real-time biodiversity telemetry, anti-poaching grid, and habitat canopy health"],
  species: ["Camera Trap Species AI", "Automated wildlife classification, bounding-box detection & CLAHE night-vision enhancement"],
  poaching: ["AI Poaching Sensor Network", "Multi-modal acoustic, seismic & thermal fusion with rapid-response ranger dispatch"],
  habitat: ["Satellite Habitat Change GIS", "Multi-temporal canopy loss, fragmentation scoring & VARI vegetation heatmaps"],
};

const state = {
  overview: null,
  sightings: [],
  sensors: [],
  alerts: [],
  habitats: [],
  samples: null,
  activeHabitat: null,
  habView: "swipe",
  lastEvalSignal: null,
  map: null,
};

function toast(msg, isError = false) {
  const wrap = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

function pillClass(text) {
  const t = (text || "").toLowerCase();
  if (t.includes("critical") || t.includes("severe")) return "critical";
  if (t.includes("high") || t.includes("moderate") || t.includes("endangered") || t.includes("vulnerable")) return "high";
  return "ok";
}

function switchTab(tabKey) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabKey));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabKey}`));
  const [title, sub] = TAB_TITLES[tabKey] || TAB_TITLES.overview;
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;

  if (tabKey === "overview" && state.overview) {
    setTimeout(() => {
      drawSpeciesChart(document.getElementById("species-chart-canvas"), state.overview.species_breakdown);
      state.map?.draw();
    }, 30);
  }
  if (tabKey === "poaching" && state.lastEvalSignal) {
    setTimeout(() => renderSignalVisuals(state.lastEvalSignal), 30);
  }
}

async function loadAllData() {
  try {
    const [health, overview, sightings, sensors, alerts, habitats, samples] = await Promise.all([
      api.health(),
      api.overview(),
      api.getSightings(),
      api.getSensors(),
      api.getAlerts(),
      api.getHabitats(),
      api.samples(),
    ]);

    state.overview = overview;
    state.sightings = sightings;
    state.sensors = sensors;
    state.alerts = alerts;
    state.habitats = habitats;
    state.samples = samples;

    document.getElementById("engine-status-text").textContent = health.vision_mode;

    renderOverview();
    renderSamples();
    renderSightingsArchive();
    renderSensorsSelect();
    renderAlertsTable();
    renderHabitatHistory();

    if (sightings.length > 0 && !document.getElementById("species-result-img").src) {
      renderSpeciesResult(sightings[0]);
    }
    if (habitats.length > 0 && !state.activeHabitat) {
      selectHabitatAnalysis(habitats[0]);
    }
  } catch (err) {
    toast(err.message, true);
  }
}

async function refreshTelemetry() {
  const [overview, sightings, sensors, alerts, habitats] = await Promise.all([
    api.overview(),
    api.getSightings(),
    api.getSensors(),
    api.getAlerts(),
    api.getHabitats(),
  ]);
  state.overview = overview;
  state.sightings = sightings;
  state.sensors = sensors;
  state.alerts = alerts;
  state.habitats = habitats;
  renderOverview();
  renderSightingsArchive();
  renderSensorsSelect();
  renderAlertsTable();
  renderHabitatHistory();
}

function renderOverview() {
  const { kpis, species_breakdown, recent_sightings, active_alert_list } = state.overview;
  document.getElementById("kpi-shannon").textContent = kpis.shannon_diversity.toFixed(2);
  document.getElementById("kpi-species-count").textContent = kpis.unique_species;
  document.getElementById("kpi-sightings-count").textContent = kpis.total_sightings;
  document.getElementById("kpi-priority-pct").textContent = `${kpis.priority_species_pct}%`;
  document.getElementById("kpi-active-alerts").textContent = kpis.active_alerts;
  document.getElementById("kpi-critical-alerts").textContent = kpis.critical_alerts;
  document.getElementById("kpi-online-sensors").textContent = `${kpis.online_sensors}/${kpis.total_sensors}`;
  document.getElementById("kpi-canopy-pct").textContent = `${kpis.avg_canopy_pct}%`;
  document.getElementById("kpi-deforested-ha").textContent = kpis.total_deforested_ha;
  document.getElementById("nav-alert-badge").textContent = kpis.active_alerts;

  state.map?.setData({
    sensors: state.sensors,
    alerts: state.alerts,
    sightings: state.sightings,
  });

  drawSpeciesChart(document.getElementById("species-chart-canvas"), species_breakdown);

  const feed = document.getElementById("overview-feed");
  feed.innerHTML = "";
  active_alert_list.forEach((a) => {
    const div = document.createElement("div");
    div.className = "feed-item";
    div.innerHTML = `
      <div>
        <div class="feed-title">${a.threat_type}</div>
        <div class="feed-sub">${a.node_code} · ${a.sector} · Risk ${a.risk_score}</div>
      </div>
      <span class="pill ${pillClass(a.severity)}">${a.severity}</span>
    `;
    div.onclick = () => switchTab("poaching");
    div.style.cursor = "pointer";
    feed.appendChild(div);
  });

  recent_sightings.slice(0, 4).forEach((s) => {
    const div = document.createElement("div");
    div.className = "feed-item";
    div.innerHTML = `
      <div>
        <div class="feed-title">${s.species_common}</div>
        <div class="feed-sub">${s.camera_id} · ${s.lighting_mode} · ${Math.round(s.confidence * 100)}% conf</div>
      </div>
      <span class="pill ${pillClass(s.iucn_status)}">${s.iucn_status.split(" ")[0]}</span>
    `;
    div.onclick = () => switchTab("species");
    div.style.cursor = "pointer";
    feed.appendChild(div);
  });
}

function renderSamples() {
  if (!state.samples) return;

  const camWrap = document.getElementById("camera-sample-chips");
  camWrap.innerHTML = "";
  state.samples.camera_traps.forEach((s) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = s.label;
    btn.onclick = async () => {
      try {
        btn.disabled = true;
        const res = await api.runSampleSighting(s.key);
        renderSpeciesResult(res);
        await refreshTelemetry();
        toast(`Classified ${res.species_common} (${Math.round(res.confidence * 100)}%)`);
      } catch (e) {
        toast(e.message, true);
      } finally {
        btn.disabled = false;
      }
    };
    camWrap.appendChild(btn);
  });

  const presetWrap = document.getElementById("sensor-preset-chips");
  presetWrap.innerHTML = "";
  state.samples.sensor_presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = p.label;
    btn.onclick = () => {
      document.getElementById("poach-db").value = p.acoustic_db;
      document.getElementById("poach-freq").value = p.dominant_freq_hz;
      document.getElementById("poach-seismic").value = p.seismic_rms;
      document.getElementById("poach-human").value = p.human_presence_prob;
      document.getElementById("poach-thermal").value = p.thermal_targets;
      document.getElementById("poach-kurtosis").value = p.impulse_kurtosis;
      document.getElementById("poach-is-night").checked = !!p.is_night;
      syncPoachSliders();
      toast(`Loaded preset: ${p.label}`);
    };
    presetWrap.appendChild(btn);
  });

  const habWrap = document.getElementById("habitat-sample-chips");
  habWrap.innerHTML = "";
  state.samples.satellite_pairs.forEach((pair) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = pair.label;
    btn.onclick = async () => {
      try {
        btn.disabled = true;
        const res = await api.runSampleHabitat(pair.key);
        selectHabitatAnalysis(res);
        await refreshTelemetry();
        toast(`Analyzed ${res.region_name}: ${res.net_change_pct >= 0 ? "+" : ""}${res.net_change_pct}% canopy`);
      } catch (e) {
        toast(e.message, true);
      } finally {
        btn.disabled = false;
      }
    };
    habWrap.appendChild(btn);
  });
}

/* ── Camera Trap Species UI ─────────────────────────────────────────────────── */

function renderSpeciesResult(res) {
  document.getElementById("species-result-img").src = res.annotated_image_b64 || "";
  document.getElementById("species-engine-used").textContent = `${res.ai_engine} · ${res.camera_id} (${res.sector})`;
  const iucnPill = document.getElementById("species-iucn-pill");
  iucnPill.textContent = res.iucn_status;
  iucnPill.className = `pill ${pillClass(res.iucn_status)}`;

  document.getElementById("res-species-common").textContent = res.species_common;
  document.getElementById("res-species-sci").textContent = res.species_scientific;
  document.getElementById("res-species-conf").textContent = `${Math.round(res.confidence * 100)}%`;

  const metaWrap = document.getElementById("res-species-meta");
  metaWrap.innerHTML = `
    <span class="pill">${res.category}</span>
    <span class="pill">${res.lighting_mode}</span>
    <span class="pill">Count: ${res.individual_count}</span>
    <span class="pill">${res.behavior}</span>
  `;

  document.getElementById("res-species-note").textContent = res.notes || "";

  const topWrap = document.getElementById("res-top3-wrap");
  topWrap.innerHTML = "";
  if (res.top_predictions && res.top_predictions.length) {
    res.top_predictions.forEach((p) => {
      const pct = Math.round(p.confidence * 100);
      const row = document.createElement("div");
      row.className = "pred-bar-row";
      row.innerHTML = `
        <span>${p.species_common}</span>
        <div class="pred-track"><div class="pred-fill" style="width:${pct}%"></div></div>
        <span>${pct}%</span>
      `;
      topWrap.appendChild(row);
    });
  }
}

function renderSightingsArchive() {
  const q = (document.getElementById("sightings-search").value || "").toLowerCase();
  const grid = document.getElementById("sightings-archive-grid");
  grid.innerHTML = "";

  state.sightings
    .filter((s) => !q || s.species_common.toLowerCase().includes(q) || s.sector.toLowerCase().includes(q))
    .forEach((s) => {
      const card = document.createElement("article");
      card.className = "archive-card";
      card.innerHTML = `
        <img src="${s.annotated_image_b64 || ""}" alt="${s.species_common}" />
        <div class="archive-body">
          <div class="archive-top">
            <div class="archive-title">${s.species_common}</div>
            <span class="pill ${pillClass(s.iucn_status)}">${Math.round(s.confidence * 100)}%</span>
          </div>
          <div class="archive-meta">${s.camera_id} · ${s.sector}</div>
          <div class="archive-meta">${s.lighting_mode} · ${s.behavior}</div>
          <div class="archive-actions">
            <button class="btn btn-ghost btn-sm" data-inspect>Inspect</button>
            <button class="btn btn-ghost btn-sm" data-del>Delete</button>
          </div>
        </div>
      `;
      card.querySelector("[data-inspect]").onclick = () => {
        renderSpeciesResult(s);
        window.scrollTo({ top: 0, behavior: "smooth" });
      };
      card.querySelector("[data-del]").onclick = async () => {
        await api.deleteSighting(s.id);
        await refreshTelemetry();
        toast("Sighting removed");
      };
      grid.appendChild(card);
    });
}

/* ── Poaching Sensors UI ────────────────────────────────────────────────────── */

function renderSensorsSelect() {
  const sel = document.getElementById("poach-node-select");
  const prev = sel.value;
  sel.innerHTML = "";
  state.sensors.forEach((n) => {
    const opt = document.createElement("option");
    opt.value = n.node_code;
    opt.textContent = `${n.node_code} — ${n.name} (${n.sensor_type})`;
    sel.appendChild(opt);
  });
  if (prev) sel.value = prev;
}

function syncPoachSliders() {
  document.getElementById("val-db").textContent = `${Number(document.getElementById("poach-db").value).toFixed(1)} dB`;
  document.getElementById("val-freq").textContent = `${document.getElementById("poach-freq").value} Hz`;
  document.getElementById("val-seismic").textContent = `${Number(document.getElementById("poach-seismic").value).toFixed(2)} mm/s`;
  document.getElementById("val-human").textContent = `${Math.round(Number(document.getElementById("poach-human").value) * 100)}%`;
}

function renderSignalVisuals(ev) {
  state.lastEvalSignal = ev;
  document.getElementById("poach-eval-summary").textContent = `${ev.threat_type} · ${ev.ai_rationale}`;
  const pill = document.getElementById("poach-severity-pill");
  pill.textContent = `${ev.severity} (${ev.risk_score})`;
  pill.className = `pill ${pillClass(ev.severity)}`;

  document.getElementById("poach-signal-metrics").innerHTML = `
    <div class="sig-box"><span>Acoustic Peak</span><strong>${ev.acoustic_db} dB</strong></div>
    <div class="sig-box"><span>Frequency</span><strong>${ev.dominant_freq_hz} Hz</strong></div>
    <div class="sig-box"><span>Seismic RMS</span><strong>${ev.seismic_rms} mm/s</strong></div>
    <div class="sig-box"><span>Human Prob</span><strong>${Math.round(ev.human_presence_prob * 100)}%</strong></div>
  `;

  drawWaveform(document.getElementById("waveform-canvas"), ev.waveform || [], ev.severity);
  drawSpectrum(document.getElementById("spectrum-canvas"), ev.spectrum || []);
}

function renderAlertsTable() {
  const tbody = document.getElementById("alerts-table-body");
  tbody.innerHTML = "";

  state.alerts.forEach((a) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="pill ${pillClass(a.severity)}">${a.severity}</span></td>
      <td><strong>${a.node_code}</strong><div class="feed-sub">${a.sector}</div></td>
      <td><strong>${a.threat_type}</strong><div class="feed-sub">${a.ai_rationale}</div></td>
      <td>${a.acoustic_db} dB · ${a.dominant_freq_hz} Hz<div class="feed-sub">Seismic ${a.seismic_rms} · Thermal ${a.thermal_targets}</div></td>
      <td><strong>${a.risk_score}</strong>/100</td>
      <td><span class="pill ${a.status === "RESOLVED" ? "ok" : a.status === "DISPATCHED" ? "high" : "critical"}">${a.status}</span><div class="feed-sub">${a.assigned_unit}</div></td>
      <td>
        <div class="action-row">
          <button class="btn btn-ghost btn-sm" data-act="DISPATCHED">Dispatch</button>
          <button class="btn btn-ghost btn-sm" data-act="RESOLVED">Resolve</button>
          <button class="btn btn-ghost btn-sm" data-act="FALSE_ALARM">False</button>
        </div>
      </td>
    `;
    tr.querySelectorAll("[data-act]").forEach((btn) => {
      btn.onclick = async () => {
        await api.updateAlert(a.id, { status: btn.dataset.act });
        await refreshTelemetry();
        toast(`Alert #${a.id} marked ${btn.dataset.act}`);
      };
    });
    tbody.appendChild(tr);
  });
}

/* ── Satellite Habitat Change UI ────────────────────────────────────────────── */

function selectHabitatAnalysis(h) {
  state.activeHabitat = h;
  document.getElementById("hab-active-title").textContent = h.region_name;
  document.getElementById("hab-active-sub").textContent = `${h.sector} · ${h.t1_label} → ${h.t2_label} (${h.area_hectares} ha)`;
  const pill = document.getElementById("hab-risk-pill");
  pill.textContent = h.risk_level;
  pill.className = `pill ${pillClass(h.risk_level)}`;

  document.getElementById("hab-img-t1").src = h.t1_b64 || "";
  document.getElementById("hab-img-t2").src = h.t2_b64 || "";
  document.getElementById("hab-tag-t1").textContent = h.t1_label;
  document.getElementById("hab-tag-t2").textContent = h.t2_label;

  updateHabitatLayerView();

  document.getElementById("hab-metrics-grid").innerHTML = `
    <div class="sig-box"><span>Canopy T1 → T2</span><strong>${h.canopy_t1_pct}% → ${h.canopy_t2_pct}%</strong></div>
    <div class="sig-box"><span>Net Canopy Shift</span><strong>${h.net_change_pct >= 0 ? "+" : ""}${h.net_change_pct}%</strong></div>
    <div class="sig-box"><span>Deforested Area</span><strong>${h.deforested_hectares} ha</strong></div>
    <div class="sig-box"><span>Regrowth Area</span><strong>${h.regrowth_hectares} ha</strong></div>
    <div class="sig-box"><span>Fragmentation</span><strong>${h.fragmentation_index}</strong></div>
    <div class="sig-box"><span>Water Shift</span><strong>${h.water_change_pct >= 0 ? "+" : ""}${h.water_change_pct}%</strong></div>
  `;
  document.getElementById("hab-ai-summary").textContent = `Affected Wildlife: ${h.affected_species}. ${h.ai_summary}`;
}

function updateHabitatLayerView() {
  const h = state.activeHabitat;
  if (!h) return;
  const swipe = document.getElementById("hab-swipe-container");
  const single = document.getElementById("hab-img-single");
  if (state.habView === "swipe") {
    swipe.hidden = false;
    single.hidden = true;
  } else if (state.habView === "change") {
    swipe.hidden = true;
    single.hidden = false;
    single.src = h.change_map_b64 || "";
  } else {
    swipe.hidden = true;
    single.hidden = false;
    single.src = h.veg_heatmap_b64 || "";
  }
}

function renderHabitatHistory() {
  const grid = document.getElementById("habitat-history-grid");
  grid.innerHTML = "";
  state.habitats.forEach((h) => {
    const card = document.createElement("article");
    card.className = "archive-card";
    card.innerHTML = `
      <img src="${h.change_map_b64 || h.t2_b64 || ""}" alt="${h.region_name}" />
      <div class="archive-body">
        <div class="archive-top">
          <div class="archive-title">${h.region_name}</div>
          <span class="pill ${pillClass(h.risk_level)}">${h.risk_level}</span>
        </div>
        <div class="archive-meta">${h.t1_label} → ${h.t2_label} · Net ${h.net_change_pct >= 0 ? "+" : ""}${h.net_change_pct}%</div>
        <div class="archive-meta">Loss: ${h.deforested_hectares} ha · Regrowth: ${h.regrowth_hectares} ha</div>
        <div class="archive-actions">
          <button class="btn btn-ghost btn-sm" data-open>Open Audit</button>
          <button class="btn btn-ghost btn-sm" data-del>Delete</button>
        </div>
      </div>
    `;
    card.querySelector("[data-open]").onclick = () => {
      selectHabitatAnalysis(h);
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
    card.querySelector("[data-del]").onclick = async () => {
      await api.deleteHabitat(h.id);
      await refreshTelemetry();
      toast("Habitat audit deleted");
    };
    grid.appendChild(card);
  });
}

function initSwipeSlider() {
  const container = document.getElementById("hab-swipe-container");
  const topImg = document.getElementById("hab-img-t1");
  const divider = document.getElementById("hab-swipe-divider");
  const handle = document.getElementById("hab-swipe-handle");
  let dragging = false;

  const setPos = (clientX) => {
    const rect = container.getBoundingClientRect();
    if (!rect.width) return;
    const pct = Math.max(5, Math.min(95, ((clientX - rect.left) / rect.width) * 100));
    topImg.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    divider.style.left = `${pct}%`;
    handle.style.left = `${pct}%`;
  };

  container.addEventListener("mousedown", (e) => { dragging = true; setPos(e.clientX); });
  window.addEventListener("mousemove", (e) => { if (dragging) setPos(e.clientX); });
  window.addEventListener("mouseup", () => { dragging = false; });
}

/* ── Boot & Event Listeners ─────────────────────────────────────────────────── */

document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.jump));
  });

  document.getElementById("btn-refresh-all").addEventListener("click", async () => {
    await refreshTelemetry();
    toast("Telemetry refreshed");
  });

  state.map = new ReserveMap(
    document.getElementById("reserve-map-canvas"),
    document.getElementById("map-tooltip"),
    (hit) => {
      if (hit.type === "sensor") {
        switchTab("poaching");
        document.getElementById("poach-node-select").value = hit.id;
      } else {
        switchTab("species");
      }
    }
  );

  // Camera Trap upload + drag/drop
  const fileInput = document.getElementById("species-file-input");
  const dropzone = document.getElementById("species-dropzone");
  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) {
      document.getElementById("species-file-label").textContent = fileInput.files[0].name;
    }
  });
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files[0]) {
      fileInput.files = e.dataTransfer.files;
      document.getElementById("species-file-label").textContent = e.dataTransfer.files[0].name;
    }
  });

  document.getElementById("species-upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = fileInput.files[0];
    if (!f) return toast("Please select a camera trap image or click a quick sample.", true);
    const fd = new FormData();
    fd.append("file", f);
    fd.append("camera_id", document.getElementById("species-camera-id").value);
    fd.append("sector", document.getElementById("species-sector").value);
    try {
      const res = await api.analyzeSighting(fd);
      renderSpeciesResult(res);
      await refreshTelemetry();
      toast(`Detected ${res.species_common} (${Math.round(res.confidence * 100)}%)`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  document.getElementById("sightings-search").addEventListener("input", renderSightingsArchive);

  // Poaching sliders & evaluation
  ["poach-db", "poach-freq", "poach-seismic", "poach-human"].forEach((id) => {
    document.getElementById(id).addEventListener("input", syncPoachSliders);
  });
  syncPoachSliders();

  document.getElementById("poaching-eval-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const ev = await api.evaluateTelemetry({
        node_code: document.getElementById("poach-node-select").value,
        acoustic_db: Number(document.getElementById("poach-db").value),
        dominant_freq_hz: Number(document.getElementById("poach-freq").value),
        seismic_rms: Number(document.getElementById("poach-seismic").value),
        human_presence_prob: Number(document.getElementById("poach-human").value),
        thermal_targets: Number(document.getElementById("poach-thermal").value),
        impulse_kurtosis: Number(document.getElementById("poach-kurtosis").value),
        is_night: document.getElementById("poach-is-night").checked,
      });
      renderSignalVisuals(ev);
      await refreshTelemetry();
      toast(`Sensor evaluation: ${ev.threat_type} [${ev.severity}]`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  // Satellite habitat upload & layer switch
  document.getElementById("hab-t1-input").addEventListener("change", (e) => {
    if (e.target.files[0]) document.getElementById("hab-t1-name").textContent = e.target.files[0].name;
  });
  document.getElementById("hab-t2-input").addEventListener("change", (e) => {
    if (e.target.files[0]) document.getElementById("hab-t2-name").textContent = e.target.files[0].name;
  });

  document.getElementById("habitat-upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f1 = document.getElementById("hab-t1-input").files[0];
    const f2 = document.getElementById("hab-t2-input").files[0];
    if (!f1 || !f2) return toast("Select both T1 Before and T2 After images, or load a sample pair.", true);
    const fd = new FormData();
    fd.append("t1_file", f1);
    fd.append("t2_file", f2);
    fd.append("region_name", document.getElementById("hab-region").value);
    fd.append("sector", document.getElementById("hab-sector").value);
    fd.append("t1_label", document.getElementById("hab-t1-label").value);
    fd.append("t2_label", document.getElementById("hab-t2-label").value);
    fd.append("area_hectares", document.getElementById("hab-area").value);
    try {
      const res = await api.analyzeHabitat(fd);
      selectHabitatAnalysis(res);
      await refreshTelemetry();
      toast(`Habitat analysis complete: ${res.risk_level}`);
    } catch (err) {
      toast(err.message, true);
    }
  });

  document.querySelectorAll("[data-hab-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-hab-view]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.habView = btn.dataset.habView;
      updateHabitatLayerView();
    });
  });

  initSwipeSlider();
  await loadAllData();

  // Render initial waveform/spectrum if alerts exist without mutating DB
  if (state.alerts.length > 0 && !state.lastEvalSignal) {
    const a = state.alerts[0];
    const synthWave = Array.from({ length: 64 }, (_, i) => {
      const t = i / 63;
      const env = Math.exp(-Math.abs(t - 0.28) * 10);
      return Number((0.85 * env * Math.sin(i * 1.6)).toFixed(3));
    });
    const synthSpec = [50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 3000, 4500, 6000].map((f) => ({
      freq_hz: f,
      energy: Number(Math.exp(-((Math.log2(f) - Math.log2(Math.max(50, a.dominant_freq_hz))) ** 2) / 1.5).toFixed(3)),
    }));
    renderSignalVisuals({ ...a, waveform: synthWave, spectrum: synthSpec });
  }
});
