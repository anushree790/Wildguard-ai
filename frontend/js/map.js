export class ReserveMap {
  constructor(canvas, tooltipEl, onNodeSelect) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.tooltip = tooltipEl;
    this.onNodeSelect = onNodeSelect;
    this.sensors = [];
    this.alerts = [];
    this.sightings = [];
    this.hitTargets = [];
    this.phase = 0;
    this._raf = null;

    this.cameras = [
      { id: "CAM-N01", sector: "North Riparian Corridor", map_x: 34, map_y: 22 },
      { id: "CAM-E04", sector: "East Canopy Highlands", map_x: 70, map_y: 42 },
      { id: "CAM-S02", sector: "West Grassland Basin", map_x: 28, map_y: 70 },
    ];

    this._bindEvents();
    this._animate();
  }

  setData({ sensors = [], alerts = [], sightings = [] }) {
    this.sensors = sensors;
    this.alerts = alerts;
    this.sightings = sightings;
  }

  _bindEvents() {
    this.canvas.addEventListener("mousemove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hit = this.hitTargets.find((t) => Math.hypot(t.x - mx, t.y - my) <= 13);
      if (hit) {
        this.canvas.style.cursor = "pointer";
        this.tooltip.hidden = false;
        this.tooltip.innerHTML = hit.html;
        this.tooltip.style.left = `${Math.min(rect.width - 230, mx + 14)}px`;
        this.tooltip.style.top = `${Math.max(8, my - 18)}px`;
      } else {
        this.canvas.style.cursor = "default";
        this.tooltip.hidden = true;
      }
    });

    this.canvas.addEventListener("mouseleave", () => {
      this.tooltip.hidden = true;
    });

    this.canvas.addEventListener("click", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hit = this.hitTargets.find((t) => Math.hypot(t.x - mx, t.y - my) <= 14);
      if (hit && this.onNodeSelect) {
        this.onNodeSelect(hit);
      }
    });
  }

  _animate() {
    this.phase = (this.phase + 0.04) % (Math.PI * 2);
    this.draw();
    this._raf = requestAnimationFrame(() => this._animate());
  }

  draw() {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    if (this.canvas.width !== Math.floor(rect.width * dpr) || this.canvas.height !== Math.floor(rect.height * dpr)) {
      this.canvas.width = Math.floor(rect.width * dpr);
      this.canvas.height = Math.floor(rect.height * dpr);
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    const w = rect.width;
    const h = rect.height;

    // Background terrain
    ctx.fillStyle = "#081210";
    ctx.fillRect(0, 0, w, h);

    // Subtle grid
    ctx.strokeStyle = "rgba(16, 185, 129, 0.07)";
    ctx.lineWidth = 1;
    for (let x = 40; x < w; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 40; y < h; y += 48) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Topographic elevation rings
    ctx.strokeStyle = "rgba(52, 211, 153, 0.11)";
    for (let i = 1; i <= 4; i++) {
      ctx.beginPath();
      ctx.ellipse(w * 0.52, h * 0.48, w * (0.11 * i), h * (0.10 * i), -0.2, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Riparian river corridor
    ctx.strokeStyle = "rgba(34, 211, 238, 0.28)";
    ctx.lineWidth = 10;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(0, h * 0.25);
    ctx.bezierCurveTo(w * 0.28, h * 0.14, w * 0.58, h * 0.42, w, h * 0.28);
    ctx.stroke();

    // Sector Labels
    ctx.fillStyle = "rgba(148, 178, 167, 0.45)";
    ctx.font = "600 11px sans-serif";
    ctx.fillText("NORTH RIPARIAN CORRIDOR", 18, 26);
    ctx.fillText("EAST CANOPY HIGHLANDS", w - 175, 26);
    ctx.fillText("WEST GRASSLAND BASIN", 18, h - 14);
    ctx.fillText("SOUTH BUFFER PERIMETER", w - 175, h - 14);

    this.hitTargets = [];

    // Pulsing threat triangulation rings
    const activeAlerts = this.alerts.filter((a) => a.status === "ACTIVE" || a.status === "DISPATCHED");
    for (const al of activeAlerts) {
      const ax = (al.map_x / 100) * w;
      const ay = (al.map_y / 100) * h;
      const pulse = 14 + ((Math.sin(this.phase) + 1) * 0.5) * 22;
      ctx.strokeStyle = al.severity === "CRITICAL" ? "rgba(239, 68, 68, 0.55)" : "rgba(245, 158, 11, 0.55)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ax, ay, pulse, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Camera Trap markers
    for (const cam of this.cameras) {
      const cx = (cam.map_x / 100) * w;
      const cy = (cam.map_y / 100) * h;
      const latest = this.sightings.find((s) => s.camera_id === cam.id);

      ctx.fillStyle = "#22d3ee";
      ctx.beginPath();
      ctx.rect(cx - 5, cy - 5, 10, 10);
      ctx.fill();

      ctx.fillStyle = "rgba(236, 253, 245, 0.8)";
      ctx.font = "11px monospace";
      ctx.fillText(cam.id, cx + 9, cy + 4);

      this.hitTargets.push({
        type: "camera",
        id: cam.id,
        x: cx,
        y: cy,
        html: `<strong>${cam.id}</strong> (${cam.sector})<br/>${
          latest ? `Latest: ${latest.species_common} (${Math.round(latest.confidence * 100)}%)` : "Camera Trap Active"
        }`,
      });
    }

    // Sensor nodes
    for (const s of this.sensors) {
      const sx = (s.map_x / 100) * w;
      const sy = (s.map_y / 100) * h;
      const isAlert = s.status === "ALERT";

      ctx.fillStyle = isAlert ? "#ef4444" : "#10b981";
      ctx.beginPath();
      ctx.arc(sx, sy, 6.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#081210";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = isAlert ? "#fecaca" : "#a7f3d0";
      ctx.font = "600 11px monospace";
      ctx.fillText(s.node_code, sx + 10, sy + 4);

      this.hitTargets.push({
        type: "sensor",
        id: s.node_code,
        x: sx,
        y: sy,
        html: `<strong>${s.node_code}</strong> · ${s.sensor_type}<br/>${s.name}<br/>Status: <b>${s.status}</b> · Battery ${s.battery_pct}%`,
      });
    }

    ctx.restore();
  }
}
