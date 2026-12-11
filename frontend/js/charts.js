function prepareCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  return { ctx, w: rect.width, h: rect.height };
}

export function drawSpeciesChart(canvas, items) {
  const setup = prepareCanvas(canvas);
  if (!setup) return;
  const { ctx, w, h } = setup;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#091210";
  ctx.fillRect(0, 0, w, h);

  if (!items || items.length === 0) {
    ctx.fillStyle = "#648278";
    ctx.font = "13px sans-serif";
    ctx.fillText("No sightings logged yet", 20, h / 2);
    return;
  }

  const maxVal = Math.max(...items.map((i) => i.count), 1);
  const rowH = Math.min(32, (h - 24) / items.length);
  const labelW = 148;
  const barAreaW = Math.max(60, w - labelW - 48);

  items.forEach((item, idx) => {
    const y = 14 + idx * rowH;
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "12px sans-serif";
    const name = item.species.length > 21 ? item.species.slice(0, 20) + "…" : item.species;
    ctx.fillText(name, 12, y + 15);

    ctx.fillStyle = "rgba(255,255,255,0.06)";
    ctx.fillRect(labelW, y + 5, barAreaW, 12);

    const bw = (item.count / maxVal) * barAreaW;
    const grad = ctx.createLinearGradient(labelW, 0, labelW + bw, 0);
    grad.addColorStop(0, "#10b981");
    grad.addColorStop(1, "#22d3ee");
    ctx.fillStyle = grad;
    ctx.fillRect(labelW, y + 5, bw, 12);

    ctx.fillStyle = "#a7f3d0";
    ctx.font = "600 12px monospace";
    ctx.fillText(String(item.count), labelW + barAreaW + 10, y + 15);
  });
}

export function drawWaveform(canvas, samples, severity = "HIGH") {
  const setup = prepareCanvas(canvas);
  if (!setup) return;
  const { ctx, w, h } = setup;

  ctx.fillStyle = "#081210";
  ctx.fillRect(0, 0, w, h);

  // Center baseline
  ctx.strokeStyle = "rgba(148, 178, 167, 0.2)";
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  ctx.fillStyle = "#94b2a7";
  ctx.font = "11px monospace";
  ctx.fillText("ACOUSTIC IMPULSE WAVEFORM", 10, 16);

  if (!samples || samples.length === 0) return;

  const color = severity === "CRITICAL" ? "#ef4444" : severity === "HIGH" ? "#f59e0b" : "#10b981";
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();

  samples.forEach((v, i) => {
    const x = (i / (samples.length - 1)) * (w - 20) + 10;
    const y = h / 2 - v * (h * 0.36);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

export function drawSpectrum(canvas, bands) {
  const setup = prepareCanvas(canvas);
  if (!setup) return;
  const { ctx, w, h } = setup;

  ctx.fillStyle = "#081210";
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = "#94b2a7";
  ctx.font = "11px monospace";
  ctx.fillText("FREQUENCY BAND ENERGY SPECTRUM (Hz)", 10, 16);

  if (!bands || bands.length === 0) return;

  const padX = 16;
  const barSpace = (w - padX * 2) / bands.length;
  const barW = Math.max(10, barSpace * 0.62);

  bands.forEach((b, idx) => {
    const x = padX + idx * barSpace + (barSpace - barW) / 2;
    const bh = b.energy * (h - 48);
    const y = h - 22 - bh;

    const grad = ctx.createLinearGradient(0, y, 0, h - 22);
    grad.addColorStop(0, "#22d3ee");
    grad.addColorStop(1, "#059669");
    ctx.fillStyle = grad;
    ctx.fillRect(x, y, barW, bh);

    ctx.fillStyle = "#648278";
    ctx.font = "10px monospace";
    const lbl = b.freq_hz >= 1000 ? `${(b.freq_hz / 1000).toFixed(1)}k` : String(b.freq_hz);
    ctx.fillText(lbl, x, h - 7);
  });
}
