async function request(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      msg = data.detail || data.message || msg;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => request("/api/health"),
  overview: () => request("/api/overview"),
  samples: () => request("/api/samples"),

  // Camera Trap Species Recognition
  getSightings: () => request("/api/sightings"),
  analyzeSighting: (formData) => request("/api/sightings/analyze", { method: "POST", body: formData }),
  runSampleSighting: (key) => request(`/api/sightings/sample/${encodeURIComponent(key)}`, { method: "POST" }),
  deleteSighting: (id) => request(`/api/sightings/${id}`, { method: "DELETE" }),

  // Poaching Sensors & Alerts
  getSensors: () => request("/api/sensors"),
  getAlerts: () => request("/api/poaching/alerts"),
  evaluateTelemetry: (payload) =>
    request("/api/poaching/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  updateAlert: (id, payload) =>
    request(`/api/poaching/alerts/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  // Satellite Habitat Change
  getHabitats: () => request("/api/habitat/analyses"),
  analyzeHabitat: (formData) => request("/api/habitat/analyze", { method: "POST", body: formData }),
  runSampleHabitat: (key) => request(`/api/habitat/sample/${encodeURIComponent(key)}`, { method: "POST" }),
  deleteHabitat: (id) => request(`/api/habitat/${id}`, { method: "DELETE" }),
};
