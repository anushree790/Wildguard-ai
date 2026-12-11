# WildGuard AI — Biodiversity & Wildlife Monitoring

Full-stack AI conservation platform implementing:

1. **Species Recognition & Classification (Camera Trap AI)**
   - Upload daylight or infrared night-vision camera trap images.
   - Automatic lighting detection + CLAHE night-vision enhancement, OpenCV salient bounding-box extraction, and wildlife species classification with IUCN Red List status (with optional Gemini Vision multimodal upgrade when `GEMINI_API_KEY` is set).
   - Calculates Shannon Biodiversity Index ($H'$) and maintains a searchable sightings archive.

2. **Poaching Detection System (AI-Enabled Sensors)**
   - Multi-modal sensor fusion across **Acoustic** (dB, dominant frequency Hz, impulse kurtosis), **Seismic** (ground vibration RMS), and **Thermal** (human presence probability & target count) nodes.
   - Classifies Gunshots, Chainsaws/Illegal Logging, Night Vehicles, Armed Foot Intrusions, and Benign Wildlife with live acoustic waveform & frequency spectrum visualizers and a Ranger Dispatch queue.

3. **AI-Driven Habitat Change Analysis (Satellite Imagery)**
   - Multi-temporal T1 (Before) vs. T2 (After) satellite imagery pipeline computing **VARI** and **ExG** vegetation indices, canopy cover %, net deforestation/regrowth hectares, water surface shift, and **canopy fragmentation index**.
   - Interactive before/after swipe comparison, AI change mask overlay, and VARI vegetation health heatmap.

## Run Locally

```bash
cd biodiversity-wildlife-monitor
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8010
```

Then open **http://127.0.0.1:8010** in your browser.

## Deploy 24/7 to the Cloud (Public Link)

Push `biodiversity-wildlife-monitor` as its own Git repository (separate from `Sensus Care AI`), then choose any option below:

### Option 1: Render (Free Tier via `render.yaml`)
1. Push the `biodiversity-wildlife-monitor` folder to GitHub.
2. In [Render](https://render.com), click **New + -> Blueprint** (or **Web Service**), connect your repo, and Render will automatically detect `render.yaml`.
3. Optionally add `GEMINI_API_KEY` in Environment Variables (works offline without it via OpenCV BioVision).
4. Once deployed, Render gives you a permanent public URL like `https://wildguard-ai.onrender.com`.

### Option 2: Railway (`railway.json` + `Dockerfile`)
1. Push the `biodiversity-wildlife-monitor` folder to GitHub.
2. In [Railway](https://railway.app), click **New Project -> Deploy from GitHub repo**.
3. Railway uses `Dockerfile` and `railway.json` automatically; click **Generate Domain** under Settings -> Networking for your public link.

### Option 3: Docker (Any Cloud VM / Fly.io / Cloud Run)
```bash
docker build -t wildguard-ai .
docker run -p 8010:8010 -e PORT=8010 wildguard-ai
```
