from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_DIR / ".env", override=False)

import json
import logging
import math
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend import models
from backend.database import SessionLocal, engine, get_db
from backend.services.habitat_ai import analyze_habitat_change
from backend.services.poaching_ai import (
    SENSOR_SCENARIO_PRESETS,
    evaluate_sensor_telemetry,
)
from backend.services.sample_generator import (
    generate_camera_trap_samples,
    generate_satellite_samples,
)
from backend.services.species_ai import analyze_camera_trap

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wildguard")

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
SAMPLES_DIR = BASE_DIR / "samples"

models.Base.metadata.create_all(bind=engine)


class TelemetryEvaluateRequest(BaseModel):
    node_code: str = Field(..., description="Sensor node code, e.g. SEN-A01")
    preset: Optional[str] = Field(None, description="Optional scenario preset key")
    acoustic_db: Optional[float] = None
    dominant_freq_hz: Optional[float] = None
    seismic_rms: Optional[float] = None
    thermal_targets: Optional[int] = None
    human_presence_prob: Optional[float] = None
    impulse_kurtosis: Optional[float] = 3.0
    is_night: Optional[bool] = True


class AlertUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(ACTIVE|DISPATCHED|RESOLVED|FALSE_ALARM)$")
    assigned_unit: Optional[str] = None


def _seed_database() -> None:
    """Seed initial sensor nodes, camera trap sightings, poaching alerts, and habitat studies."""
    cam_samples = generate_camera_trap_samples(SAMPLES_DIR)
    sat_pairs = generate_satellite_samples(SAMPLES_DIR)

    db = SessionLocal()
    try:
        if db.query(models.SensorNode).count() == 0:
            nodes = [
                models.SensorNode(
                    node_code="SEN-A01",
                    name="North River Acoustic Array",
                    sensor_type="Acoustic",
                    sector="North Riparian Corridor",
                    lat=12.412,
                    lon=76.482,
                    map_x=24.0,
                    map_y=26.0,
                    battery_pct=96,
                    status="ALERT",
                ),
                models.SensorNode(
                    node_code="SEN-T02",
                    name="East Ridge Thermal Beacon",
                    sensor_type="Thermal",
                    sector="East Canopy Highlands",
                    lat=12.398,
                    lon=76.535,
                    map_x=76.0,
                    map_y=29.0,
                    battery_pct=88,
                    status="ONLINE",
                ),
                models.SensorNode(
                    node_code="SEN-S03",
                    name="South Boundary Seismic Line",
                    sensor_type="Seismic",
                    sector="South Buffer Perimeter",
                    lat=12.352,
                    lon=76.505,
                    map_x=48.0,
                    map_y=79.0,
                    battery_pct=91,
                    status="ALERT",
                ),
                models.SensorNode(
                    node_code="SEN-H04",
                    name="West Waterhole Hybrid Node",
                    sensor_type="Hybrid",
                    sector="West Grassland Basin",
                    lat=12.376,
                    lon=76.458,
                    map_x=18.0,
                    map_y=58.0,
                    battery_pct=94,
                    status="ONLINE",
                ),
                models.SensorNode(
                    node_code="SEN-A05",
                    name="Central Core Canopy Sensor",
                    sensor_type="Acoustic",
                    sector="Core Sanctuary",
                    lat=12.382,
                    lon=76.502,
                    map_x=52.0,
                    map_y=48.0,
                    battery_pct=99,
                    status="ONLINE",
                ),
                models.SensorNode(
                    node_code="SEN-T06",
                    name="Southeast Trail Thermal Gate",
                    sensor_type="Thermal",
                    sector="South Buffer Perimeter",
                    lat=12.358,
                    lon=76.544,
                    map_x=81.0,
                    map_y=72.0,
                    battery_pct=82,
                    status="ONLINE",
                ),
            ]
            db.add_all(nodes)
            db.commit()

        if db.query(models.Sighting).count() == 0:
            now = datetime.now(timezone.utc)
            seed_configs = [
                ("tiger", "CAM-N01", "North Riparian Corridor", 12.410, 76.485, now - timedelta(hours=2)),
                ("leopard", "CAM-E04", "East Canopy Highlands", 12.395, 76.530, now - timedelta(hours=6)),
                ("elephant", "CAM-S02", "West Grassland Basin", 12.375, 76.462, now - timedelta(hours=11)),
            ]
            for key, cam_id, sector, lat, lon, ts in seed_configs:
                path = cam_samples[key]
                res = analyze_camera_trap(path.read_bytes(), filename=path.name, camera_id=cam_id, sector=sector, use_gemini=False)
                db.add(
                    models.Sighting(
                        camera_id=res["camera_id"],
                        sector=res["sector"],
                        species_common=res["species_common"],
                        species_scientific=res["species_scientific"],
                        category=res["category"],
                        iucn_status=res["iucn_status"],
                        confidence=res["confidence"],
                        individual_count=res["individual_count"],
                        lighting_mode=res["lighting_mode"],
                        behavior=res["behavior"],
                        bbox_json=json.dumps(res["bboxes"]),
                        image_filename=path.name,
                        annotated_image_b64=res["annotated_image_b64"],
                        ai_engine=res["ai_engine"],
                        notes=res["notes"],
                        lat=lat,
                        lon=lon,
                        observed_at=ts,
                    )
                )
            db.commit()

        if db.query(models.PoachingAlert).count() == 0:
            now = datetime.now(timezone.utc)
            ev1 = evaluate_sensor_telemetry(
                node_code="SEN-A01",
                sector="North Riparian Corridor",
                map_x=24.0,
                map_y=26.0,
                **{k: v for k, v in SENSOR_SCENARIO_PRESETS["gunshot"].items() if k != "label"},
            )
            ev2 = evaluate_sensor_telemetry(
                node_code="SEN-S03",
                sector="South Buffer Perimeter",
                map_x=48.0,
                map_y=79.0,
                **{k: v for k, v in SENSOR_SCENARIO_PRESETS["vehicle"].items() if k != "label"},
            )
            ev3 = evaluate_sensor_telemetry(
                node_code="SEN-T02",
                sector="East Canopy Highlands",
                map_x=76.0,
                map_y=29.0,
                **{k: v for k, v in SENSOR_SCENARIO_PRESETS["chainsaw"].items() if k != "label"},
            )

            for idx, (ev, status, unit, offset_h) in enumerate([
                (ev1, "ACTIVE", "Unassigned", 0.5),
                (ev2, "DISPATCHED", "Alpha Ranger Unit", 3.0),
                (ev3, "RESOLVED", "Bravo Canopy Team", 14.0),
            ]):
                db.add(
                    models.PoachingAlert(
                        node_code=ev["node_code"],
                        sector=ev["sector"],
                        threat_type=ev["threat_type"],
                        severity=ev["severity"],
                        confidence=ev["confidence"],
                        risk_score=ev["risk_score"],
                        acoustic_db=ev["acoustic_db"],
                        dominant_freq_hz=ev["dominant_freq_hz"],
                        seismic_rms=ev["seismic_rms"],
                        thermal_targets=ev["thermal_targets"],
                        human_presence_prob=ev["human_presence_prob"],
                        map_x=ev["map_x"],
                        map_y=ev["map_y"],
                        status=status,
                        assigned_unit=unit,
                        ai_rationale=ev["ai_rationale"],
                        detected_at=now - timedelta(hours=offset_h),
                    )
                )
            db.commit()

        if db.query(models.HabitatAnalysis).count() == 0:
            for key, region, sector, t1_lbl, t2_lbl, area in [
                ("riparian_loss", "North Riparian Logging Front", "North Riparian Corridor", "2024-Q1", "2026-Q4", 1450.0),
                ("buffer_regrowth", "South Buffer Restoration Zone", "South Buffer Perimeter", "2024-Q1", "2026-Q4", 980.0),
            ]:
                p1, p2 = sat_pairs[key]
                res = analyze_habitat_change(
                    p1.read_bytes(),
                    p2.read_bytes(),
                    region_name=region,
                    sector=sector,
                    t1_label=t1_lbl,
                    t2_label=t2_lbl,
                    area_hectares=area,
                    use_gemini=False,
                )
                db.add(models.HabitatAnalysis(**res))
            db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _seed_database()
    yield


app = FastAPI(
    title="WildGuard AI — Biodiversity & Wildlife Monitoring",
    description="AI camera-trap species classification, anti-poaching sensor fusion, and satellite habitat change analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health & Overview ──────────────────────────────────────────────────────────

@app.get("/api/health")
def health() -> Dict[str, Any]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_ready = bool(key and "your_gemini_api_key" not in key)
    return {
        "status": "ok",
        "service": "WildGuard AI",
        "vision_mode": "Gemini Vision + OpenCV" if gemini_ready else "OpenCV BioVision (Local AI)",
        "gemini_configured": gemini_ready,
    }


@app.get("/api/overview")
def get_overview(db: Session = Depends(get_db)) -> Dict[str, Any]:
    sightings = db.query(models.Sighting).order_by(models.Sighting.observed_at.desc()).all()
    sensors = db.query(models.SensorNode).all()
    alerts = db.query(models.PoachingAlert).order_by(models.PoachingAlert.detected_at.desc()).all()
    habitats = db.query(models.HabitatAnalysis).order_by(models.HabitatAnalysis.created_at.desc()).all()

    species_counts = Counter()
    endangered_count = 0
    for s in sightings:
        species_counts[s.species_common] += max(1, s.individual_count)
        if "endangered" in s.iucn_status.lower() or "vulnerable" in s.iucn_status.lower():
            endangered_count += 1

    total_individuals = sum(species_counts.values())
    shannon_h = 0.0
    if total_individuals > 0:
        for cnt in species_counts.values():
            p = cnt / float(total_individuals)
            shannon_h -= p * math.log(p)

    active_alerts = [a for a in alerts if a.status in {"ACTIVE", "DISPATCHED"}]
    avg_canopy = round(sum(h.canopy_t2_pct for h in habitats) / len(habitats), 1) if habitats else 0.0
    total_deforested = round(sum(h.deforested_hectares for h in habitats), 1)

    return {
        "kpis": {
            "total_sightings": len(sightings),
            "unique_species": len(species_counts),
            "shannon_diversity": round(shannon_h, 2),
            "priority_species_pct": round((endangered_count / len(sightings)) * 100.0, 1) if sightings else 0.0,
            "active_alerts": len(active_alerts),
            "critical_alerts": sum(1 for a in active_alerts if a.severity == "CRITICAL"),
            "online_sensors": sum(1 for n in sensors if n.status != "MAINTENANCE"),
            "total_sensors": len(sensors),
            "avg_canopy_pct": avg_canopy,
            "total_deforested_ha": total_deforested,
        },
        "species_breakdown": [
            {"species": sp, "count": cnt} for sp, cnt in species_counts.most_common(8)
        ],
        "recent_sightings": [
            {
                "id": s.id,
                "camera_id": s.camera_id,
                "sector": s.sector,
                "species_common": s.species_common,
                "iucn_status": s.iucn_status,
                "confidence": s.confidence,
                "lighting_mode": s.lighting_mode,
                "observed_at": s.observed_at.isoformat() if s.observed_at else None,
            }
            for s in sightings[:5]
        ],
        "active_alert_list": [
            {
                "id": a.id,
                "node_code": a.node_code,
                "sector": a.sector,
                "threat_type": a.threat_type,
                "severity": a.severity,
                "risk_score": a.risk_score,
                "status": a.status,
                "map_x": a.map_x,
                "map_y": a.map_y,
                "detected_at": a.detected_at.isoformat() if a.detected_at else None,
            }
            for a in active_alerts
        ],
    }


@app.get("/api/samples")
def list_samples() -> Dict[str, Any]:
    return {
        "camera_traps": [
            {"key": "tiger", "label": "Bengal Tiger (Daylight)", "camera_id": "CAM-N01", "sector": "North Riparian Corridor", "url": "/samples/camtrap_bengal_tiger.png"},
            {"key": "leopard", "label": "Indian Leopard (IR Night)", "camera_id": "CAM-E04", "sector": "East Canopy Highlands", "url": "/samples/camtrap_indian_leopard_ir.png"},
            {"key": "elephant", "label": "Asian Elephant (Meadow)", "camera_id": "CAM-S02", "sector": "West Grassland Basin", "url": "/samples/camtrap_asian_elephant.png"},
        ],
        "satellite_pairs": [
            {
                "key": "riparian_loss",
                "label": "North Riparian Logging Front (2024 vs 2026)",
                "region_name": "North Riparian Logging Front",
                "sector": "North Riparian Corridor",
                "area_hectares": 1450.0,
                "t1_url": "/samples/sat_riparian_t1_2024.png",
                "t2_url": "/samples/sat_riparian_t2_2026.png",
            },
            {
                "key": "buffer_regrowth",
                "label": "South Buffer Reforestation (2024 vs 2026)",
                "region_name": "South Buffer Restoration Zone",
                "sector": "South Buffer Perimeter",
                "area_hectares": 980.0,
                "t1_url": "/samples/sat_buffer_t1_2024.png",
                "t2_url": "/samples/sat_buffer_t2_2026.png",
            },
        ],
        "sensor_presets": [
            {"key": k, **v} for k, v in SENSOR_SCENARIO_PRESETS.items()
        ],
    }


# ── Camera Trap Species Recognition ───────────────────────────────────────────

def _sighting_to_dict(s: models.Sighting) -> Dict[str, Any]:
    return {
        "id": s.id,
        "camera_id": s.camera_id,
        "sector": s.sector,
        "species_common": s.species_common,
        "species_scientific": s.species_scientific,
        "category": s.category,
        "iucn_status": s.iucn_status,
        "confidence": s.confidence,
        "individual_count": s.individual_count,
        "lighting_mode": s.lighting_mode,
        "behavior": s.behavior,
        "bboxes": json.loads(s.bbox_json or "[]"),
        "image_filename": s.image_filename,
        "annotated_image_b64": s.annotated_image_b64,
        "ai_engine": s.ai_engine,
        "notes": s.notes,
        "observed_at": s.observed_at.isoformat() if s.observed_at else None,
    }


@app.get("/api/sightings")
def get_sightings(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    rows = db.query(models.Sighting).order_by(models.Sighting.observed_at.desc()).all()
    return [_sighting_to_dict(r) for r in rows]


@app.post("/api/sightings/analyze")
async def analyze_and_save_sighting(
    file: UploadFile = File(...),
    camera_id: str = Form("CAM-N01"),
    sector: str = Form("North Riparian Corridor"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        res = analyze_camera_trap(
            content,
            filename=file.filename or "upload.jpg",
            camera_id=camera_id,
            sector=sector,
            mime_type=file.content_type or "image/jpeg",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    row = models.Sighting(
        camera_id=res["camera_id"],
        sector=res["sector"],
        species_common=res["species_common"],
        species_scientific=res["species_scientific"],
        category=res["category"],
        iucn_status=res["iucn_status"],
        confidence=res["confidence"],
        individual_count=res["individual_count"],
        lighting_mode=res["lighting_mode"],
        behavior=res["behavior"],
        bbox_json=json.dumps(res["bboxes"]),
        image_filename=file.filename,
        annotated_image_b64=res["annotated_image_b64"],
        ai_engine=res["ai_engine"],
        notes=res["notes"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {**_sighting_to_dict(row), "top_predictions": res["top_predictions"], "image_metrics": res["image_metrics"]}


@app.post("/api/sightings/sample/{sample_key}")
def analyze_sample_sighting(sample_key: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    samples = generate_camera_trap_samples(SAMPLES_DIR)
    if sample_key not in samples:
        raise HTTPException(status_code=404, detail="Unknown sample key")
    path = samples[sample_key]
    meta = {
        "tiger": ("CAM-N01", "North Riparian Corridor"),
        "leopard": ("CAM-E04", "East Canopy Highlands"),
        "elephant": ("CAM-S02", "West Grassland Basin"),
    }[sample_key]
    res = analyze_camera_trap(path.read_bytes(), filename=path.name, camera_id=meta[0], sector=meta[1])
    row = models.Sighting(
        camera_id=res["camera_id"],
        sector=res["sector"],
        species_common=res["species_common"],
        species_scientific=res["species_scientific"],
        category=res["category"],
        iucn_status=res["iucn_status"],
        confidence=res["confidence"],
        individual_count=res["individual_count"],
        lighting_mode=res["lighting_mode"],
        behavior=res["behavior"],
        bbox_json=json.dumps(res["bboxes"]),
        image_filename=path.name,
        annotated_image_b64=res["annotated_image_b64"],
        ai_engine=res["ai_engine"],
        notes=res["notes"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {**_sighting_to_dict(row), "top_predictions": res["top_predictions"], "image_metrics": res["image_metrics"]}


@app.delete("/api/sightings/{sighting_id}")
def delete_sighting(sighting_id: int, db: Session = Depends(get_db)) -> Dict[str, str]:
    row = db.query(models.Sighting).filter(models.Sighting.id == sighting_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Sighting not found")
    db.delete(row)
    db.commit()
    return {"status": "deleted"}


# ── Poaching Detection & Sensor Network ────────────────────────────────────────

@app.get("/api/sensors")
def get_sensors(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    nodes = db.query(models.SensorNode).order_by(models.SensorNode.node_code.asc()).all()
    return [
        {
            "id": n.id,
            "node_code": n.node_code,
            "name": n.name,
            "sensor_type": n.sensor_type,
            "sector": n.sector,
            "lat": n.lat,
            "lon": n.lon,
            "map_x": n.map_x,
            "map_y": n.map_y,
            "battery_pct": n.battery_pct,
            "status": n.status,
            "last_heartbeat": n.last_heartbeat.isoformat() if n.last_heartbeat else None,
        }
        for n in nodes
    ]


@app.get("/api/poaching/alerts")
def get_poaching_alerts(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    alerts = db.query(models.PoachingAlert).order_by(models.PoachingAlert.detected_at.desc()).all()
    return [
        {
            "id": a.id,
            "node_code": a.node_code,
            "sector": a.sector,
            "threat_type": a.threat_type,
            "severity": a.severity,
            "confidence": a.confidence,
            "risk_score": a.risk_score,
            "acoustic_db": a.acoustic_db,
            "dominant_freq_hz": a.dominant_freq_hz,
            "seismic_rms": a.seismic_rms,
            "thermal_targets": a.thermal_targets,
            "human_presence_prob": a.human_presence_prob,
            "map_x": a.map_x,
            "map_y": a.map_y,
            "status": a.status,
            "assigned_unit": a.assigned_unit,
            "ai_rationale": a.ai_rationale,
            "detected_at": a.detected_at.isoformat() if a.detected_at else None,
        }
        for a in alerts
    ]


@app.post("/api/poaching/evaluate")
def evaluate_poaching_event(req: TelemetryEvaluateRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    node = db.query(models.SensorNode).filter(models.SensorNode.node_code == req.node_code).first()
    if not node:
        raise HTTPException(status_code=404, detail=f"Sensor node {req.node_code} not found")

    if req.preset and req.preset in SENSOR_SCENARIO_PRESETS:
        p = SENSOR_SCENARIO_PRESETS[req.preset]
        acoustic_db = req.acoustic_db if req.acoustic_db is not None else p["acoustic_db"]
        dominant_freq_hz = req.dominant_freq_hz if req.dominant_freq_hz is not None else p["dominant_freq_hz"]
        seismic_rms = req.seismic_rms if req.seismic_rms is not None else p["seismic_rms"]
        thermal_targets = req.thermal_targets if req.thermal_targets is not None else p["thermal_targets"]
        human_prob = req.human_presence_prob if req.human_presence_prob is not None else p["human_presence_prob"]
        kurtosis = p["impulse_kurtosis"]
        is_night = p["is_night"]
    else:
        acoustic_db = req.acoustic_db if req.acoustic_db is not None else 75.0
        dominant_freq_hz = req.dominant_freq_hz if req.dominant_freq_hz is not None else 400.0
        seismic_rms = req.seismic_rms if req.seismic_rms is not None else 0.45
        thermal_targets = req.thermal_targets if req.thermal_targets is not None else 1
        human_prob = req.human_presence_prob if req.human_presence_prob is not None else 0.65
        kurtosis = req.impulse_kurtosis or 3.0
        is_night = True if req.is_night is None else req.is_night

    ev = evaluate_sensor_telemetry(
        node_code=node.node_code,
        sector=node.sector,
        acoustic_db=acoustic_db,
        dominant_freq_hz=dominant_freq_hz,
        seismic_rms=seismic_rms,
        thermal_targets=thermal_targets,
        human_presence_prob=human_prob,
        impulse_kurtosis=kurtosis,
        is_night=is_night,
        map_x=node.map_x,
        map_y=node.map_y,
    )

    alert_status = "ACTIVE" if ev["severity"] in {"CRITICAL", "HIGH", "MEDIUM"} else "RESOLVED"
    node.status = "ALERT" if alert_status == "ACTIVE" else "ONLINE"
    node.last_heartbeat = datetime.now(timezone.utc)

    alert = models.PoachingAlert(
        node_code=ev["node_code"],
        sector=ev["sector"],
        threat_type=ev["threat_type"],
        severity=ev["severity"],
        confidence=ev["confidence"],
        risk_score=ev["risk_score"],
        acoustic_db=ev["acoustic_db"],
        dominant_freq_hz=ev["dominant_freq_hz"],
        seismic_rms=ev["seismic_rms"],
        thermal_targets=ev["thermal_targets"],
        human_presence_prob=ev["human_presence_prob"],
        map_x=ev["map_x"],
        map_y=ev["map_y"],
        status=alert_status,
        assigned_unit="Unassigned" if alert_status == "ACTIVE" else "Auto-Cleared",
        ai_rationale=ev["ai_rationale"],
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)

    return {
        "alert_id": alert.id,
        "status": alert.status,
        "detected_at": alert.detected_at.isoformat() if alert.detected_at else None,
        **ev,
    }


@app.patch("/api/poaching/alerts/{alert_id}")
def update_poaching_alert(alert_id: int, req: AlertUpdateRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    alert = db.query(models.PoachingAlert).filter(models.PoachingAlert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")

    alert.status = req.status
    if req.assigned_unit is not None:
        alert.assigned_unit = req.assigned_unit
    elif req.status == "DISPATCHED" and alert.assigned_unit == "Unassigned":
        alert.assigned_unit = "Rapid Response Ranger Unit"

    node = db.query(models.SensorNode).filter(models.SensorNode.node_code == alert.node_code).first()
    if node:
        still_active = (
            db.query(models.PoachingAlert)
            .filter(
                models.PoachingAlert.node_code == alert.node_code,
                models.PoachingAlert.id != alert.id,
                models.PoachingAlert.status.in_(["ACTIVE", "DISPATCHED"]),
            )
            .count()
        )
        node.status = "ALERT" if (req.status in {"ACTIVE", "DISPATCHED"} or still_active > 0) else "ONLINE"

    db.commit()
    db.refresh(alert)
    return {
        "id": alert.id,
        "status": alert.status,
        "assigned_unit": alert.assigned_unit,
    }


# ── Satellite Habitat Change Analysis ─────────────────────────────────────────

def _habitat_to_dict(h: models.HabitatAnalysis) -> Dict[str, Any]:
    return {
        "id": h.id,
        "region_name": h.region_name,
        "sector": h.sector,
        "t1_label": h.t1_label,
        "t2_label": h.t2_label,
        "area_hectares": h.area_hectares,
        "canopy_t1_pct": h.canopy_t1_pct,
        "canopy_t2_pct": h.canopy_t2_pct,
        "net_change_pct": h.net_change_pct,
        "deforested_hectares": h.deforested_hectares,
        "regrowth_hectares": h.regrowth_hectares,
        "fragmentation_index": h.fragmentation_index,
        "water_change_pct": h.water_change_pct,
        "risk_level": h.risk_level,
        "affected_species": h.affected_species,
        "ai_summary": h.ai_summary,
        "t1_b64": h.t1_b64,
        "t2_b64": h.t2_b64,
        "change_map_b64": h.change_map_b64,
        "veg_heatmap_b64": h.veg_heatmap_b64,
        "created_at": h.created_at.isoformat() if h.created_at else None,
    }


@app.get("/api/habitat/analyses")
def get_habitat_analyses(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    rows = db.query(models.HabitatAnalysis).order_by(models.HabitatAnalysis.created_at.desc()).all()
    return [_habitat_to_dict(r) for r in rows]


@app.post("/api/habitat/analyze")
async def run_habitat_analysis(
    t1_file: UploadFile = File(...),
    t2_file: UploadFile = File(...),
    region_name: str = Form("Custom Conservation Parcel"),
    sector: str = Form("North Riparian Corridor"),
    t1_label: str = Form("2024-Q1"),
    t2_label: str = Form("2026-Q4"),
    area_hectares: float = Form(1200.0),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    b1 = await t1_file.read()
    b2 = await t2_file.read()
    if not b1 or not b2:
        raise HTTPException(status_code=400, detail="Both T1 and T2 satellite images are required.")
    try:
        res = analyze_habitat_change(
            b1,
            b2,
            region_name=region_name,
            sector=sector,
            t1_label=t1_label,
            t2_label=t2_label,
            area_hectares=max(10.0, area_hectares),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    row = models.HabitatAnalysis(**res)
    db.add(row)
    db.commit()
    db.refresh(row)
    return _habitat_to_dict(row)


@app.post("/api/habitat/sample/{pair_key}")
def run_sample_habitat_analysis(pair_key: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    pairs = generate_satellite_samples(SAMPLES_DIR)
    if pair_key not in pairs:
        raise HTTPException(status_code=404, detail="Unknown satellite pair key")
    p1, p2 = pairs[pair_key]
    meta = {
        "riparian_loss": ("North Riparian Logging Front", "North Riparian Corridor", 1450.0),
        "buffer_regrowth": ("South Buffer Restoration Zone", "South Buffer Perimeter", 980.0),
    }[pair_key]
    res = analyze_habitat_change(
        p1.read_bytes(),
        p2.read_bytes(),
        region_name=meta[0],
        sector=meta[1],
        t1_label="2024-Q1",
        t2_label="2026-Q4",
        area_hectares=meta[2],
    )
    row = models.HabitatAnalysis(**res)
    db.add(row)
    db.commit()
    db.refresh(row)
    return _habitat_to_dict(row)


@app.delete("/api/habitat/{analysis_id}")
def delete_habitat_analysis(analysis_id: int, db: Session = Depends(get_db)) -> Dict[str, str]:
    row = db.query(models.HabitatAnalysis).filter(models.HabitatAnalysis.id == analysis_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Habitat analysis not found")
    db.delete(row)
    db.commit()
    return {"status": "deleted"}


# ── Static Assets ──────────────────────────────────────────────────────────────

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "WildGuard AI API running. Frontend not found."}
