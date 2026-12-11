from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from backend.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class Sighting(Base):
    """Camera trap wildlife detection and species classification record."""
    __tablename__ = "sightings"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(String(64), nullable=False, index=True)
    sector = Column(String(64), nullable=False)
    species_common = Column(String(120), nullable=False, index=True)
    species_scientific = Column(String(140), nullable=False)
    category = Column(String(64), nullable=False)
    iucn_status = Column(String(32), nullable=False)
    confidence = Column(Float, nullable=False)
    individual_count = Column(Integer, default=1)
    lighting_mode = Column(String(32), default="Daylight")
    behavior = Column(String(120), default="Foraging / Transit")
    bbox_json = Column(Text, default="[]")
    image_filename = Column(String(255), nullable=True)
    annotated_image_b64 = Column(Text, nullable=True)
    ai_engine = Column(String(64), default="OpenCV-BioVision")
    notes = Column(Text, default="")
    lat = Column(Float, default=12.345)
    lon = Column(Float, default=76.543)
    observed_at = Column(DateTime, default=utc_now, index=True)


class SensorNode(Base):
    """AI-enabled anti-poaching field sensor node (acoustic, seismic, thermal, camera)."""
    __tablename__ = "sensor_nodes"

    id = Column(Integer, primary_key=True, index=True)
    node_code = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(120), nullable=False)
    sensor_type = Column(String(48), nullable=False)  # Acoustic, Seismic, Thermal, Hybrid
    sector = Column(String(64), nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    map_x = Column(Float, nullable=False)  # 0..100 normalized reserve map coordinates
    map_y = Column(Float, nullable=False)
    battery_pct = Column(Integer, default=94)
    status = Column(String(32), default="ONLINE")  # ONLINE, ALERT, MAINTENANCE
    last_heartbeat = Column(DateTime, default=utc_now)


class PoachingAlert(Base):
    """Detected poaching or perimeter intrusion threat from AI sensor fusion."""
    __tablename__ = "poaching_alerts"

    id = Column(Integer, primary_key=True, index=True)
    node_code = Column(String(32), nullable=False, index=True)
    sector = Column(String(64), nullable=False)
    threat_type = Column(String(96), nullable=False)
    severity = Column(String(24), nullable=False, index=True)  # CRITICAL, HIGH, MEDIUM, LOW
    confidence = Column(Float, nullable=False)
    risk_score = Column(Float, nullable=False)
    acoustic_db = Column(Float, default=0.0)
    dominant_freq_hz = Column(Float, default=0.0)
    seismic_rms = Column(Float, default=0.0)
    thermal_targets = Column(Integer, default=0)
    human_presence_prob = Column(Float, default=0.0)
    map_x = Column(Float, default=50.0)
    map_y = Column(Float, default=50.0)
    status = Column(String(32), default="ACTIVE")  # ACTIVE, DISPATCHED, RESOLVED, FALSE_ALARM
    assigned_unit = Column(String(64), default="Unassigned")
    ai_rationale = Column(Text, default="")
    detected_at = Column(DateTime, default=utc_now, index=True)


class HabitatAnalysis(Base):
    """Multi-temporal satellite habitat change analysis record."""
    __tablename__ = "habitat_analyses"

    id = Column(Integer, primary_key=True, index=True)
    region_name = Column(String(120), nullable=False)
    sector = Column(String(64), nullable=False)
    t1_label = Column(String(64), default="2024-Q1")
    t2_label = Column(String(64), default="2026-Q4")
    area_hectares = Column(Float, default=1200.0)
    canopy_t1_pct = Column(Float, nullable=False)
    canopy_t2_pct = Column(Float, nullable=False)
    net_change_pct = Column(Float, nullable=False)
    deforested_hectares = Column(Float, nullable=False)
    regrowth_hectares = Column(Float, nullable=False)
    fragmentation_index = Column(Float, nullable=False)
    water_change_pct = Column(Float, default=0.0)
    risk_level = Column(String(32), nullable=False)  # SEVERE, MODERATE, STABLE, IMPROVING
    affected_species = Column(Text, default="")
    ai_summary = Column(Text, default="")
    t1_b64 = Column(Text, nullable=True)
    t2_b64 = Column(Text, nullable=True)
    change_map_b64 = Column(Text, nullable=True)
    veg_heatmap_b64 = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now, index=True)
