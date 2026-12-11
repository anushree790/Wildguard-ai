from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import (
    AlertUpdateRequest,
    TelemetryEvaluateRequest,
    _seed_database,
    delete_habitat_analysis,
    delete_sighting,
    evaluate_poaching_event,
    get_habitat_analyses,
    get_overview,
    get_poaching_alerts,
    get_sensors,
    get_sightings,
    health,
    list_samples,
    run_sample_habitat_analysis,
    analyze_sample_sighting,
    update_poaching_alert,
)
from backend.database import SessionLocal
from backend.services.habitat_ai import analyze_habitat_change
from backend.services.species_ai import analyze_camera_trap


def run_checks() -> None:
    _seed_database()
    db = SessionLocal()
    try:
        h = health()
        assert h["status"] == "ok"

        ov = get_overview(db=db)
        assert ov["kpis"]["total_sightings"] >= 3
        assert ov["kpis"]["total_sensors"] == 6

        samples = list_samples()
        assert len(samples["camera_traps"]) == 3
        assert len(samples["satellite_pairs"]) == 2
        assert len(samples["sensor_presets"]) == 5

        # Camera trap sample + upload analysis
        s_res = analyze_sample_sighting("leopard", db=db)
        assert s_res["lighting_mode"] == "Infrared Night-Vision"
        delete_sighting(s_res["id"], db=db)

        cam_bytes = (ROOT / "backend/samples/camtrap_bengal_tiger.png").read_bytes()
        sp = analyze_camera_trap(cam_bytes, filename="camtrap_bengal_tiger.png", use_gemini=False)
        assert sp["species_common"] == "Bengal Tiger"

        # Poaching evaluation + dispatch
        ev = evaluate_poaching_event(TelemetryEvaluateRequest(node_code="SEN-A01", preset="gunshot"), db=db)
        assert ev["severity"] == "CRITICAL"
        assert len(ev["waveform"]) == 64
        update_poaching_alert(ev["alert_id"], AlertUpdateRequest(status="RESOLVED", assigned_unit="Test Unit"), db=db)

        # Satellite habitat analysis
        h_res = run_sample_habitat_analysis("riparian_loss", db=db)
        assert h_res["deforested_hectares"] > 0
        delete_habitat_analysis(h_res["id"], db=db)

        t1 = (ROOT / "backend/samples/sat_buffer_t1_2024.png").read_bytes()
        t2 = (ROOT / "backend/samples/sat_buffer_t2_2026.png").read_bytes()
        hab = analyze_habitat_change(t1, t2, area_hectares=980.0, use_gemini=False)
        assert hab["regrowth_hectares"] > 0

        assert len(get_sightings(db=db)) >= 3
        assert len(get_sensors(db=db)) == 6
        assert len(get_poaching_alerts(db=db)) >= 3
        assert len(get_habitat_analyses(db=db)) >= 2
        print("ALL_VERIFIED_OK")
    finally:
        db.close()


if __name__ == "__main__":
    run_checks()
