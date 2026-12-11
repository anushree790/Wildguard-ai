import math
import random
from typing import Any, Dict, List


SENSOR_SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "gunshot": {
        "label": "High-Caliber Gunshot Impulse",
        "acoustic_db": 116.4,
        "dominant_freq_hz": 1840.0,
        "impulse_kurtosis": 14.2,
        "seismic_rms": 0.42,
        "thermal_targets": 2,
        "human_presence_prob": 0.94,
        "is_night": True,
    },
    "chainsaw": {
        "label": "Illegal Logging / Chainsaw Harmonic",
        "acoustic_db": 103.8,
        "dominant_freq_hz": 410.0,
        "impulse_kurtosis": 4.1,
        "seismic_rms": 0.65,
        "thermal_targets": 3,
        "human_presence_prob": 0.89,
        "is_night": False,
    },
    "vehicle": {
        "label": "Unauthorized Off-Road Night Vehicle",
        "acoustic_db": 84.5,
        "dominant_freq_hz": 98.0,
        "impulse_kurtosis": 2.4,
        "seismic_rms": 1.38,
        "thermal_targets": 2,
        "human_presence_prob": 0.86,
        "is_night": True,
    },
    "foot_patrol": {
        "label": "Armed Foot Intrusion (Thermal + Seismic)",
        "acoustic_db": 58.2,
        "dominant_freq_hz": 320.0,
        "impulse_kurtosis": 3.5,
        "seismic_rms": 0.78,
        "thermal_targets": 3,
        "human_presence_prob": 0.91,
        "is_night": True,
    },
    "wildlife_benign": {
        "label": "Elephant Herd / Wind Gust (Benign)",
        "acoustic_db": 69.0,
        "dominant_freq_hz": 42.0,
        "impulse_kurtosis": 1.9,
        "seismic_rms": 1.15,
        "thermal_targets": 5,
        "human_presence_prob": 0.09,
        "is_night": True,
    },
}


def evaluate_sensor_telemetry(
    node_code: str,
    sector: str,
    acoustic_db: float,
    dominant_freq_hz: float,
    seismic_rms: float,
    thermal_targets: int,
    human_presence_prob: float,
    impulse_kurtosis: float = 3.0,
    is_night: bool = True,
    map_x: float = 50.0,
    map_y: float = 50.0,
) -> Dict[str, Any]:
    """
    Fuse multi-modal acoustic, seismic, and thermal edge-AI readings into a
    poaching threat classification, risk score (0..100), and ranger dispatch rationale.
    """
    # Feature scoring
    gunshot_score = 0.0
    if acoustic_db >= 102.0 and 900.0 <= dominant_freq_hz <= 4500.0:
        gunshot_score += 0.52
    if impulse_kurtosis >= 8.0:
        gunshot_score += 0.36
    if human_presence_prob >= 0.65:
        gunshot_score += 0.12

    chainsaw_score = 0.0
    if 90.0 <= acoustic_db <= 112.0 and 220.0 <= dominant_freq_hz <= 750.0:
        chainsaw_score += 0.56
    if 2.5 <= impulse_kurtosis <= 6.5 and seismic_rms >= 0.35:
        chainsaw_score += 0.24
    if human_presence_prob >= 0.55:
        chainsaw_score += 0.16

    vehicle_score = 0.0
    if seismic_rms >= 0.95 and 55.0 <= dominant_freq_hz <= 190.0 and acoustic_db >= 72.0:
        vehicle_score += 0.58
    if human_presence_prob >= 0.50:
        vehicle_score += 0.28

    intrusion_score = 0.0
    if thermal_targets >= 1 and human_presence_prob >= 0.70:
        intrusion_score += 0.55
    if seismic_rms >= 0.45 and is_night:
        intrusion_score += 0.30

    benign_score = 0.0
    if human_presence_prob < 0.30 and acoustic_db < 82.0 and impulse_kurtosis < 5.0:
        benign_score += 0.78
    if dominant_freq_hz < 60.0 and human_presence_prob < 0.25:
        benign_score += 0.20

    scores = {
        "Gunshot Acoustic Signature": gunshot_score,
        "Chainsaw / Illegal Logging": chainsaw_score,
        "Unauthorized Night Vehicle": vehicle_score,
        "Armed Intrusion (Thermal/Seismic)": intrusion_score,
        "Benign Wildlife / Environmental": benign_score,
    }

    threat_type = max(scores, key=lambda k: scores[k])
    raw_conf = min(0.98, max(0.54, scores[threat_type]))

    night_mult = 1.18 if is_night else 1.0
    if threat_type == "Benign Wildlife / Environmental":
        risk_score = round(min(28.0, human_presence_prob * 40.0 + max(0.0, acoustic_db - 65.0) * 0.4), 1)
    else:
        base_risk = (
            min(40.0, max(0.0, acoustic_db - 45.0) * 0.52)
            + min(25.0, seismic_rms * 16.0)
            + human_presence_prob * 32.0
            + min(12.0, thermal_targets * 3.0)
        )
        risk_score = round(min(99.4, base_risk * night_mult), 1)

    if risk_score >= 82.0:
        severity = "CRITICAL"
    elif risk_score >= 62.0:
        severity = "HIGH"
    elif risk_score >= 35.0:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    rationale_parts: List[str] = []
    if acoustic_db >= 95:
        rationale_parts.append(f"Acoustic impulse spike at {acoustic_db:.1f} dB ({dominant_freq_hz:.0f} Hz)")
    else:
        rationale_parts.append(f"Ambient/low-band acoustic {acoustic_db:.1f} dB ({dominant_freq_hz:.0f} Hz)")

    if seismic_rms >= 0.7:
        rationale_parts.append(f"elevated ground vibration ({seismic_rms:.2f} mm/s RMS)")
    if thermal_targets > 0:
        rationale_parts.append(f"{thermal_targets} thermal silhouette(s) ({int(human_presence_prob * 100)}% human confidence)")
    if is_night and severity in {"CRITICAL", "HIGH"}:
        rationale_parts.append("curfew-hour escalation applied")

    ai_rationale = "; ".join(rationale_parts) + "."

    # Generate synthetic 64-point waveform + 16-band spectrum for live telemetry chart
    waveform = _synthesize_waveform(threat_type, acoustic_db, dominant_freq_hz, impulse_kurtosis)
    spectrum = _synthesize_spectrum(dominant_freq_hz, acoustic_db, threat_type)

    return {
        "node_code": node_code,
        "sector": sector,
        "threat_type": threat_type,
        "severity": severity,
        "confidence": round(raw_conf, 3),
        "risk_score": risk_score,
        "acoustic_db": round(acoustic_db, 1),
        "dominant_freq_hz": round(dominant_freq_hz, 1),
        "seismic_rms": round(seismic_rms, 2),
        "thermal_targets": int(thermal_targets),
        "human_presence_prob": round(human_presence_prob, 2),
        "map_x": map_x,
        "map_y": map_y,
        "ai_rationale": ai_rationale,
        "waveform": waveform,
        "spectrum": spectrum,
    }


def _synthesize_waveform(threat_type: str, db: float, freq_hz: float, kurtosis: float) -> List[float]:
    amp = min(1.0, max(0.15, (db - 35.0) / 85.0))
    pts: List[float] = []
    for i in range(64):
        t = i / 63.0
        if "Gunshot" in threat_type:
            env = math.exp(-abs(t - 0.25) * 14.0) if t >= 0.2 else 0.08
            val = amp * env * math.sin(i * 1.9) + random.uniform(-0.04, 0.04)
        elif "Chainsaw" in threat_type:
            val = amp * (0.65 * math.sin(i * 1.1) + 0.35 * math.sin(i * 2.2)) + random.uniform(-0.06, 0.06)
        elif "Vehicle" in threat_type:
            val = amp * (0.75 * math.sin(i * 0.35) + 0.25 * math.cos(i * 0.7)) + random.uniform(-0.05, 0.05)
        else:
            val = amp * 0.4 * math.sin(i * (freq_hz / 400.0)) + random.uniform(-0.08, 0.08)
        pts.append(round(max(-1.0, min(1.0, val)), 3))
    return pts


def _synthesize_spectrum(dominant_freq_hz: float, db: float, threat_type: str) -> List[Dict[str, Any]]:
    bands = [50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 3000, 4500, 6000]
    scale = min(1.0, max(0.2, (db - 30.0) / 90.0))
    out = []
    for b in bands:
        dist = abs(math.log2(max(1.0, b)) - math.log2(max(1.0, dominant_freq_hz)))
        energy = scale * math.exp(-(dist ** 2) / 1.4) + random.uniform(0.03, 0.12)
        if "Gunshot" in threat_type and b >= 1000:
            energy += 0.15 * scale
        out.append({"freq_hz": b, "energy": round(min(1.0, energy), 3)})
    return out
