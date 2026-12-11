import base64
import logging
import os
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _encode_png_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Failed to encode satellite output image")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _compute_indices(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Excess Green (ExG), VARI vegetation proxy, and water mask from RGB satellite imagery."""
    f = img_bgr.astype(np.float32) / 255.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]

    # Excess Green Index (ExG) normalized ~ [-1, 2]
    exg = 2.0 * g - r - b
    # Visible Atmospherically Resistant Index (VARI)
    denom = g + r - b
    denom = np.where(np.abs(denom) < 0.05, 0.05, denom)
    vari = np.clip((g - r) / denom, -1.0, 1.0)

    # Combined vegetation health score
    veg_score = 0.65 * exg + 0.35 * vari
    water_mask = (b > r + 0.04) & (b >= g - 0.02) & ((r + g + b) < 1.85)
    canopy_mask = (veg_score > 0.08) & (~water_mask)
    return veg_score, canopy_mask, water_mask


def _compute_fragmentation_index(canopy_mask: np.ndarray) -> float:
    """Measure canopy fragmentation (0 = intact contiguous forest, 1 = severely fragmented)."""
    mask_u8 = (canopy_mask.astype(np.uint8)) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    # Ignore background (label 0) and tiny 1-3px noise
    meaningful_patches = 0
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= 25:
            meaningful_patches += 1

    canopy_ratio = float(np.mean(canopy_mask))
    if canopy_ratio < 0.02:
        return 0.98

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_perim = sum(cv2.arcLength(c, True) for c in contours)
    total_area = max(1.0, float(np.sum(canopy_mask)))
    edge_density = total_perim / (total_area ** 0.5 * 8.0)

    patch_factor = min(1.0, meaningful_patches / 35.0)
    frag = 0.55 * min(1.0, edge_density / 6.0) + 0.45 * patch_factor
    return round(max(0.05, min(0.99, frag)), 3)


def _try_gemini_habitat_summary(
    region_name: str,
    sector: str,
    canopy_t1: float,
    canopy_t2: float,
    deforested_ha: float,
    regrowth_ha: float,
    frag_idx: float,
) -> Optional[str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or "your_gemini_api_key" in api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=6000))
        prompt = (
            f"As a conservation GIS ecologist, write a crisp 2-3 sentence habitat impact assessment for "
            f"{region_name} ({sector}). Canopy changed from {canopy_t1:.1f}% to {canopy_t2:.1f}% "
            f"({deforested_ha:.1f} ha cleared, {regrowth_ha:.1f} ha regrowth, fragmentation index {frag_idx:.2f}). "
            f"Mention wildlife corridor risk and one concrete mitigation step."
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        text = (resp.text or "").strip()
        if text:
            return text
    except Exception as exc:
        logger.warning("Gemini habitat summary fallback: %s", exc)
    return None


def analyze_habitat_change(
    t1_bytes: bytes,
    t2_bytes: bytes,
    region_name: str = "Core Reserve Sector",
    sector: str = "North Riparian Corridor",
    t1_label: str = "2024-Q1",
    t2_label: str = "2026-Q4",
    area_hectares: float = 1200.0,
    use_gemini: bool = True,
) -> Dict[str, Any]:
    """Perform multi-temporal satellite habitat change detection between T1 and T2 imagery."""
    img1 = cv2.imdecode(np.frombuffer(t1_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    img2 = cv2.imdecode(np.frombuffer(t2_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img1 is None or img2 is None:
        raise ValueError("Both T1 (Before) and T2 (After) must be valid satellite/aerial images.")

    target_w, target_h = 640, 480
    img1 = cv2.resize(img1, (target_w, target_h), interpolation=cv2.INTER_AREA)
    img2 = cv2.resize(img2, (target_w, target_h), interpolation=cv2.INTER_AREA)

    veg1, canopy1, water1 = _compute_indices(img1)
    veg2, canopy2, water2 = _compute_indices(img2)

    canopy_t1_pct = round(float(np.mean(canopy1)) * 100.0, 2)
    canopy_t2_pct = round(float(np.mean(canopy2)) * 100.0, 2)
    net_change_pct = round(canopy_t2_pct - canopy_t1_pct, 2)

    delta_veg = veg2 - veg1
    loss_mask = canopy1 & (~canopy2) & (delta_veg < -0.06)
    degrade_mask = canopy1 & canopy2 & (delta_veg < -0.14)
    gain_mask = (~canopy1) & canopy2 & (delta_veg > 0.06)

    loss_ratio = float(np.mean(loss_mask))
    gain_ratio = float(np.mean(gain_mask))
    deforested_hectares = round(loss_ratio * area_hectares, 1)
    regrowth_hectares = round(gain_ratio * area_hectares, 1)

    water1_pct = float(np.mean(water1)) * 100.0
    water2_pct = float(np.mean(water2)) * 100.0
    water_change_pct = round(water2_pct - water1_pct, 2)

    frag_idx = _compute_fragmentation_index(canopy2)

    if net_change_pct <= -10.0 or deforested_hectares >= area_hectares * 0.12:
        risk_level = "SEVERE"
    elif net_change_pct <= -3.5 or frag_idx >= 0.62:
        risk_level = "MODERATE"
    elif net_change_pct >= 2.5:
        risk_level = "IMPROVING"
    else:
        risk_level = "STABLE"

    # Build change overlay map on top of T2
    overlay = img2.copy()
    color_mask = np.zeros_like(overlay)
    color_mask[loss_mask] = (48, 52, 235)      # Crimson loss (BGR)
    color_mask[degrade_mask] = (30, 175, 245)  # Amber degradation (BGR)
    color_mask[gain_mask] = (110, 215, 55)     # Emerald regrowth (BGR)

    active = loss_mask | degrade_mask | gain_mask
    blended = overlay.copy()
    blended[active] = cv2.addWeighted(overlay, 0.35, color_mask, 0.65, 0)[active]

    # Add legend banner to change map
    cv2.rectangle(blended, (8, 8), (375, 36), (14, 20, 18), -1)
    cv2.putText(
        blended,
        "RED: Canopy Loss | AMBER: Stress | GREEN: Regrowth",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (225, 245, 235),
        1,
        cv2.LINE_AA,
    )

    # Build Vegetation Health Heatmap (ExG/VARI mapped to Viridis/Turbo)
    norm_veg = np.clip((veg2 + 0.35) / 0.95, 0.0, 1.0)
    veg_u8 = (norm_veg * 255).astype(np.uint8)
    veg_heatmap = cv2.applyColorMap(veg_u8, cv2.COLORMAP_VIRIDIS)
    cv2.rectangle(veg_heatmap, (8, 8), (285, 36), (14, 20, 18), -1)
    cv2.putText(
        veg_heatmap,
        f"T2 Vegetation Index ({t2_label})",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 245, 235),
        1,
        cv2.LINE_AA,
    )

    affected_species = _infer_affected_species(sector, risk_level)
    ai_summary = (
        _try_gemini_habitat_summary(
            region_name, sector, canopy_t1_pct, canopy_t2_pct, deforested_hectares, regrowth_hectares, frag_idx
        )
        if use_gemini
        else None
    )
    if not ai_summary:
        ai_summary = _build_deterministic_summary(
            region_name,
            canopy_t1_pct,
            canopy_t2_pct,
            deforested_hectares,
            regrowth_hectares,
            frag_idx,
            risk_level,
            water_change_pct,
        )

    return {
        "region_name": region_name,
        "sector": sector,
        "t1_label": t1_label,
        "t2_label": t2_label,
        "area_hectares": area_hectares,
        "canopy_t1_pct": canopy_t1_pct,
        "canopy_t2_pct": canopy_t2_pct,
        "net_change_pct": net_change_pct,
        "deforested_hectares": deforested_hectares,
        "regrowth_hectares": regrowth_hectares,
        "fragmentation_index": frag_idx,
        "water_change_pct": water_change_pct,
        "risk_level": risk_level,
        "affected_species": affected_species,
        "ai_summary": ai_summary,
        "t1_b64": _encode_png_b64(img1),
        "t2_b64": _encode_png_b64(img2),
        "change_map_b64": _encode_png_b64(blended),
        "veg_heatmap_b64": _encode_png_b64(veg_heatmap),
    }


def _infer_affected_species(sector: str, risk_level: str) -> str:
    s = sector.lower()
    if "riparian" in s or "river" in s or "north" in s:
        base = "Bengal Tiger, Asian Elephant, Smooth-coated Otter"
    elif "east" in s or "highland" in s or "canopy" in s:
        base = "Great Hornbill, Indian Leopard, Nilgiri Langur"
    elif "south" in s or "buffer" in s:
        base = "Sloth Bear, Indian Pangolin, Spotted Deer"
    else:
        base = "Asian Elephant, Indian Gaur, Indian Leopard"
    if risk_level == "SEVERE":
        return f"{base} (Corridor Pinch-Point Alert)"
    return base


def _build_deterministic_summary(
    region_name: str,
    c1: float,
    c2: float,
    loss_ha: float,
    gain_ha: float,
    frag: float,
    risk: str,
    water_chg: float,
) -> str:
    delta = c2 - c1
    direction = "declined" if delta < 0 else "expanded"
    action = (
        "Immediate anti-encroachment drone sweep and corridor buffer restoration recommended."
        if risk in {"SEVERE", "MODERATE"}
        else "Maintain routine quarterly satellite audits and native sapling monitoring."
    )
    return (
        f"In {region_name}, dense canopy {direction} from {c1:.1f}% to {c2:.1f}% "
        f"({loss_ha:.1f} ha cleared vs. {gain_ha:.1f} ha natural regrowth; water surface shift {water_chg:+.1f}%). "
        f"Fragmentation index stands at {frag:.2f} ({risk} habitat pressure). {action}"
    )
