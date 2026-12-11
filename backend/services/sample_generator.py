from pathlib import Path
from typing import Dict, Tuple
import cv2
import numpy as np


def _draw_forest_backdrop(w: int, h: int, night: bool = False, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if night:
        base = np.array([28, 32, 30], dtype=np.uint8)
        img[:] = base
        # Soft moonlight / IR spotlight gradient
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt(((xx - w * 0.52) / (w * 0.55)) ** 2 + ((yy - h * 0.55) / (h * 0.55)) ** 2)
        glow = np.clip(1.0 - dist, 0.0, 1.0) * 52
        for c in range(3):
            img[:, :, c] = np.clip(img[:, :, c].astype(np.float32) + glow, 0, 255).astype(np.uint8)
    else:
        # Sky/canopy gradient + forest floor
        for y in range(h):
            t = y / float(h)
            if t < 0.62:
                img[y, :] = (int(28 + 20 * t), int(68 + 40 * t), int(30 + 18 * t))
            else:
                img[y, :] = (int(26 + 15 * (1 - t)), int(56 + 22 * (1 - t)), int(44 + 20 * (1 - t)))

    # Vertical tree trunks
    for _ in range(12):
        tx = int(rng.integers(20, w - 20))
        tw = int(rng.integers(10, 28))
        col = (34, 38, 36) if night else (25, 42, 48)
        cv2.rectangle(img, (tx, 0), (tx + tw, int(h * 0.72)), col, -1)

    # Foliage texture blobs
    for _ in range(45):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, int(h * 0.78)))
        rx = int(rng.integers(24, 65))
        ry = int(rng.integers(18, 45))
        if night:
            v = int(rng.integers(30, 58))
            col = (v, v + 2, v)
        else:
            col = (
                int(rng.integers(18, 45)),
                int(rng.integers(68, 128)),
                int(rng.integers(20, 52)),
            )
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, col, -1)

    noise = rng.normal(0, 6 if not night else 8, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if night:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return img


def generate_camera_trap_samples(samples_dir: Path) -> Dict[str, Path]:
    """Generate realistic synthetic camera-trap test images for instant demo and upload testing."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Path] = {}

    # 1. Bengal Tiger (Daylight)
    tiger_path = samples_dir / "camtrap_bengal_tiger.png"
    if not tiger_path.exists():
        img = _draw_forest_backdrop(720, 480, night=False, seed=11)
        # Body, head, legs, tail (amber/orange with dark stripes)
        cv2.ellipse(img, (355, 285), (125, 58), -4, 0, 360, (32, 128, 232), -1)
        cv2.circle(img, (480, 248), 40, (35, 134, 238), -1)
        cv2.ellipse(img, (458, 212), (11, 14), 0, 0, 360, (35, 134, 238), -1)
        cv2.ellipse(img, (496, 212), (11, 14), 0, 0, 360, (35, 134, 238), -1)
        for lx in [265, 305, 405, 445]:
            cv2.rectangle(img, (lx, 315), (lx + 22, 412), (28, 114, 212), -1)
        cv2.polylines(img, [np.array([[235, 275], [175, 255], [148, 295]])], False, (30, 120, 220), 12)
        # Stripes
        for sx in range(255, 455, 20):
            cv2.line(img, (sx, 240), (sx - 8, 335), (18, 24, 34), 6)
        cv2.ellipse(img, (355, 315), (72, 22), 0, 0, 360, (220, 235, 245), -1)
        cv2.circle(img, (494, 240), 5, (20, 20, 20), -1)
        cv2.putText(img, "CAM-N01 | 2026-12-10 07:42:18", (16, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (225, 245, 225), 1, cv2.LINE_AA)
        cv2.imwrite(str(tiger_path), img)
    files["tiger"] = tiger_path

    # 2. Indian Leopard (IR Night-Vision)
    leopard_path = samples_dir / "camtrap_indian_leopard_ir.png"
    if not leopard_path.exists():
        img = _draw_forest_backdrop(720, 480, night=True, seed=29)
        cv2.ellipse(img, (340, 295), (105, 46), 5, 0, 360, (175, 182, 178), -1)
        cv2.circle(img, (232, 262), 34, (180, 186, 182), -1)
        for lx in [262, 296, 382, 412]:
            cv2.rectangle(img, (lx, 320), (lx + 18, 405), (160, 166, 162), -1)
        cv2.polylines(img, [np.array([[440, 290], [510, 270], [545, 310]])], False, (168, 174, 170), 10)
        rng = np.random.default_rng(7)
        for _ in range(42):
            rx = int(rng.integers(248, 425))
            ry = int(rng.integers(260, 326))
            cv2.circle(img, (rx, ry), 6, (45, 48, 46), 2)
        # IR eye-shine
        cv2.circle(img, (218, 256), 5, (248, 255, 248), -1)
        cv2.putText(img, "CAM-E04 [IR] | 2026-12-10 23:19:04", (16, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 230, 215), 1, cv2.LINE_AA)
        cv2.imwrite(str(leopard_path), img)
    files["leopard"] = leopard_path

    # 3. Asian Elephant (Daylight Meadow)
    elephant_path = samples_dir / "camtrap_asian_elephant.png"
    if not elephant_path.exists():
        img = _draw_forest_backdrop(720, 480, night=False, seed=83)
        cv2.ellipse(img, (360, 260), (145, 92), 0, 0, 360, (92, 96, 102), -1)
        cv2.circle(img, (505, 225), 58, (96, 100, 106), -1)
        cv2.ellipse(img, (475, 225), (36, 48), 10, 0, 360, (78, 82, 88), -1)
        for lx in [250, 300, 405, 455]:
            cv2.rectangle(img, (lx, 310), (lx + 34, 425), (84, 88, 94), -1)
        # Trunk & tusk
        cv2.polylines(img, [np.array([[552, 238], [575, 305], [556, 365], [534, 358]])], False, (88, 92, 98), 20)
        cv2.polylines(img, [np.array([[535, 262], [584, 282], [608, 270]])], False, (228, 236, 242), 7)
        cv2.putText(img, "CAM-S02 | 2026-12-09 16:08:51", (16, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (225, 245, 225), 1, cv2.LINE_AA)
        cv2.imwrite(str(elephant_path), img)
    files["elephant"] = elephant_path

    return files


def generate_satellite_samples(samples_dir: Path) -> Dict[str, Tuple[Path, Path]]:
    """Generate realistic multi-temporal T1/T2 synthetic satellite imagery pairs."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    pairs: Dict[str, Tuple[Path, Path]] = {}

    # Pair 1: Riparian Deforestation Encroachment
    t1_a = samples_dir / "sat_riparian_t1_2024.png"
    t2_a = samples_dir / "sat_riparian_t2_2026.png"
    if not t1_a.exists() or not t2_a.exists():
        w, h = 640, 480
        rng = np.random.default_rng(101)
        base = np.zeros((h, w, 3), dtype=np.uint8)
        base[:, :] = (32, 112, 34)  # Dense forest green (BGR)
        # Canopy texture
        for _ in range(900):
            cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(6, 22))
            col = (int(rng.integers(20, 46)), int(rng.integers(85, 148)), int(rng.integers(22, 48)))
            cv2.circle(base, (cx, cy), r, col, -1)
        # Winding river
        pts = np.array([[0, 120], [160, 165], [320, 140], [490, 210], [640, 185]], dtype=np.int32)
        cv2.polylines(base, [pts], False, (152, 92, 42), 26)
        cv2.imwrite(str(t1_a), base)

        # T2 adds logging road & clearcut patches
        after = base.copy()
        cv2.polylines(
            after,
            [np.array([[110, 480], [210, 360], [340, 310], [490, 340]], dtype=np.int32)],
            False,
            (88, 126, 158),
            16,
        )
        for poly in [
            np.array([[155, 290], [295, 270], [320, 385], [175, 405]], dtype=np.int32),
            np.array([[390, 260], [550, 250], [575, 390], [415, 380]], dtype=np.int32),
            np.array([[65, 210], [165, 195], [180, 275], [75, 280]], dtype=np.int32),
        ]:
            cv2.fillPoly(after, [poly], (76, 112, 148))
        # Subtle dry-soil texture in clearings
        noise = rng.normal(0, 5, after.shape)
        after = np.clip(after.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(str(t2_a), after)
    pairs["riparian_loss"] = (t1_a, t2_a)

    # Pair 2: Buffer Zone Reforestation / Recovery
    t1_b = samples_dir / "sat_buffer_t1_2024.png"
    t2_b = samples_dir / "sat_buffer_t2_2026.png"
    if not t1_b.exists() or not t2_b.exists():
        w, h = 640, 480
        rng = np.random.default_rng(202)
        img1 = np.zeros((h, w, 3), dtype=np.uint8)
        img1[:, :] = (40, 108, 42)
        for _ in range(700):
            cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
            cv2.circle(img1, (cx, cy), int(rng.integers(6, 18)), (28, int(rng.integers(88, 138)), 34), -1)
        # Degraded barren central belt in T1
        cv2.rectangle(img1, (140, 140), (500, 340), (84, 118, 148), -1)
        cv2.imwrite(str(t1_b), img1)

        img2 = img1.copy()
        # Regrowth across most of degraded belt
        for _ in range(420):
            cx, cy = int(rng.integers(145, 495)), int(rng.integers(145, 335))
            cv2.circle(img2, (cx, cy), int(rng.integers(10, 24)), (36, int(rng.integers(112, 162)), 40), -1)
        cv2.imwrite(str(t2_b), img2)
    pairs["buffer_regrowth"] = (t1_b, t2_b)

    return pairs
