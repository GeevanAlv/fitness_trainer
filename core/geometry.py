"""
Modul Geometri Vektor & Pemrosesan Sinyal (Computer Vision)
-----------------------------------------------------------
Berisi fungsi perhitungan sudut sendi berbasis aljabar vektor 2D
serta Exponential Moving Average (EMA) untuk meredam noise/getaran
titik keypoint dari kamera secara real-time.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple


Point2D = Tuple[float, float]


def calculate_angle_2d(a: Point2D, b: Point2D, c: Point2D) -> Tuple[float, Dict[str, float]]:
    """
    Menghitung sudut interior (0 - 180 derajat) pada titik sendi B
    yang dibentuk oleh segmen BA dan BC menggunakan rumus Dot Product Vektor:

        cos(theta) = (BA . BC) / (||BA|| * ||BC||)

    Mengembalikan tuple: (sudut_derajat, detail_perhitungan_akademik)
    """
    ba_x, ba_y = a[0] - b[0], a[1] - b[1]
    bc_x, bc_y = c[0] - b[0], c[1] - b[1]

    mag_ba = math.hypot(ba_x, ba_y)
    mag_bc = math.hypot(bc_x, bc_y)

    if mag_ba < 1e-6 or mag_bc < 1e-6:
        return 0.0, {"dot": 0.0, "mag_ba": mag_ba, "mag_bc": mag_bc, "cos_theta": 1.0}

    dot_product = ba_x * bc_x + ba_y * bc_y
    cos_theta = max(-1.0, min(1.0, dot_product / (mag_ba * mag_bc)))
    angle_deg = math.degrees(math.acos(cos_theta))

    return angle_deg, {
        "dot": round(dot_product, 2),
        "mag_ba": round(mag_ba, 2),
        "mag_bc": round(mag_bc, 2),
        "cos_theta": round(cos_theta, 4),
    }


def calculate_vertical_angle(top_pt: Point2D, bottom_pt: Point2D) -> float:
    """
    Menghitung kemiringan segmen (misal batang tubuh Bahu-Pinggul) terhadap sumbu vertikal.
    0 derajat = tegak lurus vertikal sempurna.
    """
    dx = top_pt[0] - bottom_pt[0]
    dy = bottom_pt[1] - top_pt[1]  # di koordinat citra, Y membesar ke bawah
    mag = math.hypot(dx, dy)
    if mag < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, dy / mag))
    return math.degrees(math.acos(cos_val))


def midpoint(p1: Point2D, p2: Point2D) -> Point2D:
    """Titik tengah antara dua koordinat 2D."""
    return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)


class EMASmoother:
    """
    Exponential Moving Average (Low-Pass Filter) untuk memperhalus sinyal sudut sendi:
        S_t = alpha * X_t + (1 - alpha) * S_{t-1}
    """

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = max(0.05, min(1.0, alpha))
        self._values: Dict[str, float] = {}

    def update(self, key: str, raw_value: float) -> float:
        if key not in self._values:
            self._values[key] = raw_value
        else:
            self._values[key] = self.alpha * raw_value + (1.0 - self.alpha) * self._values[key]
        return self._values[key]

    def reset(self, key: Optional[str] = None) -> None:
        if key is None:
            self._values.clear()
        else:
            self._values.pop(key, None)
