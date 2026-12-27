"""
Generator Kinematika Tubuh Manusia 33-Keypoint (BlazePose Compatible)
---------------------------------------------------------------------
Digunakan untuk:
1. Mode Simulasi Interaktif di Dashboard (menguji algoritma sudut & FSM tanpa kamera,
   termasuk pengujian deteksi postur benar vs postur salah).
2. Pengujian otomatis (Unit Testing) akurasi penghitung repetisi & koreksi postur.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from core.pose_detector import Keypoint


def _polar(origin: Tuple[float, float], length: float, angle_deg_from_down: float) -> Tuple[float, float]:
    """
    Menghitung titik ujung segmen dari origin dengan sudut terhadap arah vertikal bawah (+Y).
    angle_deg_from_down = 0 -> lurus ke bawah; +90 -> ke kanan; -90 -> ke kiri.
    """
    rad = math.radians(angle_deg_from_down)
    return (
        origin[0] + length * math.sin(rad),
        origin[1] + length * math.cos(rad),
    )


def generate_simulated_keypoints(
    exercise_id: str,
    t_sec: float,
    width: int = 640,
    height: int = 480,
    fault_mode: bool = False,
) -> Dict[int, Keypoint]:
    """
    Menghasilkan koordinat 33 titik BlazePose realistis sesuai fase gerakan olahraga pada waktu t_sec.
    Jika fault_mode=True, gerakan sengaja dibuat kurang tepat (misal punggung bungkuk / siku goyang)
    agar fitur koreksi postur AI dapat didemokan secara langsung.
    """
    # Fase osilasi halus [0..1] (0 = posisi awal/ekstensi, 1 = puncak kontraksi)
    phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * 0.42 * t_sec))

    cx, cy = width * 0.50, height * 0.48
    pts: Dict[int, Tuple[float, float]] = {}

    if exercise_id == "bicep_curl":
        # Tampak samping-serong menghadap kanan
        hip = (cx - 15, height * 0.56)
        shoulder = (hip[0] + 4, hip[1] - 128)
        head = (shoulder[0] + 8, shoulder[1] - 52)
        knee = (hip[0] + 6, hip[1] + 95)
        ankle = (knee[0] - 4, knee[1] + 88)

        # Jika fault_mode: siku mengayun jauh ke depan (>38 deg) & tekukan tidak penuh
        upper_arm_swing = (10.0 + 36.0 * phase) if fault_mode else (4.0 + 6.0 * phase)
        elbow = _polar(shoulder, 78.0, upper_arm_swing)

        min_curl_deg = 78.0 if fault_mode else 38.0  # sudut interior Bahu-Siku-Pergelangan
        interior_deg = 164.0 - (164.0 - min_curl_deg) * phase
        forearm_angle = upper_arm_swing + (180.0 - interior_deg)
        wrist = _polar(elbow, 72.0, forearm_angle)

        pts = _fill_bilateral_profile(head, shoulder, elbow, wrist, hip, knee, ankle)

    elif exercise_id == "squat":
        ankle = (cx + 10, height * 0.85)
        # Lutut maju sedikit saat turun
        shin_tilt = -12.0 - 18.0 * phase
        knee = _polar(ankle, 96.0, 180.0 + shin_tilt)

        # Sudut lutut: berdiri ~170°, turun ideal ~86° (atau kurang turun ~114° jika fault_mode)
        target_knee_angle = 114.0 if fault_mode else 86.0
        knee_interior = 170.0 - (170.0 - target_knee_angle) * phase
        # Arah paha dari lutut menuju pinggul
        thigh_dir_from_knee = shin_tilt + (180.0 - knee_interior)
        # Lebih mudah & akurat secara visual: tempatkan pinggul di kiri-atas lutut
        rad_shin = math.atan2(ankle[1] - knee[1], ankle[0] - knee[0])
        rad_hip = rad_shin - math.radians(knee_interior)
        hip = (knee[0] + 98.0 * math.cos(rad_hip), knee[1] + 98.0 * math.sin(rad_hip))

        # Torso lean terhadap vertikal: ideal ~22°, fault_mode bungkuk ~54°
        lean_deg = (16.0 + 40.0 * phase) if fault_mode else (10.0 + 16.0 * phase)
        shoulder = (
            hip[0] + 124.0 * math.sin(math.radians(lean_deg)),
            hip[1] - 124.0 * math.cos(math.radians(lean_deg)),
        )
        head = (shoulder[0] + 14, shoulder[1] - 48)
        # Lengan direntangkan ke depan untuk keseimbangan squat
        elbow = (shoulder[0] + 55, shoulder[1] + 22)
        wrist = (elbow[0] + 55, elbow[1] - 6)

        pts = _fill_bilateral_profile(head, shoulder, elbow, wrist, hip, knee, ankle)

    elif exercise_id == "pushup":
        # Tampak samping: kaki di kiri, tangan di kanan
        ankle = (width * 0.20, height * 0.72)
        wrist = (width * 0.74, height * 0.73)

        # Tinggi bahu turun saat phase -> 1
        sh_y = (height * 0.45) + (height * 0.16) * phase
        sh_x = width * 0.72
        shoulder = (sh_x, sh_y)

        # Pinggul: lurus pada garis ankle-shoulder, atau melorot ke bawah saat fault_mode!
        sag = 54.0 if fault_mode else 4.0
        hip = ((ankle[0] + shoulder[0]) * 0.50, (ankle[1] + shoulder[1]) * 0.50 + sag)
        knee = ((ankle[0] + hip[0]) * 0.50, (ankle[1] + hip[1]) * 0.50 + sag * 0.45)
        head = (shoulder[0] + 44, shoulder[1] - 12)

        # Hitung posisi siku menggunakan perpotongan 2 lingkaran (bahu-siku & pergelangan-siku)
        elbow = _solve_two_link_ik(shoulder, wrist, 68.0, 66.0, bend_sign=-1)
        pts = _fill_bilateral_profile(head, shoulder, elbow, wrist, hip, knee, ankle)

    elif exercise_id == "shoulder_press":
        # Tampak depan simetris
        l_hip, r_hip = (cx - 34, height * 0.68), (cx + 34, height * 0.68)
        l_sh, r_sh = (cx - 52, height * 0.41), (cx + 52, height * 0.41)
        head = (cx, height * 0.27)
        l_knee, r_knee = (cx - 36, height * 0.85), (cx + 36, height * 0.85)
        l_ank, r_ank = (cx - 36, height * 0.97), (cx + 36, height * 0.97)

        # Saat phase=0 tangan di samping bahu (siku ~78 deg), phase=1 lurus ke atas (~168 deg)
        l_phase = phase
        r_phase = max(0.0, phase * 0.45) if fault_mode else phase  # Asimetris jika fault_mode

        l_el = (l_sh[0] - 56 + 48 * l_phase, l_sh[1] + 24 - 92 * l_phase)
        l_wr = (l_el[0] + 6 - 10 * l_phase, l_el[1] - 66 - 4 * l_phase)

        r_el = (r_sh[0] + 56 - 48 * r_phase, r_sh[1] + 24 - 92 * r_phase)
        r_wr = (r_el[0] - 6 + 10 * r_phase, r_el[1] - 66 - 4 * r_phase)

        pts = {
            0: head,
            11: l_sh, 12: r_sh,
            13: l_el, 14: r_el,
            15: l_wr, 16: r_wr,
            23: l_hip, 24: r_hip,
            25: l_knee, 26: r_knee,
            27: l_ank, 28: r_ank,
            29: (l_ank[0] - 8, l_ank[1]), 30: (r_ank[0] + 8, r_ank[1]),
            31: (l_ank[0] + 8, l_ank[1]), 32: (r_ank[0] - 8, r_ank[1]),
        }

    else:  # plank
        ankle = (width * 0.20, height * 0.72)
        shoulder = (width * 0.72, height * 0.50 + 3.0 * math.sin(t_sec * 2.0))
        elbow = (width * 0.72, height * 0.73)
        wrist = (width * 0.81, height * 0.73)

        sag = (48.0 + 8.0 * math.sin(t_sec * 3.0)) if fault_mode else 3.0
        hip = ((ankle[0] + shoulder[0]) * 0.50, (ankle[1] + shoulder[1]) * 0.50 + sag)
        knee = ((ankle[0] + hip[0]) * 0.50, (ankle[1] + hip[1]) * 0.50 + sag * 0.45)
        head = (shoulder[0] + 44, shoulder[1] - 8)
        pts = _fill_bilateral_profile(head, shoulder, elbow, wrist, hip, knee, ankle)

    keypoints: Dict[int, Keypoint] = {}
    for idx, (px, py) in pts.items():
        keypoints[idx] = Keypoint(
            idx=idx,
            x=float(px),
            y=float(py),
            x_norm=float(px) / width,
            y_norm=float(py) / height,
            z=0.0,
            visibility=0.96 if idx in (0, 11, 13, 15, 23, 25, 27, 29, 31) or exercise_id == "shoulder_press" else 0.72,
        )
    return keypoints


def _solve_two_link_ik(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    l1: float,
    l2: float,
    bend_sign: int = 1,
) -> Tuple[float, float]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    d = max(1e-3, min(l1 + l2 - 1e-3, math.hypot(dx, dy)))
    a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    mx = p1[0] + a * (dx / d)
    my = p1[1] + a * (dy / d)
    rx = -dy / d * h * bend_sign
    ry = dx / d * h * bend_sign
    return (mx + rx, my + ry)


def _fill_bilateral_profile(
    head: Tuple[float, float],
    sh: Tuple[float, float],
    el: Tuple[float, float],
    wr: Tuple[float, float],
    hip: Tuple[float, float],
    knee: Tuple[float, float],
    ank: Tuple[float, float],
) -> Dict[int, Tuple[float, float]]:
    off = 10.0  # sedikit offset kedalaman untuk sisi kanan agar tampak 3D natural
    return {
        0: head,
        11: sh, 12: (sh[0] - off, sh[1] - 4),
        13: el, 14: (el[0] - off, el[1] - 4),
        15: wr, 16: (wr[0] - off, wr[1] - 4),
        23: hip, 24: (hip[0] - off, hip[1] - 4),
        25: knee, 26: (knee[0] - off, knee[1] - 4),
        27: ank, 28: (ank[0] - off, ank[1] - 4),
        29: (ank[0] - 12, ank[1] + 4), 30: (ank[0] - off - 12, ank[1]),
        31: (ank[0] + 18, ank[1] + 4), 32: (ank[0] - off + 18, ank[1]),
    }
