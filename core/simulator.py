"""
Generator Kinematika Tubuh Manusia 33-Keypoint (BlazePose Compatible)
---------------------------------------------------------------------
Menghasilkan gerakan anatomis yang akurat untuk 5 jenis latihan olahraga
baik dalam kondisi Postur Benar maupun Postur Salah (Fault Mode).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from core.pose_detector import Keypoint


def _polar(origin: Tuple[float, float], length: float, angle_deg_from_down: float) -> Tuple[float, float]:
    """
    Titik ujung segmen dari origin dengan sudut terhadap arah vertikal bawah (+Y).
    0 deg = lurus ke bawah; +90 deg = ke kanan (+X); -90 deg = ke kiri (-X); 180 deg = lurus ke atas (-Y).
    """
    rad = math.radians(angle_deg_from_down)
    return (
        origin[0] + length * math.sin(rad),
        origin[1] + length * math.cos(rad),
    )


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


def generate_simulated_keypoints(
    exercise_id: str,
    t_sec: float,
    width: int = 640,
    height: int = 480,
    fault_mode: bool = False,
) -> Dict[int, Keypoint]:
    """
    Menghasilkan koordinat 33 titik BlazePose anatomis pada waktu t_sec.
    """
    phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * 0.42 * t_sec))
    cx = width * 0.50
    pts: Dict[int, Tuple[float, float]] = {}

    if exercise_id == "bicep_curl":
        # Tampak samping-serong menghadap kanan: berdiri tegak proporsional
        ankle = (cx - 16, height * 0.86)
        knee = (cx - 10, height * 0.69)
        hip = (cx - 16, height * 0.52)
        shoulder = (cx - 12, height * 0.27)
        head = (shoulder[0] + 8, shoulder[1] - 46)

        # Fault mode: siku mengayun jauh ke depan (>38 deg) & tekukan tidak penuh
        upper_arm_swing = (12.0 + 36.0 * phase) if fault_mode else (4.0 + 5.0 * phase)
        elbow = _polar(shoulder, 76.0, upper_arm_swing)

        min_curl_deg = 82.0 if fault_mode else 36.0
        interior_deg = 164.0 - (164.0 - min_curl_deg) * phase
        forearm_angle = upper_arm_swing + (180.0 - interior_deg)
        wrist = _polar(elbow, 70.0, forearm_angle)

        pts = _fill_profile_clean(head, shoulder, elbow, wrist, hip, knee, ankle, facing_right=True)

    elif exercise_id == "squat":
        # Tampak samping menghadap kanan:
        # Mata kaki tetap di lantai, lutut maju sedikit ke kanan, PINGGUL MUNDUR KE KIRI secara anatomis!
        ankle = (cx + 12, height * 0.85)
        shin_forward_deg = 10.0 + 18.0 * phase  # betis condong ke depan (+X) saat turun
        knee = (
            ankle[0] + 92.0 * math.sin(math.radians(shin_forward_deg)),
            ankle[1] - 92.0 * math.cos(math.radians(shin_forward_deg)),
        )

        # Sudut interior lutut (Pinggul - Lutut - Mata Kaki): berdiri 170°, squat ideal 84° (fault: dangkal 116°)
        target_knee_angle = 116.0 if fault_mode else 84.0
        knee_interior = 170.0 - (170.0 - target_knee_angle) * phase

        # Vektor betis dari lutut ke mata kaki mengarah ke kiri-bawah (rad_shin ~ +110°..+118°)
        # Menambahkan knee_interior memutar vektor ke arah KIRI-ATAS (pinggul di belakang lutut!)
        rad_shin = math.atan2(ankle[1] - knee[1], ankle[0] - knee[0])
        rad_hip = rad_shin + math.radians(knee_interior)
        hip = (
            knee[0] + 94.0 * math.cos(rad_hip),
            knee[1] + 94.0 * math.sin(rad_hip),
        )

        # Kemiringan punggung ke depan (+X): ideal ~20°, fault_mode membungkuk ~54°
        lean_deg = (18.0 + 38.0 * phase) if fault_mode else (8.0 + 16.0 * phase)
        shoulder = (
            hip[0] + 116.0 * math.sin(math.radians(lean_deg)),
            hip[1] - 116.0 * math.cos(math.radians(lean_deg)),
        )
        head = (
            shoulder[0] + 42.0 * math.sin(math.radians(lean_deg * 0.5)),
            shoulder[1] - 42.0 * math.cos(math.radians(lean_deg * 0.5)),
        )
        # Lengan direntangkan ke depan dada secara proporsional untuk keseimbangan
        elbow = (shoulder[0] + 54.0, shoulder[1] + 18.0)
        wrist = (elbow[0] + 52.0, elbow[1] - 8.0)

        pts = _fill_profile_clean(head, shoulder, elbow, wrist, hip, knee, ankle, facing_right=True)

    elif exercise_id == "pushup":
        # Tampak samping: ujung kaki bertumpu di kiri, telapak tangan di kanan, kepala di kanan
        ankle = (width * 0.18, height * 0.74)
        wrist = (width * 0.74, height * 0.76)

        # Bahu turun mendekati lantai saat phase -> 1
        sh_y = (height * 0.46) + (height * 0.17) * phase
        shoulder = (width * 0.72, sh_y)

        # Pinggul lurus pada garis ankle-shoulder, atau melorot ke bawah saat fault_mode
        sag = 52.0 if fault_mode else 3.0
        hip = ((ankle[0] + shoulder[0]) * 0.50, (ankle[1] + shoulder[1]) * 0.50 + sag)
        knee = ((ankle[0] + hip[0]) * 0.50, (ankle[1] + hip[1]) * 0.50 + sag * 0.45)

        # Arah leher/kepala sejajar garis punggung
        torso_dx, torso_dy = shoulder[0] - hip[0], shoulder[1] - hip[1]
        t_len = max(1.0, math.hypot(torso_dx, torso_dy))
        head = (shoulder[0] + 42.0 * (torso_dx / t_len), shoulder[1] + 42.0 * (torso_dy / t_len) - 4.0)

        # bend_sign=+1 menekuk siku secara anatomis ke arah BELAKANG/RUSUK (kiri), bukan ke depan dagu!
        elbow = _solve_two_link_ik(shoulder, wrist, 74.0, 72.0, bend_sign=1)
        pts = _fill_profile_clean(head, shoulder, elbow, wrist, hip, knee, ankle, facing_right=True)

    elif exercise_id == "shoulder_press":
        # Tampak depan simetris
        l_hip, r_hip = (cx - 34, height * 0.68), (cx + 34, height * 0.68)
        l_sh, r_sh = (cx - 52, height * 0.41), (cx + 52, height * 0.41)
        head = (cx, height * 0.27)
        l_knee, r_knee = (cx - 36, height * 0.84), (cx + 36, height * 0.84)
        l_ank, r_ank = (cx - 36, height * 0.96), (cx + 36, height * 0.96)

        l_phase = phase
        r_phase = max(0.0, phase * 0.42) if fault_mode else phase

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

    else:  # plank (forearm plank tampak samping)
        ankle = (width * 0.18, height * 0.73)
        shoulder = (width * 0.71, height * 0.52 + 2.5 * math.sin(t_sec * 2.2))
        elbow = (width * 0.71, height * 0.76)
        wrist = (width * 0.81, height * 0.76)

        sag = (50.0 + 6.0 * math.sin(t_sec * 3.0)) if fault_mode else 2.5
        hip = ((ankle[0] + shoulder[0]) * 0.50, (ankle[1] + shoulder[1]) * 0.50 + sag)
        knee = ((ankle[0] + hip[0]) * 0.50, (ankle[1] + hip[1]) * 0.50 + sag * 0.45)

        torso_dx, torso_dy = shoulder[0] - hip[0], shoulder[1] - hip[1]
        t_len = max(1.0, math.hypot(torso_dx, torso_dy))
        head = (shoulder[0] + 42.0 * (torso_dx / t_len), shoulder[1] + 42.0 * (torso_dy / t_len))
        pts = _fill_profile_clean(head, shoulder, elbow, wrist, hip, knee, ankle, facing_right=True)

    keypoints: Dict[int, Keypoint] = {}
    is_frontal = (exercise_id == "shoulder_press")
    for idx, (px, py) in pts.items():
        # Pada tampak samping, beri visibility rendah pada sisi belakang agar tidak menggambar garis ganda berbayang
        is_front_side = idx in (0, 11, 13, 15, 23, 25, 27, 29, 31)
        vis = 0.98 if (is_frontal or is_front_side) else 0.18
        keypoints[idx] = Keypoint(
            idx=idx,
            x=float(px),
            y=float(py),
            x_norm=float(px) / width,
            y_norm=float(py) / height,
            z=0.0,
            visibility=vis,
        )
    return keypoints


def _fill_profile_clean(
    head: Tuple[float, float],
    sh: Tuple[float, float],
    el: Tuple[float, float],
    wr: Tuple[float, float],
    hip: Tuple[float, float],
    knee: Tuple[float, float],
    ank: Tuple[float, float],
    facing_right: bool = True,
) -> Dict[int, Tuple[float, float]]:
    sign = 1.0 if facing_right else -1.0
    off = -6.0 * sign
    return {
        0: head,
        11: sh, 12: (sh[0] + off, sh[1] - 3),
        13: el, 14: (el[0] + off, el[1] - 3),
        15: wr, 16: (wr[0] + off, wr[1] - 3),
        23: hip, 24: (hip[0] + off, hip[1] - 3),
        25: knee, 26: (knee[0] + off, knee[1] - 3),
        27: ank, 28: (ank[0] + off, ank[1] - 3),
        29: (ank[0] - 10 * sign, ank[1] + 4), 30: (ank[0] + off - 10 * sign, ank[1]),
        31: (ank[0] + 18 * sign, ank[1] + 4), 32: (ank[0] + off + 18 * sign, ank[1]),
    }
