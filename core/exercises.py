"""
Modul Analisis Biomekanika & Koreksi Postur Olahraga (Anti-False-Positive FSM)
------------------------------------------------------------------------------
Dilengkapi pengaman berlapis untuk penggunaan nyata di Webcam:
1. Gerbang Kalibrasi Posisi Awal (WAITING_READY): Pengguna wajib berada dalam
   postur awal yang benar & stabil terlebih dahulu sebelum repetisi dapat dimulai
   (mencegah hitungan palsu saat baru berdiri dari kursi / mundur dari laptop).
2. Validasi Batas Bingkai Kamera (In-Frame Check) & Confidence >= 0.52: Menolak
   titik kaki/tangan yang terpotong di tepi layar webcam.
3. Validasi Orientasi & Perpindahan Anatomi Nyata:
   - Squat wajib mengalami penurunan vertikal pinggul nyata dari tinggi berdiri awal.
   - Push-Up & Plank wajib dalam orientasi tubuh mendatar (tidak bisa dihitung sambil berdiri).
   - Bicep Curl wajib tubuh tegak & pergelangan naik melampaui tinggi siku.
   - Shoulder Press wajib diawali posisi tangan siap di bahu lalu didorong melewati tinggi kepala.
4. Konfirmasi Multi-Frame (Dwell Frames) & Durasi Minimum Repetisi (>= 0.85 detik).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

from core.geometry import EMASmoother, calculate_angle_2d, calculate_vertical_angle
from core.pose_detector import Keypoint, LANDMARK_NAMES


EXERCISE_CATALOG: Dict[str, Dict] = {
    "bicep_curl": {
        "id": "bicep_curl",
        "name": "Bicep Curl",
        "category": "Kekuatan Lengan Atas",
        "is_isometric": False,
        "kcal_per_rep": 0.38,
        "target_joints_label": "Bahu - Siku - Pergelangan Tangan",
        "angle_range": [40, 160],
        "default_target": 10,
        "tips": "Berdiri/duduk tegak dengan lengan lurus ke bawah terlebih dahulu hingga status 'Siap', lalu tekuk penuh ke arah bahu.",
    },
    "squat": {
        "id": "squat",
        "name": "Squat",
        "category": "Kekuatan Kaki & Glutes",
        "is_isometric": False,
        "kcal_per_rep": 0.65,
        "target_joints_label": "Pinggul - Lutut - Pergelangan Kaki",
        "angle_range": [84, 168],
        "default_target": 10,
        "tips": "Mundur hingga seluruh badan sampai mata kaki terlihat utuh. Berdiri tegak sejenak hingga status 'Siap', lalu turunkan pinggul.",
    },
    "pushup": {
        "id": "pushup",
        "name": "Push-Up",
        "category": "Dada, Bahu & Triceps",
        "is_isometric": False,
        "kcal_per_rep": 0.55,
        "target_joints_label": "Bahu - Siku - Pergelangan + Garis Tubuh",
        "angle_range": [80, 162],
        "default_target": 10,
        "tips": "Ambil posisi plank lurus mendatar (kamera dari arah samping) dengan lengan lurus hingga status 'Siap', lalu mulai turun.",
    },
    "shoulder_press": {
        "id": "shoulder_press",
        "name": "Shoulder Press",
        "category": "Bahu & Lengan Atas",
        "is_isometric": False,
        "kcal_per_rep": 0.45,
        "target_joints_label": "Bahu - Siku - Pergelangan (Kiri & Kanan)",
        "angle_range": [75, 165],
        "default_target": 10,
        "tips": "Posisikan kedua tangan di samping bahu/telinga hingga status 'Siap', lalu dorong lurus tinggi ke atas kepala.",
    },
    "plank": {
        "id": "plank",
        "name": "Plank (Tahan Postur)",
        "category": "Otot Inti (Core Stability)",
        "is_isometric": True,
        "kcal_per_sec": 0.08,
        "target_joints_label": "Bahu - Pinggul - Pergelangan Kaki",
        "angle_range": [160, 180],
        "default_target": 30,
        "tips": "Posisikan kamera dari samping. Detik waktu hanya berjalan selama tubuh mendatar dan garis bahu-pinggul-kaki lurus.",
    },
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _map_rom(angle: float, angle_at_0_pct: float, angle_at_100_pct: float) -> float:
    if abs(angle_at_100_pct - angle_at_0_pct) < 1e-6:
        return 0.0
    pct = (angle - angle_at_0_pct) / (angle_at_100_pct - angle_at_0_pct) * 100.0
    return round(_clamp(pct, 0.0, 100.0), 1)


def _is_point_in_frame(pt: Keypoint, margin_bottom: float = 0.985) -> bool:
    """Memastikan titik sendi benar-benar berada di dalam area tangkapan kamera (tidak terpotong tepi)."""
    return (-0.03 <= pt.x_norm <= 1.03) and (-0.03 <= pt.y_norm <= margin_bottom)


def _triplet_valid_conf(
    kp: Dict[int, Keypoint],
    triplet: Tuple[int, int, int],
    margin_bottom: float = 0.985,
) -> float:
    if any(i not in kp for i in triplet):
        return 0.0
    if any(not _is_point_in_frame(kp[i], margin_bottom=margin_bottom) for i in triplet):
        return 0.0
    return min(kp[i].visibility for i in triplet)


def _is_frontal_view(kp: Dict[int, Keypoint]) -> bool:
    if all(i in kp and kp[i].visibility > 0.45 for i in (11, 12, 23, 24)):
        sh_width = abs(kp[11].x - kp[12].x)
        torso_h = max(20.0, abs((kp[23].y + kp[24].y) * 0.5 - (kp[11].y + kp[12].y) * 0.5))
        return (sh_width / torso_h) >= 0.44
    return False


class ExerciseAnalyzer:
    """
    Mesin Finite State Machine (FSM) dengan Gerbang Kalibrasi Awal (WAITING_READY),
    Konfirmasi Multi-Frame (Anti-Bounce), dan Validasi Perpindahan Anatomi.
    """

    MIN_CONFIDENCE = 0.50
    READY_DWELL_FRAMES = 4       # Wajib stabil di posisi awal minimal 4 frame beruntun
    PEAK_DWELL_FRAMES = 3        # Wajib menahan puncak tekukan minimal 3 frame beruntun
    RETURN_DWELL_FRAMES = 2      # Wajib kembali ke posisi lurus minimal 2 frame beruntun
    MIN_REP_DURATION_SEC = 0.80  # Satu siklus repetisi manusia minimal 0.80 detik

    def __init__(self, exercise_id: str = "bicep_curl") -> None:
        self.exercise_id: str = exercise_id if exercise_id in EXERCISE_CATALOG else "bicep_curl"
        self.smoother = EMASmoother(alpha=0.38)
        self.reset()

    def set_exercise(self, exercise_id: str) -> None:
        if exercise_id in EXERCISE_CATALOG and exercise_id != self.exercise_id:
            self.exercise_id = exercise_id
            self.reset()

    def reset(self) -> None:
        self.smoother.reset()
        self.rep_count: int = 0
        self.good_reps: int = 0
        self.imperfect_reps: int = 0
        self.hold_seconds: float = 0.0
        self.active_duration_sec: float = 0.0
        self.stage: str = "AMBIL POSISI"

        # Status FSM: WAITING_READY -> EXTENDED -> CONTRACTED -> EXTENDED (+1 Rep)
        self._fsm_phase: str = "WAITING_READY"
        self._ready_streak: int = 0
        self._peak_streak: int = 0
        self._return_streak: int = 0
        self._lost_tracking_streak: int = 0
        self._rep_start_time: float = 0.0
        self._last_rep_completed_at: float = -10.0

        self._locked_side: Optional[str] = None
        self._baseline_hip_y: Optional[float] = None
        self._peak_angle_in_cycle: Optional[float] = None
        self._had_posture_issue_in_rep: bool = False
        self._last_time: Optional[float] = None
        self._score_history: List[float] = []
        self._angle_history: List[float] = []

    def _reset_calibration_on_tracking_loss(self) -> None:
        """Jika pengguna keluar dari kamera atau baru pindah posisi, wajib kalibrasi posisi awal lagi."""
        self._lost_tracking_streak += 1
        if self._lost_tracking_streak >= 8:
            self._fsm_phase = "WAITING_READY"
            self._ready_streak = 0
            self._peak_streak = 0
            self._return_streak = 0
            self._locked_side = None
            self._baseline_hip_y = None
            self.stage = "AMBIL POSISI"

    def _select_best_side(
        self,
        keypoints: Dict[int, Keypoint],
        left_triplet: Tuple[int, int, int],
        right_triplet: Tuple[int, int, int],
        margin_bottom: float = 0.985,
    ) -> Tuple[str, Tuple[int, int, int], float]:
        l_conf = _triplet_valid_conf(keypoints, left_triplet, margin_bottom=margin_bottom)
        r_conf = _triplet_valid_conf(keypoints, right_triplet, margin_bottom=margin_bottom)
        if l_conf >= r_conf:
            return "Kiri", left_triplet, l_conf
        return "Kanan", right_triplet, r_conf

    def update(
        self,
        keypoints: Dict[int, Keypoint],
        timestamp_sec: Optional[float] = None,
    ) -> Dict:
        now = timestamp_sec if timestamp_sec is not None else time.monotonic()
        if self._last_time is None or now < self._last_time:
            dt = 0.0
        else:
            dt = max(0.0, min(0.25, now - self._last_time))
        self._last_time = now

        meta = EXERCISE_CATALOG[self.exercise_id]

        if not keypoints:
            self._reset_calibration_on_tracking_loss()
            return self._build_payload(
                meta=meta,
                detected=False,
                active_side="-",
                active_joints=[],
                secondary_joints=[],
                raw_angle=0.0,
                smoothed_angle=0.0,
                secondary_angle=0.0,
                rom_percent=0.0,
                form_score=0,
                feedback="Tubuh belum terdeteksi — masuk ke area kamera dan ambil posisi awal",
                feedback_status="info",
                vector_math={},
                confidence=0.0,
                voice_cue="",
            )

        if self.exercise_id == "bicep_curl":
            res = self._analyze_bicep_curl(keypoints, now)
        elif self.exercise_id == "squat":
            res = self._analyze_squat(keypoints, now)
        elif self.exercise_id == "pushup":
            res = self._analyze_pushup(keypoints, now)
        elif self.exercise_id == "shoulder_press":
            res = self._analyze_shoulder_press(keypoints, now)
        else:
            res = self._analyze_plank(keypoints, dt)

        if res["detected"]:
            self._lost_tracking_streak = 0
            self.active_duration_sec += dt
            self._score_history.append(float(res["form_score"]))
            if len(self._score_history) > 600:
                self._score_history = self._score_history[-600:]
            self._angle_history.append(round(float(res["smoothed_angle"]), 1))
            if len(self._angle_history) > 90:
                self._angle_history = self._angle_history[-90:]
        else:
            self._reset_calibration_on_tracking_loss()

        return self._build_payload(meta=meta, **res)

    # ------------------------------------------------------------------
    # 1. BICEP CURL
    # ------------------------------------------------------------------
    def _analyze_bicep_curl(self, kp: Dict[int, Keypoint], now: float) -> Dict:
        l_trip, r_trip = (11, 13, 15), (12, 14, 16)
        l_conf = _triplet_valid_conf(kp, l_trip, margin_bottom=0.98)
        r_conf = _triplet_valid_conf(kp, r_trip, margin_bottom=0.98)

        if max(l_conf, r_conf) < self.MIN_CONFIDENCE:
            return self._missing_joints_result("Tampilkan bahu, siku, dan pergelangan tangan secara utuh di kamera")

        # Pastikan batang tubuh berdiri/duduk tegak (bukan sedang membungkuk memegang mouse/kursi)
        hip_check = 23 if (23 in kp and kp[23].visibility > 0.4) else (24 if (24 in kp and kp[24].visibility > 0.4) else None)
        sh_check = 11 if hip_check == 23 else 12
        if hip_check is not None and sh_check in kp:
            torso_tilt = calculate_vertical_angle(kp[sh_check].xy, kp[hip_check].xy)
            if torso_tilt > 38.0:
                self._fsm_phase = "WAITING_READY"
                self._ready_streak = 0
                return self._missing_joints_result("Berdiri atau duduk tegak terlebih dahulu sebelum memulai Bicep Curl")

        l_raw, l_vm = calculate_angle_2d(kp[11].xy, kp[13].xy, kp[15].xy) if l_conf >= self.MIN_CONFIDENCE else (180.0, {})
        r_raw, r_vm = calculate_angle_2d(kp[12].xy, kp[14].xy, kp[16].xy) if r_conf >= self.MIN_CONFIDENCE else (180.0, {})
        l_ang = self.smoother.update("curl_L", l_raw) if l_conf >= self.MIN_CONFIDENCE else 180.0
        r_ang = self.smoother.update("curl_R", r_raw) if r_conf >= self.MIN_CONFIDENCE else 180.0

        both_visible = (l_conf >= self.MIN_CONFIDENCE and r_conf >= self.MIN_CONFIDENCE)
        if both_visible:
            if self._locked_side == "Kiri" and l_ang < 142.0:
                side = "Kiri"
            elif self._locked_side == "Kanan" and r_ang < 142.0:
                side = "Kanan"
            else:
                side = "Kiri" if l_ang <= r_ang else "Kanan"
                if self._fsm_phase != "WAITING_READY" and min(l_ang, r_ang) < 130.0:
                    self._locked_side = side
        else:
            side = "Kiri" if l_conf >= r_conf else "Kanan"
            self._locked_side = None

        if side == "Kiri":
            triplet, conf, raw_angle, angle, vmath = l_trip, l_conf, l_raw, l_ang, l_vm
            other_joints = list(r_trip) if both_visible and r_ang < 132.0 else []
            hip_idx = 23
        else:
            triplet, conf, raw_angle, angle, vmath = r_trip, r_conf, r_raw, r_ang, r_vm
            other_joints = list(l_trip) if both_visible and l_ang < 132.0 else []
            hip_idx = 24

        sh_pt, el_pt, wr_pt = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        frontal = _is_frontal_view(kp)
        upper_arm_drift = 0.0
        if hip_idx in kp and kp[hip_idx].visibility > 0.35:
            raw_drift, _ = calculate_angle_2d(kp[hip_idx].xy, sh_pt, el_pt)
            upper_arm_drift = self.smoother.update(f"drift_{side}", raw_drift)

        # GERBANG KALIBRASI AWAL: Lengan harus lurus ke bawah dulu (wrist di bawah siku & sudut >= 146°)
        arm_hanging_down = (wr_pt[1] > el_pt[1] + 15.0) and (el_pt[1] > sh_pt[1] + 15.0)
        if self._fsm_phase == "WAITING_READY":
            if angle >= 146.0 and arm_hanging_down:
                self._ready_streak += 1
                if self._ready_streak >= self.READY_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self.stage = "SIAP"
            else:
                self._ready_streak = 0
            return {
                "detected": True,
                "active_side": side,
                "active_joints": list(triplet),
                "secondary_joints": [],
                "raw_angle": raw_angle,
                "smoothed_angle": angle,
                "secondary_angle": upper_arm_drift,
                "secondary_label": "Sudut Bukaan Siku-Bahu",
                "rom_percent": 0.0,
                "form_score": 100,
                "feedback": "Luruskan lengan ke bawah di samping badan untuk memulai hitungan",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        rom = _map_rom(angle, 158.0, 44.0)
        form_score = 100
        feedback = "Postur lengan bagus — lanjutkan gerakan!"
        status = "good"
        voice_cue = ""

        drift_limit = 54.0 if frontal else 33.0
        if upper_arm_drift > drift_limit:
            penalty = min(35, int((upper_arm_drift - drift_limit) * 1.4))
            form_score -= penalty
            feedback = (
                "Rapatkan siku ke pinggang, jangan melebar ke samping!"
                if frontal
                else "Siku terlalu mengayun maju! Jaga siku rapat di samping badan"
            )
            status = "warning" if upper_arm_drift < (drift_limit + 13.0) else "error"
            self._had_posture_issue_in_rep = True

        # Validasi puncak curl: sudut <= 58° DAN pergelangan benar-benar naik di atas tinggi siku
        forearm_len = max(20.0, math.hypot(wr_pt[0] - el_pt[0], wr_pt[1] - el_pt[1]))
        wrist_curled_up = wr_pt[1] < (el_pt[1] - 0.15 * forearm_len)

        if self._fsm_phase == "EXTENDED":
            if angle < 132.0:
                if self._peak_angle_in_cycle is None:
                    self._rep_start_time = now
                self.stage = "ANGKAT"
                self._peak_angle_in_cycle = (
                    angle if self._peak_angle_in_cycle is None else min(self._peak_angle_in_cycle, angle)
                )
            else:
                if self._peak_angle_in_cycle is not None and 62.0 < self._peak_angle_in_cycle < 115.0:
                    feedback = "Tekuk lengan lebih penuh ke arah bahu agar terhitung 1 repetisi!"
                    status = "warning"
                    form_score = min(form_score, 78)
                self._peak_angle_in_cycle = None
                self.stage = "SIAP"

            if angle <= 58.0 and wrist_curled_up:
                self._peak_streak += 1
                if self._peak_streak >= self.PEAK_DWELL_FRAMES:
                    self._fsm_phase = "CONTRACTED"
                    self._return_streak = 0
                    self.stage = "TAHAN PUNCAK"
                    if status == "good":
                        feedback = "Kontraksi penuh! Luruskan kembali lengan ke bawah"
            else:
                self._peak_streak = 0
        else:  # CONTRACTED
            if angle > 75.0:
                self.stage = "TURUN"
            if angle >= 146.0 and arm_hanging_down:
                self._return_streak += 1
                if self._return_streak >= self.RETURN_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self._peak_streak = 0
                    self._return_streak = 0
                    self._locked_side = None
                    self._peak_angle_in_cycle = None

                    if (now - self._last_rep_completed_at) >= self.MIN_REP_DURATION_SEC and (now - self._rep_start_time) >= 0.45:
                        self._last_rep_completed_at = now
                        self.rep_count += 1
                        if self._had_posture_issue_in_rep:
                            self.imperfect_reps += 1
                        else:
                            self.good_reps += 1
                        self.stage = "SELESAI"
                        feedback = f"Repetisi #{self.rep_count} berhasil!"
                        status = "good"
                        voice_cue = f"{self.rep_count}"
                    self._had_posture_issue_in_rep = False
            else:
                self._return_streak = 0

        return {
            "detected": True,
            "active_side": "Kedua Lengan" if other_joints else side,
            "active_joints": list(triplet),
            "secondary_joints": other_joints,
            "raw_angle": raw_angle,
            "smoothed_angle": angle,
            "secondary_angle": upper_arm_drift,
            "secondary_label": "Sudut Bukaan Siku-Bahu",
            "rom_percent": rom,
            "form_score": max(40, form_score),
            "feedback": feedback,
            "feedback_status": status,
            "vector_math": vmath,
            "confidence": conf,
            "voice_cue": voice_cue,
        }

    # ------------------------------------------------------------------
    # 2. SQUAT (Wajib Kalibrasi Berdiri Penuh + Penurunan Vertikal Pinggul Nyata)
    # ------------------------------------------------------------------
    def _analyze_squat(self, kp: Dict[int, Keypoint], now: float) -> Dict:
        # margin_bottom=0.97 menolak kaki yang sebenarnya terpotong di bawah layar webcam!
        side, triplet, conf = self._select_best_side(kp, (23, 25, 27), (24, 26, 28), margin_bottom=0.975)
        if conf < self.MIN_CONFIDENCE:
            self._fsm_phase = "WAITING_READY"
            self._ready_streak = 0
            return self._missing_joints_result("Mundur sedikit agar seluruh badan hingga mata kaki terlihat utuh")

        hip_pt, knee_pt, ankle_pt = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        raw_angle, vmath = calculate_angle_2d(hip_pt, knee_pt, ankle_pt)
        angle = self.smoother.update("primary", raw_angle)

        frontal = _is_frontal_view(kp)
        sh_idx = 11 if side == "Kiri" else 12
        torso_lean = 0.0
        spine_joints: List[int] = []
        if sh_idx in kp and kp[sh_idx].visibility > 0.4:
            spine_joints = [sh_idx, triplet[0]]
            raw_lean = calculate_vertical_angle(kp[sh_idx].xy, hip_pt)
            torso_lean = self.smoother.update("secondary", raw_lean)

        leg_len = max(60.0, ankle_pt[1] - hip_pt[1])
        standing_upright = (angle >= 158.0) and (hip_pt[1] < knee_pt[1] - 25.0) and (knee_pt[1] < ankle_pt[1] - 25.0)

        # GERBANG KALIBRASI AWAL: Pengguna WAJIB berdiri tegak utuh dulu sebelum squat pertama dihitung!
        if self._fsm_phase == "WAITING_READY":
            if standing_upright and torso_lean < 28.0:
                self._ready_streak += 1
                if self._ready_streak >= self.READY_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self._baseline_hip_y = hip_pt[1]
                    self.stage = "SIAP"
            else:
                self._ready_streak = 0
            return {
                "detected": True,
                "active_side": side,
                "active_joints": list(triplet),
                "secondary_joints": spine_joints,
                "raw_angle": raw_angle,
                "smoothed_angle": angle,
                "secondary_angle": torso_lean,
                "secondary_label": "Kemiringan Punggung",
                "rom_percent": 0.0,
                "form_score": 100,
                "feedback": "Berdiri tegak menghadap/menyamping kamera hingga status 'Siap'",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        # Perbarui tinggi berdiri acuan secara halus saat posisi berdiri tegak
        if standing_upright and self._fsm_phase == "EXTENDED":
            if self._baseline_hip_y is None:
                self._baseline_hip_y = hip_pt[1]
            else:
                self._baseline_hip_y = 0.85 * self._baseline_hip_y + 0.15 * hip_pt[1]

        rom = _map_rom(angle, 166.0, 88.0)
        form_score = 100
        feedback = "Postur squat stabil — jaga keseimbangan!"
        status = "good"
        voice_cue = ""

        if not frontal and torso_lean > 43.0:
            penalty = min(35, int((torso_lean - 43.0) * 1.3))
            form_score -= penalty
            feedback = "Punggung terlalu membungkuk ke depan! Tegakkan dada"
            status = "warning" if torso_lean < 53.0 else "error"
            self._had_posture_issue_in_rep = True
        elif frontal and all(i in kp and kp[i].visibility > 0.45 for i in (25, 26, 27, 28)):
            knee_w = abs(kp[25].x - kp[26].x)
            ank_w = max(20.0, abs(kp[27].x - kp[28].x))
            if angle < 140.0 and knee_w < ank_w * 0.72:
                form_score -= 22
                feedback = "Lutut menekuk ke dalam! Jaga lutut sejajar arah ujung kaki"
                status = "warning"
                self._had_posture_issue_in_rep = True

        # Pastikan pinggul benar-benar turun secara vertikal minimal 16% dari panjang kaki berdiri!
        hip_drop = (hip_pt[1] - self._baseline_hip_y) if self._baseline_hip_y is not None else 0.0
        standing_leg_span = max(80.0, ankle_pt[1] - (self._baseline_hip_y or hip_pt[1]))
        valid_hip_descent = hip_drop >= (0.16 * standing_leg_span)

        if self._fsm_phase == "EXTENDED":
            if angle < 148.0:
                if self._peak_angle_in_cycle is None:
                    self._rep_start_time = now
                self.stage = "TURUN"
                self._peak_angle_in_cycle = (
                    angle if self._peak_angle_in_cycle is None else min(self._peak_angle_in_cycle, angle)
                )
                if 98.0 < angle < 132.0 and status == "good":
                    feedback = "Turunkan pinggul sedikit lagi hingga paha sejajar lantai"
            else:
                if self._peak_angle_in_cycle is not None and 98.0 < self._peak_angle_in_cycle < 138.0:
                    feedback = "Squat kurang dalam! Turunkan pinggul hingga sudut lutut < 98°"
                    status = "warning"
                    form_score = min(form_score, 75)
                self._peak_angle_in_cycle = None
                self.stage = "SIAP"

            if angle <= 98.0 and valid_hip_descent:
                self._peak_streak += 1
                if self._peak_streak >= self.PEAK_DWELL_FRAMES:
                    self._fsm_phase = "CONTRACTED"
                    self._return_streak = 0
                    self.stage = "TAHAN BAWAH"
                    if status == "good":
                        feedback = "Kedalaman squat bagus! Dorong tumit untuk berdiri tegak"
            else:
                self._peak_streak = 0
        else:
            if angle > 112.0:
                self.stage = "NAIK"
            if standing_upright and angle >= 158.0:
                self._return_streak += 1
                if self._return_streak >= self.RETURN_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self._peak_streak = 0
                    self._return_streak = 0
                    self._peak_angle_in_cycle = None
                    if (now - self._last_rep_completed_at) >= self.MIN_REP_DURATION_SEC and (now - self._rep_start_time) >= 0.50:
                        self._last_rep_completed_at = now
                        self.rep_count += 1
                        if self._had_posture_issue_in_rep:
                            self.imperfect_reps += 1
                        else:
                            self.good_reps += 1
                        self.stage = "SELESAI"
                        feedback = f"Squat #{self.rep_count} mantap!"
                        status = "good"
                        voice_cue = f"{self.rep_count}"
                    self._had_posture_issue_in_rep = False
            else:
                self._return_streak = 0

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
            "secondary_joints": spine_joints,
            "raw_angle": raw_angle,
            "smoothed_angle": angle,
            "secondary_angle": torso_lean,
            "secondary_label": "Kemiringan Punggung",
            "rom_percent": rom,
            "form_score": max(40, form_score),
            "feedback": feedback,
            "feedback_status": status,
            "vector_math": vmath,
            "confidence": conf,
            "voice_cue": voice_cue,
        }

    # ------------------------------------------------------------------
    # 3. PUSH-UP (Wajib Posisi Tubuh Mendatar Horizontal!)
    # ------------------------------------------------------------------
    def _analyze_pushup(self, kp: Dict[int, Keypoint], now: float) -> Dict:
        side, triplet, conf = self._select_best_side(kp, (11, 13, 15), (12, 14, 16))
        if conf < self.MIN_CONFIDENCE:
            return self._missing_joints_result("Posisikan kamera dari arah samping agar lengan & tubuh terlihat")

        sh_pt, el_pt, wr_pt = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        raw_angle, vmath = calculate_angle_2d(sh_pt, el_pt, wr_pt)
        angle = self.smoother.update("primary", raw_angle)

        hip_idx = 23 if side == "Kiri" else 24
        ank_idx = 27 if side == "Kiri" else 28
        if hip_idx not in kp or kp[hip_idx].visibility < 0.4:
            return self._missing_joints_result("Tampilkan bahu hingga pinggul/kaki dari arah samping")

        # Cek bahwa tubuh memang mendatar (bukan sedang berdiri tegak di depan kamera!)
        ref_lower_pt = kp[ank_idx].xy if (ank_idx in kp and kp[ank_idx].visibility > 0.35) else kp[hip_idx].xy
        horiz_deg = calculate_vertical_angle(sh_pt, ref_lower_pt)
        if horiz_deg < 46.0:
            self._fsm_phase = "WAITING_READY"
            self._ready_streak = 0
            return {
                "detected": True,
                "active_side": side,
                "active_joints": list(triplet),
                "secondary_joints": [],
                "raw_angle": raw_angle,
                "smoothed_angle": angle,
                "secondary_angle": horiz_deg,
                "secondary_label": "Orientasi Mendatar",
                "rom_percent": 0.0,
                "form_score": 80,
                "feedback": "Ambil posisi plank atas mendatar di lantai untuk memulai Push-Up",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        body_line = 175.0
        body_joints: List[int] = []
        if ank_idx in kp and kp[ank_idx].visibility > 0.32:
            body_joints = [triplet[0], hip_idx, ank_idx]
            raw_body, _ = calculate_angle_2d(sh_pt, kp[hip_idx].xy, kp[ank_idx].xy)
            body_line = self.smoother.update("secondary", raw_body)

        if self._fsm_phase == "WAITING_READY":
            if angle >= 148.0:
                self._ready_streak += 1
                if self._ready_streak >= self.READY_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self.stage = "SIAP"
            else:
                self._ready_streak = 0
            return {
                "detected": True,
                "active_side": side,
                "active_joints": list(triplet),
                "secondary_joints": body_joints,
                "raw_angle": raw_angle,
                "smoothed_angle": angle,
                "secondary_angle": body_line,
                "secondary_label": "Kelurusan Garis Tubuh",
                "rom_percent": 0.0,
                "form_score": 100,
                "feedback": "Luruskan kedua lengan pada posisi plank atas hingga status 'Siap'",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        rom = _map_rom(angle, 160.0, 82.0)
        form_score = 100
        feedback = "Garis tubuh lurus — pertahankan kontrol!"
        status = "good"
        voice_cue = ""

        if body_line < 152.0:
            penalty = min(40, int((152.0 - body_line) * 1.4))
            form_score -= penalty
            feedback = "Pinggul melorot/menekuk! Luruskan garis bahu-pinggul-kaki"
            status = "warning" if body_line > 140.0 else "error"
            self._had_posture_issue_in_rep = True

        if self._fsm_phase == "EXTENDED":
            if angle < 142.0:
                if self._peak_angle_in_cycle is None:
                    self._rep_start_time = now
                self.stage = "TURUN"
                self._peak_angle_in_cycle = (
                    angle if self._peak_angle_in_cycle is None else min(self._peak_angle_in_cycle, angle)
                )
            else:
                if self._peak_angle_in_cycle is not None and 98.0 < self._peak_angle_in_cycle < 134.0:
                    feedback = "Turunkan dada lebih rendah hingga siku ~90 derajat"
                    status = "warning"
                    form_score = min(form_score, 76)
                self._peak_angle_in_cycle = None
                self.stage = "SIAP"

            if angle <= 96.0:
                self._peak_streak += 1
                if self._peak_streak >= self.PEAK_DWELL_FRAMES:
                    self._fsm_phase = "CONTRACTED"
                    self._return_streak = 0
                    self.stage = "TAHAN BAWAH"
                    if status == "good":
                        feedback = "Kedalaman push-up optimal! Dorong kembali ke atas"
            else:
                self._peak_streak = 0
        else:
            if angle > 110.0:
                self.stage = "ANGKAT"
            if angle >= 152.0:
                self._return_streak += 1
                if self._return_streak >= self.RETURN_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self._peak_streak = 0
                    self._return_streak = 0
                    self._peak_angle_in_cycle = None
                    if (now - self._last_rep_completed_at) >= self.MIN_REP_DURATION_SEC and (now - self._rep_start_time) >= 0.45:
                        self._last_rep_completed_at = now
                        self.rep_count += 1
                        if self._had_posture_issue_in_rep:
                            self.imperfect_reps += 1
                        else:
                            self.good_reps += 1
                        self.stage = "SELESAI"
                        feedback = f"Push-Up #{self.rep_count} sempurna!"
                        status = "good"
                        voice_cue = f"{self.rep_count}"
                    self._had_posture_issue_in_rep = False
            else:
                self._return_streak = 0

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
            "secondary_joints": body_joints,
            "raw_angle": raw_angle,
            "smoothed_angle": angle,
            "secondary_angle": body_line,
            "secondary_label": "Kelurusan Garis Tubuh",
            "rom_percent": rom,
            "form_score": max(40, form_score),
            "feedback": feedback,
            "feedback_status": status,
            "vector_math": vmath,
            "confidence": conf,
            "voice_cue": voice_cue,
        }

    # ------------------------------------------------------------------
    # 4. SHOULDER PRESS (Wajib Tangan Siap di Samping Bahu Lalu Dorong di Atas Kepala)
    # ------------------------------------------------------------------
    def _analyze_shoulder_press(self, kp: Dict[int, Keypoint], now: float) -> Dict:
        l_trip, r_trip = (11, 13, 15), (12, 14, 16)
        l_conf = _triplet_valid_conf(kp, l_trip)
        r_conf = _triplet_valid_conf(kp, r_trip)
        if max(l_conf, r_conf) < self.MIN_CONFIDENCE:
            return self._missing_joints_result("Tampilkan tubuh bagian atas & ruang tangan di atas kepala")

        both_visible = (l_conf >= self.MIN_CONFIDENCE and r_conf >= self.MIN_CONFIDENCE)
        side = "Kiri" if l_conf >= r_conf else "Kanan"
        triplet = l_trip if side == "Kiri" else r_trip
        other_joints = list(r_trip if side == "Kiri" else l_trip) if both_visible else []
        conf = max(l_conf, r_conf)

        raw_angle, vmath = calculate_angle_2d(kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy)
        asymmetry = 0.0
        if both_visible:
            l_ang, _ = calculate_angle_2d(kp[11].xy, kp[13].xy, kp[15].xy)
            r_ang, _ = calculate_angle_2d(kp[12].xy, kp[14].xy, kp[16].xy)
            raw_angle = (l_ang + r_ang) * 0.5
            asymmetry = self.smoother.update("secondary", abs(l_ang - r_ang))

        angle = self.smoother.update("primary", raw_angle)

        # Pergelangan tangan wajib berada di atas bahu (dan saat puncak, berada di atas tinggi hidung/kepala!)
        sh_y = kp[triplet[0]].y
        el_y = kp[triplet[1]].y
        wr_y = kp[triplet[2]].y
        head_y = kp[0].y if (0 in kp and kp[0].visibility > 0.4) else (sh_y - 40.0)

        hands_at_rack = (wr_y < sh_y + 18.0) and (wr_y < el_y) and (angle <= 108.0)
        hands_overhead = (wr_y < head_y) and (el_y < sh_y + 5.0)

        if self._fsm_phase == "WAITING_READY":
            if hands_at_rack:
                self._ready_streak += 1
                if self._ready_streak >= self.READY_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self.stage = "SIAP"
            else:
                self._ready_streak = 0
            return {
                "detected": True,
                "active_side": "Kedua Lengan" if both_visible else side,
                "active_joints": list(triplet),
                "secondary_joints": other_joints,
                "raw_angle": raw_angle,
                "smoothed_angle": angle,
                "secondary_angle": asymmetry,
                "secondary_label": "Selisih Simetri Kiri-Kanan",
                "rom_percent": 0.0,
                "form_score": 100,
                "feedback": "Angkat tangan menekuk di samping bahu/telinga untuk memulai Shoulder Press",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        rom = _map_rom(angle, 78.0, 160.0) if wr_y < sh_y + 25.0 else 0.0
        form_score = 100
        feedback = "Dorong kedua tangan lurus tinggi ke atas kepala"
        status = "good"
        voice_cue = ""

        # Jika pengguna menurunkan tangan ke pinggang (batal press), kembalikan ke WAITING_READY tanpa hitung rep!
        if wr_y > sh_y + 45.0:
            self._fsm_phase = "WAITING_READY"
            self._ready_streak = 0
            self.stage = "AMBIL POSISI"
            return {
                "detected": True,
                "active_side": "Kedua Lengan" if both_visible else side,
                "active_joints": list(triplet),
                "secondary_joints": other_joints,
                "raw_angle": raw_angle,
                "smoothed_angle": angle,
                "secondary_angle": asymmetry,
                "secondary_label": "Selisih Simetri Kiri-Kanan",
                "rom_percent": 0.0,
                "form_score": 100,
                "feedback": "Angkat kembali tangan ke samping bahu untuk memulai Shoulder Press",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        if asymmetry > 24.0:
            form_score -= min(30, int((asymmetry - 24.0) * 1.2))
            feedback = "Tinggi dorongan tangan kiri & kanan kurang seimbang!"
            status = "warning"
            self._had_posture_issue_in_rep = True

        if self._fsm_phase == "EXTENDED":
            if angle > 106.0:
                if self._peak_streak == 0:
                    self._rep_start_time = now
                self.stage = "ANGKAT"
            else:
                self.stage = "SIAP"

            if hands_overhead and angle >= 146.0:
                self._peak_streak += 1
                if self._peak_streak >= self.PEAK_DWELL_FRAMES:
                    self._fsm_phase = "CONTRACTED"
                    self._return_streak = 0
                    self.stage = "PUNCAK ATAS"
                    if status == "good":
                        feedback = "Ekstensi penuh! Turunkan kembali sejajar bahu"
            else:
                self._peak_streak = 0
        else:
            if angle < 138.0:
                self.stage = "TURUN"
            if hands_at_rack and angle <= 106.0:
                self._return_streak += 1
                if self._return_streak >= self.RETURN_DWELL_FRAMES:
                    self._fsm_phase = "EXTENDED"
                    self._peak_streak = 0
                    self._return_streak = 0
                    if (now - self._last_rep_completed_at) >= self.MIN_REP_DURATION_SEC:
                        self._last_rep_completed_at = now
                        self.rep_count += 1
                        if self._had_posture_issue_in_rep:
                            self.imperfect_reps += 1
                        else:
                            self.good_reps += 1
                        self.stage = "SELESAI"
                        feedback = f"Shoulder Press #{self.rep_count} selesai!"
                        status = "good"
                        voice_cue = f"{self.rep_count}"
                    self._had_posture_issue_in_rep = False
            else:
                self._return_streak = 0

        return {
            "detected": True,
            "active_side": "Kedua Lengan" if both_visible else side,
            "active_joints": list(triplet),
            "secondary_joints": other_joints,
            "raw_angle": raw_angle,
            "smoothed_angle": angle,
            "secondary_angle": asymmetry,
            "secondary_label": "Selisih Simetri Kiri-Kanan",
            "rom_percent": rom,
            "form_score": max(40, form_score),
            "feedback": feedback,
            "feedback_status": status,
            "vector_math": vmath,
            "confidence": conf,
            "voice_cue": voice_cue,
        }

    # ------------------------------------------------------------------
    # 5. PLANK
    # ------------------------------------------------------------------
    def _analyze_plank(self, kp: Dict[int, Keypoint], dt: float) -> Dict:
        side, triplet, conf = self._select_best_side(kp, (11, 23, 27), (12, 24, 28))
        if conf < self.MIN_CONFIDENCE:
            return self._missing_joints_result("Posisikan kamera dari samping agar bahu, pinggul & kaki terlihat")

        sh_pt, hip_pt, ank_pt = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        raw_angle, vmath = calculate_angle_2d(sh_pt, hip_pt, ank_pt)
        body_angle = self.smoother.update("primary", raw_angle)

        torso_vertical_deg = calculate_vertical_angle(sh_pt, ank_pt)
        is_horizontal = torso_vertical_deg > 52.0

        arm_joints = [11, 13, 15] if side == "Kiri" else [12, 14, 16]
        if not all(i in kp and kp[i].visibility > 0.35 for i in arm_joints):
            arm_joints = []

        voice_cue = ""
        if not is_horizontal:
            self.stage = "AMBIL POSISI"
            self._ready_streak = 0
            return {
                "detected": True,
                "active_side": side,
                "active_joints": list(triplet),
                "secondary_joints": arm_joints,
                "raw_angle": raw_angle,
                "smoothed_angle": body_angle,
                "secondary_angle": torso_vertical_deg,
                "secondary_label": "Sudut Horizontal Tubuh",
                "rom_percent": 0.0,
                "form_score": 75,
                "feedback": "Ambil posisi plank mendatar di lantai untuk memulai penghitung waktu",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        rom = _map_rom(body_angle, 140.0, 176.0)
        if body_angle >= 160.0:
            self._ready_streak += 1
            if self._ready_streak >= self.READY_DWELL_FRAMES:
                prev_milestone = int(self.hold_seconds) // 10
                self.hold_seconds += dt
                new_milestone = int(self.hold_seconds) // 10
                if new_milestone > prev_milestone and int(self.hold_seconds) >= 10:
                    voice_cue = f"{int(self.hold_seconds)} detik"
                self.stage = "TAHAN"
                feedback = f"Postur plank lurus sempurna! Pertahankan ({self.hold_seconds:.1f} dtk)"
            else:
                self.stage = "SIAP"
                feedback = "Posisi plank terdeteksi, tahan stabil..."
            form_score = min(100, int(85 + (body_angle - 160.0) * 0.85))
            status = "good"
        else:
            self.stage = "KOREKSI"
            form_score = max(45, int(80 - (160.0 - body_angle) * 1.5))
            feedback = "Waktu dijeda — luruskan kembali punggung dan pinggul Anda!"
            status = "warning" if body_angle >= 148.0 else "error"

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
            "secondary_joints": arm_joints,
            "raw_angle": raw_angle,
            "smoothed_angle": body_angle,
            "secondary_angle": torso_vertical_deg,
            "secondary_label": "Sudut Horizontal Tubuh",
            "rom_percent": rom,
            "form_score": form_score,
            "feedback": feedback,
            "feedback_status": status,
            "vector_math": vmath,
            "confidence": conf,
            "voice_cue": voice_cue,
        }

    def _missing_joints_result(self, msg: str) -> Dict:
        return {
            "detected": False,
            "active_side": "-",
            "active_joints": [],
            "secondary_joints": [],
            "raw_angle": 0.0,
            "smoothed_angle": 0.0,
            "secondary_angle": 0.0,
            "secondary_label": "-",
            "rom_percent": 0.0,
            "form_score": 0,
            "feedback": msg,
            "feedback_status": "info",
            "vector_math": {},
            "confidence": 0.0,
            "voice_cue": "",
        }

    def _build_payload(self, meta: Dict, **kwargs) -> Dict:
        avg_score = (
            int(round(sum(self._score_history) / len(self._score_history)))
            if self._score_history
            else 100
        )
        if meta["is_isometric"]:
            calories = round(self.hold_seconds * float(meta.get("kcal_per_sec", 0.08)), 2)
        else:
            calories = round(self.rep_count * float(meta.get("kcal_per_rep", 0.45)), 2)

        active_joints: List[int] = kwargs.get("active_joints", [])
        joint_names = [LANDMARK_NAMES.get(j, f"Sendi #{j}") for j in active_joints]

        return {
            "exercise_id": self.exercise_id,
            "exercise_name": meta["name"],
            "category": meta["category"],
            "is_isometric": meta["is_isometric"],
            "default_target": meta.get("default_target", 10),
            "tips": meta["tips"],
            "target_joints_label": meta["target_joints_label"],
            "detected": kwargs["detected"],
            "rep_count": self.rep_count,
            "good_reps": self.good_reps,
            "imperfect_reps": self.imperfect_reps,
            "hold_seconds": round(self.hold_seconds, 1),
            "stage": self.stage,
            "primary_angle": round(float(kwargs["smoothed_angle"]), 1),
            "raw_angle": round(float(kwargs["raw_angle"]), 1),
            "secondary_angle": round(float(kwargs.get("secondary_angle", 0.0)), 1),
            "secondary_label": kwargs.get("secondary_label", "-"),
            "rom_percent": kwargs["rom_percent"],
            "form_score": kwargs["form_score"],
            "avg_form_score": avg_score,
            "calories": calories,
            "elapsed_sec": int(round(self.active_duration_sec)),
            "feedback": kwargs["feedback"],
            "feedback_status": kwargs["feedback_status"],
            "active_side": kwargs["active_side"],
            "active_joints": active_joints,
            "secondary_joints": kwargs.get("secondary_joints", []),
            "active_joint_names": joint_names,
            "confidence": round(float(kwargs.get("confidence", 0.0)) * 100.0, 1),
            "vector_math": kwargs.get("vector_math", {}),
            "angle_history": self._angle_history[-45:],
            "voice_cue": kwargs.get("voice_cue", ""),
        }
