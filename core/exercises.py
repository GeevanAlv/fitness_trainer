"""
Modul Analisis Biomekanika & Koreksi Postur Olahraga (Finite State Machine)
---------------------------------------------------------------------------
Mendukung 5 jenis latihan:
1. Bicep Curl       (Sudut Bahu - Siku - Pergelangan + stabilitas lengan atas)
2. Squat            (Sudut Pinggul - Lutut - Engkel + kemiringan punggung)
3. Push-Up          (Sudut Bahu - Siku - Pergelangan + kelurusan garis tubuh)
4. Shoulder Press   (Sudut Bahu - Siku - Pergelangan + keseimbangan kiri-kanan)
5. Plank            (Kelurusan Bahu - Pinggul - Engkel + penghitung waktu isometrik)
"""

from __future__ import annotations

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
        "angle_range": [38, 160],
        "tips": "Berdiri menyamping atau serong 45° ke kamera. Jaga siku tetap rapat di samping pinggang saat mengangkat beban.",
    },
    "squat": {
        "id": "squat",
        "name": "Squat",
        "category": "Kekuatan Kaki & Glutes",
        "is_isometric": False,
        "kcal_per_rep": 0.65,
        "target_joints_label": "Pinggul - Lutut - Pergelangan Kaki",
        "angle_range": [82, 168],
        "tips": "Pastikan seluruh badan hingga mata kaki terlihat kamera (berdiri agak menyamping). Jaga dada tetap tegak.",
    },
    "pushup": {
        "id": "pushup",
        "name": "Push-Up",
        "category": "Dada, Bahu & Triceps",
        "is_isometric": False,
        "kcal_per_rep": 0.55,
        "target_joints_label": "Bahu - Siku - Pergelangan + Garis Tubuh",
        "angle_range": [78, 162],
        "tips": "Posisikan kamera dari samping agar garis lurus bahu, pinggul, dan mata kaki dapat dianalisis.",
    },
    "shoulder_press": {
        "id": "shoulder_press",
        "name": "Shoulder Press",
        "category": "Bahu & Lengan Atas",
        "is_isometric": False,
        "kcal_per_rep": 0.45,
        "target_joints_label": "Bahu - Siku - Pergelangan (Simetri Kiri & Kanan)",
        "angle_range": [72, 165],
        "tips": "Menghadap lurus ke kamera. Dorong kedua tangan ke atas kepala secara seimbang hingga lengan lurus.",
    },
    "plank": {
        "id": "plank",
        "name": "Plank (Tahan Postur)",
        "category": "Otot Inti (Core Stability)",
        "is_isometric": True,
        "kcal_per_sec": 0.08,
        "target_joints_label": "Bahu - Pinggul - Pergelangan Kaki",
        "angle_range": [162, 180],
        "tips": "Posisikan kamera dari samping. Waktu hanya bertambah selama garis bahu-pinggul-kaki tetap lurus!",
    },
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _map_rom(angle: float, angle_at_0_pct: float, angle_at_100_pct: float) -> float:
    if abs(angle_at_100_pct - angle_at_0_pct) < 1e-6:
        return 0.0
    pct = (angle - angle_at_0_pct) / (angle_at_100_pct - angle_at_0_pct) * 100.0
    return round(_clamp(pct, 0.0, 100.0), 1)


class ExerciseAnalyzer:
    """
    Mesin Finite State Machine (FSM) untuk menghitung repetisi, skor akurasi postur,
    estimasi kalori, dan menghasilkan umpan balik koreksi postur secara real-time.
    """

    def __init__(self, exercise_id: str = "bicep_curl") -> None:
        self.exercise_id: str = exercise_id if exercise_id in EXERCISE_CATALOG else "bicep_curl"
        self.smoother = EMASmoother(alpha=0.35)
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
        self.stage: str = "SIAP"
        self._fsm_phase: str = "EXTENDED"  # EXTENDED -> CONTRACTED -> EXTENDED
        self._peak_angle_in_cycle: Optional[float] = None
        self._had_posture_issue_in_rep: bool = False
        self._last_time: Optional[float] = None
        self._session_start: float = time.monotonic()
        self._score_history: List[float] = []
        self._angle_history: List[float] = []
        self._last_voice_event: str = ""

    def _select_best_side(
        self,
        keypoints: Dict[int, Keypoint],
        left_triplet: Tuple[int, int, int],
        right_triplet: Tuple[int, int, int],
    ) -> Tuple[str, Tuple[int, int, int], float]:
        l_conf = min((keypoints[i].visibility for i in left_triplet if i in keypoints), default=0.0)
        r_conf = min((keypoints[i].visibility for i in right_triplet if i in keypoints), default=0.0)
        if len([i for i in left_triplet if i in keypoints]) < 3:
            l_conf = 0.0
        if len([i for i in right_triplet if i in keypoints]) < 3:
            r_conf = 0.0

        if l_conf >= r_conf:
            return "Kiri", left_triplet, l_conf
        return "Kanan", right_triplet, r_conf

    def update(
        self,
        keypoints: Dict[int, Keypoint],
        timestamp_sec: Optional[float] = None,
    ) -> Dict:
        now = timestamp_sec if timestamp_sec is not None else time.monotonic()
        dt = 0.0 if self._last_time is None else max(0.0, min(0.25, now - self._last_time))
        self._last_time = now

        meta = EXERCISE_CATALOG[self.exercise_id]
        voice_cue = ""

        if not keypoints:
            return self._build_payload(
                meta=meta,
                detected=False,
                active_side="-",
                active_joints=[],
                raw_angle=0.0,
                smoothed_angle=0.0,
                secondary_angle=0.0,
                rom_percent=0.0,
                form_score=0,
                feedback="Tubuh belum terdeteksi — posisikan badan di depan kamera",
                feedback_status="info",
                vector_math={},
                confidence=0.0,
                voice_cue="",
            )

        if self.exercise_id == "bicep_curl":
            res = self._analyze_bicep_curl(keypoints)
        elif self.exercise_id == "squat":
            res = self._analyze_squat(keypoints)
        elif self.exercise_id == "pushup":
            res = self._analyze_pushup(keypoints)
        elif self.exercise_id == "shoulder_press":
            res = self._analyze_shoulder_press(keypoints)
        else:
            res = self._analyze_plank(keypoints, dt)

        if res["detected"]:
            self._score_history.append(float(res["form_score"]))
            if len(self._score_history) > 600:
                self._score_history = self._score_history[-600:]
            self._angle_history.append(round(float(res["smoothed_angle"]), 1))
            if len(self._angle_history) > 90:
                self._angle_history = self._angle_history[-90:]
            voice_cue = res.get("voice_cue", "")

        return self._build_payload(meta=meta, **res)

    # ------------------------------------------------------------------
    # 1. BICEP CURL
    # ------------------------------------------------------------------
    def _analyze_bicep_curl(self, kp: Dict[int, Keypoint]) -> Dict:
        side, triplet, conf = self._select_best_side(kp, (11, 13, 15), (12, 14, 16))
        if conf < 0.35:
            return self._missing_joints_result("Tampilkan bahu, siku, dan pergelangan tangan lebih jelas")

        a, b, c = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        raw_angle, vmath = calculate_angle_2d(a, b, c)
        angle = self.smoother.update("primary", raw_angle)

        # Cek stabilitas lengan atas (Hip - Shoulder - Elbow)
        hip_idx = 23 if side == "Kiri" else 24
        upper_arm_drift = 0.0
        if hip_idx in kp and kp[hip_idx].visibility > 0.3:
            raw_drift, _ = calculate_angle_2d(kp[hip_idx].xy, a, b)
            upper_arm_drift = self.smoother.update("secondary", raw_drift)

        rom = _map_rom(angle, 160.0, 40.0)
        form_score = 100
        feedback = "Postur lengan stabil — lanjutkan gerakan!"
        status = "good"
        voice_cue = ""

        if upper_arm_drift > 32.0:
            penalty = min(35, int((upper_arm_drift - 32.0) * 1.4))
            form_score -= penalty
            feedback = "Siku terlalu maju! Rapatkan siku di samping badan"
            status = "warning" if upper_arm_drift < 45 else "error"
            self._had_posture_issue_in_rep = True

        # FSM Repetisi Bicep Curl: Lurus (> 150°) -> Tekuk (< 52°) -> Lurus (> 148°)
        if self._fsm_phase == "EXTENDED":
            if angle < 135:
                self.stage = "ANGKAT (CONCENTRIC)"
                self._peak_angle_in_cycle = (
                    angle if self._peak_angle_in_cycle is None else min(self._peak_angle_in_cycle, angle)
                )
            else:
                if self._peak_angle_in_cycle is not None and self._peak_angle_in_cycle > 68 and self._peak_angle_in_cycle < 118:
                    feedback = "Tekuk siku lebih penuh ke arah bahu agar kontraksi maksimal!"
                    status = "warning"
                    form_score = min(form_score, 78)
                self._peak_angle_in_cycle = None
                self.stage = "SIAP / LURUS"

            if angle <= 60.0:
                self._fsm_phase = "CONTRACTED"
                self.stage = "PUNCAK KONTRAKSI"
                if status == "good":
                    feedback = "Kontraksi penuh! Turunkan perlahan"
        else:  # CONTRACTED
            if angle > 74.0:
                self.stage = "TURUN (ECCENTRIC)"
            if angle >= 146.0:
                self._fsm_phase = "EXTENDED"
                self._peak_angle_in_cycle = None
                self.rep_count += 1
                if self._had_posture_issue_in_rep:
                    self.imperfect_reps += 1
                else:
                    self.good_reps += 1
                self._had_posture_issue_in_rep = False
                self.stage = "REPETISI SELESAI"
                feedback = f"Repetisi #{self.rep_count} tercatat dengan baik!"
                status = "good"
                voice_cue = f"{self.rep_count}"

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
            "raw_angle": raw_angle,
            "smoothed_angle": angle,
            "secondary_angle": upper_arm_drift,
            "secondary_label": "Ayunan Siku-Bahu",
            "rom_percent": rom,
            "form_score": max(40, form_score),
            "feedback": feedback,
            "feedback_status": status,
            "vector_math": vmath,
            "confidence": conf,
            "voice_cue": voice_cue,
        }

    # ------------------------------------------------------------------
    # 2. SQUAT
    # ------------------------------------------------------------------
    def _analyze_squat(self, kp: Dict[int, Keypoint]) -> Dict:
        side, triplet, conf = self._select_best_side(kp, (23, 25, 27), (24, 26, 28))
        if conf < 0.35:
            return self._missing_joints_result("Mundur sedikit agar pinggul, lutut, dan mata kaki terlihat")

        hip_pt, knee_pt, ankle_pt = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        raw_angle, vmath = calculate_angle_2d(hip_pt, knee_pt, ankle_pt)
        angle = self.smoother.update("primary", raw_angle)

        # Kemiringan punggung (Bahu - Pinggul terhadap sumbu vertikal)
        sh_idx = 11 if side == "Kiri" else 12
        torso_lean = 0.0
        if sh_idx in kp and kp[sh_idx].visibility > 0.3:
            raw_lean = calculate_vertical_angle(kp[sh_idx].xy, hip_pt)
            torso_lean = self.smoother.update("secondary", raw_lean)

        rom = _map_rom(angle, 168.0, 88.0)
        form_score = 100
        feedback = "Postur squat stabil — jaga keseimbangan!"
        status = "good"
        voice_cue = ""

        if torso_lean > 43.0:
            penalty = min(35, int((torso_lean - 43.0) * 1.3))
            form_score -= penalty
            feedback = "Punggung terlalu condong ke depan! Tegakkan dada"
            status = "warning" if torso_lean < 54 else "error"
            self._had_posture_issue_in_rep = True

        if angle < 68.0:
            feedback = "Squat terlalu rendah — hati-hati tekanan berlebih pada lutut"
            status = "warning"
            form_score = min(form_score, 85)

        if self._fsm_phase == "EXTENDED":
            if angle < 150.0:
                self.stage = "TURUN (ECCENTRIC)"
                self._peak_angle_in_cycle = (
                    angle if self._peak_angle_in_cycle is None else min(self._peak_angle_in_cycle, angle)
                )
                if 102.0 < angle < 132.0 and status == "good":
                    feedback = "Turunkan pinggul sedikit lagi hingga paha sejajar lantai"
            else:
                if self._peak_angle_in_cycle is not None and 102.0 < self._peak_angle_in_cycle < 140.0:
                    feedback = "Squat kurang dalam! Tekuk lutut hingga sudut < 100 derajat"
                    status = "warning"
                    form_score = min(form_score, 75)
                self._peak_angle_in_cycle = None
                self.stage = "BERDIRI TEGAK"

            if angle <= 100.0:
                self._fsm_phase = "CONTRACTED"
                self.stage = "POSISI BAWAH"
                if status == "good":
                    feedback = "Kedalaman squat bagus! Dorong tumit untuk berdiri"
        else:
            if angle > 112.0:
                self.stage = "NAIK (CONCENTRIC)"
            if angle >= 158.0:
                self._fsm_phase = "EXTENDED"
                self._peak_angle_in_cycle = None
                self.rep_count += 1
                if self._had_posture_issue_in_rep:
                    self.imperfect_reps += 1
                else:
                    self.good_reps += 1
                self._had_posture_issue_in_rep = False
                self.stage = "REPETISI SELESAI"
                feedback = f"Squat #{self.rep_count} mantap!"
                status = "good"
                voice_cue = f"{self.rep_count}"

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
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
    # 3. PUSH-UP
    # ------------------------------------------------------------------
    def _analyze_pushup(self, kp: Dict[int, Keypoint]) -> Dict:
        side, triplet, conf = self._select_best_side(kp, (11, 13, 15), (12, 14, 16))
        if conf < 0.35:
            return self._missing_joints_result("Posisikan kamera dari samping agar lengan & tubuh terlihat")

        sh_pt, el_pt, wr_pt = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        raw_angle, vmath = calculate_angle_2d(sh_pt, el_pt, wr_pt)
        angle = self.smoother.update("primary", raw_angle)

        # Kelurusan garis badan (Bahu - Pinggul - Mata Kaki)
        hip_idx = 23 if side == "Kiri" else 24
        ank_idx = 27 if side == "Kiri" else 28
        body_line = 175.0
        if hip_idx in kp and ank_idx in kp and kp[hip_idx].visibility > 0.28 and kp[ank_idx].visibility > 0.28:
            raw_body, _ = calculate_angle_2d(sh_pt, kp[hip_idx].xy, kp[ank_idx].xy)
            body_line = self.smoother.update("secondary", raw_body)

        rom = _map_rom(angle, 162.0, 82.0)
        form_score = 100
        feedback = "Garis tubuh lurus — pertahankan kontrol!"
        status = "good"
        voice_cue = ""

        if body_line < 152.0:
            penalty = min(40, int((152.0 - body_line) * 1.4))
            form_score -= penalty
            feedback = "Pinggul menekuk/turun! Kencangkan perut agar punggung lurus"
            status = "warning" if body_line > 140 else "error"
            self._had_posture_issue_in_rep = True

        if self._fsm_phase == "EXTENDED":
            if angle < 145.0:
                self.stage = "TURUN"
                self._peak_angle_in_cycle = (
                    angle if self._peak_angle_in_cycle is None else min(self._peak_angle_in_cycle, angle)
                )
            else:
                if self._peak_angle_in_cycle is not None and 96.0 < self._peak_angle_in_cycle < 135.0:
                    feedback = "Turunkan dada lebih dekat ke lantai (siku ~90 derajat)"
                    status = "warning"
                    form_score = min(form_score, 76)
                self._peak_angle_in_cycle = None
                self.stage = "POSISI PLANK ATAS"

            if angle <= 95.0:
                self._fsm_phase = "CONTRACTED"
                self.stage = "BAWAH (90 DEG)"
                if status == "good":
                    feedback = "Kedalaman push-up optimal! Dorong ke atas"
        else:
            if angle > 108.0:
                self.stage = "DORONG NAIK"
            if angle >= 154.0:
                self._fsm_phase = "EXTENDED"
                self._peak_angle_in_cycle = None
                self.rep_count += 1
                if self._had_posture_issue_in_rep:
                    self.imperfect_reps += 1
                else:
                    self.good_reps += 1
                self._had_posture_issue_in_rep = False
                self.stage = "REPETISI SELESAI"
                feedback = f"Push-Up #{self.rep_count} sempurna!"
                status = "good"
                voice_cue = f"{self.rep_count}"

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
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
    # 4. SHOULDER PRESS
    # ------------------------------------------------------------------
    def _analyze_shoulder_press(self, kp: Dict[int, Keypoint]) -> Dict:
        side, triplet, conf = self._select_best_side(kp, (11, 13, 15), (12, 14, 16))
        if conf < 0.35:
            return self._missing_joints_result("Tampilkan tubuh bagian atas & rentang tangan di atas kepala")

        raw_angle, vmath = calculate_angle_2d(kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy)
        angle = self.smoother.update("primary", raw_angle)

        # Cek simetri lengan kiri vs kanan jika keduanya terlihat
        asymmetry = 0.0
        if all(i in kp and kp[i].visibility > 0.35 for i in (11, 13, 15, 12, 14, 16)):
            l_ang, _ = calculate_angle_2d(kp[11].xy, kp[13].xy, kp[15].xy)
            r_ang, _ = calculate_angle_2d(kp[12].xy, kp[14].xy, kp[16].xy)
            asymmetry = self.smoother.update("secondary", abs(l_ang - r_ang))

        rom = _map_rom(angle, 75.0, 165.0)
        form_score = 100
        feedback = "Dorong beban lurus ke atas kepala dengan stabil"
        status = "good"
        voice_cue = ""

        if asymmetry > 24.0:
            form_score -= min(30, int((asymmetry - 24.0) * 1.2))
            feedback = "Tinggi dorongan tangan kiri & kanan kurang seimbang!"
            status = "warning"
            self._had_posture_issue_in_rep = True

        # Pada Shoulder Press: Posisi awal siku tertekuk (~70-95°), puncak lurus di atas (>156°)
        # Pastikan pergelangan tangan memang berada di atas bahu (y pergelangan < y bahu)
        wrist_above_shoulder = kp[triplet[2]].y < kp[triplet[0]].y + 20

        if self._fsm_phase == "EXTENDED":  # di sini EXTENDED berarti posisi siap di bahu
            if angle <= 98.0 and wrist_above_shoulder:
                self.stage = "SIAP DI BAHU"
            elif wrist_above_shoulder and angle > 98.0:
                self.stage = "DORONG KE ATAS"

            if wrist_above_shoulder and angle >= 150.0:
                self._fsm_phase = "CONTRACTED"
                self.stage = "PUNCAK ATAS"
                if status == "good":
                    feedback = "Ekstensi penuh! Turunkan kembali sejajar telinga/bahu"
        else:
            if angle < 140.0:
                self.stage = "TURUN TERKONTROL"
            if angle <= 104.0:
                self._fsm_phase = "EXTENDED"
                self.rep_count += 1
                if self._had_posture_issue_in_rep:
                    self.imperfect_reps += 1
                else:
                    self.good_reps += 1
                self._had_posture_issue_in_rep = False
                self.stage = "REPETISI SELESAI"
                feedback = f"Shoulder Press #{self.rep_count} selesai!"
                status = "good"
                voice_cue = f"{self.rep_count}"

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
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
    # 5. PLANK (Isometric Hold Timer)
    # ------------------------------------------------------------------
    def _analyze_plank(self, kp: Dict[int, Keypoint], dt: float) -> Dict:
        side, triplet, conf = self._select_best_side(kp, (11, 23, 27), (12, 24, 28))
        if conf < 0.35:
            return self._missing_joints_result("Posisikan kamera dari samping agar bahu, pinggul & kaki terlihat")

        sh_pt, hip_pt, ank_pt = kp[triplet[0]].xy, kp[triplet[1]].xy, kp[triplet[2]].xy
        raw_angle, vmath = calculate_angle_2d(sh_pt, hip_pt, ank_pt)
        body_angle = self.smoother.update("primary", raw_angle)

        # Pastikan tubuh memang dalam orientasi horizontal (bukan berdiri lurus!)
        torso_vertical_deg = calculate_vertical_angle(sh_pt, ank_pt)
        is_horizontal = torso_vertical_deg > 52.0

        voice_cue = ""
        if not is_horizontal:
            self.stage = "PERSIAPAN PLANK"
            return {
                "detected": True,
                "active_side": side,
                "active_joints": list(triplet),
                "raw_angle": raw_angle,
                "smoothed_angle": body_angle,
                "secondary_angle": torso_vertical_deg,
                "secondary_label": "Sudut Horizontal Tubuh",
                "rom_percent": 0.0,
                "form_score": 70,
                "feedback": "Ambil posisi plank mendatar untuk memulai penghitung waktu",
                "feedback_status": "info",
                "vector_math": vmath,
                "confidence": conf,
                "voice_cue": "",
            }

        rom = _map_rom(body_angle, 140.0, 176.0)
        if body_angle >= 160.0:
            prev_milestone = int(self.hold_seconds) // 10
            self.hold_seconds += dt
            new_milestone = int(self.hold_seconds) // 10
            if new_milestone > prev_milestone and int(self.hold_seconds) >= 10:
                voice_cue = f"{int(self.hold_seconds)} detik"
            self.stage = "TAHAN POSTUR"
            form_score = min(100, int(85 + (body_angle - 160.0) * 0.85))
            feedback = f"Postur plank lurus sempurna! Pertahankan ({self.hold_seconds:.1f} dtk)"
            status = "good"
        else:
            self.stage = "KOREKSI PINGGUL"
            form_score = max(45, int(80 - (160.0 - body_angle) * 1.5))
            feedback = "Timer dijeda — luruskan garis punggung dan pinggul Anda!"
            status = "warning" if body_angle >= 148.0 else "error"

        return {
            "detected": True,
            "active_side": side,
            "active_joints": list(triplet),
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

        elapsed_sec = int(time.monotonic() - self._session_start)

        return {
            "exercise_id": self.exercise_id,
            "exercise_name": meta["name"],
            "category": meta["category"],
            "is_isometric": meta["is_isometric"],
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
            "elapsed_sec": elapsed_sec,
            "feedback": kwargs["feedback"],
            "feedback_status": kwargs["feedback_status"],
            "active_side": kwargs["active_side"],
            "active_joints": active_joints,
            "active_joint_names": joint_names,
            "confidence": round(float(kwargs.get("confidence", 0.0)) * 100.0, 1),
            "vector_math": kwargs.get("vector_math", {}),
            "angle_history": self._angle_history[-45:],
            "voice_cue": kwargs.get("voice_cue", ""),
        }
