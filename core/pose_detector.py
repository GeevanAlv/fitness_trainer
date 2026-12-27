"""
Modul Deteksi Pose Tubuh (MediaPipe BlazePose 33 Landmarks) & Visualisasi Skeleton OpenCV
-----------------------------------------------------------------------------------------
Kompatibel penuh dengan MediaPipe Tasks Vision API modern (`PoseLandmarker`, MediaPipe >= 0.10 / 1.x)
maupun legacy `mp.solutions.pose` (misalnya di lingkungan Google Colab lama).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np


# Indeks standar 33 titik BlazePose (MediaPipe Pose)
LANDMARK_NAMES: Dict[int, str] = {
    0: "Hidung",
    11: "Bahu Kiri",
    12: "Bahu Kanan",
    13: "Siku Kiri",
    14: "Siku Kanan",
    15: "Pergelangan Kiri",
    16: "Pergelangan Kanan",
    23: "Pinggul Kiri",
    24: "Pinggul Kanan",
    25: "Lutut Kiri",
    26: "Lutut Kanan",
    27: "Engkel Kiri",
    28: "Engkel Kanan",
}

# Koneksi tulang utama tubuh untuk visualisasi skeleton yang bersih
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (11, 12),  # Garis bahu
    (11, 13), (13, 15),  # Lengan kiri
    (12, 14), (14, 16),  # Lengan kanan
    (11, 23), (12, 24),  # Torso kiri & kanan
    (23, 24),  # Garis pinggul
    (23, 25), (25, 27),  # Kaki kiri
    (24, 26), (26, 28),  # Kaki kanan
    (27, 29), (29, 31), (27, 31),  # Telapak kiri
    (28, 30), (30, 32), (28, 32),  # Telapak kanan
]


@dataclass
class Keypoint:
    idx: int
    x: float          # Koordinat piksel X
    y: float          # Koordinat piksel Y
    x_norm: float     # Koordinat ternormalisasi [0..1]
    y_norm: float     # Koordinat ternormalisasi [0..1]
    z: float          # Kedalaman relatif
    visibility: float # Confidence / visibilitas [0..1]

    @property
    def xy(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def xy_int(self) -> Tuple[int, int]:
        return (int(round(self.x)), int(round(self.y)))


class PoseDetector:
    """
    Pembungkus (Wrapper) Detektor Pose Tubuh berbasis MediaPipe BlazePose.
    """

    def __init__(
        self,
        model_variant: str = "full",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_variant = model_variant
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._last_ts_ms: int = 0
        self._backend: str = "tasks"
        self._landmarker = None
        self._legacy_pose = None

        self._init_detector()

    def _resolve_model_path(self) -> str:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, "models")
        preferred = (
            "pose_landmarker_lite.task"
            if self.model_variant == "lite"
            else "pose_landmarker_full.task"
        )
        fallback = "pose_landmarker_lite.task"
        pref_path = os.path.join(models_dir, preferred)
        if os.path.exists(pref_path):
            return pref_path
        fb_path = os.path.join(models_dir, fallback)
        if os.path.exists(fb_path):
            return fb_path

        # Jika belum terunduh, panggil setup_models otomatis
        from setup_models import ensure_models
        return ensure_models(only_lite=(self.model_variant == "lite"))

    def _init_detector(self) -> None:
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = self._resolve_model_path()
            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self.min_detection_confidence,
                min_pose_presence_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
            self._backend = "tasks"
        elif hasattr(mp, "solutions"):
            self._legacy_pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1 if self.model_variant != "lite" else 0,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._backend = "legacy_solutions"
        else:
            raise RuntimeError("MediaPipe Pose API tidak ditemukan pada environment ini.")

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> Dict[int, Keypoint]:
        """
        Mendeteksi 33 titik sendi dari citra BGR OpenCV.
        Mengembalikan dictionary {index_sendi: Keypoint} atau dict kosong jika tidak ada orang.
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        keypoints: Dict[int, Keypoint] = {}

        if self._backend == "tasks" and self._landmarker is not None:
            raw_ts = int(timestamp_ms) if timestamp_ms is not None else int(time.monotonic() * 1000)
            ts_ms = max(raw_ts, self._last_ts_ms + 1)
            self._last_ts_ms = ts_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                landmarks = result.pose_landmarks[0]
                for idx, lm in enumerate(landmarks):
                    vis = float(lm.visibility) if lm.visibility is not None else 0.9
                    pres = float(lm.presence) if getattr(lm, "presence", None) is not None else 1.0
                    conf = min(vis, pres) if pres < 0.5 else vis
                    keypoints[idx] = Keypoint(
                        idx=idx,
                        x=float(lm.x) * w,
                        y=float(lm.y) * h,
                        x_norm=float(lm.x),
                        y_norm=float(lm.y),
                        z=float(lm.z),
                        visibility=conf,
                    )
        elif self._legacy_pose is not None:
            result = self._legacy_pose.process(frame_rgb)
            if result.pose_landmarks:
                for idx, lm in enumerate(result.pose_landmarks.landmark):
                    keypoints[idx] = Keypoint(
                        idx=idx,
                        x=float(lm.x) * w,
                        y=float(lm.y) * h,
                        x_norm=float(lm.x),
                        y_norm=float(lm.y),
                        z=float(lm.z),
                        visibility=float(lm.visibility),
                    )

        return keypoints

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._legacy_pose is not None:
            self._legacy_pose.close()
            self._legacy_pose = None


def draw_angle_arc(
    canvas: np.ndarray,
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    angle_deg: float,
    color_bgr: Tuple[int, int, int],
) -> None:
    """Menggambar busur visualisasi sudut geometri langsung pada titik sendi B."""
    bx, by = int(round(b[0])), int(round(b[1]))
    ang1 = math.degrees(math.atan2(a[1] - b[1], a[0] - b[0]))
    ang2 = math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]))

    diff = (ang2 - ang1 + 180) % 360 - 180
    start_ang = ang1
    end_ang = ang1 + diff

    overlay = canvas.copy()
    radius = max(22, min(42, int(canvas.shape[1] * 0.04)))
    cv2.ellipse(
        overlay,
        (bx, by),
        (radius, radius),
        0,
        start_ang,
        end_ang,
        color_bgr,
        -1,
        cv2.LINE_AA,
    )
    cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)
    cv2.ellipse(
        canvas,
        (bx, by),
        (radius, radius),
        0,
        start_ang,
        end_ang,
        color_bgr,
        2,
        cv2.LINE_AA,
    )

    label = f"{int(round(angle_deg))} deg"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    lx = max(8, min(canvas.shape[1] - tw - 16, bx + 16))
    ly = max(th + 12, min(canvas.shape[0] - 12, by - 12))

    cv2.rectangle(
        canvas,
        (lx - 6, ly - th - 6),
        (lx + tw + 6, ly + 6),
        (15, 23, 42),
        -1,
    )
    cv2.rectangle(
        canvas,
        (lx - 6, ly - th - 6),
        (lx + tw + 6, ly + 6),
        color_bgr,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        label,
        (lx, ly),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )


def render_cv_overlay(
    frame_bgr: np.ndarray,
    keypoints: Dict[int, Keypoint],
    analysis: Dict,
    draw_hud_banner: bool = False,
) -> np.ndarray:
    """
    Menggambar skeleton tubuh, highlight sendi aktif, busur sudut geometri,
    dan indikator ROM pada citra video OpenCV.
    """
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    status = analysis.get("feedback_status", "info")
    if status == "good":
        accent_bgr = (142, 235, 34)     # Neon Emerald/Lime (BGR)
    elif status == "warning":
        accent_bgr = (28, 179, 245)     # Amber/Gold (BGR)
    elif status == "error":
        accent_bgr = (85, 75, 244)      # Coral Red (BGR)
    else:
        accent_bgr = (240, 200, 56)     # Cyan Sky (BGR)

    base_bone_color = (225, 195, 65)    # Cyan lembut

    if keypoints:
        # 1. Gambar semua koneksi skeleton
        for idx_a, idx_b in POSE_CONNECTIONS:
            kp_a = keypoints.get(idx_a)
            kp_b = keypoints.get(idx_b)
            if kp_a and kp_b and kp_a.visibility > 0.32 and kp_b.visibility > 0.32:
                cv2.line(out, kp_a.xy_int, kp_b.xy_int, (20, 30, 48), 5, cv2.LINE_AA)
                cv2.line(out, kp_a.xy_int, kp_b.xy_int, base_bone_color, 2, cv2.LINE_AA)

        # 2. Highlight triplet sendi utama yang sedang dianalisis
        active_triplet: Sequence[int] = analysis.get("active_joints", [])
        if len(active_triplet) == 3:
            ia, ib, ic = active_triplet
            if ia in keypoints and ib in keypoints and ic in keypoints:
                ka, kb, kc = keypoints[ia], keypoints[ib], keypoints[ic]
                cv2.line(out, ka.xy_int, kb.xy_int, accent_bgr, 4, cv2.LINE_AA)
                cv2.line(out, kb.xy_int, kc.xy_int, accent_bgr, 4, cv2.LINE_AA)
                draw_angle_arc(
                    out,
                    ka.xy,
                    kb.xy,
                    kc.xy,
                    float(analysis.get("primary_angle", 0.0)),
                    accent_bgr,
                )

        # 3. Gambar titik sendi (keypoints)
        active_set = set(active_triplet)
        for idx, kp in keypoints.items():
            if idx < 11 and idx != 0:
                continue  # Abaikan detail mikro wajah agar visual bersih
            if kp.visibility <= 0.32:
                continue
            radius = 7 if idx in active_set else 4
            fill = accent_bgr if idx in active_set else (250, 250, 255)
            cv2.circle(out, kp.xy_int, radius + 2, (15, 23, 42), -1, cv2.LINE_AA)
            cv2.circle(out, kp.xy_int, radius, fill, -1, cv2.LINE_AA)

    # 4. Vertical Range-of-Motion (ROM) Bar di sisi kanan layar
    rom = int(round(float(analysis.get("rom_percent", 0.0))))
    bar_w = max(12, int(w * 0.018))
    bar_x1 = w - bar_w - 18
    bar_x2 = w - 18
    bar_y1 = int(h * 0.18)
    bar_y2 = int(h * 0.80)
    bar_h = bar_y2 - bar_y1

    overlay = out.copy()
    cv2.rectangle(overlay, (bar_x1 - 4, bar_y1 - 28), (bar_x2 + 4, bar_y2 + 24), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    cv2.rectangle(out, (bar_x1, bar_y1), (bar_x2, bar_y2), (71, 85, 105), 1)

    fill_h = int(bar_h * max(0, min(100, rom)) / 100.0)
    if fill_h > 0:
        cv2.rectangle(out, (bar_x1 + 1, bar_y2 - fill_h), (bar_x2 - 1, bar_y2 - 1), accent_bgr, -1)

    cv2.putText(
        out,
        f"{rom}%",
        (bar_x1 - 8, bar_y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )

    # 5. Banner HUD lengkap (berguna untuk mode OpenCV Desktop / file ekspor video .mp4)
    if draw_hud_banner:
        banner = out.copy()
        cv2.rectangle(banner, (12, 12), (min(w - 12, 430), 112), (15, 23, 42), -1)
        cv2.addWeighted(banner, 0.78, out, 0.22, 0, out)
        cv2.rectangle(out, (12, 12), (min(w - 12, 430), 112), accent_bgr, 2)

        ex_label = analysis.get("exercise_name", "Latihan")
        is_hold = analysis.get("is_isometric", False)
        metric_txt = (
            f"DURASI: {analysis.get('hold_seconds', 0.0):.1f}s"
            if is_hold
            else f"REPETISI: {analysis.get('rep_count', 0)}"
        )
        stage_txt = f"FASE: {analysis.get('stage', 'IDLE')} | SKOR: {analysis.get('form_score', 100)}%"
        fb_txt = str(analysis.get("feedback", ""))[:48]

        cv2.putText(out, f"{ex_label.upper()}  |  {metric_txt}", (24, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (248, 250, 252), 2, cv2.LINE_AA)
        cv2.putText(out, stage_txt, (24, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (148, 163, 184), 1, cv2.LINE_AA)
        cv2.putText(out, fb_txt, (24, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, accent_bgr, 2, cv2.LINE_AA)

    return out
