"""
Generator Video Sampel Pengujian (.mp4 H.264) untuk AI Fitness Trainer
----------------------------------------------------------------------
Membuat video karakter manusia 2D bertekstur (baju olahraga, lengan, wajah)
sehingga jaringan saraf MediaPipe BlazePose dapat mendeteksi 33 titik sendi
secara visual dari piksel video (.mp4) untuk keperluan uji coba cepat!
"""

from __future__ import annotations

import os
import cv2
import numpy as np

from core.simulator import generate_simulated_keypoints


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")


def draw_shaded_athlete(width: int, height: int, exercise_id: str, t_sec: float) -> np.ndarray:
    # Latar belakang ruangan gym terang agar kontras tubuh optimal bagi neural network
    img = np.full((height, width, 3), (232, 235, 238), dtype=np.uint8)
    # Lantai gym
    floor_y = int(height * 0.87)
    cv2.rectangle(img, (0, floor_y), (width, height), (185, 192, 202), -1)
    cv2.line(img, (0, floor_y), (width, floor_y), (145, 155, 168), 2)

    kps = generate_simulated_keypoints(exercise_id, t_sec, width=width, height=height, fault_mode=False)
    pts = {i: k.xy_int for i, k in kps.items()}

    skin = (152, 182, 224)     # BGR warna kulit natural
    shirt = (150, 72, 38)      # BGR baju biru tua olahraga
    pants = (52, 58, 68)       # BGR celana training gelap
    shoes = (40, 40, 180)      # BGR sepatu olahraga

    # Jika tampak samping (bicep_curl, squat, pushup), beri lebar torso agar proporsi manusia utuh
    if exercise_id in ("bicep_curl", "squat", "pushup", "plank"):
        sh = np.array(pts[11], dtype=np.float32)
        hip = np.array(pts[23], dtype=np.float32)
        vec = hip - sh
        norm = max(1.0, float(np.linalg.norm(vec)))
        perp = np.array([-vec[1] / norm, vec[0] / norm]) * 22.0

        p1 = tuple(np.int32(sh - perp))
        p2 = tuple(np.int32(sh + perp))
        p3 = tuple(np.int32(hip + perp * 0.9))
        p4 = tuple(np.int32(hip - perp * 0.9))

        # Kaki belakang (bayangan sedikit lebih gelap)
        cv2.line(img, pts[24], pts[26], (38, 42, 50), 26, cv2.LINE_AA)
        cv2.line(img, pts[26], pts[28], (38, 42, 50), 20, cv2.LINE_AA)

        # Torso
        cv2.fillConvexPoly(img, np.array([p1, p2, p3, p4], np.int32), shirt, cv2.LINE_AA)
        cv2.circle(img, tuple(np.int32(hip)), 21, pants, -1, cv2.LINE_AA)

        # Kaki depan
        cv2.line(img, pts[23], pts[25], pants, 28, cv2.LINE_AA)
        cv2.line(img, pts[25], pts[27], skin, 21, cv2.LINE_AA)
        cv2.ellipse(img, (pts[27][0] + 10, pts[27][1] + 4), (20, 10), 0, 0, 360, shoes, -1, cv2.LINE_AA)

        # Leher & Kepala
        hx, hy = pts[0]
        cv2.line(img, pts[11], (hx, hy), skin, 16, cv2.LINE_AA)
        cv2.circle(img, (hx, hy), 24, skin, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx - 3, hy - 10), (25, 16), -10, 165, 365, (35, 30, 28), -1, cv2.LINE_AA)
        cv2.circle(img, (hx + 10, hy - 2), 3, (30, 30, 30), -1, cv2.LINE_AA)

        # Lengan & Dumbbell kecil di tangan
        cv2.line(img, pts[11], pts[13], shirt, 22, cv2.LINE_AA)
        cv2.line(img, pts[13], pts[15], skin, 18, cv2.LINE_AA)
        cv2.circle(img, pts[15], 10, skin, -1, cv2.LINE_AA)
        if exercise_id == "bicep_curl":
            cv2.circle(img, pts[15], 13, (45, 45, 50), -1, cv2.LINE_AA)
    else:
        # Tampak depan (shoulder_press)
        torso = np.array([pts[11], pts[12], pts[24], pts[23]], np.int32)
        cv2.fillConvexPoly(img, torso, shirt, cv2.LINE_AA)
        cv2.rectangle(img, (pts[23][0] - 12, pts[23][1] - 10), (pts[24][0] + 12, pts[24][1] + 18), pants, -1)

        for hip_i, knee_i, ank_i in [(23, 25, 27), (24, 26, 28)]:
            cv2.line(img, pts[hip_i], pts[knee_i], pants, 28, cv2.LINE_AA)
            cv2.line(img, pts[knee_i], pts[ank_i], skin, 21, cv2.LINE_AA)
            cv2.ellipse(img, (pts[ank_i][0], pts[ank_i][1] + 3), (15, 9), 0, 0, 360, shoes, -1, cv2.LINE_AA)

        hx, hy = pts[0]
        mid_sh = ((pts[11][0] + pts[12][0]) // 2, (pts[11][1] + pts[12][1]) // 2)
        cv2.line(img, mid_sh, (hx, hy), skin, 16, cv2.LINE_AA)
        cv2.circle(img, (hx, hy), 25, skin, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hx, hy - 11), (26, 15), 0, 180, 360, (35, 30, 28), -1, cv2.LINE_AA)
        cv2.circle(img, (hx - 8, hy - 2), 3, (30, 30, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (hx + 8, hy - 2), 3, (30, 30, 30), -1, cv2.LINE_AA)

        for sh_i, el_i, wr_i in [(11, 13, 15), (12, 14, 16)]:
            cv2.line(img, pts[sh_i], pts[el_i], skin, 21, cv2.LINE_AA)
            cv2.line(img, pts[el_i], pts[wr_i], skin, 17, cv2.LINE_AA)
            cv2.rectangle(img, (pts[wr_i][0] - 16, pts[wr_i][1] - 6), (pts[wr_i][0] + 16, pts[wr_i][1] + 6), (45, 45, 50), -1)

    return img


def create_sample_video(filename: str, exercise_id: str, duration_sec: float = 8.0, fps: int = 25) -> str:
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    out_path = os.path.join(SAMPLES_DIR, filename)
    width, height = 640, 480

    writer = cv2.VideoWriter(
        out_path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, (width, height)
    )
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    total_frames = int(duration_sec * fps)
    for f in range(total_frames):
        t = f / float(fps)
        frame = draw_shaded_athlete(width, height, exercise_id, t)
        writer.write(frame)

    writer.release()
    print(f"[OK] Video sampel dibuat: {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    create_sample_video("sampel_shoulder_press.mp4", "shoulder_press", duration_sec=8.0)
    create_sample_video("sampel_bicep_curl.mp4", "bicep_curl", duration_sec=8.0)
    create_sample_video("sampel_squat.mp4", "squat", duration_sec=8.0)
