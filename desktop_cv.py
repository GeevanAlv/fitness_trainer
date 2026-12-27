"""
Mode Desktop Klasik OpenCV (`cv2.imshow`) untuk AI Fitness Trainer
------------------------------------------------------------------
Alternatif ringan tanpa browser apabila dosen ingin melihat pemrosesan
jendela OpenCV murni secara langsung.

Cara menjalankan:
  python desktop_cv.py                        # Menggunakan Webcam laptop
  python desktop_cv.py --video samples/demo_squat.mp4
  python desktop_cv.py --simulate             # Mode simulasi tanpa kamera

Kontrol Keyboard pada Jendela OpenCV:
  [1] Bicep Curl   [2] Squat   [3] Push-Up   [4] Shoulder Press   [5] Plank
  [R] Reset Repetisi           [F] Uji Postur Salah (Mode Simulasi)
  [Q] atau [ESC] Keluar
"""

from __future__ import annotations

import argparse
import time
import cv2
import numpy as np

from core.exercises import ExerciseAnalyzer
from core.pose_detector import PoseDetector, render_cv_overlay
from core.simulator import generate_simulated_keypoints


KEY_TO_EXERCISE = {
    ord("1"): "bicep_curl",
    ord("2"): "squat",
    ord("3"): "pushup",
    ord("4"): "shoulder_press",
    ord("5"): "plank",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Fitness Trainer - Mode OpenCV Window")
    parser.add_argument("--camera", type=int, default=0, help="Indeks webcam (default: 0)")
    parser.add_argument("--video", type=str, default="", help="Path file video .mp4 opsional")
    parser.add_argument("--exercise", type=str, default="bicep_curl", help="Jenis latihan awal")
    parser.add_argument("--simulate", action="store_true", help="Gunakan simulasi kinematika tanpa kamera")
    args = parser.parse_args()

    analyzer = ExerciseAnalyzer(args.exercise)
    detector = None if args.simulate else PoseDetector(model_variant="lite")
    cap = None

    if not args.simulate:
        source = args.video if args.video else args.camera
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("[PERINGATAN] Kamera/video tidak dapat dibuka. Beralih ke Mode Simulasi otomatis.")
            args.simulate = True

    fault_mode = False
    t_start = time.monotonic()
    print("[INFO] Jendela OpenCV aktif. Tekan 1-5 untuk ganti gerakan, R untuk reset, Q untuk keluar.")

    try:
        while True:
            if args.simulate:
                frame = np.full((540, 960, 3), (24, 18, 12), dtype=np.uint8)
                t_sec = time.monotonic() - t_start
                keypoints = generate_simulated_keypoints(
                    analyzer.exercise_id, t_sec, width=960, height=540, fault_mode=fault_mode
                )
            else:
                ret, frame = cap.read()
                if not ret:
                    if args.video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break
                if not args.video:
                    frame = cv2.flip(frame, 1)
                keypoints = detector.detect(frame)

            analysis = analyzer.update(keypoints)
            vis = render_cv_overlay(frame, keypoints, analysis, draw_hud_banner=True)

            footer = "[1]Curl [2]Squat [3]PushUp [4]Press [5]Plank | [R]Reset [Q]Keluar"
            cv2.putText(
                vis,
                footer,
                (16, vis.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (203, 213, 225),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("AI Fitness Trainer - Computer Vision (OpenCV + MediaPipe)", vis)
            key = cv2.waitKey(16 if args.simulate else 1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("r"), ord("R")):
                analyzer.reset()
            elif key in (ord("f"), ord("F")):
                fault_mode = not fault_mode
            elif key in KEY_TO_EXERCISE:
                analyzer.set_exercise(KEY_TO_EXERCISE[key])
    finally:
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
