"""
Script otomatis untuk mengunduh model MediaPipe Pose Landmarker resmi dari Google.
Model disimpan secara lokal di folder `models/` agar aplikasi dapat berjalan 100% offline.
"""

import os
import urllib.request

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

MODEL_URLS = {
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    ),
}


def ensure_models(only_lite: bool = False) -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    targets = ["pose_landmarker_lite.task"] if only_lite else list(MODEL_URLS.keys())

    for filename in targets:
        dest = os.path.join(MODELS_DIR, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"[OK] Model sudah tersedia: {filename} ({os.path.getsize(dest) / 1e6:.1f} MB)")
            continue
        url = MODEL_URLS[filename]
        print(f"[DOWNLOAD] Mengunduh {filename} dari Google MediaPipe...")
        urllib.request.urlretrieve(url, dest)
        print(f"[SELESAI] Tersimpan di {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")

    full_path = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
    lite_path = os.path.join(MODELS_DIR, "pose_landmarker_lite.task")
    return full_path if os.path.exists(full_path) else lite_path


if __name__ == "__main__":
    ensure_models(only_lite=False)
