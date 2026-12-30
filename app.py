"""
AI Fitness Trainer - Server Utama Computer Vision (Python + Tornado + MediaPipe + OpenCV)
-----------------------------------------------------------------------------------------
Menyediakan:
- Antarmuka Web Dashboard Modern di http://127.0.0.1:8000
- WebSocket Real-Time (/ws/live) untuk analisis frame Webcam, Video Upload/Contoh, & Simulasi AI
- Pemrosesan & Ekspor Video Beranotasi Skeleton CV (/api/export_video)
- Penyimpanan Permanen Riwayat Sesi Latihan (/api/history) ke outputs/riwayat_latihan.json
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import time
import uuid
import webbrowser
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import tornado.httpserver
import tornado.ioloop
import tornado.web
import tornado.websocket

from core.exercises import EXERCISE_CATALOG, ExerciseAnalyzer
from core.pose_detector import POSE_CONNECTIONS, Keypoint, PoseDetector, render_cv_overlay
from core.simulator import generate_simulated_keypoints


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
HISTORY_FILE = os.path.join(OUTPUTS_DIR, "riwayat_latihan.json")

os.makedirs(SAMPLES_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def load_history() -> List[Dict[str, Any]]:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def write_history(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[:200], f, ensure_ascii=False, indent=2)
    return history[:200]


def save_history_entry(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    history = load_history()
    history.insert(0, entry)
    return write_history(history)


def serialize_keypoints(keypoints: Dict[int, Keypoint]) -> List[Dict[str, Any]]:
    return [
        {
            "id": kp.idx,
            "x": round(kp.x_norm, 4),
            "y": round(kp.y_norm, 4),
            "v": round(kp.visibility, 3),
        }
        for kp in keypoints.values()
    ]


class IndexHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        index_path = os.path.join(STATIC_DIR, "index.html")
        with open(index_path, "r", encoding="utf-8") as f:
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.set_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.write(f.read())


class CatalogHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        samples = []
        # Urutkan sesuai urutan katalog latihan agar konsisten di UI
        ordered_ex_ids = list(EXERCISE_CATALOG.keys())
        found_files = set()

        if os.path.exists(SAMPLES_DIR):
            all_files = sorted(os.listdir(SAMPLES_DIR))
            for ex_id in ordered_ex_ids:
                expected = f"sampel_{ex_id}.mp4"
                if expected in all_files:
                    found_files.add(expected)
                    ex_name = EXERCISE_CATALOG[ex_id]["name"].replace(" (Tahan Postur)", "")
                    samples.append({
                        "filename": expected,
                        "exercise_id": ex_id,
                        "url": f"/samples/{expected}",
                        "label": f"Contoh {ex_name}",
                    })

            for fname in all_files:
                if fname not in found_files and fname.lower().endswith((".mp4", ".webm", ".avi", ".mov")):
                    matched_ex = next((eid for eid in ordered_ex_ids if eid in fname.lower()), "")
                    samples.append({
                        "filename": fname,
                        "exercise_id": matched_ex,
                        "url": f"/samples/{fname}",
                        "label": fname.replace("_", " ").rsplit(".", 1)[0].title(),
                    })

        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-cache")
        self.write(json.dumps({
            "exercises": list(EXERCISE_CATALOG.values()),
            "connections": POSE_CONNECTIONS,
            "samples": samples,
        }, ensure_ascii=False))


class HistoryHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-cache")
        self.write(json.dumps({"history": load_history(), "file_path": HISTORY_FILE}, ensure_ascii=False))

    def post(self) -> None:
        self.set_header("Content-Type", "application/json; charset=utf-8")
        try:
            body = json.loads(self.request.body.decode("utf-8"))
        except Exception:
            self.set_status(400)
            self.write({"error": "Payload JSON tidak valid"})
            return

        action = body.get("action", "add")
        if action == "clear":
            write_history([])
            self.write({"history": []})
            return

        if action == "delete":
            target_id = str(body.get("id", ""))
            history = [item for item in load_history() if str(item.get("id")) != target_id]
            updated = write_history(history)
            self.write({"history": updated})
            return

        entry = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            "exercise_id": body.get("exercise_id", "bicep_curl"),
            "exercise_name": body.get("exercise_name", "Latihan"),
            "mode": body.get("mode", "Kamera Live"),
            "rep_count": int(body.get("rep_count", 0)),
            "good_reps": int(body.get("good_reps", 0)),
            "imperfect_reps": int(body.get("imperfect_reps", 0)),
            "hold_seconds": round(float(body.get("hold_seconds", 0.0)), 1),
            "is_isometric": bool(body.get("is_isometric", False)),
            "avg_form_score": int(body.get("avg_form_score", 100)),
            "calories": round(float(body.get("calories", 0.0)), 2),
            "duration_sec": int(body.get("duration_sec", 0)),
        }
        updated = save_history_entry(entry)
        self.write(json.dumps({"history": updated, "saved": entry}, ensure_ascii=False))


class ExportVideoHandler(tornado.web.RequestHandler):
    """
    Memproses file video (.mp4 / .avi / .webm) secara penuh menggunakan OpenCV + MediaPipe
    dan menghasilkan file video H.264 baru dengan overlay skeleton & HUD statistik repetisi.
    """

    def post(self) -> None:
        files = self.request.files.get("video")
        if not files:
            self.set_status(400)
            self.write({"error": "File video tidak ditemukan pada request."})
            return

        exercise_id = self.get_argument("exercise", "squat")
        model_variant = self.get_argument("model", "lite")

        upload = files[0]
        ext = os.path.splitext(upload["filename"])[1].lower() or ".mp4"
        job_id = uuid.uuid4().hex[:8]
        in_path = os.path.join(OUTPUTS_DIR, f"input_{job_id}{ext}")
        out_filename = f"hasil_cv_{exercise_id}_{job_id}.mp4"
        out_path = os.path.join(OUTPUTS_DIR, out_filename)

        with open(in_path, "wb") as f:
            f.write(upload["body"])

        detector = PoseDetector(model_variant=model_variant)
        analyzer = ExerciseAnalyzer(exercise_id=exercise_id)

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            detector.close()
            self.set_status(400)
            self.write({"error": "Format video tidak dapat dibaca oleh OpenCV."})
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1 or fps > 120:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        if width > 960:
            scale = 960.0 / width
            width = 960
            height = int(round(height * scale))
        width = width - (width % 2)
        height = height - (height % 2)

        writer = cv2.VideoWriter(
            out_path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, (width, height)
        )
        if not writer.isOpened():
            writer = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )

        frame_idx = 0
        last_analysis: Dict[str, Any] = {}
        t0 = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                ts_ms = int((frame_idx / fps) * 1000) + 1
                ts_sec = frame_idx / fps
                keypoints = detector.detect(frame, timestamp_ms=ts_ms)
                last_analysis = analyzer.update(keypoints, timestamp_sec=ts_sec)
                annotated = render_cv_overlay(frame, keypoints, last_analysis, draw_hud_banner=True)
                writer.write(annotated)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()
            detector.close()
            try:
                os.remove(in_path)
            except OSError:
                pass

        elapsed = round(time.perf_counter() - t0, 2)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.write(json.dumps({
            "download_url": f"/outputs/{out_filename}",
            "filename": out_filename,
            "frames_processed": frame_idx,
            "processing_sec": elapsed,
            "summary": last_analysis,
        }, ensure_ascii=False))


class LivePoseWebSocket(tornado.websocket.WebSocketHandler):
    """
    Saluran WebSocket berkecepatan tinggi untuk analisis pose real-time frame-demi-frame.
    """

    def check_origin(self, origin: str) -> bool:
        return True

    def open(self) -> None:
        self.model_variant = "lite"
        self.detector: Optional[PoseDetector] = PoseDetector(model_variant=self.model_variant)
        self.analyzer = ExerciseAnalyzer("bicep_curl")
        self.sim_t_sec: float = 0.0
        self.sim_last_wall: Optional[float] = None

    def on_message(self, message: str | bytes) -> None:
        try:
            data = json.loads(message)
        except Exception:
            return

        msg_type = data.get("type")

        if msg_type == "config":
            ex_id = data.get("exercise")
            if ex_id:
                self.analyzer.set_exercise(ex_id)
                self.sim_t_sec = 0.0
                self.sim_last_wall = None

            new_model = data.get("model")
            if new_model in ("lite", "full") and new_model != self.model_variant:
                self.model_variant = new_model
                if self.detector is not None:
                    self.detector.close()
                self.detector = PoseDetector(model_variant=self.model_variant)

            self.write_message(json.dumps({
                "type": "ack",
                "exercise": self.analyzer.exercise_id,
                "model": self.model_variant,
            }))

        elif msg_type == "reset":
            self.analyzer.reset()
            self.sim_t_sec = 0.0
            self.sim_last_wall = None
            empty_state = self.analyzer.update({})
            self.write_message(json.dumps({
                "type": "result",
                "keypoints": [],
                "analysis": empty_state,
                "inference_ms": 0.0,
            }))

        elif msg_type == "simulate_tick":
            t0 = time.perf_counter()
            fault_mode = bool(data.get("fault_mode", False))
            speed = float(data.get("speed", 1.0))
            now = time.monotonic()
            if self.sim_last_wall is None:
                dt = 0.036
            else:
                dt = min(0.12, max(0.0, now - self.sim_last_wall))
            self.sim_last_wall = now
            self.sim_t_sec += dt * max(0.25, min(2.5, speed))

            keypoints = generate_simulated_keypoints(
                self.analyzer.exercise_id,
                t_sec=self.sim_t_sec,
                width=640,
                height=480,
                fault_mode=fault_mode,
            )
            analysis = self.analyzer.update(keypoints, timestamp_sec=self.sim_t_sec)
            inf_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.write_message(json.dumps({
                "type": "result",
                "keypoints": serialize_keypoints(keypoints),
                "analysis": analysis,
                "inference_ms": inf_ms,
                "simulated": True,
            }))

        elif msg_type == "frame":
            img_b64: str = data.get("image", "")
            if not img_b64:
                return
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]

            t0 = time.perf_counter()
            try:
                img_bytes = base64.b64decode(img_b64)
                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            except Exception:
                return

            if frame_bgr is None:
                return

            keypoints = self.detector.detect(frame_bgr) if self.detector else {}
            analysis = self.analyzer.update(keypoints)
            inf_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            self.write_message(json.dumps({
                "type": "result",
                "keypoints": serialize_keypoints(keypoints),
                "analysis": analysis,
                "inference_ms": inf_ms,
                "simulated": False,
            }))

    def on_close(self) -> None:
        if getattr(self, "detector", None) is not None:
            self.detector.close()
            self.detector = None


def make_app() -> tornado.web.Application:
    return tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/exercises", CatalogHandler),
            (r"/api/history", HistoryHandler),
            (r"/api/export_video", ExportVideoHandler),
            (r"/ws/live", LivePoseWebSocket),
            (r"/static/(.*)", tornado.web.StaticFileHandler, {"path": STATIC_DIR}),
            (r"/samples/(.*)", tornado.web.StaticFileHandler, {"path": SAMPLES_DIR}),
            (r"/outputs/(.*)", tornado.web.StaticFileHandler, {"path": OUTPUTS_DIR}),
        ],
        websocket_max_message_size=15 * 1024 * 1024,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Fitness Trainer - Computer Vision Web Server")
    parser.add_argument("--port", type=int, default=8000, help="Port server HTTP (default: 8000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--no-browser", action="store_true", help="Jangan buka tab browser otomatis")
    args = parser.parse_args()

    app = make_app()
    server = tornado.httpserver.HTTPServer(
        app,
        max_buffer_size=150 * 1024 * 1024,
        max_body_size=150 * 1024 * 1024,
    )
    server.listen(args.port, address=args.host)

    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print("  AI FITNESS TRAINER - COMPUTER VISION STUDIO")
    print("=" * 64)
    print(f"  Server aktif di : {url}")
    print("  Tekan Ctrl + C di terminal ini untuk menghentikan aplikasi.")
    print("=" * 64)

    if not args.no_browser:
        tornado.ioloop.IOLoop.current().call_later(0.8, lambda: webbrowser.open(url))

    try:
        tornado.ioloop.IOLoop.current().start()
    except KeyboardInterrupt:
        print("\n[INFO] Server dihentikan.")


if __name__ == "__main__":
    main()
