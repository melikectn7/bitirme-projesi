"""
Akustik Caydirma Servisi -- pencere tabanli cikarim ve karar dugumu.

C++ cekirdegi zaman damgali halka tampondan bir ANALYZE_WINDOW istegi
gonderir; bu servis penceredeki TUM kareler uzerinde cikarim yapar,
zamansal karar katmanini calistirir ve tek bir karar dondurur.

Calisma zamani bagimliliklari: numpy, opencv, onnxruntime, pygame.
PyTorch calisma zamaninda KULLANILMAZ (Raspberry Pi 5 tasinabilirligi).
"""
import json
import os
import random
import socket
import struct
import sys
import time
import traceback
from collections import deque

import cv2
import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_detector import OnnxYoloDetector
from temporal_decision import TemporalAggregator

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "config/system.json"
with open(CONFIG_PATH) as f:
    CFG = json.load(f)

SOCKET_PATH = CFG["ipc"]["socket_path"]
MAX_MESSAGE_BYTES = 16 * 1024 * 1024


# --------------------------------------------------------------------------
# Uzunluk onekli cerceveleme -- C++ IpcClient ile ayni protokol
# --------------------------------------------------------------------------
def recv_exactly(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_framed(conn):
    header = recv_exactly(conn, 4)
    if header is None:
        return None
    (length,) = struct.unpack("!I", header)
    if length > MAX_MESSAGE_BYTES:
        raise ValueError(f"istek cok buyuk: {length} bayt")
    body = recv_exactly(conn, length)
    return None if body is None else body.decode("utf-8")


def send_framed(conn, payload):
    data = payload.encode("utf-8")
    conn.sendall(struct.pack("!I", len(data)) + data)


# --------------------------------------------------------------------------
# Aliskanlik karsiti (habituation-resistant) caydirma dizilimi
# --------------------------------------------------------------------------
class DeterrenceController:
    """
    Sabit bir sesin tekrari hayvanda akustik aliskanlik olusturur. Bu denetleyici
    her tur icin bir ses havuzunu, art arda tekrari engelleyecek ve en az
    kullanilani oncelikleyecek sekilde dondurur; ayrica ardisik tetiklemeler
    arasinda bir bekleme suresi uygular.
    """

    def __init__(self, cfg):
        self.sounds_dir = cfg["sounds_dir"]
        self.cooldown = float(cfg["cooldown_seconds"])
        self.species_sounds = cfg["species_sounds"]
        self.last_played_at = 0.0
        self.history = {s: deque(maxlen=4) for s in self.species_sounds}
        self.play_counts = {s: {w: 0 for w in pool}
                            for s, pool in self.species_sounds.items()}
        self.audio_ready = False
        try:
            pygame.mixer.init()
            self.audio_ready = True
        except Exception as exc:
            print(f"[DETERRENCE] Ses cihazi baslatilamadi ({exc}); sessiz modda devam.")

    def select(self, species):
        pool = self.species_sounds.get(species)
        if not pool:
            return None
        recent = self.history[species]
        candidates = [w for w in pool if not recent or w != recent[-1]] or list(pool)
        fewest = min(self.play_counts[species][w] for w in candidates)
        least_used = [w for w in candidates if self.play_counts[species][w] == fewest]
        return random.choice(least_used)

    def trigger(self, species):
        now = time.monotonic()
        if now - self.last_played_at < self.cooldown:
            return {"played": False, "reason": "cooldown",
                    "cooldown_remaining_s": round(self.cooldown - (now - self.last_played_at), 2)}

        choice = self.select(species)
        if choice is None:
            return {"played": False, "reason": "no_sound_mapped_for_species"}

        path = os.path.join(self.sounds_dir, choice)
        if not self.audio_ready:
            return {"played": False, "reason": "audio_device_unavailable", "would_play": choice}
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
        except Exception as exc:
            return {"played": False, "reason": f"playback_error: {exc}", "would_play": choice}

        self.last_played_at = now
        self.history[species].append(choice)
        self.play_counts[species][choice] += 1
        return {"played": True, "sound": choice,
                "sequence_position": len(self.history[species]),
                "play_counts": dict(self.play_counts[species])}


# --------------------------------------------------------------------------
# Baslatma
# --------------------------------------------------------------------------
det_cfg = CFG["detection"]
print("[DAEMON] ONNX modelleri yukleniyor (PyTorch kullanilmiyor)...")
boar_det = OnnxYoloDetector(det_cfg["boar_model"], det_cfg["boar_conf"],
                            input_size=det_cfg["input_size"])
coco_det = OnnxYoloDetector(det_cfg["coco_model"], det_cfg["coco_conf"],
                            input_size=det_cfg["input_size"])

warm = np.zeros((480, 640, 3), dtype=np.uint8)
for _ in range(2):
    boar_det.detect(warm)
    coco_det.detect(warm)
print(f"[DAEMON] Hazir. Saglayici: {boar_det.provider} | "
      f"torch yuklu mu: {'torch' in sys.modules}")

deterrence = DeterrenceController(CFG["deterrence"])
TCFG = CFG["temporal"]

if os.path.exists(SOCKET_PATH):
    os.remove(SOCKET_PATH)
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(SOCKET_PATH)
server.listen(4)
print(f"[DAEMON] UNIX soketi hazir: {SOCKET_PATH}")


def analyze_window(req):
    frames = req.get("frames", [])
    agg = TemporalAggregator(
        iou_threshold=TCFG["iou_match_threshold"],
        max_frames_missing=TCFG["max_frames_missing"],
        min_hits=TCFG["min_hits"],
        min_mean_confidence=TCFG["min_mean_confidence"],
    )

    t0 = time.perf_counter()
    read_failures, last_img, last_dets = 0, None, []

    for entry in frames:
        img = cv2.imread(entry["path"])
        if img is None:
            read_failures += 1
            continue
        dets = ([(d, "boar") for d in boar_det.detect(img)] +
                [(d, "coco") for d in coco_det.detect(img)])
        agg.update(dets, entry["seq"], entry["ts_mono_ms"])
        last_img, last_dets = img, dets

    inference_ms = (time.perf_counter() - t0) * 1000.0
    result = agg.decide()

    if last_img is not None:
        annotate(last_img, last_dets, result)

    action = {"played": False, "reason": "no_target"}
    if result["decision"] == "WILDLIFE_DETECTED":
        action = deterrence.trigger(result["species"])
    elif result["decision"] == "FALSE_ALARM_FILTERED":
        action = {"played": False, "reason": "false_alarm_suppressed"}
    elif result["decision"] == "LIVESTOCK_PROTECTED":
        action = {"played": False, "reason": "livestock_suppressed"}

    window_span_ms = 0.0
    if len(frames) >= 2:
        window_span_ms = frames[-1]["ts_mono_ms"] - frames[0]["ts_mono_ms"]

    return {
        "decision": result["decision"],
        "species": result["species"],
        "winning_track": result["winning_track"],
        "qualifying_tracks": result["qualifying_tracks"],
        "rejected_tracks": result["rejected_tracks"][:5],
        "criteria": result["criteria"],
        "acoustic_action": action,
        "timing": {
            "frames_in_window": len(frames),
            "frames_unreadable": read_failures,
            "window_span_ms": round(window_span_ms, 1),
            "inference_ms": round(inference_ms, 2),
            "inference_ms_per_frame": round(inference_ms / max(len(frames) - read_failures, 1), 2),
        },
        "window_first_ts_wall": frames[0]["ts_wall"] if frames else None,
        "window_last_ts_wall": frames[-1]["ts_wall"] if frames else None,
        "clahe_applied": req.get("clahe_applied", False),
        "output_image": "data/detection_result.jpg",
    }


def annotate(img, dets, result):
    colour = {"boar": (255, 120, 0), "coco": (0, 180, 255)}
    for det, source in dets:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        cv2.rectangle(img, (x1, y1), (x2, y2), colour[source], 2)
        cv2.putText(img, f"{det['label']} {det['conf']:.2f}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour[source], 2)
    banner = result["decision"]
    if result["species"]:
        banner += f" :: {result['species']}"
    cv2.putText(img, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
    cv2.putText(img, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    cv2.imwrite("data/detection_result.jpg", img)


print("[DAEMON] C++ cekirdegi bekleniyor...\n")
while True:
    conn = None
    try:
        conn, _ = server.accept()
        payload = recv_framed(conn)
        if payload is None:
            continue
        req = json.loads(payload)
        if req.get("type") != "ANALYZE_WINDOW":
            send_framed(conn, json.dumps({"error": f"bilinmeyen istek: {req.get('type')}"}))
            continue
        send_framed(conn, json.dumps(analyze_window(req)))
    except (ConnectionError, BrokenPipeError) as exc:
        # Istemci erken kapandi -- servis ayakta kalir.
        print(f"[DAEMON] Baglanti hatasi: {exc}")
    except Exception:
        # Tek bir bozuk istek servisi ASLA dusurmemeli.
        print("[DAEMON] Istek islenemedi:\n" + traceback.format_exc())
        try:
            if conn:
                send_framed(conn, json.dumps({"error": "internal_error"}))
        except Exception:
            pass
    finally:
        if conn:
            conn.close()
