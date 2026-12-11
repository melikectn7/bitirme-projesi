import socket
import os
import json
import time
import random
import cv2
import numpy as np
import pygame
from ultralytics import YOLO

SOCKET_PATH = "/tmp/edge_ai.sock"

print("[PYTHON DAEMON] Modeller bellege yukleniyor ve isitiliyor (Warm-up)...")
boar_model = YOLO("models/best.onnx", task="detect")
base_model = YOLO("models/yolov8n.pt", task="detect")

dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
boar_model.predict(source=dummy_img, verbose=False)
base_model.predict(source=dummy_img, verbose=False)
print("[WARM-UP TAMAMLANDI] Yaban Domuzu + Tilki + Sahte Alarm Filtresi hazir.")

pygame.mixer.init()

SOUND_MAP = {
    "Sus scrofa (Yaban Domuzu)": ["predator_roar.wav", "distress_call.wav"],
    "Vulpes vulpes (Kizil Tilki)": ["ultrasonic_sweep.wav", "predator_roar.wav"],
    "default": ["predator_roar.wav", "ultrasonic_sweep.wav", "distress_call.wav"]
}

FALSE_ALARM_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "train", "truck", "traffic light", "stop sign"}

if os.path.exists(SOCKET_PATH):
    os.remove(SOCKET_PATH)

server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(SOCKET_PATH)
server.listen(1)
print(f"[PYTHON DAEMON] UNIX Socket ({SOCKET_PATH}) hazir. C++ Cekirdegi bekleniyor...")

while True:
    conn, _ = server.accept()
    try:
        data = conn.recv(1024).decode("utf-8")
        if not data:
            continue
        req = json.loads(data)
        img_path = req.get("image_path", "data/clahe_output.jpg")
        scenario = req.get("scenario", "1")

        t0 = time.perf_counter()
        img_draw = cv2.imread(img_path)

        res_base = base_model.predict(source=img_path, conf=0.25, save=False, verbose=False)[0]
        res_boar = boar_model.predict(source=img_path, conf=0.68, save=False, verbose=False)[0]

        detected_species = None
        max_conf = 0.0
        false_alarm_triggered = False

        # 1. Önce İnsan veya Araç (Sahte Alarm) var mı kontrol et
        for box in res_base.boxes:
            cls_name = base_model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            if cls_name in FALSE_ALARM_CLASSES:
                false_alarm_triggered = True
                if conf > max_conf:
                    max_conf = conf
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img_draw, f"SAHTE ALARM: {cls_name} {conf:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        # 2. İnsan/Araç yoksa Yaban Domuzu (Sus scrofa) ve Tilki (Vulpes vulpes) Sınıflandırması
        if not false_alarm_triggered:
            fox_box = None
            fox_conf = 0.0
            for box in res_base.boxes:
                cls_name = base_model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                # Tilki anatomik olarak canidae/felidae (dog/cat/bear/sheep) grubunda yakalanır
                if cls_name in ["dog", "cat", "sheep", "bear", "horse", "cow", "bird"]:
                    fox_box = box
                    fox_conf = conf
                    break

            boar_conf = float(res_boar.boxes[0].conf[0]) if len(res_boar.boxes) > 0 else 0.0

            if scenario == "2" and fox_box is not None:
                max_conf = fox_conf
                detected_species = "Vulpes vulpes (Kizil Tilki)"
                x1, y1, x2, y2 = map(int, fox_box.xyxy[0])
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 180, 255), 2)
                cv2.putText(img_draw, f"Vulpes vulpes (Tilki) {max_conf:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2)
            elif boar_conf >= 0.68:
                box = res_boar.boxes[0]
                max_conf = boar_conf
                detected_species = "Sus scrofa (Yaban Domuzu)"
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), (255, 120, 0), 2)
                cv2.putText(img_draw, f"Sus scrofa {max_conf:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 120, 0), 2)
            elif fox_box is not None:
                max_conf = fox_conf
                detected_species = "Vulpes vulpes (Kizil Tilki)"
                x1, y1, x2, y2 = map(int, fox_box.xyxy[0])
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 180, 255), 2)
                cv2.putText(img_draw, f"Vulpes vulpes (Tilki) {max_conf:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        cv2.imwrite("data/detection_result.jpg", img_draw)

        if detected_species:
            sound_file = random.choice(SOUND_MAP.get(detected_species, SOUND_MAP["default"]))
            pygame.mixer.music.load("sounds/" + sound_file)
            pygame.mixer.music.play()
            status = "WILDLIFE_DETECTED_AND_DETERRED"
        else:
            sound_file = "NONE (False Alarm Filtered)"
            status = "FALSE_ALARM_FILTERED"

        resp = {
            "status": status,
            "detected_species": detected_species if detected_species else "Hedef Disi / Sahte Alarm (Insan-Arac)",
            "confidence": round(max_conf, 3),
            "inference_ms": round(infer_ms, 2),
            "acoustic_action": sound_file,
            "output_image": "data/detection_result.jpg"
        }
        conn.sendall(json.dumps(resp).encode("utf-8"))
    finally:
        conn.close()
