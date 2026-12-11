"""
Karar katmani dogrulama kosumu (regression harness).

Her test girdisi icin bir analiz penceresi simule eder: ayni sahneden
kucuk kamera titresimi uygulanmis N kare uretir, iki modeli de calistirir,
zamansal karar katmanini besler ve beklenen karar ile karsilastirir.

Kullanim:  venv/bin/python scripts/validate_decisions.py
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_detector import OnnxYoloDetector
from temporal_decision import TemporalAggregator

CFG = json.load(open("config/system.json"))
D, T = CFG["detection"], CFG["temporal"]

# (goruntu, beklenen karar, beklenen tur, aciklama)
# Tur de dogrulanir: yalnizca karari kontrol eden bir test, tilkiye
# "sus_scrofa" diyen bir sistemi GECTI olarak isaretler.
CASES = [
    ("data/wild_boar.jpg",  "WILDLIFE_DETECTED",    "sus_scrofa",
     "Gercek yaban domuzu -> caydirma bekleniyor"),
    ("data/fox.jpg",        "WILDLIFE_DETECTED",    "vulpes_vulpes",
     "Kizil tilki -> tilki olarak tanimlanmali"),
    ("data/test_frame.jpg", "FALSE_ALARM_FILTERED", None,
     "Insan + arac -> bastirma bekleniyor"),
]
VIDEO_CASES = [
    ("data/test_videos/13116513_3840_2160_32fps.mp4", "LIVESTOCK_PROTECTED", None,
     "Keci surusu -> ciftlik hayvani korumasi bekleniyor"),
]


def jitter(img, i):
    """Kucuk oteleme: gercek kamera titresimini taklit eder, izleri zorlar."""
    dx, dy = int(3 * np.sin(i * 0.7)), int(2 * np.cos(i * 0.9))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def run_window(frames, boar, coco):
    agg = TemporalAggregator(T["iou_match_threshold"], T["max_frames_missing"],
                             T["min_hits"], T["min_mean_confidence"])
    for i, img in enumerate(frames):
        dets = ([(d, "boar") for d in boar.detect(img)] +
                [(d, "coco") for d in coco.detect(img)])
        agg.update(dets, i, i * 125.0)
    return agg.decide()


def main():
    boar = OnnxYoloDetector(D["boar_model"], D["boar_conf"], input_size=D["input_size"])
    coco = OnnxYoloDetector(D["coco_model"], D["coco_conf"], input_size=D["input_size"])
    n = CFG["window"]["size"]
    w, h = CFG["source"]["width"], CFG["source"]["height"]

    rows, failures = [], 0

    for path, expected, exp_species, note in CASES:
        base = cv2.resize(cv2.imread(path), (w, h))
        res = run_window([jitter(base, i) for i in range(n)], boar, coco)
        rows.append((os.path.basename(path), expected, exp_species, res, note))

    for path, expected, exp_species, note in VIDEO_CASES:
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(f, (w, h)))
        cap.release()
        res = run_window(frames, boar, coco)
        rows.append((os.path.basename(path), expected, exp_species, res, note))

    print(f"\n{'GIRDI':<32} {'BEKLENEN KARAR':<22} {'ALINAN KARAR':<22} "
          f"{'BEK. TUR':<15} {'ALINAN TUR':<15} SONUC")
    print("-" * 125)
    for name, expected, exp_species, res, note in rows:
        got, got_species = res["decision"], res["species"]
        ok = (got == expected) and (got_species == exp_species)
        failures += (not ok)
        print(f"{name:<32} {expected:<22} {got:<22} "
              f"{str(exp_species):<15} {str(got_species):<15} {'GECTI' if ok else 'KALDI'}")
        if res["winning_track"]:
            wt = res["winning_track"]
            print(f"{'':<32} kazanan iz: ort_guven={wt['mean_conf']} "
                  f"kalicilik={wt['persistence']} kaynak={wt['source']}")

    print("-" * 125)
    print(f"{len(rows) - failures}/{len(rows)} gecti\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
