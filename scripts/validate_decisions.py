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
from acoustic_daemon import _detect_native_capabilities
from onnx_detector import OnnxYoloDetector
from risk_scorer import RiskScorer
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


def fit_aspect(img, max_w, max_h):
    """frame_source.hpp ile ayni oran-korumali boyutlandirma."""
    h, w = img.shape[:2]
    if w > max_w or h > max_h:
        s = min(max_w / w, max_h / h)
        return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                          interpolation=cv2.INTER_LINEAR)
    return img


def run_window(frames, boar, coco, use_coco_fox_proxy, use_coco_livestock):
    agg = TemporalAggregator(
        T["iou_match_threshold"], T["max_frames_missing"],
        T["min_hits"], T["min_mean_confidence"],
        use_coco_fox_proxy=use_coco_fox_proxy,
        use_coco_livestock=use_coco_livestock,
    )
    for i, img in enumerate(frames):
        dets = ([(d, "boar") for d in boar.detect(img)] +
                [(d, "coco") for d in coco.detect(img)])
        agg.update(dets, i, i * 125.0, frame_shape=img.shape[:2])
    return agg.decide()


def main():
    boar = OnnxYoloDetector(
        D["boar_model"], D["boar_conf"],
        input_size=D["input_size"],
        cross_class_iou=D.get("cross_class_iou", 0.70),
        roi_refinement=D.get("roi_refinement"),
    )
    coco = OnnxYoloDetector(
        D["coco_model"], D["coco_conf"],
        input_size=D["input_size"],
        cross_class_iou=None,
        roi_refinement=None,
    )
    auto_fox, auto_ls = _detect_native_capabilities(boar)
    use_coco_fox_proxy = T.get("use_coco_fox_proxy", auto_fox)
    use_coco_livestock = T.get("use_coco_livestock", auto_ls)
    roi_on = bool(D.get("roi_refinement", {}).get("enabled", False))
    print(f"Model: {D['boar_model']} | siniflar: {boar.names} | ROI dogrulama: {roi_on} | "
          f"COCO tilki vekili: {use_coco_fox_proxy} | COCO ciftlik kurali: {use_coco_livestock}")

    n = CFG["window"]["size"]
    w, h = CFG["source"]["width"], CFG["source"]["height"]

    rows, failures = [], 0

    for path, expected, exp_species, note in CASES:
        base = fit_aspect(cv2.imread(path), w, h)
        res = run_window([jitter(base, i) for i in range(n)], boar, coco,
                         use_coco_fox_proxy, use_coco_livestock)
        rows.append((os.path.basename(path), expected, exp_species, res, note))

    for path, expected, exp_species, note in VIDEO_CASES:
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(fit_aspect(f, w, h))
        cap.release()
        res = run_window(frames, boar, coco, use_coco_fox_proxy, use_coco_livestock)
        rows.append((os.path.basename(path), expected, exp_species, res, note))

    scorer = RiskScorer(CFG.get("risk"))
    print(f"\n{'GIRDI':<32} {'BEKLENEN KARAR':<22} {'ALINAN KARAR':<22} "
          f"{'BEK. TUR':<15} {'ALINAN TUR':<15} {'RISK':<12} SONUC")
    print("-" * 138)
    for name, expected, exp_species, res, note in rows:
        got, got_species = res["decision"], res["species"]
        risk = scorer.evaluate(res, hour_override=14)
        ok = (got == expected) and (got_species == exp_species)
        failures += (not ok)
        risk_str = f"{risk['score']:.0f} ({risk['level']})"
        print(f"{name:<32} {expected:<22} {got:<22} "
              f"{str(exp_species):<15} {str(got_species):<15} {risk_str:<12} {'GECTI' if ok else 'KALDI'}")
        if res["winning_track"]:
            wt = res["winning_track"]
            print(f"{'':<32} kazanan iz: ort_guven={wt['mean_conf']} "
                  f"kalicilik={wt['persistence']} kaynak={wt['source']} | {risk['summary']}")

    print("-" * 138)
    print(f"{len(rows) - failures}/{len(rows)} gecti\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
