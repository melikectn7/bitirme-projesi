"""
Final Sunumu / Juri Canli Demo Arayuzu (HUD).

Canli webcam, video dosyasi veya tek bir goruntu uzerinde tum hatti
(ONNX 4-Sinif + Secici ROI Dogrulama + COCO Guvenlik Filtresi + Zamansal
Karar Katmani + Risk Skorlama + Akustik Caydirma + Bildirim) gorsel
olarak calistirir.

Kullanim ornekleri:
  # 1) Laptop kamerasi ile canli demo:
  venv/bin/python scripts/live_demo.py --source webcam

  # 2) Keci surusu videosu ile demo:
  venv/bin/python scripts/live_demo.py --source data/test_videos/13116513_3840_2160_32fps.mp4

  # 3) 7 ozneli sahne uzerinde 'r' tusuyla canli ROI ac/kapa demosu:
  venv/bin/python scripts/live_demo.py --source data/test_7subjects_scene.jpg

  # 4) Ekransiz (headless) cikti gorseli uretme:
  venv/bin/python scripts/live_demo.py --source data/test_7subjects_scene.jpg --headless --save-out data/demo_hud_preview.jpg

Klavye kisayollari (pencere acikken):
  r : Secici ROI Dogrulamayi canli ac / kapat (ablasyon demosu)
  q / ESC : Cikis
"""
import argparse
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acoustic_daemon import DeterrenceController, _detect_native_capabilities
from notifier import AlertNotifier
from onnx_detector import OnnxYoloDetector
from risk_scorer import RiskScorer
from temporal_decision import FALSE_ALARM_LABELS, TemporalAggregator


SPECIES_COLORS = {
    "Sus scrofa":         (0, 0, 255),     # kirmizi
    "Vulpes vulpes":      (0, 140, 255),   # turuncu
    "Diger yaban hayati": (255, 180, 0),   # mavi
    "Ciftlik hayvani":    (0, 200, 0),     # yesil
}

RISK_COLORS = {
    "NONE":     (140, 140, 140),
    "LOW":      (0, 200, 120),
    "MEDIUM":   (0, 210, 255),
    "HIGH":     (0, 130, 255),
    "CRITICAL": (0, 0, 255),
}


def fit_aspect(img, max_w, max_h):
    h, w = img.shape[:2]
    if w > max_w or h > max_h:
        s = min(max_w / w, max_h / h)
        return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                          interpolation=cv2.INTER_LINEAR)
    return img


def draw_hud(frame, custom_dets, coco_dets, decision_res, risk, action, notif,
             latency_ms, roi_enabled):
    """Kare uzerine renkli tespit kutulari ve ustte ozet HUD paneli cizer."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    scale_f = max(0.5, min(0.72, w / 1100.0))
    thick = 2 if w < 900 else 3

    for d in custom_dets:
        x1, y1, x2, y2 = map(int, d["xyxy"])
        col = SPECIES_COLORS.get(d["label"], (255, 0, 255))
        tag = f"{d['label']} {d['conf']:.2f}" + (" [ROI]" if d.get("refined") else "")
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
        cv2.putText(vis, tag, (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale_f, col, 2)

    for d in coco_dets:
        if d["label"] in FALSE_ALARM_LABELS:
            x1, y1, x2, y2 = map(int, d["xyxy"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), thick)
            cv2.putText(vis, f"COCO:{d['label']} {d['conf']:.2f}", (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, scale_f, (0, 255, 255), 2)

    # Ust HUD bandi
    hud_h = 84
    canvas = np.zeros((h + hud_h, w, 3), dtype=np.uint8)
    canvas[:hud_h] = (24, 26, 30)
    canvas[hud_h:] = vis

    decision = decision_res["decision"]
    sp = decision_res.get("species")
    title = f"{decision}" + (f" :: {sp}" if sp else "")
    dec_col = (0, 210, 0) if decision == "LIVESTOCK_PROTECTED" else (
        (0, 220, 255) if decision == "FALSE_ALARM_FILTERED" else (
            (0, 80, 255) if decision == "WILDLIFE_DETECTED" else (180, 180, 180)
        )
    )
    cv2.putText(canvas, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, dec_col, 2)

    # Risk skoru ve ilerleme cubugu (sag ust)
    r_score = float(risk["score"])
    r_level = risk["level"]
    r_col = RISK_COLORS.get(r_level, (200, 200, 200))
    bar_w = min(220, max(120, w // 4))
    bar_x = w - bar_w - 16
    cv2.putText(canvas, f"RISK: {r_score:.0f}/100 ({r_level})", (bar_x, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, r_col, 2)
    cv2.rectangle(canvas, (bar_x, 36), (bar_x + bar_w, 50), (65, 68, 75), -1)
    fill_w = int(bar_w * min(max(r_score, 0.0), 100.0) / 100.0)
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x, 36), (bar_x + fill_w, 50), r_col, -1)

    # Alt bilgi satirlari
    sound_txt = action.get("sound") if action.get("played") else action.get("reason", "-")
    notif_txt = f"{notif.get('channel')} ({'GONDERILDI' if notif.get('sent') else notif.get('reason', '-')})"
    line2 = f"Ozet: {risk['summary']}"
    line3 = (f"ROI: {'ACIK' if roi_enabled else 'KAPALI'} | "
             f"Gecikme: {latency_ms:.0f} ms | Ses: {sound_txt} | Bildirim: {notif_txt}")
    cv2.putText(canvas, line2[:95], (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 225), 1)
    cv2.putText(canvas, line3[:115], (14, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (175, 185, 195), 1)
    return canvas


def main():
    ap = argparse.ArgumentParser(description="Canli gorsel demo arayuzu")
    ap.add_argument("--config", default="config/system.json")
    ap.add_argument("--source", default="webcam",
                    help="'webcam', '/dev/video0', video yolu veya goruntu yolu")
    ap.add_argument("--no-audio", action="store_true", help="Ses calmayi kapat")
    ap.add_argument("--no-notify", action="store_true", help="Bildirim gondermeyi kapat")
    ap.add_argument("--headless", action="store_true", help="Pencere acmadan calistir")
    ap.add_argument("--save-out", default="", help="Son kareyi bu dosyaya kaydet")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    det_cfg = cfg["detection"]
    tcfg = cfg["temporal"]
    roi_cfg = dict(det_cfg.get("roi_refinement") or {"enabled": True})

    boar_det = OnnxYoloDetector(
        det_cfg["boar_model"], det_cfg["boar_conf"],
        input_size=det_cfg["input_size"],
        cross_class_iou=det_cfg.get("cross_class_iou", 0.70),
        roi_refinement=roi_cfg,
    )
    coco_det = OnnxYoloDetector(
        det_cfg["coco_model"], det_cfg["coco_conf"],
        input_size=det_cfg["input_size"],
        cross_class_iou=None, roi_refinement=None,
    )
    auto_fox, auto_ls = _detect_native_capabilities(boar_det)
    use_fox_proxy = tcfg.get("use_coco_fox_proxy", auto_fox)
    use_coco_ls = tcfg.get("use_coco_livestock", auto_ls)

    deterrence = DeterrenceController(cfg["deterrence"], init_audio=not args.no_audio)
    risk_scorer = RiskScorer(cfg.get("risk"))
    notif_cfg = dict(cfg.get("notifications") or {})
    if args.no_notify:
        notif_cfg["enabled"] = False
    notifier = AlertNotifier(notif_cfg)

    is_image = os.path.isfile(args.source) and args.source.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )

    def eval_single_image(img_bgr):
        t0 = time.perf_counter()
        c_dets = boar_det.detect(img_bgr)
        k_dets = coco_det.detect(img_bgr)
        ms = (time.perf_counter() - t0) * 1000.0

        # Tek goruntuyu pencere uzunlugu kadar tekrarlayarak zamansal + risk kararini hesapla
        win_n = cfg["window"]["size"]
        agg = TemporalAggregator(
            tcfg["iou_match_threshold"], tcfg["max_frames_missing"],
            tcfg["min_hits"], tcfg["min_mean_confidence"],
            use_coco_fox_proxy=use_fox_proxy, use_coco_livestock=use_coco_ls,
        )
        combined = [(d, "boar") for d in c_dets] + [(d, "coco") for d in k_dets]
        for i in range(win_n):
            agg.update(combined, i, i * 125.0, frame_shape=img_bgr.shape[:2])
        res = agg.decide()
        risk = risk_scorer.evaluate(res)
        action = {"played": False, "reason": "suppressed"}
        if res["decision"] == "WILDLIFE_DETECTED" and risk["should_deter"]:
            action = deterrence.trigger(res["species"])
        notif = notifier.notify(res, risk, action, image_path=args.save_out or args.source)
        hud = draw_hud(img_bgr, c_dets, k_dets, res, risk, action, notif, ms,
                       bool(boar_det.roi_refinement.get("enabled", False)))
        return hud, res, risk, ms

    if is_image:
        img = cv2.imread(args.source)
        if img is None:
            print(f"[DEMO] Goruntu okunamadi: {args.source}")
            return 1
        while True:
            hud, res, risk, ms = eval_single_image(img)
            print(f"[DEMO] ROI={boar_det.roi_refinement.get('enabled')} | "
                  f"{res['decision']} | risk={risk['score']}/100 ({risk['level']}) | {ms:.1f} ms")
            if args.save_out:
                cv2.imwrite(args.save_out, hud)
            if args.headless:
                break
            cv2.imshow("Edge AI - Canli Demo (r: ROI ac/kapa, q: cikis)", hud)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                boar_det.roi_refinement["enabled"] = not boar_det.roi_refinement.get("enabled", False)
        if not args.headless:
            cv2.destroyAllWindows()
        deterrence.shutdown()
        return 0

    # Video veya webcam akisi
    if args.source == "webcam":
        cap = cv2.VideoCapture(cfg["source"].get("device", "/dev/video0"), cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"[DEMO] Kaynak acilamadi: {args.source}")
        return 1

    win_n = cfg["window"]["size"]
    ring = deque(maxlen=win_n)
    seq = 0
    max_w = max(cfg["source"]["width"], 960)
    max_h = max(cfg["source"]["height"], 540)
    last_hud = None

    try:
        while True:
            ok, raw = cap.read()
            if not ok or raw is None:
                break
            frame = fit_aspect(raw, max_w, max_h)
            t0 = time.perf_counter()
            c_dets = boar_det.detect(frame)
            k_dets = coco_det.detect(frame)
            ms = (time.perf_counter() - t0) * 1000.0

            combined = [(d, "boar") for d in c_dets] + [(d, "coco") for d in k_dets]
            ring.append((seq, time.monotonic() * 1000.0, combined, frame.shape[:2]))
            seq += 1

            agg = TemporalAggregator(
                tcfg["iou_match_threshold"], tcfg["max_frames_missing"],
                min(tcfg["min_hits"], len(ring)), tcfg["min_mean_confidence"],
                use_coco_fox_proxy=use_fox_proxy, use_coco_livestock=use_coco_ls,
            )
            for s_id, ts_ms, dets, shp in ring:
                agg.update(dets, s_id, ts_ms, frame_shape=shp)
            res = agg.decide()
            risk = risk_scorer.evaluate(res)

            action = {"played": False, "reason": "no_target"}
            if res["decision"] == "WILDLIFE_DETECTED":
                action = (deterrence.trigger(res["species"]) if risk["should_deter"]
                          else {"played": False, "reason": "risk_below_deterrence_threshold"})
            elif res["decision"] == "LIVESTOCK_PROTECTED":
                action = {"played": False, "reason": "livestock_suppressed"}
            elif res["decision"] == "FALSE_ALARM_FILTERED":
                action = {"played": False, "reason": "false_alarm_suppressed"}

            notif = notifier.notify(res, risk, action, image_path=args.save_out or "data/detection_result.jpg")
            last_hud = draw_hud(frame, c_dets, k_dets, res, risk, action, notif, ms,
                                bool(boar_det.roi_refinement.get("enabled", False)))

            if not args.headless:
                cv2.imshow("Edge AI - Canli Demo (r: ROI ac/kapa, q: cikis)", last_hud)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    boar_det.roi_refinement["enabled"] = not boar_det.roi_refinement.get("enabled", False)
            elif seq >= win_n:
                break
    finally:
        cap.release()
        if last_hud is not None and args.save_out:
            cv2.imwrite(args.save_out, last_hud)
        if not args.headless:
            cv2.destroyAllWindows()
        deterrence.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
