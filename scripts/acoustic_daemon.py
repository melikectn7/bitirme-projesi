"""
Akustik Caydirma Servisi -- pencere tabanli cikarim ve karar dugumu.

C++ cekirdegi zaman damgali halka tampondan bir ANALYZE_WINDOW istegi
gonderir; bu servis penceredeki kareler uzerinde cikarim yapar (kayan
pencerede ortusen kareler seq+zaman damgasi anahtariyla onbelleklenir),
zamansal karar katmanini calistirir ve tek bir karar dondurur.

Calisma zamani bagimliliklari: numpy, opencv, onnxruntime, pygame.
PyTorch calisma zamaninda KULLANILMAZ (Raspberry Pi 5 tasinabilirligi).
"""
import json
import os
import random
import signal
import socket
import struct
import sys
import time
import traceback
from collections import OrderedDict, deque

import cv2
import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from notifier import AlertNotifier
from onnx_detector import OnnxYoloDetector
from risk_scorer import RiskScorer
from temporal_decision import TemporalAggregator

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
# Kayan pencere cikarim onbellegi (ortusen karelerde cift cikarimi onler)
# --------------------------------------------------------------------------
class DetectionCache:
    """
    Kayan pencerede (orn. size=12, stride=6) her kare ardisik iki pencerede
    yer alir. Ayni (seq, ts_mono_ms, path) anahtarina sahip karelerin ONNX
    tespitlerini saklayarak gereksiz cift cikarimi engeller (~2x hizlanma).
    """

    def __init__(self, maxsize=64):
        self.maxsize = max(int(maxsize), 1)
        self._store = OrderedDict()

    @staticmethod
    def make_key(entry):
        return (entry.get("seq"), entry.get("ts_mono_ms"), entry.get("path"))

    def get(self, entry):
        key = self.make_key(entry)
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(self, entry, dets):
        key = self.make_key(entry)
        self._store[key] = dets
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)


# --------------------------------------------------------------------------
# Aliskanlik karsiti + Kapali Dongu (Closed-Loop) Uyarlanabilir Caydirma
# --------------------------------------------------------------------------
class DeterrenceController:
    """
    Sabit bir sesin tekrari hayvanda akustik aliskanlik olusturur. Bu denetleyici:
      1) Her tur icin ses havuzunu art arda tekrari engelleyecek, tarihsel
         caydirma basarisini (Laplace duzeltmeli) ve az kullanimi oncelikleyecek
         sekilde uyarlanabilir olarak secer.
      2) Kapali dongu geri bildirim (closed-loop): Ses calindiktan sonraki
         pencerelerde ayni turun sahneden ayrilip ayrilmadigini izler.
         - Tur kaybolduysa  -> DETERRENCE_EFFECTIVE (sesin basari puani artar)
         - Tur kaldiysa     -> ESCALATION (alternatif sese gec + acil bildirim)
    """

    def __init__(self, cfg, init_audio=True):
        self.sounds_dir = cfg["sounds_dir"]
        self.cooldown = float(cfg["cooldown_seconds"])
        self.species_sounds = cfg["species_sounds"]
        self.escalation_after_windows = max(1, int(cfg.get("escalation_after_windows", 2)))
        # None: cihaz yeni acildiginda (uptime < cooldown) ilk tetikleme bloklanmasin.
        self.last_played_at = None
        self.history = {s: deque(maxlen=4) for s in self.species_sounds}
        self.play_counts = {s: {w: 0 for w in pool}
                            for s, pool in self.species_sounds.items()}
        self.effectiveness = {
            s: {w: {"effective": 0, "escalated": 0} for w in pool}
            for s, pool in self.species_sounds.items()
        }
        self.pending_episode = None
        self.audio_ready = False
        if init_audio:
            try:
                pygame.mixer.init()
                self.audio_ready = True
            except Exception as exc:
                print(f"[DETERRENCE] Ses cihazi baslatilamadi ({exc}); sessiz modda devam.")

    def _eff_score(self, species, sound):
        st = self.effectiveness.get(species, {}).get(sound, {"effective": 0, "escalated": 0})
        return (st["effective"] + 1.0) / (st["effective"] + st["escalated"] + 2.0)

    def select(self, species, exclude_sound=None):
        pool = self.species_sounds.get(species)
        if not pool:
            return None
        recent = self.history[species]
        blocked = set()
        if recent:
            blocked.add(recent[-1])
        if exclude_sound:
            blocked.add(exclude_sound)
        candidates = [w for w in pool if w not in blocked] or list(pool)

        # Uyarlanabilir secim: en yuksek etkinlik orani, esitlikte en az kullanilan
        best_rank = max(
            (round(self._eff_score(species, w), 3), -self.play_counts[species][w])
            for w in candidates
        )
        top = [
            w for w in candidates
            if (round(self._eff_score(species, w), 3), -self.play_counts[species][w]) == best_rank
        ]
        return random.choice(top)

    def evaluate_feedback(self, decision_result, event_store=None, ts_wall=None):
        """Onceki caydirmanin sahadaki etkisini sonraki pencerede degerlendirir."""
        ep = self.pending_episode
        if ep is None:
            return {"status": "IDLE"}

        target_sp = ep["species"]
        sound = ep["sound"]
        qualifying = decision_result.get("qualifying_tracks") or []
        still_present = any(q.get("species") == target_sp for q in qualifying)

        if not still_present:
            elapsed = ep["windows_checked"] + 1
            if target_sp in self.effectiveness and sound in self.effectiveness[target_sp]:
                self.effectiveness[target_sp][sound]["effective"] += 1
            if event_store is not None:
                event_store.record_deterrence_outcome(
                    species=target_sp, sound=sound, outcome="EFFECTIVE",
                    windows_elapsed=elapsed, ts_wall=ts_wall,
                )
            self.pending_episode = None
            return {
                "status": "DETERRENCE_EFFECTIVE",
                "species": target_sp,
                "sound": sound,
                "windows_elapsed": elapsed,
                "sound_effectiveness": round(self._eff_score(target_sp, sound), 3),
            }

        ep["windows_checked"] += 1
        if ep["windows_checked"] >= self.escalation_after_windows and not ep["escalated"]:
            ep["escalated"] = True
            if target_sp in self.effectiveness and sound in self.effectiveness[target_sp]:
                self.effectiveness[target_sp][sound]["escalated"] += 1
            if event_store is not None:
                event_store.record_deterrence_outcome(
                    species=target_sp, sound=sound, outcome="ESCALATED",
                    windows_elapsed=ep["windows_checked"], ts_wall=ts_wall,
                )
            return {
                "status": "ESCALATION",
                "species": target_sp,
                "previous_sound": sound,
                "windows_elapsed": ep["windows_checked"],
                "sound_effectiveness": round(self._eff_score(target_sp, sound), 3),
            }

        return {
            "status": "MONITORING",
            "species": target_sp,
            "sound": sound,
            "windows_checked": ep["windows_checked"],
        }

    def trigger(self, species, force_escalation=False, exclude_sound=None):
        now = time.monotonic()
        if (not force_escalation
                and self.last_played_at is not None
                and (now - self.last_played_at) < self.cooldown):
            return {
                "played": False,
                "reason": "cooldown",
                "cooldown_remaining_s": round(self.cooldown - (now - self.last_played_at), 2),
            }

        choice = self.select(species, exclude_sound=exclude_sound)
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
        self.pending_episode = {
            "species": species,
            "sound": choice,
            "windows_checked": 0,
            "escalated": False,
        }
        return {
            "played": True,
            "sound": choice,
            "escalated": force_escalation,
            "sequence_position": len(self.history[species]),
            "play_counts": dict(self.play_counts[species]),
            "effectiveness_score": round(self._eff_score(species, choice), 3),
        }

    def shutdown(self):
        if self.audio_ready:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self.audio_ready = False


def annotate(img, dets, result, risk=None, output_path="data/detection_result.jpg"):
    species_colour = {
        "Sus scrofa": (0, 0, 255),
        "Vulpes vulpes": (0, 140, 255),
        "Diger yaban hayati": (255, 180, 0),
        "Ciftlik hayvani": (0, 200, 0),
    }
    for det, source in dets:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        c = species_colour.get(det["label"], (0, 220, 255) if source == "coco" else (255, 120, 0))
        tag = f"{det['label']} {det['conf']:.2f}" + (" [ROI]" if det.get("refined") else "")
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        cv2.putText(img, tag, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    banner = result["decision"]
    if result["species"]:
        banner += f" :: {result['species']}"
    if risk is not None:
        banner += f" | RISK {risk['score']:.0f}/100 ({risk['level']})"
    cv2.putText(img, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3)
    cv2.putText(img, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)
    cv2.imwrite(output_path, img)


def analyze_window(req, boar_det, coco_det, deterrence, tcfg,
                   cache=None, use_coco_fox_proxy=True, use_coco_livestock=True,
                   risk_scorer=None, notifier=None):
    frames = req.get("frames", [])
    agg = TemporalAggregator(
        iou_threshold=tcfg["iou_match_threshold"],
        max_frames_missing=tcfg["max_frames_missing"],
        min_hits=tcfg["min_hits"],
        min_mean_confidence=tcfg["min_mean_confidence"],
        use_coco_fox_proxy=use_coco_fox_proxy,
        use_coco_livestock=use_coco_livestock,
    )

    t0 = time.perf_counter()
    read_failures, cache_hits, inferred = 0, 0, 0
    last_entry, last_img, last_dets = None, None, []

    for entry in frames:
        cached = cache.get(entry) if cache is not None else None
        if cached is not None:
            dets, frame_shape = cached
            cache_hits += 1
            last_entry, last_img, last_dets = entry, None, dets
        else:
            img = cv2.imread(entry["path"])
            if img is None:
                read_failures += 1
                continue
            frame_shape = img.shape[:2]
            dets = ([(d, "boar") for d in boar_det.detect(img)] +
                    [(d, "coco") for d in coco_det.detect(img)])
            if cache is not None:
                cache.put(entry, (dets, frame_shape))
            inferred += 1
            last_entry, last_img, last_dets = entry, img, dets
        agg.update(dets, entry["seq"], entry["ts_mono_ms"], frame_shape=frame_shape)

    inference_ms = (time.perf_counter() - t0) * 1000.0
    result = agg.decide()

    last_ts_wall = frames[-1]["ts_wall"] if frames else None
    scorer = risk_scorer if risk_scorer is not None else RiskScorer()
    risk = scorer.evaluate(result, ts_wall=last_ts_wall)

    # Kapali dongu caydirma geri bildirimi: onceki ses etkili oldu mu?
    event_store = notifier.store if notifier is not None else None
    feedback = deterrence.evaluate_feedback(
        result, event_store=event_store, ts_wall=last_ts_wall
    )
    escalating = feedback.get("status") == "ESCALATION"

    if last_img is None and last_entry is not None:
        last_img = cv2.imread(last_entry["path"])
    if last_img is not None:
        annotate(last_img, last_dets, result, risk=risk)

    action = {"played": False, "reason": "no_target"}
    if result["decision"] == "WILDLIFE_DETECTED":
        if risk["should_deter"]:
            action = deterrence.trigger(
                result["species"],
                force_escalation=escalating,
                exclude_sound=feedback.get("previous_sound") if escalating else None,
            )
        else:
            action = {"played": False, "reason": "risk_below_deterrence_threshold"}
    elif result["decision"] == "FALSE_ALARM_FILTERED":
        action = {"played": False, "reason": "false_alarm_suppressed"}
    elif result["decision"] == "LIVESTOCK_PROTECTED":
        action = {"played": False, "reason": "livestock_suppressed"}

    if notifier is not None:
        notification = notifier.notify(
            result, risk, action,
            image_path="data/detection_result.jpg",
            ts_wall=last_ts_wall,
            deterrence_feedback=feedback,
            force=escalating,
        )
    else:
        notification = {"sent": False, "channel": "none", "reason": "notifier_disabled"}

    window_span_ms = 0.0
    if len(frames) >= 2:
        window_span_ms = frames[-1]["ts_mono_ms"] - frames[0]["ts_mono_ms"]

    return {
        "decision": result["decision"],
        "species": result["species"],
        "risk": risk,
        "deterrence_feedback": feedback,
        "notification": notification,
        "winning_track": result["winning_track"],
        "qualifying_tracks": result["qualifying_tracks"],
        "rejected_tracks": result["rejected_tracks"][:5],
        "criteria": result["criteria"],
        "acoustic_action": action,
        "timing": {
            "frames_in_window": len(frames),
            "frames_inferred": inferred,
            "frames_cached": cache_hits,
            "frames_unreadable": read_failures,
            "window_span_ms": round(window_span_ms, 1),
            "inference_ms": round(inference_ms, 2),
            "inference_ms_per_frame": round(inference_ms / max(inferred, 1), 2),
        },
        "window_first_ts_wall": frames[0]["ts_wall"] if frames else None,
        "window_last_ts_wall": last_ts_wall,
        "clahe_applied": req.get("clahe_applied", False),
        "output_image": "data/detection_result.jpg",
    }


def _detect_native_capabilities(detector):
    """Ozel model cok sinifli ise (tilki / ciftlik) COCO vekillerini otomatik kapatir."""
    lower_names = {str(v).strip().lower() for v in detector.names.values()}
    has_native_fox = any(k in lower_names for k in ("vulpes vulpes", "vulpes_vulpes", "fox"))
    has_native_livestock = any(k in lower_names for k in ("ciftlik hayvani", "livestock"))
    return (not has_native_fox), (not has_native_livestock)


def run_daemon(config_path):
    with open(config_path) as f:
        cfg = json.load(f)

    socket_path = cfg["ipc"]["socket_path"]
    det_cfg = cfg["detection"]
    tcfg = cfg["temporal"]

    print("[DAEMON] ONNX modelleri yukleniyor (PyTorch kullanilmiyor)...")
    boar_det = OnnxYoloDetector(
        det_cfg["boar_model"], det_cfg["boar_conf"],
        input_size=det_cfg["input_size"],
        cross_class_iou=det_cfg.get("cross_class_iou", 0.70),
        roi_refinement=det_cfg.get("roi_refinement"),
    )
    coco_det = OnnxYoloDetector(
        det_cfg["coco_model"], det_cfg["coco_conf"],
        input_size=det_cfg["input_size"],
        cross_class_iou=None,
        roi_refinement=None,
    )

    warm = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(2):
        boar_det.detect(warm)
        coco_det.detect(warm)

    auto_fox_proxy, auto_coco_ls = _detect_native_capabilities(boar_det)
    use_coco_fox_proxy = tcfg.get("use_coco_fox_proxy", auto_fox_proxy)
    use_coco_livestock = tcfg.get("use_coco_livestock", auto_coco_ls)

    print(f"[DAEMON] Hazir. Saglayici: {boar_det.provider} | "
          f"girdi_tipi: {boar_det.input_dtype.__name__} | "
          f"torch yuklu mu: {'torch' in sys.modules}")
    roi_on = bool(det_cfg.get("roi_refinement", {}).get("enabled", False))
    print(f"[DAEMON] Ozel model siniflari: {boar_det.names} | "
          f"ROI dogrulama: {roi_on} | "
          f"COCO tilki vekili: {use_coco_fox_proxy} | COCO ciftlik kurali: {use_coco_livestock}")

    deterrence = DeterrenceController(cfg["deterrence"])
    risk_scorer = RiskScorer(cfg.get("risk"))
    notifier = AlertNotifier(cfg.get("notifications"))
    print(f"[DAEMON] Bildirim kanali: {notifier.active_channel} "
          f"(etkin: {notifier.enabled}, cooldown: {notifier.cooldown}s)")
    cache_size = max(int(cfg.get("buffer", {}).get("capacity", 48)),
                     int(cfg.get("window", {}).get("size", 12)) * 4)
    cache = DetectionCache(maxsize=cache_size)

    if os.path.exists(socket_path):
        os.remove(socket_path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(4)
    server.settimeout(1.0)
    print(f"[DAEMON] UNIX soketi hazir: {socket_path}")
    print("[DAEMON] C++ cekirdegi bekleniyor... (Durdurmak icin Ctrl-C)\n")

    running = True

    def _on_signal(signum, _frame):
        nonlocal running
        print(f"\n[DAEMON] Sinyal alindi ({signum}), kapatiliyor...")
        running = False

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        while running:
            conn = None
            try:
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                payload = recv_framed(conn)
                if payload is None:
                    continue
                req = json.loads(payload)
                if req.get("type") != "ANALYZE_WINDOW":
                    send_framed(conn, json.dumps({"error": f"bilinmeyen istek: {req.get('type')}"}))
                    continue
                resp = analyze_window(
                    req, boar_det, coco_det, deterrence, tcfg,
                    cache=cache,
                    use_coco_fox_proxy=use_coco_fox_proxy,
                    use_coco_livestock=use_coco_livestock,
                    risk_scorer=risk_scorer,
                    notifier=notifier,
                )
                send_framed(conn, json.dumps(resp))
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
    finally:
        server.close()
        if os.path.exists(socket_path):
            try:
                os.remove(socket_path)
            except OSError:
                pass
        deterrence.shutdown()
        print("[DAEMON] Temiz sekilde durduruldu.")


if __name__ == "__main__":
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config/system.json"
    run_daemon(cfg_path)
