"""
Asenkron Bildirim Modulu (Telegram Bot API / WhatsApp Cloud API + SQLite + JSONL).

Ek ucuncu parti paket gerektirmez (yalnizca Python standart kutuphanesi:
urllib, threading, json, sqlite3). Raspberry Pi 5 tasinabilirligini korur.

- Tum gizli anahtarlar ortam degiskenlerinden veya proje kokundeki `.env`
  dosyasindan okunur (Git'e ASLA islenmez).
- Ag istekleri arka plan is parcaciginda (daemon thread) calisir; ONNX
  cikarim dongusunu bloklamaz.
- Her bildirim icin olay fotografi `data/alert_snapshots/` altina kalici
  arsivlenir; teslimat durumu (SENT / FAILED / LOCAL_ONLY), HTTP kodu ve
  uzak mesaj kimligi (Telegram message_id / WhatsApp id) `data/events.db`
  SQLite veritabanina ve `data/alerts.jsonl` dosyasina kaydedilir.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

from event_store import EventStore


def load_dotenv(path=".env"):
    """Basit .env yukleyici (ek bagimlilik gerektirmez, mevcut env'i ezmez)."""
    if not os.path.isfile(path):
        return
    try:
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass


def _build_multipart(fields, file_field, file_path):
    """Standart kutuphane ile multipart/form-data govdesi olusturur."""
    boundary = f"----EdgeAI{uuid.uuid4().hex}"
    chunks = []
    for key, val in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        chunks.append(f"{val}\r\n".encode("utf-8"))

    if file_path and os.path.isfile(file_path):
        filename = os.path.basename(file_path)
        with open(file_path, "rb") as fh:
            data = fh.read()
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n".encode()
        )
        chunks.append(data)
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    return body, f"multipart/form-data; boundary={boundary}"


SPECIES_TR = {
    "sus_scrofa": "Yaban Domuzu (Sus scrofa)",
    "vulpes_vulpes": "Kızıl Tilki (Vulpes vulpes)",
    "other_wildlife": "Diğer Yaban Hayatı",
    "livestock": "Çiftlik Hayvanı",
    "false_alarm": "İnsan / Araç",
}

LEVEL_TR = {
    "CRITICAL": "KRİTİK",
    "HIGH":     "YÜKSEK",
    "MEDIUM":   "ORTA",
    "LOW":      "DÜŞÜK",
    "NONE":     "YOK",
}

DECISION_TR = {
    "WILDLIFE_DETECTED":    "Yaban Hayvanı Tespit Edildi",
    "LIVESTOCK_PROTECTED":  "Çiftlik Hayvanı Koruma Modu",
    "FALSE_ALARM_FILTERED": "İnsan / Araç Algılandı (Güvenlik)",
    "NO_QUALIFYING_TARGET": "Nitelikli Hedef Yok",
}

ACOUSTIC_REASON_TR = {
    "livestock_suppressed":            "çiftlik hayvanı koruması",
    "false_alarm_suppressed":          "insan/araç güvenliği",
    "cooldown":                        "bekleme süresi (cooldown)",
    "risk_below_deterrence_threshold": "risk eşiği altı",
    "audio_device_unavailable":        "ses cihazı hazır değil",
    "no_target":                       "hedef yok",
}


def _format_local_time(ts_wall=None):
    """ISO-8601 UTC/yerel zaman damgasini okunakli yerel saate cevirir."""
    dt = None
    if ts_wall:
        try:
            dt = datetime.fromisoformat(ts_wall.replace("Z", "+00:00")).astimezone()
        except Exception:
            dt = None
    if dt is None:
        dt = datetime.now().astimezone()
    offset = dt.strftime("%z")
    tz_str = f"UTC{offset[:3]}:{offset[3:]}" if len(offset) == 5 else "Yerel"
    return f"{dt.strftime('%d.%m.%Y %H:%M:%S')} ({tz_str})"


def _summarize_detected_species(decision_result):
    """Penceredeki tum nitelikli turleri (varsa adetleriyle) Turkce listeler."""
    qualifying = decision_result.get("qualifying_tracks") or []
    counts = {}
    for q in qualifying:
        sp = q.get("species")
        if sp:
            counts[sp] = counts.get(sp, 0) + 1

    if counts:
        order = ("sus_scrofa", "vulpes_vulpes", "other_wildlife", "livestock", "false_alarm")
        ordered_keys = [k for k in order if k in counts] + [k for k in counts if k not in order]
        parts = []
        for k in ordered_keys:
            name = SPECIES_TR.get(k, k)
            parts.append(f"{name} x{counts[k]}" if counts[k] > 1 else name)
        return ", ".join(parts)

    sp = decision_result.get("species")
    if not sp:
        wt = decision_result.get("winning_track") or {}
        sp = wt.get("species")
    return SPECIES_TR.get(sp, sp or "Bilinmiyor")


def format_alert_message(decision_result, risk, acoustic_action, ts_wall=None,
                         deterrence_feedback=None):
    """Ciftciye gonderilecek sade, emojisiz, okunakli Turkce uyari metni."""
    level_tr = LEVEL_TR.get(risk["level"], risk["level"])
    decision_tr = DECISION_TR.get(decision_result["decision"], decision_result["decision"])
    species_list = _summarize_detected_species(decision_result)
    time_tr = _format_local_time(ts_wall)

    if acoustic_action.get("played"):
        sound_info = f"Ses çalındı ({acoustic_action.get('sound')})"
    else:
        raw_reason = acoustic_action.get("reason", "-")
        reason_tr = ACOUSTIC_REASON_TR.get(raw_reason, raw_reason)
        sound_info = f"Çalınmadı ({reason_tr})"

    lines = [
        f"TARLA GÜVENLİK UYARISI — {level_tr} RİSK ({risk['score']:.0f}/100)",
        "",
        f"Tespit: {species_list}",
        f"Durum: {decision_tr}",
        f"Caydırma: {sound_info}",
        f"Zaman: {time_tr}",
    ]
    if risk.get("scenario") == "herd_under_threat":
        lines.append("Not: Sürü yakınında hedef yaban hayvanı tespit edildi; ses bastırıldı, kontrol önerilir.")
    elif deterrence_feedback and deterrence_feedback.get("status") == "ESCALATION":
        lines.append("Not: Hayvan caydırıcı sese rağmen tarlada kalmaya devam ediyor; alternatif sese geçildi.")
    return "\n".join(lines)


class AlertNotifier:
    def __init__(self, cfg=None, dotenv_path=".env", event_store=None):
        load_dotenv(dotenv_path)
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.channel = str(cfg.get("channel", "auto")).lower()
        self.cooldown = float(cfg.get("cooldown_seconds", 30.0))
        self.log_path = cfg.get("log_path", "data/alerts.jsonl")
        self.db_path = cfg.get("db_path", "data/events.db")
        self.snapshots_dir = cfg.get("snapshots_dir", "data/alert_snapshots")
        self.timeout_s = float(cfg.get("http_timeout_seconds", 8.0))
        self.async_dispatch = bool(cfg.get("async_dispatch", True))

        self.store = event_store if event_store is not None else EventStore(
            db_path=self.db_path, snapshots_dir=self.snapshots_dir
        )

        self.tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        self.wa_token = os.environ.get("WHATSAPP_TOKEN", "").strip()
        self.wa_phone_id = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "").strip()
        self.wa_to = os.environ.get("WHATSAPP_TO", "").strip()

        self.active_channel = self._resolve_channel()
        self.last_sent_at = None
        self._lock = threading.Lock()

    def _resolve_channel(self):
        if self.channel == "telegram" and self.tg_token and self.tg_chat_id:
            return "telegram"
        if self.channel == "whatsapp" and self.wa_token and self.wa_phone_id and self.wa_to:
            return "whatsapp"
        if self.channel == "auto":
            if self.wa_token and self.wa_phone_id and self.wa_to:
                return "whatsapp"
            if self.tg_token and self.tg_chat_id:
                return "telegram"
        return "local_log"

    def _append_local_log(self, record):
        if not self.log_path:
            return
        parent = os.path.dirname(self.log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _send_telegram(self, text, image_path):
        if image_path and os.path.isfile(image_path):
            url = f"https://api.telegram.org/bot{self.tg_token}/sendPhoto"
            body, ctype = _build_multipart(
                {"chat_id": self.tg_chat_id, "caption": text},
                "photo",
                image_path,
            )
            req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
        else:
            url = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
            payload = json.dumps({"chat_id": self.tg_chat_id, "text": text}).encode("utf-8")
            req = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}
            )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            msg_id = None
            try:
                msg_id = str(json.loads(raw).get("result", {}).get("message_id"))
                if msg_id == "None":
                    msg_id = None
            except Exception:
                pass
            return resp.status, msg_id

    def _send_whatsapp(self, text, image_path):
        headers_auth = {"Authorization": f"Bearer {self.wa_token}"}
        media_id = None
        if image_path and os.path.isfile(image_path):
            up_url = f"https://graph.facebook.com/v20.0/{self.wa_phone_id}/media"
            body, ctype = _build_multipart(
                {"messaging_product": "whatsapp"},
                "file",
                image_path,
            )
            up_req = urllib.request.Request(
                up_url, data=body, headers={**headers_auth, "Content-Type": ctype}
            )
            with urllib.request.urlopen(up_req, timeout=self.timeout_s) as resp:
                media_id = json.loads(resp.read().decode("utf-8")).get("id")

        msg_url = f"https://graph.facebook.com/v20.0/{self.wa_phone_id}/messages"
        if media_id:
            payload = {
                "messaging_product": "whatsapp",
                "to": self.wa_to,
                "type": "image",
                "image": {"id": media_id, "caption": text},
            }
        else:
            payload = {
                "messaging_product": "whatsapp",
                "to": self.wa_to,
                "type": "text",
                "text": {"body": text},
            }
        req = urllib.request.Request(
            msg_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={**headers_auth, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            msg_id = None
            try:
                msgs = json.loads(raw).get("messages") or []
                if msgs:
                    msg_id = str(msgs[0].get("id"))
            except Exception:
                pass
            return resp.status, msg_id

    def _dispatch_remote(self, row_id, channel, text, image_path):
        try:
            if channel == "telegram":
                status, msg_id = self._send_telegram(text, image_path)
            elif channel == "whatsapp":
                status, msg_id = self._send_whatsapp(text, image_path)
            else:
                return
            self.store.update_delivery(
                row_id, status="SENT", http_status=status, remote_message_id=msg_id
            )
            print(f"[NOTIFIER] {channel} bildirimi gonderildi (HTTP {status}, msg_id={msg_id}).")
        except Exception as exc:
            self.store.update_delivery(row_id, status="FAILED", error_msg=str(exc))
            print(f"[NOTIFIER] {channel} gonderim hatasi: {exc}")

    def notify(self, decision_result, risk, acoustic_action,
               image_path="data/detection_result.jpg", ts_wall=None,
               deterrence_feedback=None, force=False):
        """Risk katmani should_notify=True donerse bildirimi SQLite+JSONL kaydeder ve gonderir."""
        if not self.enabled:
            return {"sent": False, "channel": self.active_channel, "reason": "disabled"}
        if not force and not risk.get("should_notify", False):
            return {"sent": False, "channel": self.active_channel, "reason": "risk_below_threshold"}

        now = time.monotonic()
        if not force and self.last_sent_at is not None and (now - self.last_sent_at) < self.cooldown:
            return {
                "sent": False,
                "channel": self.active_channel,
                "reason": "cooldown",
                "cooldown_remaining_s": round(self.cooldown - (now - self.last_sent_at), 2),
            }

        self.last_sent_at = now
        ts = ts_wall or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        species = decision_result.get("species")
        if not species:
            wt = decision_result.get("winning_track") or {}
            species = wt.get("species")

        # Kalici fotograf arsivi (detection_result.jpg uzerine yazilmadan once)
        snapshot = self.store.archive_snapshot(image_path, species=species, ts_wall=ts)
        send_img = snapshot or image_path

        message = format_alert_message(
            decision_result, risk, acoustic_action,
            ts_wall=ts, deterrence_feedback=deterrence_feedback,
        )
        fb_status = (deterrence_feedback or {}).get("status")
        init_status = "PENDING" if self.active_channel in ("telegram", "whatsapp") else "LOCAL_ONLY"

        row_id = self.store.insert_notification(
            ts_wall=ts,
            channel=self.active_channel,
            status=init_status,
            decision=decision_result["decision"],
            species=species,
            risk_score=risk["score"],
            risk_level=risk["level"],
            scenario=risk["scenario"],
            sound_played=acoustic_action.get("sound") if acoustic_action.get("played") else None,
            deterrence_feedback=fb_status,
            snapshot_path=snapshot,
            message_text=message,
        )

        record = {
            "event_id": row_id,
            "ts_wall": ts,
            "channel": self.active_channel,
            "status": init_status,
            "decision": decision_result["decision"],
            "species": species,
            "risk_score": risk["score"],
            "risk_level": risk["level"],
            "scenario": risk["scenario"],
            "deterrence_feedback": fb_status,
            "snapshot_path": snapshot,
            "message": message,
        }
        self._append_local_log(record)

        if self.active_channel in ("telegram", "whatsapp"):
            if self.async_dispatch:
                t = threading.Thread(
                    target=self._dispatch_remote,
                    args=(row_id, self.active_channel, message, send_img),
                    daemon=True,
                )
                t.start()
            else:
                self._dispatch_remote(row_id, self.active_channel, message, send_img)

        return {
            "sent": True,
            "event_id": row_id,
            "channel": self.active_channel,
            "db_path": self.db_path,
            "snapshot_path": snapshot,
            "logged_to": self.log_path,
            "async": self.async_dispatch and self.active_channel != "local_log",
        }
