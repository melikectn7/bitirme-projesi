"""
SQLite Olay ve Bildirim Veritabani (data/events.db).

Ek ucuncu parti paket gerektirmez (Python yerlesik sqlite3).
Telegram / WhatsApp uzerinden gonderilen tum bildirimlerin kalici kaydini,
teslimat durumunu (SENT / FAILED / LOCAL_ONLY), HTTP durum kodunu, uzak
mesaj kimligini (Telegram message_id / WhatsApp message id), arsivlenmis
olay fotografini ve kapali dongu caydirma sonuclarini (EFFECTIVE / ESCALATED)
saklar.
"""
import csv
import os
import shutil
import sqlite3
import threading
from datetime import datetime, timezone


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS notifications (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_wall             TEXT NOT NULL,
    channel             TEXT NOT NULL,
    status              TEXT NOT NULL,
    http_status         INTEGER,
    remote_message_id   TEXT,
    error_msg           TEXT,
    decision            TEXT NOT NULL,
    species             TEXT,
    risk_score          REAL NOT NULL,
    risk_level          TEXT NOT NULL,
    scenario            TEXT,
    sound_played        TEXT,
    deterrence_feedback TEXT,
    snapshot_path       TEXT,
    message_text        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS deterrence_outcomes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_wall         TEXT NOT NULL,
    species         TEXT NOT NULL,
    sound           TEXT NOT NULL,
    outcome         TEXT NOT NULL,
    windows_elapsed INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notifications_ts ON notifications(ts_wall);
CREATE INDEX IF NOT EXISTS idx_notifications_species ON notifications(species);
CREATE INDEX IF NOT EXISTS idx_outcomes_species_sound ON deterrence_outcomes(species, sound);
"""


class EventStore:
    """Thread-safe SQLite kayit katmani + olay fotograf arsivleyici."""

    def __init__(self, db_path="data/events.db", snapshots_dir="data/alert_snapshots"):
        self.db_path = db_path
        self.snapshots_dir = snapshots_dir
        self._lock = threading.Lock()
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if snapshots_dir:
            os.makedirs(snapshots_dir, exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._lock, self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def archive_snapshot(self, src_image_path, species=None, ts_wall=None):
        """detection_result.jpg uzerine yazilmadan once kalici bir kopya arsivler."""
        if not src_image_path or not os.path.isfile(src_image_path) or not self.snapshots_dir:
            return None
        os.makedirs(self.snapshots_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        tag = (species or "olay").replace(" ", "_").replace("/", "_")
        dst = os.path.join(self.snapshots_dir, f"{stamp}_{tag}.jpg")
        try:
            shutil.copy2(src_image_path, dst)
            return dst
        except OSError:
            return None

    def insert_notification(self, *, ts_wall, channel, status, decision, species,
                            risk_score, risk_level, scenario, sound_played,
                            deterrence_feedback, snapshot_path, message_text,
                            http_status=None, remote_message_id=None, error_msg=None):
        ts = ts_wall or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO notifications (
                    ts_wall, channel, status, http_status, remote_message_id, error_msg,
                    decision, species, risk_score, risk_level, scenario,
                    sound_played, deterrence_feedback, snapshot_path, message_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts, channel, status, http_status, remote_message_id, error_msg,
                    decision, species, float(risk_score), risk_level, scenario,
                    sound_played, deterrence_feedback, snapshot_path, message_text,
                ),
            )
            return cur.lastrowid

    def update_delivery(self, row_id, *, status, http_status=None,
                        remote_message_id=None, error_msg=None):
        if row_id is None:
            return
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE notifications
                   SET status = ?, http_status = ?, remote_message_id = ?, error_msg = ?
                 WHERE id = ?
                """,
                (status, http_status, remote_message_id, error_msg, row_id),
            )

    def record_deterrence_outcome(self, *, species, sound, outcome, windows_elapsed, ts_wall=None):
        ts = ts_wall or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO deterrence_outcomes (ts_wall, species, sound, outcome, windows_elapsed)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, species, sound, outcome, int(windows_elapsed)),
            )

    def summary_stats(self):
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM notifications").fetchone()[0]
            by_status = dict(conn.execute(
                "SELECT status, COUNT(*) FROM notifications GROUP BY status"
            ).fetchall())
            by_species = dict(conn.execute(
                "SELECT COALESCE(species, 'yok'), COUNT(*) FROM notifications GROUP BY species"
            ).fetchall())
            by_level = dict(conn.execute(
                "SELECT risk_level, COUNT(*) FROM notifications GROUP BY risk_level"
            ).fetchall())
            outcomes = dict(conn.execute(
                "SELECT outcome, COUNT(*) FROM deterrence_outcomes GROUP BY outcome"
            ).fetchall())
            sound_stats = [
                dict(r) for r in conn.execute(
                    """
                    SELECT species, sound,
                           SUM(CASE WHEN outcome = 'EFFECTIVE' THEN 1 ELSE 0 END) AS effective,
                           SUM(CASE WHEN outcome = 'ESCALATED' THEN 1 ELSE 0 END) AS escalated,
                           COUNT(*) AS total
                      FROM deterrence_outcomes
                     GROUP BY species, sound
                     ORDER BY total DESC
                    """
                ).fetchall()
            ]
            recent = [
                dict(r) for r in conn.execute(
                    "SELECT * FROM notifications ORDER BY id DESC LIMIT 25"
                ).fetchall()
            ]
        return {
            "total_notifications": total,
            "by_status": by_status,
            "by_species": by_species,
            "by_level": by_level,
            "deterrence_outcomes": outcomes,
            "sound_stats": sound_stats,
            "recent_notifications": recent,
        }

    def export_csv(self, csv_path="data/events_export.csv"):
        parent = os.path.dirname(csv_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM notifications ORDER BY id ASC").fetchall()
            cols = [d[0] for d in conn.execute("SELECT * FROM notifications LIMIT 0").description]
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for r in rows:
                w.writerow([r[c] for c in cols])
        return len(rows)
