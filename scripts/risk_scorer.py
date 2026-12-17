"""
Tehdit / Risk Skorlama Katmani.

Zamansal karar katmaninin (TemporalAggregator) urettigi iz kanitlarini
bir araya getirerek 0-100 arasi aciklanabilir bir tehdit skoru, seviye
(NONE / LOW / MEDIUM / HIGH / CRITICAL) ve aksiyon onerileri (caydir / bildir)
hesaplar.

Bilesenler (toplam 100 puan):
  1. Tur Tehlike Agirligi (0-40)  : Sus scrofa=40, Vulpes vulpes=32, Diger=20
  2. Kanit Gucu           (0-25)  : 25 * (mean_conf * persistence)
  3. Grup / Suru Sayisi   (0-15)  : 1 iz=5, 2 iz=10, 3+ iz=15
  4. Yakinlik (Kutu Alani)(0-10)  : min(area_ratio / 0.25, 1.0) * 10
  5. Gece / Alacakaranlik (0-10)  : Gece (20-06)=10, Alacakaranlik=5, Gunduz=0

Ozel kural -- Suru Tehdit Altinda (HERD_UNDER_THREAT):
  Ayni pencerede hem ciftlik hayvani (livestock) hem hedef yaban hayvani
  (sus_scrofa / vulpes_vulpes) nitelikli iz olarak gorunurse:
  - Akustik caydirma yine BASTIRILIR (ciftcinin surusunu panikletmemek icin),
  - Ancak risk skoru CRITICAL (>= 85) yapilir ve acil bildirim tetiklenir.
"""
from datetime import datetime


DEFAULT_SPECIES_SEVERITY = {
    "sus_scrofa": 40.0,
    "vulpes_vulpes": 32.0,
    "other_wildlife": 20.0,
}

TARGET_PREDATOR_SPECIES = {"sus_scrofa", "vulpes_vulpes"}


def _parse_local_hour(ts_wall=None):
    """ISO-8601 UTC/yerel zaman damgasindan saat bilgisini cikarir."""
    if ts_wall:
        try:
            iso = ts_wall.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso)
            return dt.astimezone().hour
        except Exception:
            pass
    return datetime.now().hour


class RiskScorer:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.species_severity = dict(DEFAULT_SPECIES_SEVERITY)
        self.species_severity.update(cfg.get("species_severity", {}))
        self.deter_other_min_risk = float(cfg.get("deter_other_wildlife_min_risk", 65.0))
        self.notify_min_risk = float(cfg.get("notify_min_risk", 35.0))
        self.herd_threat_floor = float(cfg.get("herd_threat_min_score", 85.0))
        self.herd_threat_min_persistence = float(cfg.get("herd_threat_min_persistence", 0.50))
        self.herd_threat_min_evidence = float(cfg.get("herd_threat_min_evidence", 0.40))

    @staticmethod
    def _level(score):
        if score <= 0:
            return "NONE"
        if score < 35:
            return "LOW"
        if score < 60:
            return "MEDIUM"
        if score < 80:
            return "HIGH"
        return "CRITICAL"

    @staticmethod
    def _time_points(hour):
        if hour >= 20 or hour < 6:
            return 10.0, "night"
        if 6 <= hour < 8 or 18 <= hour < 20:
            return 5.0, "twilight"
        return 0.0, "day"

    def evaluate(self, decision_result, ts_wall=None, hour_override=None):
        """
        decision_result: TemporalAggregator.decide() ciktisi.
        Returns: {score, level, should_deter, should_notify, scenario, factors, summary}
        """
        decision = decision_result["decision"]
        qualifying = decision_result.get("qualifying_tracks", [])

        livestock = [q for q in qualifying if q["species"] == "livestock"]
        false_alarms = [q for q in qualifying if q["species"] == "false_alarm"]

        # Ayni fiziksel iz (track_id) uzerinde zaten daha guclu bir livestock veya
        # false_alarm kaniti varsa, ayni nesnenin zayif yaban hayvani salinimini ayir.
        best_non_wild = {}
        for q in livestock + false_alarms:
            tid = q["track_id"]
            if tid not in best_non_wild or q["score"] > best_non_wild[tid]:
                best_non_wild[tid] = q["score"]

        wildlife = [
            q for q in qualifying
            if q["species"] not in ("false_alarm", "livestock")
            and q["score"] > best_non_wild.get(q["track_id"], -1.0)
        ]

        # Suru icindeki tekil koyu keci salinimlari (dusuk kalicilik) ile gercek
        # bir yirtici/domuz izini ayirmak icin, ciftlik hayvani varken yalnizca
        # guclu ve ayri yaban izleri tehdit sayilir.
        livestock_tids = {q["track_id"] for q in livestock}
        if livestock:
            wildlife = [
                q for q in wildlife
                if q["track_id"] not in livestock_tids
                and float(q.get("persistence", 1.0)) >= self.herd_threat_min_persistence
                and float(q.get("score", 0.0)) >= self.herd_threat_min_evidence
            ]

        # 1) Hic nitelikli yaban hayvani yoksa risk 0
        if not wildlife:
            reason = "no_wildlife"
            if false_alarms:
                reason = "human_or_vehicle_present"
            elif livestock:
                reason = "livestock_only"
            return {
                "score": 0.0,
                "level": "NONE",
                "should_deter": False,
                "should_notify": False,
                "scenario": reason,
                "factors": {},
                "summary": "Tehdit yok",
            }

        # 2) En yuksek tehditli yaban hayvani izini sec
        primary = max(
            wildlife,
            key=lambda q: (self.species_severity.get(q["species"], 15.0), q["score"]),
        )
        species = primary["species"]

        # 5 bilesenli skor hesabi
        p_species = float(self.species_severity.get(species, 15.0))
        p_evidence = 25.0 * min(float(primary["score"]), 1.0)
        unique_wildlife_tracks = len({q["track_id"] for q in wildlife})
        p_group = 5.0 if unique_wildlife_tracks == 1 else (10.0 if unique_wildlife_tracks == 2 else 15.0)
        max_area = max(float(q.get("area_ratio", 0.0)) for q in wildlife)
        p_proximity = min(max_area / 0.25, 1.0) * 10.0

        hour = hour_override if hour_override is not None else _parse_local_hour(ts_wall)
        p_time, period = self._time_points(hour)

        raw_score = min(p_species + p_evidence + p_group + p_proximity + p_time, 100.0)

        # 3) Baglamsal senaryo ve aksiyon kurallari
        herd_under_threat = bool(livestock) and any(
            q["species"] in TARGET_PREDATOR_SPECIES for q in wildlife
        )

        if decision == "FALSE_ALARM_FILTERED":
            # Insan/arac mevcut: ses calinmaz, ancak hedef yaban hayvani da varsa
            # bilgi amacli bildirim gonderilebilir.
            score = round(raw_score, 1)
            scenario = "human_and_wildlife_co_present"
            should_deter = False
            should_notify = score >= self.notify_min_risk
            summary = f"Insan/arac mevcut ({species} tespit edildi, ses bastirildi)"
        elif herd_under_threat:
            # Suru + yirtici/domuz birlikte: ses bastirilir, risk CRITICAL, acil bildirim!
            score = round(max(raw_score, self.herd_threat_floor), 1)
            scenario = "herd_under_threat"
            should_deter = False
            should_notify = True
            summary = f"KRITIK: Suru yakininda {species} tespit edildi (ses bastirildi, acil bildirim)"
        elif decision == "LIVESTOCK_PROTECTED":
            score = round(raw_score, 1)
            scenario = "livestock_and_other_wildlife"
            should_deter = False
            should_notify = score >= self.notify_min_risk
            summary = f"Ciftlik hayvani korunuyor (yaninda {species})"
        else:
            # WILDLIFE_DETECTED
            score = round(raw_score, 1)
            if species in TARGET_PREDATOR_SPECIES:
                scenario = "target_wildlife_intrusion"
                should_deter = True
                should_notify = True
                summary = f"Hedef tur ihlali: {species} (risk {score}/100)"
            else:
                scenario = "other_wildlife_intrusion"
                should_deter = score >= self.deter_other_min_risk
                should_notify = score >= self.notify_min_risk
                summary = (
                    f"Diger yaban hayati (yuksek risk {score}/100 -> caydir + bildir)"
                    if should_deter
                    else (
                        f"Diger yaban hayati (risk {score}/100 -> yalnizca bildir)"
                        if should_notify
                        else f"Diger yaban hayati (dusuk risk {score}/100 -> kayit)"
                    )
                )

        return {
            "score": score,
            "level": self._level(score),
            "should_deter": should_deter,
            "should_notify": should_notify,
            "scenario": scenario,
            "factors": {
                "species_pts": round(p_species, 1),
                "evidence_pts": round(p_evidence, 1),
                "group_pts": round(p_group, 1),
                "wildlife_track_count": unique_wildlife_tracks,
                "proximity_pts": round(p_proximity, 1),
                "max_area_ratio": round(max_area, 4),
                "time_pts": round(p_time, 1),
                "time_period": period,
                "herd_under_threat": herd_under_threat,
            },
            "summary": summary,
        }
