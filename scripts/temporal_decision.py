"""
Zamansal Karar Katmani -- standart YOLO hattina yapilan mudahale.

Standart YOLO hatti:   on-isleme -> omurga -> boyun -> bas -> NMS -> kutular
                       ve karar tek bir t aninda verilir.

Bu modul NMS ile uygulama katmani ARASINA yerlesir. Kareler arasi uzamsal
iliskilendirme (IoU tabanli aclikli eslestirme, Kalman'siz SORT turevi) ile
izler olusturur ve tur karari her kare icin degil, her IZ icin, pencere
boyunca biriktirilen kanit uzerinden verilir.

Gerekcesi olcumle sabittir: tek kare guveni bu modelde ayirt edici degildir
(gercek yaban domuzu 0.63; tilki goruntusu 0.92; insan+otobus sahnesi 0.74).
Tek kareden alinan hicbir esik bu uc degeri ayiramaz. Zaman icinde biriken
kanit ayirir: hatali pozitifler tutarsizdir, gercek pozitifler sureklidir.
"""
from collections import defaultdict

FALSE_ALARM_LABELS = {
    "person", "bicycle", "car", "motorcycle", "bus", "train", "truck",
    "traffic light", "stop sign",
}

# COCO'da yaban domuzu/tilki sinifi yoktur. Sus scrofa icin ozel egitilmis
# model kullanilir. Tilki icin HENUZ egitilmis model YOKTUR; COCO'nun
# kopek/kedi siniflari gecici vekil olarak kullanilir ve ciktida acikca
# "provisional_proxy" olarak isaretlenir.
VULPES_PROXY_LABELS = {"dog", "cat"}

# Ciftlik hayvani koruma kategorisi.
# Gerekce: elimizdeki tek test videosu bir KECI SURUSU icerir ve ozel egitilmis
# Sus scrofa modeli bu keciler uzerinde 0.93'e varan guvenle, her karede
# tutarli sekilde atesliyor. Tutarli hatali pozitifler zamansal birikimle
# ELENMEZ -- 5 pencerenin 5'i de WILDLIFE_DETECTED verdi. Tarimsal bir
# caydirma sisteminin ciftcinin kendi surusune yirtici sesi calmasi kabul
# edilemez; bu nedenle ciftlik hayvani kaniti caydirmayi bastirir.
#
# SINIRLILIK: COCO'da yaban domuzu sinifi yoktur ve gercek bir domuz
# goruntusunde COCO 'bear' dondurmektedir ('sheep'/'cow' degil), bu kural bu
# ayrima dayanir. Tek videoyla dogrulanmistir; iki sinifli model yeniden
# egitildikten sonra yeniden degerlendirilmelidir.
LIVESTOCK_LABELS = {"sheep", "cow", "horse"}


# Ozel egitilmis model sinif adlarini ic tur anahtarlarina esler.
# Mevcut tek sinifli (Sus scrofa) ve yeni 4 sinifli modelin ikisini de destekler.
CUSTOM_LABEL_MAP = {
    "sus scrofa": "sus_scrofa",
    "sus_scrofa": "sus_scrofa",
    "wild-boar": "sus_scrofa",
    "vulpes vulpes": "vulpes_vulpes",
    "vulpes_vulpes": "vulpes_vulpes",
    "fox": "vulpes_vulpes",
    "diger yaban hayati": "other_wildlife",
    "other_wildlife": "other_wildlife",
    "ciftlik hayvani": "livestock",
    "livestock": "livestock",
}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class Tracklet:
    """Pencere boyunca tek bir uzamsal hedefin biriken kaniti."""

    _next_id = 0

    def __init__(self, det, source, seq, ts_mono_ms, frame_area=None):
        Tracklet._next_id += 1
        self.id = Tracklet._next_id
        self.xyxy = det["xyxy"]
        self.hits = 0
        self.misses = 0
        self.first_seq = seq
        self.last_seq = seq
        self.first_ts = ts_mono_ms
        self.last_ts = ts_mono_ms
        self.max_area_ratio = 0.0
        # kaynak modele gore ayrilmis kanit
        self.custom_confs = defaultdict(list)
        self.coco_confs = defaultdict(list)
        self.observe(det, source, seq, ts_mono_ms, frame_area=frame_area)

    def observe(self, det, source, seq, ts_mono_ms, frame_area=None):
        # Ayni karede ozel model kutusu varsa COCO kutusuyla ezilmesin.
        if source != "coco" or self.last_seq != seq:
            self.xyxy = det["xyxy"]
        if frame_area and frame_area > 0:
            x1, y1, x2, y2 = det["xyxy"]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            self.max_area_ratio = max(self.max_area_ratio, min(area / frame_area, 1.0))
        self.last_seq = seq
        self.last_ts = ts_mono_ms
        self.misses = 0
        if source != "coco":
            key = CUSTOM_LABEL_MAP.get(det["label"].strip().lower(), "sus_scrofa")
            self.custom_confs[key].append(det["conf"])
        else:
            self.coco_confs[det["label"]].append(det["conf"])

    def mark_seen(self):
        self.hits += 1

    @staticmethod
    def _mean(v):
        return sum(v) / len(v) if v else 0.0

    def duration_ms(self):
        return self.last_ts - self.first_ts

    def evidence(self, window_frames, use_coco_fox_proxy=True, use_coco_livestock=True):
        """Tur bazinda biriken kanit skoru: ortalama guven x kalicilik orani."""
        out = {}

        # 1) Ozel egitilmis modelden gelen yerel sinif kanitlari
        for species, confs in self.custom_confs.items():
            if not confs:
                continue
            persistence = min(len(confs) / window_frames, 1.0)
            entry = {
                "mean_conf": self._mean(confs),
                "peak_conf": max(confs),
                "frames_present": len(confs),
                "persistence": persistence,
                "score": self._mean(confs) * persistence,
                "source": f"custom_model:{species}",
            }
            if species == "livestock":
                entry["labels"] = ["livestock"]
            out[species] = entry

        # 2) Gecici COCO tilki vekili (yalnizca yerel tilki kaniti yoksa)
        if use_coco_fox_proxy and "vulpes_vulpes" not in out:
            fox_confs = [c for lbl in VULPES_PROXY_LABELS for c in self.coco_confs.get(lbl, [])]
            if fox_confs:
                persistence = min(len(fox_confs) / window_frames, 1.0)
                out["vulpes_vulpes"] = {
                    "mean_conf": self._mean(fox_confs),
                    "peak_conf": max(fox_confs),
                    "frames_present": len(fox_confs),
                    "persistence": persistence,
                    "score": self._mean(fox_confs) * persistence,
                    "source": "coco_proxy:dog/cat (provisional - no trained fox model)",
                }

        # 3) COCO ciftlik hayvani korumasi (yerel ciftlik sinifi yoksa)
        if use_coco_livestock and "livestock" not in out:
            ls_confs = [c for lbl in LIVESTOCK_LABELS for c in self.coco_confs.get(lbl, [])]
            if ls_confs:
                persistence = min(len(ls_confs) / window_frames, 1.0)
                labels = sorted({lbl for lbl in LIVESTOCK_LABELS if self.coco_confs.get(lbl)})
                out["livestock"] = {
                    "mean_conf": self._mean(ls_confs),
                    "peak_conf": max(ls_confs),
                    "frames_present": len(ls_confs),
                    "persistence": persistence,
                    "score": self._mean(ls_confs) * persistence,
                    "labels": labels,
                    "source": "coco:" + ",".join(labels),
                }

        # 4) COCO insan/arac yanlis alarm filtresi
        fa_confs = [c for lbl in FALSE_ALARM_LABELS for c in self.coco_confs.get(lbl, [])]
        if fa_confs:
            persistence = min(len(fa_confs) / window_frames, 1.0)
            labels = sorted({lbl for lbl in FALSE_ALARM_LABELS if self.coco_confs.get(lbl)})
            out["false_alarm"] = {
                "mean_conf": self._mean(fa_confs),
                "peak_conf": max(fa_confs),
                "frames_present": len(fa_confs),
                "persistence": persistence,
                "score": self._mean(fa_confs) * persistence,
                "labels": labels,
                "source": "coco:" + ",".join(labels),
            }
        return out


class TemporalAggregator:
    """Bir analiz penceresi boyunca izleri olusturur ve tek bir karar uretir."""

    def __init__(self, iou_threshold=0.3, max_frames_missing=3,
                 min_hits=4, min_mean_confidence=0.55,
                 use_coco_fox_proxy=True, use_coco_livestock=True):
        self.iou_threshold = iou_threshold
        self.max_frames_missing = max_frames_missing
        self.min_hits = min_hits
        self.min_mean_confidence = min_mean_confidence
        self.use_coco_fox_proxy = use_coco_fox_proxy
        self.use_coco_livestock = use_coco_livestock
        self.tracks = []
        self.frames_processed = 0

    def update(self, detections, seq, ts_mono_ms, frame_shape=None):
        """detections: [(det, source)] -- iki modelin ayni karedeki ciktilari.

        Kaynak bazli (per-source) IoU eslestirmesi kullanilir: ayni fiziksel nesneyi
        goren ozel model ve COCO kutulari ayri Tracklet'lere bolunmek yerine tek
        bir Tracklet icinde birlesir; ayni kaynak icinde bir iz kare basina en fazla
        bir kez guncellenir.
        """
        self.frames_processed += 1
        matched_tracks = set()
        frame_area = (frame_shape[0] * frame_shape[1]) if frame_shape else None

        # Kaynaklari grupla (once ozel model, sonra coco)
        by_source = defaultdict(list)
        for det, source in detections:
            by_source[source].append(det)
        source_order = [s for s in by_source if s != "coco"]
        if "coco" in by_source:
            source_order.append("coco")

        for source in source_order:
            src_dets = by_source[source]
            pairs = []
            for di, det in enumerate(src_dets):
                for ti, trk in enumerate(self.tracks):
                    score = iou(det["xyxy"], trk.xyxy)
                    if score >= self.iou_threshold:
                        pairs.append((score, di, ti))
            pairs.sort(reverse=True)

            used_det, used_trk_src = set(), set()
            for score, di, ti in pairs:
                if di in used_det or ti in used_trk_src:
                    continue
                self.tracks[ti].observe(
                    src_dets[di], source, seq, ts_mono_ms, frame_area=frame_area
                )
                used_det.add(di)
                used_trk_src.add(ti)
                matched_tracks.add(ti)

            for di, det in enumerate(src_dets):
                if di not in used_det:
                    self.tracks.append(
                        Tracklet(det, source, seq, ts_mono_ms, frame_area=frame_area)
                    )
                    matched_tracks.add(len(self.tracks) - 1)

        for ti, trk in enumerate(self.tracks):
            if ti in matched_tracks:
                trk.mark_seen()
            else:
                trk.misses += 1

        self.tracks = [t for t in self.tracks if t.misses <= self.max_frames_missing]

    def decide(self):
        """Pencere sonunda tek karar. Tur karari iz duzeyinde verilir."""
        n = max(self.frames_processed, 1)
        qualifying, rejected = [], []

        for trk in self.tracks:
            ev = trk.evidence(
                n,
                use_coco_fox_proxy=self.use_coco_fox_proxy,
                use_coco_livestock=self.use_coco_livestock,
            )
            for species, e in ev.items():
                record = {
                    "track_id": trk.id,
                    "species": species,
                    "frames_present": e["frames_present"],
                    "track_hits": trk.hits,
                    "mean_conf": round(e["mean_conf"], 3),
                    "peak_conf": round(e["peak_conf"], 3),
                    "persistence": round(e["persistence"], 3),
                    "score": round(e["score"], 3),
                    "duration_ms": round(trk.duration_ms(), 1),
                    "area_ratio": round(trk.max_area_ratio, 4),
                    "source": e["source"],
                }
                if species in ("false_alarm", "livestock"):
                    record["labels"] = e["labels"]
                # Zamansal nitelik kosulu: hem kalicilik hem guven gerekir.
                if e["frames_present"] >= self.min_hits and e["mean_conf"] >= self.min_mean_confidence:
                    qualifying.append(record)
                else:
                    rejected.append(dict(record, rejected_because=(
                        "too_few_frames" if e["frames_present"] < self.min_hits
                        else "mean_confidence_below_threshold")))

        qualifying.sort(key=lambda r: r["score"], reverse=True)

        # Bastirma oncelikleri: insan/arac > ciftlik hayvani > yabani tur.
        false_alarms = [q for q in qualifying if q["species"] == "false_alarm"]
        livestock = [q for q in qualifying if q["species"] == "livestock"]
        species_hits = [q for q in qualifying
                        if q["species"] not in ("false_alarm", "livestock")]

        if false_alarms:
            decision, winner = "FALSE_ALARM_FILTERED", false_alarms[0]
        elif livestock:
            decision, winner = "LIVESTOCK_PROTECTED", livestock[0]
        elif species_hits:
            decision, winner = "WILDLIFE_DETECTED", species_hits[0]
        else:
            decision, winner = "NO_QUALIFYING_TARGET", None

        return {
            "decision": decision,
            "species": winner["species"] if winner and decision == "WILDLIFE_DETECTED" else None,
            "winning_track": winner,
            "qualifying_tracks": qualifying,
            "rejected_tracks": rejected,
            "frames_in_window": n,
            "active_tracks": len(self.tracks),
            "criteria": {
                "min_frames_present": self.min_hits,
                "min_mean_confidence": self.min_mean_confidence,
                "iou_match_threshold": self.iou_threshold,
            },
        }
