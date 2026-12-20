"""
Torch'suz YOLOv8 ONNX cikarim sarmalayicisi.

Ultralytics paketi PyTorch'u zorunlu bagimlilik olarak getirir; PyTorch bir
Raspberry Pi 5 uzerinde kurulum boyutu, yukleme suresi ve bellek basincindan
dolayi calisma zamaninda tasinamaz. Bu modul yalnizca
numpy + opencv + onnxruntime kullanir. PyTorch sadece egitim ve disa aktarma
(offline) asamasinda gereklidir.

Ek katman -- Secici ROI Dogrulama (Adaptive Coarse-to-Fine Refinement):
Kalabalik veya kucuk olcekli sahnelerde (orn. inek/keci merasinin yaninda
yaban domuzu/tilki/tavsan) tek gecisli 640x640 cikarimda kutu konumu dogru
bulunsa bile cevre baglami (context bias) siniflandirmayi bozabilir.
Guveni belirsiz (conf < conf_trigger) tespitler kucuk bir kenar payiyla
kirpilarak ayni ONNX modelinde yeniden siniflandirilir; bos veya yuksek
guvenli karelerde sifir ek maliyet uretir.

Desteklenen cikti bicimi: YOLOv8 detect -> (1, 4 + nc, 8400)
"""
import ast
import os
import cv2
import numpy as np
import onnxruntime as ort


def _box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class OnnxYoloDetector:
    def __init__(self, model_path, conf_threshold=0.35, iou_threshold=0.45,
                 input_size=640, providers=None, cross_class_iou=0.70,
                 roi_refinement=None):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.cross_class_iou = cross_class_iou
        self.roi_refinement = dict(roi_refinement or {})

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = min(os.cpu_count() or 4, 4)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, opts, providers=providers or ["CPUExecutionProvider"])

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta.get("names", "{}"))
        self.provider = self.session.get_providers()[0]

    # ---------- preprocessing ----------
    def _letterbox(self, img):
        """Resize preserving aspect ratio, pad to a square input. Returns (blob, scale, pad)."""
        h, w = img.shape[:2]
        s = min(self.input_size / h, self.input_size / w)
        nh, nw = int(round(h * s)), int(round(w * s))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        top, left = (self.input_size - nh) // 2, (self.input_size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized

        blob = canvas[:, :, ::-1].transpose(2, 0, 1)             # BGR->RGB, HWC->CHW
        blob = (np.ascontiguousarray(blob, dtype=np.float32) / 255.0).astype(
            self.input_dtype, copy=False
        )
        return blob[None], s, (left, top)

    # ---------- single-pass inference ----------
    def _detect_raw(self, img):
        """Single forward pass + class-wise NMS. Returns list of detection dicts."""
        blob, scale, (pad_x, pad_y) = self._letterbox(img)
        raw = self.session.run(None, {self.input_name: blob})[0]

        pred = np.squeeze(raw, axis=0).T.astype(np.float32, copy=False)  # (8400, 4+nc)
        if pred.size == 0:
            return []

        scores_all = pred[:, 4:]
        cls_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(scores_all.shape[0]), cls_ids]

        keep = confs >= self.conf_threshold
        if not np.any(keep):
            return []
        pred, cls_ids, confs = pred[keep], cls_ids[keep], confs[keep]

        # cxcywh (letterboxed px) -> xyxy (original image px)
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        x2 = (cx + bw / 2 - pad_x) / scale
        y2 = (cy + bh / 2 - pad_y) / scale

        h, w = img.shape[:2]
        x1, x2 = np.clip(x1, 0, w), np.clip(x2, 0, w)
        y1, y2 = np.clip(y1, 0, h), np.clip(y2, 0, h)

        # cv2.dnn.NMSBoxesBatched: sinif bazli, torch gerektirmeyen NMS uygulamasi
        rects = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        scores_list = confs.astype(float).tolist()
        class_list = cls_ids.astype(int).tolist()
        if hasattr(cv2.dnn, "NMSBoxesBatched"):
            idx = cv2.dnn.NMSBoxesBatched(
                rects, scores_list, class_list,
                self.conf_threshold, self.iou_threshold,
            )
        else:
            idx = cv2.dnn.NMSBoxes(
                rects, scores_list, self.conf_threshold, self.iou_threshold,
            )
        if len(idx) == 0:
            return []
        idx = np.array(idx).flatten()

        return [{
            "cls_id": int(cls_ids[i]),
            "label": self.names.get(int(cls_ids[i]), str(int(cls_ids[i]))),
            "conf": float(confs[i]),
            "xyxy": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
        } for i in idx]

    @staticmethod
    def _dedupe_cross_class(dets, iou_thr):
        """Ayni fiziksel nesne uzerine binen cift-sinif kutularini (IoU >= iou_thr) tekillestirir."""
        if not iou_thr or len(dets) <= 1:
            return dets
        ordered = sorted(dets, key=lambda d: d["conf"], reverse=True)
        kept = []
        for cand in ordered:
            if all(_box_iou(cand["xyxy"], k["xyxy"]) < iou_thr for k in kept):
                kept.append(cand)
        return kept

    def _refine_rois(self, img, dets):
        """Secici iki asamali ROI dogrulama: belirsiz tespitleri odaklanmis kirpma uzerinde dogrular."""
        cfg = self.roi_refinement
        if not cfg.get("enabled", False) or not dets:
            return dets

        conf_trigger = float(cfg.get("conf_trigger", 0.85))
        pad_ratio = float(cfg.get("pad_ratio", 0.20))
        min_box_px = float(cfg.get("min_box_px", 16))
        max_area_ratio = float(cfg.get("max_area_ratio", 0.75))
        match_iou = float(cfg.get("match_iou", 0.40))
        max_crops = int(cfg.get("max_crops", 6))

        h, w = img.shape[:2]
        frame_area = max(float(w * h), 1.0)

        candidates = []
        for idx, d in enumerate(dets):
            if d["conf"] >= conf_trigger:
                continue
            x1, y1, x2, y2 = d["xyxy"]
            bw, bh = x2 - x1, y2 - y1
            if bw < min_box_px or bh < min_box_px:
                continue
            if (bw * bh) / frame_area > max_area_ratio:
                continue
            candidates.append(idx)

        # En belirsiz kutulari oncele ve ust sinirla (RPi 5 gecikme butcesi)
        candidates.sort(key=lambda i: dets[i]["conf"])
        for idx in candidates[:max_crops]:
            d = dets[idx]
            x1, y1, x2, y2 = d["xyxy"]
            bw, bh = x2 - x1, y2 - y1
            pad_x = max(16, int(round(bw * pad_ratio)))
            pad_y = max(16, int(round(bh * pad_ratio)))
            cx1, cy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
            cx2, cy2 = min(w, int(x2) + pad_x), min(h, int(y2) + pad_y)
            if cx2 <= cx1 or cy2 <= cy1:
                continue

            crop = img[cy1:cy2, cx1:cx2]
            crop_dets = self._dedupe_cross_class(
                self._detect_raw(crop), self.cross_class_iou
            )
            target_local = [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]
            matches = [
                cd for cd in crop_dets
                if _box_iou(cd["xyxy"], target_local) >= match_iou
            ]
            if not matches:
                continue
            best = max(matches, key=lambda c: c["conf"])
            if best["conf"] >= d["conf"]:
                d["cls_id"] = best["cls_id"]
                d["label"] = best["label"]
                d["conf"] = best["conf"]
                d["refined"] = True

        return dets

    # ---------- public inference ----------
    def detect(self, img):
        """Returns a list of dicts: {cls_id, label, conf, xyxy[, refined]}, in original image coords."""
        dets = self._detect_raw(img)
        dets = self._dedupe_cross_class(dets, self.cross_class_iou)
        dets = self._refine_rois(img, dets)
        return dets
