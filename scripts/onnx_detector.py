"""
Torch'suz YOLOv8 ONNX cikarim sarmalayicisi.

Ultralytics paketi PyTorch'u zorunlu bagimlilik olarak getirir; PyTorch bir
Raspberry Pi 5 uzerinde kurulum boyutu, yukleme suresi ve bellek basincindan
dolayi calisma zamaninda tasinamaz. Bu modul yalnizca
numpy + opencv + onnxruntime kullanir. PyTorch sadece egitim ve disa aktarma
(offline) asamasinda gereklidir.

Desteklenen cikti bicimi: YOLOv8 detect -> (1, 4 + nc, 8400)
"""
import ast
import cv2
import numpy as np
import onnxruntime as ort


class OnnxYoloDetector:
    def __init__(self, model_path, conf_threshold=0.35, iou_threshold=0.45,
                 input_size=640, providers=None):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, opts, providers=providers or ["CPUExecutionProvider"])

        self.input_name = self.session.get_inputs()[0].name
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
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
        return blob[None], s, (left, top)

    # ---------- inference ----------
    def detect(self, img):
        """Returns a list of dicts: {cls_id, label, conf, xyxy}, in original image coords."""
        blob, scale, (pad_x, pad_y) = self._letterbox(img)
        raw = self.session.run(None, {self.input_name: blob})[0]

        pred = np.squeeze(raw, axis=0).T                         # (8400, 4+nc)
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

        # cv2.dnn.NMSBoxes: torch gerektirmeyen NMS uygulamasi
        rects = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        idx = cv2.dnn.NMSBoxes(rects, confs.astype(float).tolist(),
                               self.conf_threshold, self.iou_threshold)
        if len(idx) == 0:
            return []
        idx = np.array(idx).flatten()

        return [{
            "cls_id": int(cls_ids[i]),
            "label": self.names.get(int(cls_ids[i]), str(int(cls_ids[i]))),
            "conf": float(confs[i]),
            "xyxy": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
        } for i in idx]
