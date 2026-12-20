"""
Coklu Calisma Zamani ve Nicemleme Kiyaslama Betigi (Benchmark).

Her varyanti izole bir alt surecte (subprocess) olcer; boylece baslatma suresi
ve tepe RAM (RSS MB) degerleri birbirini etkilemeden temiz olculur.

Olculen varyantlar:
  - ONNX Runtime FP32 (varsayilan / 4-thread RPi5 benzeri)
  - ONNX Runtime FP16 (varsayilan / 4-thread RPi5 benzeri)
  - ONNX Runtime INT8 (dinamik nicemleme)
  - PyTorch / Ultralytics FP32 (eski calisma zamani referansi — kuruluysa)
  - NCNN (kuruluysa)

Ciktilar:
  - docs/benchmark_results.csv
  - docs/benchmark_chart.png

Kullanim:
  venv/bin/python scripts/benchmark_runtimes.py
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WORKER_CODE = r"""
import json, os, sys, time
import cv2, numpy as np, psutil

sys.path.insert(0, "scripts")
spec = json.loads(sys.argv[1])
kind = spec["kind"]
path = spec["path"]
threads = spec.get("threads")
runs = spec.get("runs", 20)
warmup = spec.get("warmup", 3)

proc = psutil.Process(os.getpid())
t_start = time.perf_counter()

if kind == "onnx":
    import onnxruntime as ort
    from onnx_detector import OnnxYoloDetector
    det = OnnxYoloDetector(path, conf_threshold=0.35, input_size=640)
    if threads:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        det.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    infer_fn = lambda im: det.detect(im)
elif kind == "pytorch":
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics_bench")
    from ultralytics import YOLO
    model = YOLO(path)
    def infer_fn(im):
        r = model.predict(im, imgsz=640, conf=0.35, verbose=False)[0]
        return [{"label": model.names[int(b.cls[0])], "conf": float(b.conf[0])} for b in r.boxes]
else:
    raise ValueError(f"Desteklenmeyen kind: {kind}")

load_s = time.perf_counter() - t_start

def fit(im):
    h, w = im.shape[:2]
    if w > 640 or h > 480:
        s = min(640 / w, 480 / h)
        return cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_LINEAR)
    return im

wb = fit(cv2.imread("data/wild_boar.jpg"))
fx = fit(cv2.imread("data/fox.jpg"))
tf = fit(cv2.imread("data/test_frame.jpg"))
cap = cv2.VideoCapture("data/test_videos/13116513_3840_2160_32fps.mp4")
_, gf = cap.read()
cap.release()
gt = fit(gf)

for _ in range(warmup):
    infer_fn(gt)

times = []
for _ in range(runs):
    t0 = time.perf_counter()
    infer_fn(gt)
    times.append((time.perf_counter() - t0) * 1000.0)

rss_mb = proc.memory_info().rss / (1024 * 1024)

def top_str(dets):
    if not dets:
        return "yok"
    best = max(dets, key=lambda d: d["conf"])
    return f"{best['label']} ({best['conf']:.2f})"

out = {
    "name": spec["name"],
    "size_mb": round(os.path.getsize(path) / 1e6, 2),
    "load_s": round(load_s, 2),
    "mean_ms": round(float(np.mean(times)), 2),
    "p95_ms": round(float(np.percentile(times, 95)), 2),
    "fps": round(1000.0 / max(float(np.mean(times)), 1e-6), 2),
    "rss_mb": round(rss_mb, 1),
    "wild_boar": top_str(infer_fn(wb)),
    "fox": top_str(infer_fn(fx)),
    "bg_fp": len(infer_fn(tf)),
    "goat": top_str(infer_fn(gt)),
}
print("BENCH_JSON:" + json.dumps(out, ensure_ascii=False))
"""


def run_one(spec):
    res = subprocess.run(
        [sys.executable, "-c", WORKER_CODE, json.dumps(spec)],
        capture_output=True, text=True, timeout=180,
    )
    if res.returncode != 0:
        print(f"[ATLANDI] {spec['name']}: {res.stderr.strip().splitlines()[-1] if res.stderr else 'hata'}")
        return None
    for line in res.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:"):])
    return None


def make_chart(rows, out_path):
    labels = [r["name"] for r in rows]
    sizes = [r["size_mb"] for r in rows]
    latencies = [r["mean_ms"] for r in rows]
    rams = [r["rss_mb"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=200)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], sizes, "Model Boyutu (MB)", "MB", "#4b5563"),
        (axes[1], latencies, "Ortalama Çıkarım Gecikmesi (ms/kare)", "ms", "#1f2937"),
        (axes[2], rams, "Bellek Kullanımı (RSS MB)", "MB", "#6b7280"),
    ]
    y_pos = np.arange(len(labels))
    for ax, vals, title, unit, color in panels:
        bars = ax.barh(y_pos, vals, color=color, height=0.58, edgecolor="#111827", linewidth=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(labels), fontsize=9.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel(unit, fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        max_v = max(vals) if vals else 1.0
        ax.set_xlim(0, max_v * 1.24)
        for bar, v in zip(bars, vals):
            ax.text(v + max_v * 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}", va="center", ha="left", fontsize=8.8, color="#111827")

    fig.suptitle(
        "4 Sınıflı YOLOv8n Çalışma Zamanı ve Nicemleme Karşılaştırması (640×640, x86 CPU)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--csv-out", default="docs/benchmark_results.csv")
    ap.add_argument("--chart-out", default="docs/benchmark_chart.png")
    args = ap.parse_args()

    specs = [
        {"name": "ONNX FP32",             "kind": "onnx",    "path": "models/hayvan_4sinif_fp32.onnx", "runs": args.runs},
        {"name": "ONNX FP32 (4-Thread)",  "kind": "onnx",    "path": "models/hayvan_4sinif_fp32.onnx", "threads": 4, "runs": args.runs},
        {"name": "ONNX FP16",             "kind": "onnx",    "path": "models/hayvan_4sinif_fp16.onnx", "runs": args.runs},
        {"name": "ONNX FP16 (4-Thread)",  "kind": "onnx",    "path": "models/hayvan_4sinif_fp16.onnx", "threads": 4, "runs": args.runs},
        {"name": "ONNX INT8 (Dinamik)",   "kind": "onnx",    "path": "models/hayvan_4sinif_int8.onnx", "runs": args.runs},
        {"name": "PyTorch FP32 (Eski)",   "kind": "pytorch", "path": "models/hayvan_4sinif_best.pt",   "runs": args.runs},
    ]

    rows = []
    for sp in specs:
        if not os.path.isfile(sp["path"]):
            continue
        r = run_one(sp)
        if r:
            rows.append(r)

    print(f"\n{'VARYANT':<23} {'BOYUT':>7} {'ACILIS':>7} {'ORT ms':>8} {'P95 ms':>8} {'FPS':>6} {'RAM MB':>8}  {'BG_FP':>5}")
    print("-" * 82)
    for r in rows:
        print(f"{r['name']:<23} {r['size_mb']:>6.2f}M {r['load_s']:>6.2f}s "
              f"{r['mean_ms']:>8.1f} {r['p95_ms']:>8.1f} {r['fps']:>6.2f} {r['rss_mb']:>8.1f}  {r['bg_fp']:>5}")

    if rows:
        os.makedirs(os.path.dirname(args.csv_out), exist_ok=True)
        with open(args.csv_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        make_chart(rows, args.chart_out)
        print(f"\n[TAMAM] CSV: {args.csv_out} | Grafik: {args.chart_out}")


if __name__ == "__main__":
    main()
