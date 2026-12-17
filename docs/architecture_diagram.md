# Büyük Resim Sistem Mimari Blok Diyagramı

Otonom Vahşi Hayvan Algılama ve Uyarlanabilir Akustik Caydırma Sistemi (Edge AI, Raspberry Pi 5 hedefli).

Vektör sürüm (Word / LaTeX / PowerPoint sunumu için): [architecture_diagram.svg](file:///home/melike-ctn/bitirme_projesi/docs/architecture_diagram.svg)

```mermaid
flowchart TB
    CFG[("Tek Yapilandirma Kaynagi<br/>config/system.json + .env")]

    subgraph EDGE["1. C++17 Kenar Cekirdegi (caydirma_core)"]
        direction LR
        SRC["Surekli Kamera / Video<br/>V4L2 /dev/video0 veya MP4<br/>Oran-korumali 640x360"]
        SKIP["Kare Ornekleme<br/>1 / N kare atlama<br/>(Opsiyonel CLAHE: Kapali)"]
        RING["Zaman Damgali Halka Tampon<br/>RAM tmpfs (/dev/shm)<br/>48 yuva | mono_ms + ISO-8601"]
        WIN["Kayan Pencere Paketleyici<br/>size=12, stride=6"]
        SRC --> SKIP --> RING --> WIN
    end

    IPC["UNIX Domain Socket IPC<br/>/tmp/edge_ai.sock<br/>4B big-endian uzunluk onekli JSON"]

    subgraph PY["2. PyTorch'suz Python Cikarim ve Karar Servisi (acoustic_daemon.py)"]
        direction TB
        CACHE["Kayan Pencere Onbellegi<br/>(seq, ts_mono_ms) -> ~2x hizlanma"]

        subgraph DET["Cift ONNX Runtime Cikarimi (FP32 / FP16 / INT8)"]
            direction LR
            M1["Ozel 4-Sinifli YOLOv8n<br/>Sus scrofa | Vulpes vulpes<br/>Diger Yaban | Ciftlik Hayvani<br/>+ Secici ROI Dogrulama"]
            M2["COCO YOLOv8n<br/>Insan / Arac Guvenlik Filtresi<br/>(person, car, truck, bus...)"]
        end

        TEMP["Zamansal Karar Katmani (YOLO Mudahaleleri)<br/>Kaynak-bazli IoU Iz Eslestirme (Tracklet)<br/>Skor = ort_guven x kalicilik | min_hits=4<br/>Oncelik: Insan/Arac > Ciftlik > Yaban Hayati"]

        RISK["Tehdit / Risk Skorlama Katmani (0-100)<br/>Tur (40) + Kanit (25) + Grup (15)<br/>+ Yakinlik (10) + Gece/Saat (10)<br/>Ozel Kural: Suru Tehdit Altinda -> CRITICAL"]

        CACHE --> DET --> TEMP --> RISK
    end

    subgraph ACT["3. Uyarlanabilir Aksiyon ve Cikti Katmani"]
        direction LR
        ACOUSTIC["Akustik Caydirma Denetleyicisi<br/>Aliskanlik karsiti dizilim<br/>Tekrarsiz + En az calinan + 10s cooldown<br/>(Insan/Ciftlik varsa BASTIRILIR)"]
        NOTIFY["Asenkron Bildirim Modulu<br/>WhatsApp Cloud / Telegram Bot<br/>+ Yerel data/alerts.jsonl<br/>Fotograf + Risk Skoru + Zaman"]
        VIS["Gorsel Cikti / Canli Demo HUD<br/>data/detection_result.jpg<br/>scripts/live_demo.py"]
    end

    CFG -.-> EDGE
    CFG -.-> PY
    WIN --> IPC --> CACHE
    RISK -->|"should_deter=True"| ACOUSTIC
    RISK -->|"should_notify=True"| NOTIFY
    RISK --> VIS
```

## Katman Özeti (Rapor Tablosu)

| Katman | Teknoloji / Dosya | Temel Sorumluluk |
|---|---|---|
| **Yakalama & Tampon** | C++17, OpenCV, V4L2 (`src/main.cpp`, `include/*.hpp`) | Sürekli akış, 1/N kare örnekleme, RAM `tmpfs` halka tampon, monotonik + duvar saati damgalama |
| **IPC İletişimi** | UNIX Domain Socket (`include/ipc_client.hpp`) | 4 bayt uzunluk önekli çerçeveleme, bağlantı ve okuma zaman aşımı |
| **ONNX Çıkarım & ROI** | ONNX Runtime, OpenCV (`scripts/onnx_detector.py`) | PyTorch'suz 4 sınıflı + COCO çıkarım, FP16 desteği, sınıf-bazlı NMS, Seçici ROI Doğrulama (`4/7 → 7/7`) |
| **Zamansal Karar** | Python (`scripts/temporal_decision.py`) | Pencere boyunca iz (`Tracklet`) birikimi, çoklu-model iz birleştirme, güvenlik/çiftlik bastırma hiyerarşisi |
| **Tehdit / Risk Skorlama** | Python (`scripts/risk_scorer.py`) | 5 bileşenli açıklanabilir 0–100 risk skoru, `other_wildlife` eşiği ve `herd_under_threat` kritik uyarısı |
| **Akustik & Bildirim** | `pygame`, `urllib` (`scripts/acoustic_daemon.py`, `scripts/notifier.py`) | Alışkanlık karşıtı ses havuzu + asenkron WhatsApp/Telegram fotoğraf bildirimi + `alerts.jsonl` günlüğü |
