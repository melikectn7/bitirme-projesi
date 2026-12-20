# Sistem Mimari Blok Diyagramı

Otonom Vahşi Hayvan Algılama ve Uyarlanabilir Akustik Caydırma Sistemi (Edge AI, Raspberry Pi 5 hedefli).

Sade vektör sürüm (Word / LaTeX / PowerPoint sunumu için): [architecture_diagram.svg](file:///home/melike-ctn/bitirme_projesi/docs/architecture_diagram.svg)

```mermaid
flowchart TB
    CFG[("Merkezi Yapılandırma<br/>config/system.json · .env")]

    subgraph EDGE["1. C++17 Kenar Yakalama Çekirdeği (caydirma_core)"]
        direction LR
        SRC["Sürekli Kamera / Video<br/>V4L2 veya MP4 · 640×360"]
        SKIP["Kare Örnekleme<br/>Her 4 karede 1 (1/N)"]
        RING["Halka Tampon (RAM)<br/>tmpfs · 48 zaman damgalı kare"]
        WIN["Kayan Pencere<br/>12 kare · 6 adım"]
        SRC --> SKIP --> RING --> WIN
    end

    IPC["UNIX Domain Socket IPC (/tmp/edge_ai.sock)<br/>4B uzunluk önekli JSON"]

    subgraph PY["2. PyTorch'suz Python Çıkarım, Karar ve Risk Servisi (acoustic_daemon.py)"]
        direction TB
        CACHE["Kayan Pencere Önbelleği<br/>Örtüşen 6/12 kare (~2× hızlanma)"]

        subgraph DET["Çift ONNX Runtime Çıkarımı (FP32 / FP16 / INT8)"]
            direction LR
            M1["Özel 4 Sınıflı YOLOv8n<br/>Yaban Domuzu · Kızıl Tilki<br/>Diğer Yaban · Çiftlik Hayvanı<br/>+ Seçici ROI Doğrulama (4/7 → 7/7)"]
            M2["COCO YOLOv8n Filtresi<br/>İnsan ve Araç Güvenlik Kalkanı"]
        end

        TEMP["Zamansal Karar Katmanı<br/>IoU iz eşleştirme · ort. güven × kalıcılık<br/>Öncelik: İnsan/Araç > Çiftlik > Yaban Hayatı"]

        RISK["Tehdit ve Risk Skorlama (0–100)<br/>Tür (40) + Kanıt (25) + Grup (15) + Yakınlık (10) + Saat (10)<br/>Sürü Yakınında Hedef Tür → Ses Bastırılır + KRİTİK Bildirim"]

        CACHE --> DET --> TEMP --> RISK
    end

    subgraph ACT["3. Uyarlanabilir Aksiyon, Bildirim ve Görselleştirme"]
        direction LR
        ACOUSTIC["Akustik Caydırma<br/>Alışkanlık karşıtı ses havuzu<br/>10 sn bekleme · İnsan/sürü varken çalmaz"]
        NOTIFY["Asenkron Çiftçi Bildirimi<br/>Telegram & WhatsApp Cloud API<br/>Kutulu fotoğraf + tür + risk + yerel saat"]
        VIS["Görsel Çıktı ve Olay Günlüğü<br/>Canlı HUD (live_demo.py)<br/>data/alerts.jsonl"]
    end

    CFG -.-> EDGE
    CFG -.-> PY
    WIN --> IPC --> CACHE
    RISK -->|"Caydırma Gerekli"| ACOUSTIC
    RISK -->|"Risk ≥ Eşik / Kritik"| NOTIFY
    RISK -->|"Her Pencere"| VIS
```

## Katman Özeti (Rapor Tablosu)

| Katman | Teknoloji / Dosya | Temel Sorumluluk |
|---|---|---|
| **Yakalama ve Tampon** | C++17, OpenCV, V4L2 (`src/main.cpp`, `include/*.hpp`) | Sürekli akış, 1/N kare örnekleme, RAM `tmpfs` halka tampon, monotonik + yerel/UTC zaman damgalama |
| **IPC Haberleşmesi** | UNIX Domain Socket (`include/ipc_client.hpp`) | 4 bayt uzunluk önekli çerçeveleme, bağlantı ve okuma zaman aşımı |
| **ONNX Çıkarım ve ROI** | ONNX Runtime, OpenCV (`scripts/onnx_detector.py`) | PyTorch'suz 4 sınıflı + COCO çıkarım, FP16 desteği, sınıf bazlı NMS, Seçici ROI Doğrulama (`4/7 → 7/7`) |
| **Zamansal Karar** | Python (`scripts/temporal_decision.py`) | Pencere boyunca iz (`Tracklet`) birikimi, çoklu-model iz birleştirme, güvenlik/çiftlik bastırma hiyerarşisi |
| **Tehdit ve Risk Skorlama** | Python (`scripts/risk_scorer.py`) | 5 bileşenli açıklanabilir 0–100 risk skoru, `other_wildlife` eşiği ve `herd_under_threat` kritik uyarısı |
| **Akustik ve Bildirim** | `pygame`, `urllib` (`scripts/acoustic_daemon.py`, `scripts/notifier.py`) | Alışkanlık karşıtı ses havuzu + asenkron Telegram/WhatsApp fotoğraf bildirimi + `alerts.jsonl` günlüğü |
