# Otonom Vahsi Hayvan Algilama ve Uyarlanabilir Akustik Caydirma Sistemi

Mersin Universitesi, Bilgisayar Muhendisligi bitirme projesi.

Tarim alanlarini yaban domuzu (*Sus scrofa*), kizil tilki (*Vulpes vulpes*)
ve diger yaban hayvanlarindan korumayi, ciftlik hayvanlarini ve insanlari
ise guvenle ayirt etmeyi amaclayan Edge AI (Raspberry Pi 5 hedefli) tabanli
bir algilama, risk skorlama, bildirim ve akustik caydirma sistemi.

## Mimari

Detayli vektor blok diyagrami: [docs/architecture_diagram.svg](docs/architecture_diagram.svg) | [docs/architecture_diagram.md](docs/architecture_diagram.md)

```
surekli kamera  ->  kare ornekleme  ->  zaman damgali halka tampon (tmpfs)
   (C++ / V4L2)      (1/N kare)              (48 yuva, RAM)
                                                   |
                                      pencere halinde analiz istegi
                                      (UNIX soket, uzunluk onekli)
                                                   v
                              kayan pencere onbellegi (~2x hizlanma)
                                                   |
                                                   v
                              iki ONNX modeli (PyTorch'suz calisma zamani)
                              - Ozel 4-Sinif YOLOv8n + Secici ROI Dogrulama
                                (Sus scrofa | Vulpes vulpes | Diger | Ciftlik)
                              - COCO YOLOv8n (insan/arac guvenlik filtresi)
                                                   |
                                                   v
                        ZAMANSAL KARAR KATMANI (kaynak-bazli IoU izleri)
                                                   |
                                                   v
                        TEHDIT / RISK SKORLAMA (0-100, 5 bilesenli)
                               |                                |
                               v                                v
                  akustik caydirma                 asenkron ciftci bildirimi
              (aliskanlik karsiti dizilim)     (Telegram / WhatsApp + alerts.jsonl)
```

Karar **tek bir kareden degil**, bir pencere boyunca biriken kanittan verilir.
Ek olarak belirsiz veya kalabalik sahnelerde **Secici Iki Asamali ROI Dogrulama**
uygulanarak baglam onyargisi giderilir (7 ozneli coklu tur sahnesinde `4/7 -> 7/7`).

## Kurulum

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt

cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j4
```

Calisma zamani **PyTorch gerektirmez** (`numpy` + `opencv-python` + `onnxruntime` + `pygame`).
PyTorch ve Ultralytics yalnizca egitim ve ONNX disa aktarma icin (offline)
gereklidir. Bildirim modulu ek paket gerektirmez (Python standart kutuphanesi).

## Calistirma

### 1. Uctan Uca Sistem (C++ Cekirdegi + Python Servisi)

Iki terminal:

```bash
# Terminal 1: Cikarim, karar, risk, bildirim ve akustik servisi
venv/bin/python scripts/acoustic_daemon.py

# Terminal 2: C++ kenar cekirdegi (video dosyasi)
./build-cmake/caydirma_core
```

Canli webcam ile calistirmak icin hazir `config/webcam.json` kullanilabilir:

```bash
venv/bin/python scripts/acoustic_daemon.py config/webcam.json
./build-cmake/caydirma_core config/webcam.json
```

### 2. Canli Gorsel Demo Arayuzu (Sunum / Juri HUD)

```bash
# Laptop kamerasi ile canli demo
venv/bin/python scripts/live_demo.py --source webcam

# 7 ozneli sahnede 'r' tusuyla canli ROI ablasyon demosu
venv/bin/python scripts/live_demo.py --source data/test_7subjects_scene.jpg --no-audio --no-notify
```

### 3. Telegram / WhatsApp Bildirimi ve SQLite Kayit Raporu

```bash
cp .env.example .env
# .env icine TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID (veya WHATSAPP_*) yazin.

# Tum gonderilen/basarisiz bildirimleri, message_id'leri ve caydirma basari
# oranlarini HTML rapor + CSV olarak disa aktar:
venv/bin/python scripts/event_report.py
xdg-open data/events_report.html
```

`.env` `.gitignore` icindedir; her bildirim kalici olarak `data/events.db`
(SQLite) veritabanina, `data/alerts.jsonl` dosyasina ve `data/alert_snapshots/`
arsivine kaydedilir.

### 4. Calisma Zamani Benchmark ve Raspberry Pi 5 Dagitim

```bash
# ONNX FP32/FP16/INT8 + 4-Thread + PyTorch kiyaslama tablosu ve grafigi:
venv/bin/python scripts/benchmark_runtimes.py

# Raspberry Pi 5 uzerinde systemd otomatik baslatma kurulumu:
bash deploy/install_rpi5.sh
```

## Yapilandirma

Tum ayarlar `config/system.json` icindedir ve hem C++ hem Python tarafindan
okunur. **Donanim degisimi yalnizca `source` bolumunu etkiler:**

| Bolum | Ne yapar |
|---|---|
| `source` | `v4l2` (gercek kamera) veya `file` (tekrarlanabilir video), oran-korumali boyutlandirma |
| `sampling.process_every_nth_frame` | Isleme frekansini dusurur (`1/N` kare atlama) |
| `buffer` | tmpfs halka tamponun konumu ve kapasitesi (48 yuva) |
| `window.size` / `window.stride` | Analiz penceresi boyutu (12) ve kayma adimi (6) |
| `detection` | 4 sinifli ONNX modeli (`fp32`/`fp16`/`int8`), `cross_class_iou`, `roi_refinement` |
| `temporal` | Kaynak-bazli IoU iz eslestirme ve kanit nitelik esikleri |
| `risk` | 0-100 risk skorlama esikleri (`deter_other_wildlife_min_risk`, `herd_threat_min_score`) |
| `notifications` | Kanal (`auto`/`telegram`/`whatsapp`/`local_log`), 30 s cooldown, asenkron gonderim |
| `preprocess.clahe_enabled` | Varsayilan **kapali**; yalnizca ablasyon icin |
| `deterrence.cooldown_seconds` | Ardisik caydirmalar arasi bekleme (10 s) |

## Dogrulama

```bash
venv/bin/python scripts/validate_decisions.py
```

Dort karar yolunu da sinar ve hem karari hem turu hem de risk skorunu dogrular.
Mevcut durum: **4/4 gecti** (COCO tilki vekili ve COCO ciftlik kurali **kapali**;
4 sinifli ozel model yerel siniflariyla dogrudan karar verir):

| Girdi | Karar | Tur | Ort. Guven | Kalicilik | Risk | Sonuc |
|---|---|---|---:|---:|---|---|
| `wild_boar.jpg` | `WILDLIFE_DETECTED` | `sus_scrofa` | 0.828 | 1.00 | 76 (HIGH) | GECTI |
| `fox.jpg` | `WILDLIFE_DETECTED` | `vulpes_vulpes` | 0.690 | 1.00 | 64 (HIGH) | GECTI |
| `test_frame.jpg` | `FALSE_ALARM_FILTERED` | — | 0.885 | 1.00 | 0 (NONE) | GECTI |
| Keci surusu videosu | `LIVESTOCK_PROTECTED` | — | 0.762 | 0.67 | 0 (NONE) | GECTI |

## Bilinen Sinirliliklar

- **Raspberry Pi 5 olcumleri henuz yoktur.** Tum gecikme sayilari x86 CPU
  (varsayilan ve 4-thread kisitli) uzerinde alinmistir; donanim geldiginde
  ayni `scripts/benchmark_runtimes.py` komutu ile olculur.
- `sounds/` icindeki uc `.wav` dosyasi 3.5 saniyelik sentetik akustik
  caydirma profilleridir (44.1 kHz Nyquist siniri icinde `<= 17.5 kHz`;
  gercek saha kayitlariyla istenildigi zaman degistirilebilir).
- Proje basligindaki "Multi-Sensor Fusion" ifadesi mevcut tek-sensorlu (surekli
  kamera) mimariyle hizalanmalidir (danismanla netlestirilmeli).
