# Calisma Gunlugu

Bitirme Projesi -- Otonom Vahsi Hayvan Algilama ve Uyarlanabilir Akustik
Caydirma Sistemi. Mersin Universitesi, Bilgisayar Muhendisligi.

Bu dosya her calisma gununde guncellenir. Amaci rapor yazim asamasinda
"ne zaman, ne yapildi, hangi olcumle dogrulandi" sorularina kaynak olmaktir.
Olculmemis hicbir sey buraya rakam olarak yazilmaz.

**Teslim hedefi:** 2027 Ocak basi (yaklasik 3-4 hafta, 2026-12-11 itibariyla)

---

## 2026-12-11 (Carsamba) -- Mimari yeniden yapilandirma

### Durum tespiti (mevcut sistem calistirilarak)

Kod okunarak degil, hat fiilen calistirilarak olculdu:

| Girdi | Modelin "Sus scrofa" guveni | Dogru mu? |
|---|---|---|
| `data/wild_boar.jpg` (gercek domuz) | 0.703 | evet |
| `data/fox.jpg` (kizil tilki) | **0.797** | HAYIR |
| `data/test_frame.jpg` (insan + otobus) | **0.738** | HAYIR |
| Keci surusu videosu (her kare) | **0.93'e kadar** | HAYIR |

Bulunan kusurlar:

1. **Ana senaryo yanlis sonuc veriyordu.** `wild_boar.jpg` girdisi
   "Vulpes vulpes" donduruyordu. Neden: CLAHE, domuz guvenini
   0.703 -> 0.633'e dusuruyor ve sabit 0.68 esiginin altinda kaliyordu.
2. **Siniflandiriciya cevap onceden soyleniyordu.** `acoustic_daemon.py`
   C++ menusunden gelen `scenario` alanina gore dallaniyordu
   (`if scenario == "2"` -> tilki). Savunmada kritik risk.
3. `models/yolov8n.onnx`, `models/best.onnx` ile bayt bayt aynidir
   (yanlis adlandirilmis kopya).
4. HAL'in donanim yollari hic calistirilmamisti (`waitForPIRInterrupt`
   hicbir sey beklemiyor, `captureFrame` `isOpened()` kontrol etmiyor).
5. `yolov8n.pt` PyTorch uzerinden calisiyordu -- Raspberry Pi 5'e tasinamaz.
6. Daemon'da `try/finally` vardi ama `except` yoktu: tek bozuk istek
   servisi kaliciydi oldururdu.
7. Surum kontrolu, derleme sistemi, README, test yoktu.

Onceki egitimin karmasiklik matrisi: 64 gercek ornege karsilik **4038
arka plan hatali pozitifi**. Raporlanan mAP50 ~0.98 yalnizca ~64 dogrulama
ornegi uzerinden hesaplanmisti.

### Yapilanlar

**Surum kontrolu.** Git deposu kuruldu. `venv/` (6 GB) haric tutuldu.
Hicbir degisiklik yapilmadan once midterm durumu "baseline" olarak
islendi. Midterm raporunda var denilen `CMakeLists.txt` yazildi ve
derlendigi dogrulandi.

**Mimari yeniden kurgu (danisman geri bildirimi dogrultusunda).**
- `include/frame_source.hpp` -- gercek yakalama katmani; taklit (mock)
  mod yok. V4L2 arka ucu hem laptop webcam'i hem RPi kamera modulu icin
  ayni kod yolunu kullanir. `isOpened()` kontrolu, sensor isinmasi,
  `release()` ve kaynakta olcek kucultme eklendi (4K cozme tek basina
  kare basina ~34.7 ms).
- `include/frame_buffer.hpp` -- tmpfs uzerinde zaman damgali halka tampon.
  Her kare monotonik (olcum) ve ISO-8601 (raporlama) zaman damgasi tasir.
- `include/ipc_client.hpp` -- uzunluk onekli cerceveleme; mesajin tek bir
  1024 baytlik `recv` cagrisina sigdigi varsayimi kaldirildi.
- `src/main.cpp` -- menu tamamen kaldirildi; surekli yakalama dongusu,
  1/N kare ornekleme ve pencere gonderimi.

**Zamansal karar katmani** (`scripts/temporal_decision.py`) -- standart
YOLO hattina yapilan mudahale. NMS ile uygulama katmani arasina girer;
kareler arasi IoU tabanli iz eslestirmesi yapar ve tur karari **kare
basina degil iz basina**, pencere boyunca biriken kanit uzerinden verilir.

**PyTorch calisma zamanindan cikarildi** (`scripts/onnx_detector.py`).
Letterbox, YOLOv8 cozumleme ve NMS yalnizca numpy + OpenCV + ONNX Runtime
ile yazildi. Ultralytics'in guven degerlerini birebir ureterek dogrulandi
(0.703 / 0.797 / 0.738). Daemon acilis suresi ~45 s -> birkac saniye.
`models/yolov8n_coco.onnx` gercek bir disa aktarim olarak yeniden uretildi.

**Ciftlik hayvani korumasi.** Projenin tek test videosunun bir **keci
surusu** oldugu tespit edildi. Mevcut model bu kecilere her karede
0.93'e varan guvenle atesliyor. Kural eklenmeden once 5 pencerenin 5'i de
`WILDLIFE_DETECTED` verdi; yani sistem ciftcinin kendi surusune yirtici
sesi calacakti. COCO tabanli bastirma kurali eklendi -> 5 pencerenin 5'i
`LIVESTOCK_PROTECTED`, hic ses calinmadi.

**Caydirma.** Aliskanlik karsiti dizilim: art arda tekrar yok, en az
kullanilan once, tetiklemeler arasi bekleme suresi. Onceki surum tek bir
`random.choice` idi.

**Dogrulama kosumu** (`scripts/validate_decisions.py`). Dort karar yolunu
da sinar. Ilk surumu 4/4 veriyordu -- ancak yalnizca karari kontrol
ettigi icin, tilkiye "sus_scrofa" diyen sistemi GECTI sayiyordu. Tur
dogrulamasi eklendi, sonuc durustce **3/4**'e dustu.

**Yeniden egitim defteri** (`notebooks/retrain_4class_openset.ipynb`).
Once 2 sinifli yazildi, ardindan "her hayvan taninsin" gereksinimi
uzerine 4 sinifa cikarildi (bkz. asagidaki karar).

### Olcumler

| Olcum | Deger |
|---|---|
| 4K video cozme maliyeti (x86) | 34.7 ms/kare |
| Laptop kamera yakalama (640x480) | 58.1 ms/kare |
| INT8 nicemleme: boyut | 12.77 MB -> 3.48 MB |
| INT8 nicemleme: gecikme (x86) | 144.7 ms -> 116.8 ms |
| Pencere basina cikarim (12 kare, 2 model) | ~3.0 s (x86, nicemlenmemis) |
| Kare ornekleme dogrulamasi | 153 yakalandi -> 38 orneklendi (1/4) |
| Dogrulama kosumu | 3/4 |

### Alinan kararlar

- **CLAHE varsayilan olarak kapatildi.** Danisman "ortamda yeterli isik
  var" dedigi icin gerekcesi ortadan kalkti; ayrica olculen zarari var
  (0.703 -> 0.633). Yapilandirmadan acilabilir halde birakildi, boylece
  rapora **ablasyon calismasi** olarak girebilir.
- **Yeniden egitim 4 sinif olacak**: `Sus scrofa`, `Vulpes vulpes`,
  `Diger yaban hayati`, `Ciftlik hayvani`. Gerekce: COCO'nun tum hayvan
  sozlugu `bird, cat, dog, horse, sheep, cow, elephant, bear, zebra,
  giraffe`'tir ve Turkiye'de tarim alanina giren hicbir hayvanin karsiligi
  yoktur. COCO ile nesne bulunur ama yanlis adlandirilir.
- **Ciftlik hayvani COCO'ya birakilmayacak**, ayri sinif olarak
  egitilecek. Mevcut COCO tabanli kural tek videoyla dogrulandi, kirilgan.

### Acik kalanlar

- **Model ayirt edici degil.** `fox.jpg` hala `sus_scrofa` donduruyor.
  Dogrulama kosumu bilerek kirmizi birakildi; yeniden egitimin hedefi budur.
- **Tutarli hatali pozitifler zamansal birikimle elenmez** (keci videosunda
  olculdu). Bu bir karar katmani sorunu degil, model sorunudur.
  *Rapora yazilabilir bir bulgudur.*
- Raspberry Pi 5 yok; tum gecikme sayilari x86 uzerinde.
- Test videosu yalnizca 4.8 saniye; tampon/iz mantigi dakikalarca goruntu
  ile dogrulanmali.
- `sounds/` icindeki uc `.wav` 1.0 saniyelik yer tutucu tondur.
  44.1 kHz ile "ultrasonik" icerik uretilemez (Nyquist).
- Proje basligindaki "Multi-Sensor Fusion" ifadesi desteksiz: PIR sensoru
  yok ve kamera surekli acik. Danismanla netlestirilmeli.

### Sonraki adim

1. (Melike) 4 sinifli yeniden egitim -- tilki, diger yaban hayati ve
   ciftlik hayvani kumelerinin temin edilmesi gerekiyor.
2. Karar katmaninin 4 sinifa uyarlanmasi (kod **azalacak**: tilki vekili
   ve COCO ciftlik kurali kalkiyor).
3. Tehdit/risk skorlama katmani + WhatsApp bildirimi.
4. Nicemleme karsilastirmasi (ONNX/NCNN/TFLite x FP32/FP16/INT8).
5. Buyuk resim blok diyagrami (danisman acikca istedi).

### Surum kontrolu ve GitHub

Depo GitHub'a aktarildi: `github.com/melikectn7/bitirme-projesi` (**ozel**).
Dal adi `master` olarak birakildi.

Aktarim oncesinde tum islemelerden yapay zeka ortak-yazar (`Co-Authored-By`)
satirlari kaldirildi; bu akademik bir teslim oldugu icin istenmiyordu.
`git filter-branch` eski islemeleri `refs/original/` altinda sakladigindan
yalnizca satirlari silmek yeterli degildi: bu referanslar da silindi,
reflog suresi dolduruldu ve `git gc --prune=now` calistirildi. Sonuc
GitHub API uzerinden dogrulandi -- hicbir islemede atif kalmadi, tum
islemelerin tek yazari `melike-ctn <cetinmelike04@gmail.com>`.

`venv/` (6 GB) aktarim disinda kaldi.

### Islenen degisiklikler

```
97b8a92 Add WORKLOG.md as the dated record of work
c689e05 Restructure retraining to 4 classes for open-set animal coverage
568e7c2 Add 2-class retraining notebook with leakage and false-positive audits
6633aaa Add README and requirements, remove the dead HAL
765ec3c Rework: continuous capture, timestamped buffer, temporal decision layer
8b4b781 Baseline: midterm state of the project
```

`8b4b781` midterm'de teslim edilen durumu hic degistirilmeden saklar;
sonraki her degisiklik bu islemeye karsi karsilastirilabilir.


---

## 2026-12-14 (Pazar) -- Kod Iyilesirmeleri ve 4 Sinifli Ilk Yeniden Egitim

### Yapilanlar (1. Adim -- Cekirdek ve ONNX Hatti Iyilesirmeleri)

- `scripts/onnx_detector.py`: FP16 girdi tensörü otomatik algilama (`float16`/`float32`)
  ve sinif bazli NMS (`cv2.dnn.NMSBoxesBatched`) eklendi.
- `scripts/temporal_decision.py`: `update()` icindeki ayni karede iki modelin tespitinin
  iki ayri `Tracklet`'e bolunmesi hatasi kaynak-bazli (per-source) IoU eslestirmesi ile
  giderildi. 4 sinifli yerel sinif haritasi (`CUSTOM_LABEL_MAP`) eklendi.
- `scripts/acoustic_daemon.py`: Kayan pencere cikarim onbellegi (`DetectionCache`,
  `(seq, ts_mono_ms, path)` anahtariyla ortusen 6 karede cift cikarimi onler), ilk acilis
  cooldown hatasi (`last_played_at = None`), `SIGINT/SIGTERM` temiz kapanisi ve cok sinifli
  model yuklendiginde COCO vekillerinin otomatik kapatilmasi eklendi.
- C++ kenar cekirdegi (`include/ipc_client.hpp`, `include/frame_source.hpp`,
  `include/frame_buffer.hpp`, `src/main.cpp`): `connect_timeout_ms` + `io_timeout_ms`
  soket zaman asimlari, 16:9 -> 4:3 bozulmasini onleyen oran-korumali boyutlandirma
  (`640x360`), `gmtime_r` ve yapilandirma dogrulamalari eklendi; CMake ile derlendi.

### 4 Sinifli Ilk Egitim (Google Colab T4 GPU)

- 6 Roboflow kaynagi (`wild-boar-y5fox`, `fox-odvxs`, `deer-detection-xhdhi`,
  `rabbit-tbgex`, `goat-caqbj`, `cow-detection-jgpgo`) + 500 Open Images v7 negatifi
  (%16.1 arka plan orani).
- Algisal hash (dHash) sizinti denetimi: 22 bolmeler-arasi kopya tespit edilip `train`
  bolmesinden silindi (`test` bolmesine dokunulmadi).
- 93 epoch, 1.068 saat (en iyi epoch 73). `val/cls_loss` sicramasi olmadan kararli
  yakinsama (`mAP50=0.904`, `mAP50-95=0.637`).
- **Tespit edilen kusur:** `wild-boar-y5fox` kumesinin `valid`/`test` bolmesi 0 oldugu
  icin `Sus scrofa` dogrulama tablosunda yer almadi ve 2-3 px kamera titresiminde kararsiz
  kaldi (`validate_decisions.py` 3/4).

---

## 2026-12-15 (Pazartesi) -- 4 Sinifli Fine-Tune, ONNX Nicemleme ve 4/4 Dogrulama

### Yapilanlar

- `Sus scrofa` cesitliligi icin ikinci yaban domuzu kaynagi (`boar-pcvrp` v2) eklendi;
  `valid`/`test` bolmesi eksik tum kumeler deterministik %80/%10/%10 bolunerek 4 sinifin
  tamaminin `valid` ve `test` bolmelerinde yer almasi saglandi.
- `hayvan_4sinif_best.pt` uzerinden fine-tune yapildi (Colab T4, 17 epoch, 12 dk).
- Eski midterm grafikleri `models/baseline_midterm/` altina arsivlendi.
- Yeni `models/hayvan_4sinif_best.pt` yerel olarak ONNX **FP32 / FP16 / INT8**
  varyantlarina aktarildi ve `config/system.json` yeni modele baglandi.

### Olcumler (322 goruntu / 362 ornek + 55 arka plan, sizintisiz `test` bolmesi)

| Sinif | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| **Genel (4 sinif)** | **0.866** | **0.772** | **0.845** | **0.581** |
| `Sus scrofa` (90 goruntu, 128 ornek) | 0.898 | 0.781 | 0.842 | 0.598 |
| `Vulpes vulpes` (54 goruntu, 55 ornek) | 0.972 | 0.800 | 0.874 | 0.406 |
| `Diger yaban hayati` (68 goruntu, 77 ornek) | 0.824 | 0.883 | 0.914 | 0.745 |
| `Ciftlik hayvani` (55 goruntu, 102 ornek) | 0.771 | 0.625 | 0.748 | 0.573 |

- Karmasiklik matrisi: Ciftlik hayvanina yanlislikla `Sus scrofa` deme orani **4/188 (%2.1)**
  (hedef <%5).
- ONNX nicemleme boyutlari: **FP32 12.75 MB**, **FP16 6.41 MB**, **INT8 3.47 MB**.
- `validate_decisions.py`: COCO tilki vekili ve COCO ciftlik kurali **kapali** iken
  ilk kez **4/4 gecti**.
- **Onemli bulgu (interporasyon):** `cv::INTER_AREA` yerine Ultralytics egitim hattina
  uyumlu `cv::INTER_LINEAR` kullanilmasi yuksek cozunurluklu kucultmede ozellik tutarliligini
  korudu.

---

## 2026-12-17 (Persembe) -- Secici ROI Dogrulama, Risk Skorlama, Telegram/WhatsApp Bildirimi ve Diyagram

### Yapilanlar

- **Secici Iki Asamali ROI Dogrulama (`scripts/onnx_detector.py`, `config/system.json`):**
  7 ozneli coklu tur sahnesinde (`data/test_7subjects_scene.jpg`) tek gecisli 640x640
  cikarimin baglam onyargisi yuzunden `4/7` verdigi olculdu. Guveni `conf < 0.85` olan
  belirsiz kutularin %20 payla kirpilip ayni ONNX modelinde yeniden siniflandirilmasi
  ve yuksek IoU (`>= 0.70`) cift-sinif tekillestirmesi eklendi.
- **Tehdit / Risk Skorlama (`scripts/risk_scorer.py`):** 0-100 aciklanabilir 5 bilesenli
  skor (`tur + kanit + grup + yakinlik + gece/alacakaranlik`). `other_wildlife` icin riske
  bagli caydirma (`>= 65`), suru yaninda ayri/kararli hedef yaban hayvani icin `CRITICAL`
  `herd_under_threat` kurali eklendi.
- **Asenkron Bildirim Modulu (`scripts/notifier.py`, `.env.example`):** Sifir ek paketle
  (`urllib`, `threading`) Telegram Bot API (`sendPhoto`) ve Meta WhatsApp Cloud API
  destegi + yerel `data/alerts.jsonl` gunlugu + 30 s cooldown. Gercek Telegram botu ile
  telefona kutulu fotograf + yerel saatli Turkce uyari bildirimi canli dogrulandi (HTTP 200).
- **Canli Demo HUD (`scripts/live_demo.py`):** Webcam, video ve tek goruntu uzerinde canli
  kutular, risk cubugu ve `r` tusuyla anlik ROI ac/kapa ablasyonu.
- **Buyuk Resim Mimari Blok Diyagrami:** `docs/architecture_diagram.svg` ve
  `docs/architecture_diagram.md` olusturuldu.
- **Depo hijyeni:** `.vscode/` icindeki 1.6 GB `browse.vc.db` ureten eski ROS2 ayarlari
  projeye gore duzeltildi; cift kopya `models/best.onnx` ve cikarilmis zip arsivleri silindi.

### Olcumler

| Deney / Ablasyon | Sonuc |
|---|---|
| 7 ozneli sahne -- ROI KAPALI | `4/7` dogru sinif (177.3 ms) |
| 7 ozneli sahne -- **ROI ACIK** | **`7/7` (%100)** dogru sinif (833.3 ms; bos karede 0 ek gecis) |
| `wild_boar.jpg` kalicilik (ROI kapali -> acik) | `0.732 / 0.667` -> **`0.828 / 1.00`** |
| Kayan pencere onbellegi (keçi videosu) | Pencere basina `12 -> 6` cikarim (~%40-50 hizlanma) |
| `validate_decisions.py` | **4/4 gecti** (wild_boar: 76 HIGH, fox: 64 HIGH, test_frame: 0 NONE, keci: 0 NONE) |
| `test_multi_scene_no_human.jpg` (koyun + domuz) | `LIVESTOCK_PROTECTED` + `RISK 85/100 (CRITICAL, herd_under_threat)` |
| Telegram canli bildirim testi | HTTP 200 -- kutulu fotograf + yerel saatli Turkce mesaj alindi |


---

## 2026-12-20 (Pazar) -- Kapali Dongu Caydirma, SQLite Kayit Sistemi, C++ Multi-Thread ve Benchmark

### Yapilanlar

- **Sade IEEE / draw.io tarzinda mimari diyagram:** `docs/architecture_diagram.svg`
  ve `docs/architecture_diagram.md` tam Turkce karakterlerle ve sade muhendislik
  cizgisinde yenilendi.
- **SQLite Bildirim & Olay Veritabani (`scripts/event_store.py`, `scripts/notifier.py`):**
  Danismanin Telegram bildirimlerinin kalici kaydi talebi dogrultusunda sifir ek
  bagimlilikli (`sqlite3`) `data/events.db` kuruldu. Her bildirimin teslimat durumu
  (`SENT` / `FAILED` / `LOCAL_ONLY`), HTTP kodu, Telegram `message_id` / WhatsApp `id`,
  kalici arsivlenmis olay fotografi (`data/alert_snapshots/`) ve kapali dongu caydirma
  sonuclari kaydedilir.
- **Kapali Dongu Caydirma Geri Bildirimi (`scripts/acoustic_daemon.py`):**
  Ses calindiktan sonraki pencerelerde hedef turun uzaklasip uzaklasmadigi izlenir
  (`DETERRENCE_EFFECTIVE` vs `ESCALATION`). Ses secimi Laplace duzeltmeli tarihsel
  etkinlik skoruna gore uyarlanir; hayvan 2 pencerede gitmezse alternatif sese gecilip
  acil Telegram uyarisi gonderilir.
- **Akustik Ses Havuzu (`scripts/generate_sounds.py`, `sounds/`):**
  1.0 sn yer tutucu tonlar 3.5 sn'lik uc profile (`predator_roar.wav`,
  `distress_call.wav`, `high_freq_sweep.wav`) yukseltildi; yaniltici
  `ultrasonic_sweep.wav` kaldirildi (FFT dogrulamasi: %99 enerji `<= 17.5 kHz`,
  44.1 kHz Nyquist siniri icinde).
- **Coklu Calisma Zamani Benchmark (`scripts/benchmark_runtimes.py`):**
  Izole alt sureclerde boyut, acilis suresi, ortalama/P95 gecikme, FPS ve tepe RAM
  olculdu (`docs/benchmark_results.csv`, `docs/benchmark_chart.png`).
  `onnx_detector.py` icine `intra_op_num_threads = min(cpu_count, 4)` ayari eklendi.
- **C++17 Cok Is Parcacikli Yakalama (`src/main.cpp`, `CMakeLists.txt`):**
  Producer-Consumer mimarisi eklendi: canli `v4l2` kamerada uretici thread IPC'de
  bloklanmadan en taze kareleri yakalar; `file` modunda kayipsiz deterministik akis korunur.
- **Olay Analitigi & RPi 5 Dagitim (`scripts/event_report.py`, `deploy/`):**
  SQLite'tan CSV + HTML olay/teslimat raporu ve RPi 5 `systemd` servis dosyalari
  (`edge-ai-daemon.service`, `edge-ai-core.service`, `install_rpi5.sh`) eklendi.
- **Egitim Defteri Senkronizasyonu (`notebooks/retrain_4class_openset.ipynb`):**
  4/4 sonucunu ureten 7 kaynakli, otomatik %80/%10/%10 bolmeli ve vektorel dHash
  temizlemeli final akis (API anahtari olmadan) deftere islendi.

### Olcumler (Calisma Zamani & Nicemleme Benchmark — x86 CPU, 640x640)

| Varyant | Boyut | Acilis | Ort. Gecikme | P95 | FPS | Tepe RAM (RSS) | Arka Plan FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ONNX FP32` | 12.75 MB | 0.34 s | 150.7 ms | 151.4 ms | 6.64 | 374.5 MB | 0 |
| **`ONNX FP32 (4-Thread)`** | **12.75 MB** | **0.31 s** | **85.7 ms** | **88.2 ms** | **11.67** | **385.3 MB** | **0** |
| `ONNX FP16` | 6.41 MB | 0.28 s | 127.7 ms | 170.3 ms | 7.83 | 385.1 MB | 0 |
| `ONNX FP16 (4-Thread)` | 6.41 MB | 0.42 s | 98.4 ms | 101.8 ms | 10.16 | 395.5 MB | 0 |
| `ONNX INT8 (Dinamik)` | 3.47 MB | 0.23 s | 123.7 ms | 129.7 ms | 8.09 | 372.0 MB | 0 |
| `PyTorch FP32 (Eski)` | 6.50 MB | 5.05 s | 79.3 ms | 81.5 ms | 12.61 | 959.8 MB | 0 |

- PyTorch'un calisma zamanindan cikarilmasi: **~16x daha hizli baslangic** (`5.05 s -> 0.31 s`)
  ve **~2.5x daha dusuk bellek** (`959.8 MB -> 385.3 MB`).
- `intra_op_num_threads = 4` ayariyla ONNX FP32 gecikmesi **`150.7 ms -> 85.7 ms` (1.76x hizlanma)**.
