# Otonom Vahsi Hayvan Algilama ve Uyarlanabilir Akustik Caydirma Sistemi

Mersin Universitesi, Bilgisayar Muhendisligi bitirme projesi.

Tarim alanlarini yaban domuzu (*Sus scrofa*) ve kizil tilki (*Vulpes vulpes*)
gibi yabani hayvanlardan korumayi amaclayan, Edge AI tabanli bir algilama ve
akustik caydirma sistemi.

## Mimari

```
surekli kamera  ->  kare ornekleme  ->  zaman damgali halka tampon (tmpfs)
   (C++ / V4L2)      (1/N kare)              (48 yuva, RAM)
                                                   |
                                      pencere halinde analiz istegi
                                      (UNIX soket, uzunluk onekli)
                                                   v
                              iki ONNX modeli, penceredeki TUM kareler
                              (Sus scrofa ozel modeli + COCO yolov8n)
                                                   |
                                                   v
                        ZAMANSAL KARAR KATMANI  (YOLO hattina mudahale)
                        IoU ile iz eslestirme -> iz basina kanit birikimi
                                                   |
                                                   v
                     karar  ->  akustik caydirma (aliskanlik karsiti dizilim)
```

Karar **tek bir kareden degil**, bir pencere boyunca biriken kanittan verilir.
Gerekce olcumludur: bu modelde tek kare guveni ayirt edici degildir (gercek
yaban domuzu 0.63, tilki goruntusu 0.92, insan+otobus sahnesi 0.74) ve tek
kareden alinan hicbir esik bu uc degeri birbirinden ayiramaz.

## Kurulum

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt

cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j4
```

Calisma zamani **PyTorch gerektirmez** (numpy + OpenCV + ONNX Runtime).
PyTorch ve Ultralytics yalnizca egitim ve ONNX disa aktarma icin, gelistirme
makinesinde gereklidir. Bu ayrim Raspberry Pi 5 tasinabilirligi icindir.

## Calistirma

Iki surec, iki terminal:

```bash
# 1) Cikarim ve karar servisi
venv/bin/python scripts/acoustic_daemon.py

# 2) C++ kenar cekirdegi
./build-cmake/caydirma_core
```

Durdurmak icin Ctrl-C.

## Yapilandirma

Tum ayarlar `config/system.json` icindedir ve hem C++ hem Python tarafindan
okunur. **Donanim degisimi yalnizca `source` bolumunu etkiler:**

```jsonc
"source": {
  "type": "v4l2",            // gercek kamera (laptop webcam VEYA RPi kamera modulu)
  "device": "/dev/video0",
  "file_path": "data/test_videos/...mp4",   // type="file" ise tekrarlanabilir test
  "width": 640, "height": 480
}
```

Diger onemli bolumler:

| Bolum | Ne yapar |
|---|---|
| `sampling.process_every_nth_frame` | Isleme frekansini dusurur (frame skipping) |
| `buffer` | tmpfs halka tamponun konumu ve kapasitesi |
| `window.size` / `window.stride` | Analiz penceresi boyutu ve kayma adimi |
| `temporal` | Iz eslestirme ve kanit nitelik esikleri |
| `preprocess.clahe_enabled` | Varsayilan **kapali**; yalnizca ablasyon icin |
| `deterrence.cooldown_seconds` | Ardisik caydirmalar arasi bekleme |

## Dogrulama

```bash
venv/bin/python scripts/validate_decisions.py
```

Dort karar yolunu da sinar ve **karari degil, turu de** dogrular.

Mevcut durum: **3/4**. `fox.jpg` hala `sus_scrofa` olarak tanimlaniyor; ozel
egitilmis model ayirt edici degil (tilki goruntusunde 0.79 ile atesliyor).
Bu basarisizlik bilerek gorunur birakilmistir ve yeniden egitimin hedefidir.

## Bilinen sinirliliklar

- **Tilki icin egitilmis model yoktur.** COCO'nun `dog`/`cat` siniflari gecici
  vekil olarak kullanilir ve ciktida `provisional_proxy` olarak isaretlenir.
- **Ozel model ayirt edici degil.** Elimizdeki tek test videosu bir keci
  surusudur ve model bu keciler uzerinde 0.93'e varan guvenle her karede
  atesler. Tutarli hatali pozitifler zamansal birikimle elenmez; bu nedenle
  COCO tabanli ciftlik hayvani korumasi eklenmistir.
- **Raspberry Pi 5 olcumleri henuz yoktur.** Gecikme sayilari x86 uzerinde
  alinmistir. Olcum kosumu donanim geldiginde ayni komutla calisir.
- `sounds/` icindeki uc `.wav` dosyasi 1.0 saniyelik yer tutucu tonlardir.
  44.1 kHz ornekleme ile "ultrasonik" icerik uretilemez (Nyquist siniri).
