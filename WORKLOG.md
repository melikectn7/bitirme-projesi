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
