# Drone_Hunter_Sistemi (Python tarafi)

Bu klasor repo kokundeki `README.md` ile birlikte okunmalidir. Asagidaki tum komutlar bu klasorden calistirilir.

Cok sensorlu (kamera + akustik + radar) drone tespit ve karar destek prototipi. Tez konusu:
**cok sensorlu veri fuzyonunun, tek sensore gore kazancini bozulmus kosullarda (dusuk gorus, gurultu,
baglanti kaybi) olcmek.**

Bu bir arastirma prototipidir; saha dogrulamasi yapilmamistir.

## Mevcut durum (durust tablo)

| Bilesen | Durum | Not |
|---|---|---|
| Kamera tespiti | **4 sinifli model (drone/kus/ucak/helikopter)**; kus/ucak yanlis alarmi olculdu | Ilk (yalnizca drone) model kus/ucak karelerinin %94-99'una drone diyordu. Acik drone verisi + Svanstrom ile yeniden egitilen model: kus %6, ucak %25, helikopter %21; yakin/orta drone yakalama %99/%96. `vision.model_path = models/vision_drone4.pt`; kus/ucak/helikopter ekranda gosterilir, fuzyona girmez (`vision.non_threat_labels`). |
| Akustik siniflandirma | Gercek veriyle egitilmis CNN **sisteme bagli** (config ile secilir) | `acoustic.classifier = "cnn"`: tespit karari egitilmis modelden (DADS + Svanstrom, asagida). Varsayilan hala eski kural (`"bands"`, 4 frekans bandi enerjisi, dogrulanmadi). CNN canli mikrofonla sahada denenmedi. |
| Akustik mesafe | Yaklasik/uydurma | Enerjiden formulle uretiliyor, fiziksel olcum degil. CNN modunda akustik olay mesafe tasimaz. |
| Akustik yon (TDOA) | **Algoritma var, orchestrator'a bagli, sentetik testte dogrulandi** | `src/acoustic_engine/tdoa.py` (GCC-PHAT). Config: `acoustic.angle_mode = "tdoa"` ile iki kanal kaydedilir. Iki mikrofonlu donanimda test edilmedi. |
| Radar | **Simulasyon** | ROS2 turtlesim (`external/`). `Delta`, hedef yon dogrusu ile sabit bir hiperbol arasindaki kesisim diskriminantidir; konumlama degil geometrik testtir. Ayrintilar: `external/README.md`. |
| Fuzyon | Calisiyor | **Yeni:** yon (aci) icin Kalman filtresi + zaman damgasina gore min-heap siralama tamponu (`src/tracking/`). Iz dogrulanana kadar eski agirlikli ortalama kullanilir. Olcum gurultuleri (R) varsayilan olarak sabit; istenirse ortama gore ogrenilen modelden gelir (yalnizca sentetik veriyle egitildi). Tehditler varis zamanina gore ikinci bir heap'te siralanir. Veri iliskilendirme yok (aktif her sey tek hedef). |
| Zaman asimi / bayat veri | **Yeni, testli** | Kaynak basina azami olay yasi; asan olay fuzyondan cikar. |
| Sensor sagligi | **Yeni, testli** | OK / STALE / FAULT / UNKNOWN. "Hedef yok" ile "sensor bozuk" ayrilir. |
| RF bozulma modu | Kismen | Tetikleyici 1: radar metninde "ILETISIM KESINTISI" (`Delta>0` etiketi, simulasyonda neredeyse hep aktif, RF olcumu degil). Tetikleyici 2 (yeni): radar heartbeat zaman asimi. Gercek jammer testi yok. |
| Tehdit skoru, dost/dusman | Calisiyor | Elle ayarlanmis agirliklarla kural tabanli, aciklanabilir. |
| Termal | Kapali; drone modeli icin egitim hatti hazir, **henuz egitilmedi** | Donanim yok. Eski kural: esigi asan en buyuk sicak bolge (drone'a ozgu degil). Yeni: `thermal.detector = "yolo"` ile Svanstrom kizilotesi videolarinda egitilecek 4 sinifli model (kus/ucak/helikopteri ayirir); `thermal.video_path` ile kamera olmadan IR videosu uzerinde calisir. |
| STM32 | Kopru kodu var, kapali | Kart yazilimi bu repoda yer almiyor. |

## Tez dogrultusunda yapilan degisiklikler

1. **Sessiz hata yutma kaldirildi** (`analyzer.py`): mikrofon bozulursa `last_error` doluyor.
2. **Radar zaman damgasi duzeltildi** (`radar_bridge.py`): olaylar okundugu anda damgalaniyordu, bu yuzden
   eski bir log satiri TTL'e takilmadan sonsuza kadar "taze" kaliyordu. Artik satirdaki ROS epoch damgasi,
   yoksa dosya yazilma zamani kullaniliyor. Sinir: damga WSL saatine aittir; Windows saatiyle farkliysa
   bayatlik hesabi sapar.
   **Delta'dan aci uretilmiyor:** Delta bir yol farki degil diskriminant oldugu icin eski `asin` donusumu
   (her zaman ~39 derece uretiyordu) varsayilan olarak kapatildi (`delta_is_path_difference`). Radar izi artik
   aci tasimiyor; ekranda aci yoksa 90 derece varsayilan olarak cizilir.
3. **Bayat olay eleme** (`fusion_center.drop_stale`, kaynak basina azami yas).
4. **Sensor saglik izleyici** (`research_core/sensor_health.py`) ve orchestrator'a baglanti.
5. **Heartbeat tabanli baglanti kaybi**: radar log'una `HEARTBEAT` satiri yazilirsa, durdugunda
   `LOCAL_SENSOR_HOLD` / `SAFE_ALERT` modlari anahtar kelime olmadan da tetiklenir. Heartbeat satiri hic yoksa
   radar durumu UNKNOWN kalir, yanlis alarm uretilmez.
6. **Secilebilir birlestirme kurali** (`ThreatScorer(aggregation="mean"|"noisy_or")`). Varsayilan hala `mean`.
7. **TDOA yon kestirimi** (`acoustic_engine/tdoa.py`), sentetik testte dogrulandi.
8. **Goreli yollar**: config'teki mutlak `C:/Users/...` yollari kaldirildi.
9. **Kalman takibi ve siralama tamponu** (`src/tracking/`): sensorler farkli gecikmelerle geldigi icin olaylar once
   olcum zamanina gore bir min-heap'te bekletilir, sonra sirayla aci + acisal hiz durumlu Kalman filtresine verilir.
   Kaynak basina olcum gurultusu guvenle olceklenir, kapi testi (NIS) aykiri olcumu eler, cikis "simdi"ye ileri
   tahmin edilir. `MultiSensorPipeline` varsayilan olarak kullanir (`use_tracker=False` ile kapatilir);
   cikista `metadata.angle_source` ("kalman" / "weighted_mean") ve `metadata.track` bulunur.
10. **Tehdit oncelik kuyrugu** (`src/tracking/threat_queue.py`): hedefler en yakina gore degil, korunan bolgeye
   **tahmini varis zamanina** gore siralanir (min-heap). Yaklasma hizi son 3 sn'deki mesafe olcumlerine oturtulan
   dogrudan bulunur; anahtar mutlak varis anidir, bu yuzden saat ilerledikce eskimez. Guncellemede eski girdi silinmez,
   surumu eskir (tembel silme): guncelleme O(log n). Uzaklasan/duran hedefler sona, kendi aralarinda tehdit skoruna gore.
   Cikista `metadata.eta_s`, `closing_speed_mps`, `range_source` ve ilk 5 hedeflik `threat_queue` bulunur.
   **Sinir:** ETA, mesafe olcumu kadar iyidir; akustik mesafe yaklasik oldugu icin `range_source == "acoustic"`
   iken ETA kaba bir tahmindir. Veri iliskilendirme olmadigindan pipeline su an tek hedef (`T1`) besler;
   kuyruk coklu hedefe hazirdir ve testleri coklu hedefle yapilir.
11. **TDOA orchestrator'a baglandi** (`acoustic_engine/bearing_source.py`). `orchestrator_config.json` icinde
   `acoustic.angle_mode`:
   - `"band_sector"` (varsayilan, eski davranis): frekans bandina gore **sabit** aci (IHA -> 120 derece). Bu bir yon
     olcumu degildir ve Kalman'a da girer; gercek kullanimda `"tdoa"` ya da `"none"` secilmeli.
   - `"tdoa"`: iki kanal kaydedilir (`mic_distance_m`, `mic_a_left`), GCC-PHAT ile aci bulunur. Korelasyon tepesi
     zayifsa (`tdoa_min_confidence`, varsayilan 0.2) aci verilmez; testte ilisiksiz gurultu hep reddedildi, 0 dB'de
     30 derecelik kaynak ~0.3 guvenle kabul edildi. Metadata: `angle_method`, `tdoa_status`, `tdoa_confidence`.
   - `"none"`: akustik yalnizca tespit verir, aci vermez.
   Varsayilan, demo davranisi bozulmasin diye `band_sector` birakildi.
12. **Ortama gore ogrenilen sensor guvenilirligi** (`src/tracking/reliability.py`): Kalman'in olcum gurultusu (R)
   artik sabit tablo yerine ortam ozelliklerinden (sis, gurultu ...) **kucuk bir sinir agiyla** tahmin edilebilir.
   Her sensor icin 1 gizli katmanli ag `log(sigma^2)` uretir; etiketli kayitlardaki aci artiklariyla Gauss negatif
   log-olabilirligi en kucuklenerek (geri yayilim + Adam, yalnizca numpy) egitilir. Aykirilar (yansima) R'yi
   sisirmesin diye 3-sigma ayiklama ile iki ek gecis yapilir; aykiri olcumleri zaten Kalman kapisi eler.
   Kullanim: `BearingTracker(reliability=SensorReliabilityModel.load(...))`, her dongude
   `pipeline.process(..., env_context={"fog": .., "noise": ..})`. Model yoksa davranis aynen eskisi gibi.
   Not: guven (confidence) olceklemesi ogrenilen std'ye de uygulanir (`std / sqrt(guven)`).
13. **Egitilmis akustik CNN sisteme baglandi** (`acoustic_engine/cnn_detector.py`). `acoustic.classifier = "cnn"` iken
   kayit 16 kHz'e gecer, her 0.5 sn pencere modelden gecer, son 3 pencerenin ortalamasi esikle (0.5) karsilastirilir
   (egitimdeki klip duzeyi kararla ayni mantik). Bantlarda enerji olsa bile (araba, konusma) CNN drone demiyorsa olay
   uretilmez. Model dosyasi: `models/acoustic_cnn_pcen_eq_adapted.pt` (git disi). Tek basina deneme:
   `python scripts\acoustic_cnn_check.py --wav <dosya>` ya da `--mic --seconds 10`.
14. **Kamera ve termal drone modelleri icin egitim hatti** (`ml/vision`, `ml/thermal`, `ml/detection`): asagida.

## Testler

Bu klasorden (`Drone_Hunter_Sistemi/`) PowerShell'de:

    $env:PYTHONPATH = "src"
    python tests\test_degradation.py
    python tests\test_tdoa.py
    python tests\test_tracking.py
    python tests\test_reliability.py
    python tests\test_acoustic_cnn.py
    python tests\test_detection_data.py
    python tests\test_svanstrom_labels.py


TDOA testi idealize sentetik sinyal kullanir (yansima, ruzgar, mikrofon farki yok); gercek ortamdaki
dogrulugu gostermez.

## Bozulma deneyi (iskelet)

    $env:PYTHONPATH = "src"
    python experiments\degradation_eval.py


**Sentetik ve varsayimsal.** `SENSOR_MODEL` tablosundaki sayilar olculmus degildir; uretilen CSV bir performans
sonucu olarak alintilanmamalidir. Amac, metrik kodunu ve boru hattinin bozulma altindaki davranisini hazir
tutmaktir. Gercek kayitlar gelince `build_stream` benzeri bir fonksiyonla ayni metrikler hesaplanacak.

Iskeletin gosterdigi yapisal bir nokta: `mean` birlestirmede zayif bir sensor eklemek guclu bir tespitin
skorunu dusurebilir. Tezde bu, birlestirme kuralinin karsilastirilmasi icin bir arastirma sorusudur.

## Kalman / siralama tamponu deneyi (sentetik)

    $env:PYTHONPATH = "src"
    python experiments\tracking_eval.py

Kamera + akustik akisi uzerinde uc yontemi karsilastirir: eski agirlikli ortalama, tamponsuz Kalman, Kalman + heap.
Cikti: `experiments/results/tracking_eval.png` ve CSV'ler. **Sensor degerleri varsayimsaldir**; sonuc yontemlerin
goreli davranisini gosterir, sistem performansi olarak alintilanmamalidir. Ozet bulgular (5 tohum):

- Kalman, agirlikli ortalamaya gore aci hatasini belirgin dusuruyor (RMSE ~5.3-5.7 -> ~2.1-2.6 derece; siste ~9 -> ~3-4).
- Tampon, **hassas sensor gec geldiginde** fayda sagliyor (kamera 120-200 ms, akustik 20-80 ms: 2.45 -> 2.15 derece).
- Gec gelen sadece gurultulu sensorse tamponun kazanci yok, bekleme suresi zarar veriyor (2.09 -> 2.64).
  Pencere, hassas sensorun azami gecikmesine gore secilmeli; gercek gecikmeler olculunce ayarlanacak.

## Ogrenilen sensor guvenilirligi deneyi (sentetik)

    $env:PYTHONPATH = "src"
    python experiments\reliability_eval.py

Kamera hatasi sisle (1.5 + 12 f^2), akustik hata gurultuyle (3 + 12 n) buyuyor, akustikte %3 yansima var. Her sensor
icin 4000 etiketli ornekle ag egitilir, sonra 60 sn'lik bir takipte (acik -> yogun sis -> ruzgar -> sis + gurultu)
sabit R, ogrenilen R ve gercek std'yi bilen "kahin" R karsilastirilir. Cikti: `experiments/results/reliability_eval.png`,
`reliability_eval_summary.csv`, `reliability_model_synthetic.json`. **Sensor modeli varsayimsaldir.** Sonuc (5 tohum, RMSE derece):

| Yontem | Acik | Yogun sis | Ruzgar/gurultu | Sis + gurultu | Tum |
|---|---|---|---|---|---|
| Sabit R (kamera 2, akustik 8) | 0.81 | 5.34 | 1.09 | 3.48 | 3.29 |
| Ogrenilen R | 0.83 | 1.65 | 1.02 | 2.43 | 1.62 |
| Kahin R (ust sinir) | 0.82 | 1.64 | 1.01 | 2.38 | 1.60 |

- Kazanc siste: sabit R kameraya hala 2 derece guveniyor, ogrenilen R siste kameranin ~11 derece oldugunu biliyor.
- Ogrenilen R kahine cok yakin; yani bu sentetik kurulumda ag hatanin ortama bagimliligini neredeyse tam ogreniyor.
- Ayiklama olmadan (ilk denemede) akustik std yansimalar yuzunden ~2.5 kat sisti, RMSE 1.74'te kaldi.
- Gercek dunyada asil zorluk, ortam ozelliklerini (sis, gurultu) sahada olcmek ve gercek acinin bilindigi kayit
  toplamaktir; bunlar yokken bu deney yalnizca yontemin dogru calistigini gosterir.

## Kamera drone modeli

    powershell -ExecutionPolicy Bypass -File ml\vision\run_vision.ps1                    # varsayilan: 15 bin egitim karesi, 50 epoch
    powershell -ExecutionPolicy Bypass -File ml\vision\run_vision.ps1 -MaxTrain 5000 -Epochs 10   # hizli deneme

- Veri: [pathikg/drone-detection-dataset](https://huggingface.co/datasets/pathikg/drone-detection-dataset)
  (MIT; Pawelczyk & Wojtyra 2020, ~51 bin egitim / 2.6 bin test karesi, 640x480, tek sinif). Betik indirir (~4.7 GB).
- Sizinti onlemi: kareler YouTube videolarindan; dogrulama her parquet dosyasinin son %10'luk bitisik blogu,
  test veri setinin kendi test bolumu (egitimde kullanilmaz).
- Baslangic: COCO on-egitimli YOLOv8n. Cikti: `models/vision_drone.pt`, `experiments/results/vision_drone/results.json`
  (test mAP50, precision, recall, **boyuta gore yakalama** - kucuk/orta/buyuk drone - ve drone'suz karede yanlis alarm).
### Sonuc (13 Kasim 2026, RTX 4050 Laptop, 50 epoch, 1.8 saat)

Bagimsiz test: veri setinin kendi test bolumu, 2625 kare / 2863 drone, egitimde hic kullanilmadi. Esik 0.25, IoU 0.5.

| Olcu | Kisa deneme (4.5 bin kare, 10 epoch) | Tam egitim (13.5 bin kare, 50 epoch) |
|---|---|---|
| mAP50 | 0.825 | **0.878** |
| mAP50-95 | 0.383 | 0.427 |
| Precision | 0.864 | 0.906 |
| Recall | 0.758 | 0.818 |
| Yakalama, kucuk drone (< 32x32 px, 1040 adet) | 0.689 | 0.772 |
| Yakalama, orta (32-96 px, 1013 adet) | 0.783 | 0.821 |
| Yakalama, buyuk (> 96 px, 810 adet) | 0.873 | 0.925 |

Yorum ve sinirlar:
- **Dogrulama kumesinde mAP50 0.984, testte 0.878.** Dogrulama kareleri egitimle ayni videolardan (bitisik blok);
  komsu kareler benzer oldugu icin iyimser. Gercek basari olarak **test sonucu** alinmali.
- Kucuk (uzak) drone en zor grup; tam egitimin en cok kazandirdigi yer de burasi (0.69 -> 0.77).
- Veri setinde drone'suz kare yok; kus/ucak gibi karistiricilara verilen yanlis alarm orani bu deneyle olculemez
  (Svanstrom gorunur isik videolari bunun icin aday).
- Modeller (`*.pt`) git disidir; egitim grafikleri `experiments/results/vision_drone/`.

- Bilinen sinir: tek sinifli model artik `person` tespit etmez; dost/dusman ayrimindaki "operator" ipucu kaybolur.
  Kus/ucak gibi karistiricilar etiketli degil; yanlis alarm testi icin ayrica karistirici verisi gerekir.

### Ikinci tur: kus/ucak yanlis alarmi ve 4 sinifli model (21 Kasim 2026)

Ilk modelin test kumesinde ne kus ne ucak vardi. Svanstrom normal kamera videolarinda (285 video, 640x512;
video duzeyinde bolme, test: 45 video / 2845 kare) iki model karsilastirildi. Esik 0.25, kare duzeyi.

    powershell -ExecutionPolicy Bypass -File ml\vision\run_vision_svanstrom.ps1

| Svanstrom test kumesi | Ilk model (yalnizca drone) | **4 sinifli model** |
|---|---|---|
| Ucak karesinde "drone" deme | **0.99** | 0.25 |
| Kus karesinde "drone" deme | **0.94** | 0.06 |
| Helikopter karesinde "drone" deme | **0.89** | 0.21 |
| Drone yakalama - YAKIN | 0.66 | **0.99** |
| Drone yakalama - ORTA | 0.15 | **0.96** |
| Drone yakalama - UZAK | 0.00 | 0.09 |

| Ilk acik test kumesi (pathikg, 2625 kare) | Ilk model | 4 sinifli model |
|---|---|---|
| Yakalama, kucuk / orta / buyuk drone | 0.77 / 0.82 / 0.93 | 0.70 / 0.80 / 0.89 |

Yorum ve sinirlar:
- **Ilk model aslinda "ucan cisim dedektoru"ydu:** kendi test kumesinde mAP50 0.88 alirken kus/ucak karelerinin
  %94-99'una drone diyordu. Egitim verisinde karistirici sinif yoksa yuksek mAP yaniltici olabiliyor.
- Yeni model kus/ucak/helikopteri buyuk olcude ayiriyor ve Svanstrom kamerasindaki drone'lari da cok daha iyi buluyor
  (ilk model bu kamerada orta mesafede %15'te kaliyordu: alan kaymasi).
- **Bedeli:** ilk acik test kumesinde drone yakalama 3-7 puan dustu (en cok kucuk drone'da). Ucak ve helikopter
  yanlis alarmi hala %20-25; uzak drone (%9) cozulmedi. Egitim: 30 epoch, 2.6 saat; dogrulama mAP50 en iyi 0.87 (epoch 17).
- Termal modelde oldugu gibi helikopter en sik karisan sinif. Uzak hedef her iki kamerada da acik problem.

**Daha buyuk model denemesi (YOLOv8s, ~3 kat parametre, ayni veri ve 30 epoch, 3.8 saat):**

| | YOLOv8n (kullanilan) | YOLOv8s |
|---|---|---|
| Svanstrom: ucak / kus / helikopter karesinde "drone" deme | 0.25 / **0.06** / 0.21 | 0.26 / 0.11 / 0.22 |
| Svanstrom: drone yakalama yakin / orta / uzak | 0.99 / **0.96** / **0.09** | 0.99 / 0.91 / 0.02 |
| Acik test kumesi: kucuk / orta / buyuk drone | 0.70 / 0.80 / 0.89 | **0.76 / 0.84 / 0.93** |

- Buyuk model Svanstrom'da daha iyi degil, biraz daha kotu; yalnizca ilk acik test kumesinde onde (ilk modelin seviyesine geri dondu).
- Dogrulama mAP50 epoch 15'te en yuksek (0.86), sonra 0.80'e dustu: veri miktarina gore fazla kapasite / asiri uyum belirtisi.
  Sinirlayan model boyutu degil, karistirici sinif verisinin azligi (195 egitim videosu).
- Sistemde kucuk model kaliyor: Svanstrom'da daha iyi ve kare basina ~3 kat daha hizli.

## Termal drone modeli

Veri: **Svanstrom IR videolari** (akustik testte kullanilan veri setinin kizilotesi kismi; Zenodo 10.5281/zenodo.5500576):
365 video, 320x256, 30 FPS, DRONE / BIRD / AIRPLANE / HELICOPTER, mesafe sinifi CLOSE / MEDIUM / DISTANT.

    powershell -ExecutionPolicy Bypass -File ml\thermal\run_thermal_svanstrom.ps1
    powershell -ExecutionPolicy Bypass -File ml\thermal\run_thermal_svanstrom.ps1 -Every 15 -Epochs 10   # hizli deneme

- **Etiketler:** MATLAB `groundTruth` nesnesi; scipy dogrudan acamiyor (`MatlabOpaque`). `ml/thermal/svanstrom_labels.py`
  nesnenin gizli MCOS akisini cozer (IR_DRONE_001: 301 karenin 301'inde kutu, kutular gorsel olarak dogrulandi).
- **4 sinif:** model kus/ucak/helikopteri drone'dan ayirmayi ogrenir; sistemde yalnizca `drone` tehdit olayi uretir.
- **Bolme:** video duzeyinde; her (sinif, mesafe) grubunda numara sirasiyla bitisik %70/15/15 (ardisik videolar ayni ucusa ait olabilir).
- **Ek test olculeri** (`results.json` -> `test_by_video_meta`): mesafeye gore drone yakalama ve kus/ucak/helikopter
  karelerinde "drone" deme orani (yanlis alarm). Kamera modelinde olculemeyen kisim bu.
- Sistemde: `thermal.enabled = true`, `thermal.detector = "yolo"`; kamera yoksa `thermal.video_path` ile bir IR videosu.
- Alternatif: Anti-UAV icin `ml/thermal/prepare_thermal.py` + `run_thermal.ps1` (dogrulanmadi).

### Sonuc (13 Kasim 2026, YOLOv8n) - kismen basarili

Test: 55 video (14 orta, 6 uzak, 4 yakin mesafe drone videosu + 31 kus/ucak/helikopter), egitimde hic kullanilmadi. Esik 0.25.

| Olcu | Kisa deneme (640 px, her 15. kare, 10 epoch) | Tam (640 px, her 5. kare, erken durma) | **Tam, 1280 px (30 epoch, 2.5 saat) - kullanilan model** |
|---|---|---|---|
| Drone yakalama - YAKIN (kare) | 0.86 | 0.85 | **0.88** |
| Drone yakalama - ORTA | 0.94 | 0.70 | **0.84** |
| Drone yakalama - UZAK | 0.03 | 0.00 | **0.00** |
| Kus karesinde "drone" deme | 0.17 | 0.10 | 0.12 |
| Ucak karesinde "drone" deme | 0.08 | 0.08 | 0.06 |
| Helikopter karesinde "drone" deme | 0.33 | 0.24 | 0.25 |
| mAP50 (4 sinif) | 0.34 | 0.32 | 0.35 |
| Cikarim suresi (RTX 4050) | 2.8 ms | 2.7 ms | 11.3 ms |

Yorum ve sinirlar:
- **Uzak drone tespit edilemiyor; 1280 px de cozmedi** (376 uzak drone karesinin hicbiri). 320x256 IR karede uzak drone
  birkac pikseldir; goruntuyu buyutmek yeni bilgi eklemez. Kucuk nesne icin ozel yaklasimlar (ardisik kare farki /
  hareket ipucu, P2 kucuk-nesne katmani, daha yuksek cozunurluklu sensor) gelecek calisma.
- 1280 px orta mesafede belirgin kazandirdi (0.70 -> 0.84), yanlis alarmlari degistirmedi; bedeli 4 kat cikarim suresi
  (11 ms, gercek zaman icin hala yeterli). Sistemde bu model kullaniliyor (`thermal.imgsz = 1280`).
- Tam egitim yanlis alarmlari azaltti (helikopter 0.33 -> 0.24, kus 0.17 -> 0.10) ama orta mesafe yakalama dustu: model daha temkinli.
  Test yalnizca 14 orta mesafe videosu oldugu icin iki kosu arasindaki fark kismen gurultu olabilir.
- Dogrulama mAP50 ~0.55, test 0.32: 255 egitim videosu ve kareleri birbirine cok benzer; model veri cesitliligiyle sinirli.
- **En sik karisiklik helikopter -> drone** (ikisinde de sicak motor/rotor). Fuzyonda akustik CNN helikopteri
  ayirabildigi icin (Svanstrom testinde helikopter yanlis alarmi 0) termal + akustik birlikte bu acigi kapatabilir; olculmedi.

## Akustik drone siniflandirici (gercek veri)

Kucuk bir CNN, 0.5 sn'lik log-mel spektrogramdan drone olasiligi uretir (`src/acoustic_engine/features.py`,
`cnn_model.py`). Egitim verisi DADS (Hugging Face, MIT lisansi; 6 parca indirildi), bagimsiz test verisi
Svanstrom veri setinin 90 ses kaydidir (CC0, egitimde hic kullanilmaz).

    powershell -ExecutionPolicy Bypass -File ml\acoustic\run_acoustic.ps1

Veriler repo disinda durur: `%USERPROFILE%\data\dads\*.parquet`, `%USERPROFILE%\data\svanstrom\`.
Veri hazirlamada alinan onlemler: (1) DADS'ta drone klipleri ~0.5 sn, digerleri ~4 sn oldugundan tum ornekler
0.5 sn pencereye cevrilir (ilk denemede 1 sn pencere + tekrarlama kullanildi; tekrarlamanin yarattigi yapay
periyodiklik gercek kayitlara genellemeyi bozdugu icin birakildi); "yalnizca sure" ile alinabilen dogruluk
raporlanir (kisayol testi). (2) Dogrulama kumesi her dosyada her etiketin son %15'lik bitisik blogudur.
(3) Uzun kliplerden en fazla 8 pencere alinir. (4) Egitimde drone orneklerinin yarisina rastgele SNR'de
(-5..20 dB) drone'suz bir ornek eklenir (arka plan karistirma). Sonuclar: `experiments/results/acoustic/`.

### Akustik sonuclar (10 Kasim 2026)

    powershell -ExecutionPolicy Bypass -File ml\acoustic\run_acoustic_v2.ps1

Svanstrom sutunlari ayni 45 kayitlik test yarisinda olculdu (her siniftan 15; uyarlamada kullanilmadi). Esik 0.5.

| Model | DADS dogrulama (dengeli dogr.) | Svanstrom klip AUC | Drone yakalama | Arka plan yanlis alarm | Helikopter yanlis alarm |
|---|---|---|---|---|---|
| Temel (CMN) | 0.996 | 0.800 | 0.13 | 0.00 | 0.00 |
| Temel + 45 kayitla uyarlama | 0.992 | 0.996 | 0.60 | 0.00 | 0.00 |
| PCEN + EQ artirma | 0.988 | 0.880 | 0.13 | 0.00 | 0.00 |
| PCEN + EQ + 45 kayitla uyarlama | 0.971 | 1.000 | 0.80 | 0.00 | 0.00 |

Yorum ve sinirlar:
- Ayni kaynakta (DADS) neredeyse kusursuz olan model, farkli mikrofon/ortamda (Svanstrom) belirgin dusuyor: alan kaymasi.
  Hedef ortamdan az sayida etiketli kayitla uyarlama bu farki buyuk olcude kapatiyor.
- Test kumesi kucuk (45 kayit, 15 drone): 0.80 yakalama = 12/15; AUC 1.000 kesin bir ust sinir degil, belirsizlik genis.
- Svanstrom ses kayitlarinin bir kismi ayni oturumlardan/videolardan geliyor olabilir; bitisik bolme bunu azaltir
  ama tamamen dislamaz. Kesin genelleme icin bu sistemin kendi mikrofonlariyla alinmis kayitlar gerekli.
- PCEN'in uyarlamasiz kazanci (0.80 -> 0.88 klip AUC) 45 kayitta; 90 kaydin tamaminda 0.707 -> 0.744. Kucuk ama ayni yonde.
- Sistemde kullanilacak model: `models/acoustic_cnn_pcen_eq_adapted.pt` (repoda degil, `*.pt` git disi).

## Gercek dedektor ciktilariyla bozulma altinda fuzyon (Kasim 2026)

Onceki fuzyon sonuclari yalnizca sentetik sensor modelleriyle olculmustu. Bu deneyde egitilmis
UC GERCEK dedektorun (kamera `vision_drone4.pt`, termal `thermal_drone.pt`, ses
`acoustic_cnn_pcen_eq_adapted.pt`) Svanstrom verisinde, egitimde hic gormedikleri videolar ve
kayitlar uzerindeki ciktilari kullanildi. Kod: `experiments/real_fusion/`, model:
`src/research_core/quality_fusion.py`, testler: `tests/test_quality_fusion.py`.

    powershell -ExecutionPolicy Bypass -File experiments\real_fusion\run_real_fusion.ps1   # GPU, ~40 dk
    python experiments/real_fusion/fusion_eval.py            # GPU'suz, ~15 sn
    python experiments/real_fusion/report.py                 # tablo + grafik

**Kontrollu bozulmalar** (`degrade.py`, 3 seviye): kamerada sis, karanlik, gurultu, bulaniklik;
termalde gurultu, bulaniklik, kontrast kaybi (termal "crossover"); seste pembe gurultu
(SNR +10 / 0 / -10 dB, "ruzgar"). 37.375 kamera, 35.200 termal kare olcumu, 7.200 ses penceresi.

**Sanal (chimeric) ornekler - onemli varsayim.** Svanstrom'daki kamera ve termal videolar ayni
yerde ama AYNI ANDA cekilmemis (kareler karsilastirildi, drone farkli konumlarda); ses kayitlari
da ayri. Bu yuzden her test ornegi ayni sinif + ayni mesafe grubundan secilen gercek bir kamera
karesi, gercek bir termal kare ve gercek bir ses penceresinden kurulur (cok-biyometrik fuzyonda
kullanilan "virtual users" yontemi). Varsayim: sinif ve mesafe bilindiginde sensor hatalari
bagimsizdir. Gercek senkron kayit bu varsayimi test etmek icin hala gerekli.

**Bolme:** fuzyon egitimi = kamera/termal DOGRULAMA videolari + uyarlamada kullanilmamis ses
kayitlarinin yarisi; fuzyon testi = TEST videolari + diger yari. 10 farkli rastgele eslestirme.

### 1. Bulgu: kalite ozellikleri sinifi ele veriyordu (kisayol)

Ilk denemede "kaliteye duyarli" fuzyon her senaryoda en iyiydi, hatta senaryoya ozel egitilmis
ust siniri bile geciyordu. Kontrol icin modele dedektor skorlarini HIC vermeden yalnizca kalite
ozelliklerini (parlaklik, kontrast, keskinlik, gurultu, ses seviyesi...) verdik:

| Kalite ozelligi nasil alindi | Skorsuz "sizinti kontrolu" AUC (0.5 olmali) |
|---|---|
| Karenin mutlak kalitesi | **0.97** (temiz), 0.93 (karisik) |
| Karenin kendi temiz haline gore farki | 0.70 - 0.84 (bozuk senaryolar) |
| **Ortam kalitesi** (ayni kosuldaki baska karelerden; kullanilan) | **0.50** |

Yani veri setinde drone videolari ile kus/ucak/helikopter videolari farkli sahnelerde cekildigi
icin model "guvenilirlik" degil "bu hangi sahne" ogreniyordu. Asagidaki tum sonuclar kisayolu
kapatan **ortam kalitesi** ile alindi: kalite yalnizca ortami (sis, karanlik, ruzgar) anlatir.
Sahada karsiligi: sisi/karanligi hedeften degil sahnenin genelinden olcmek.

### 2. Sonuclar (AUC, 10 eslestirmenin ortalamasi, std <= 0.01)

| Yontem | temiz | sis-3 | gece-3 | kamera gurultu-3 | termal kontrast-3 | ruzgar-3 | sis+ruzgar-3 | karisik |
|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.798 | 0.675 | 0.525 | 0.437 | 0.798 | 0.798 | 0.675 | 0.666 |
| Yalniz termal | 0.695 | 0.695 | 0.695 | 0.695 | 0.508 | 0.695 | 0.695 | 0.619 |
| Yalniz ses | 0.978 | 0.978 | 0.978 | 0.978 | 0.978 | 0.771 | 0.771 | 0.940 |
| Noisy-OR | 0.963 | 0.959 | 0.964 | 0.955 | 0.969 | 0.816 | 0.775 | 0.911 |
| Ogrenilen sabit agirlik, temiz veriyle | 0.974 | 0.960 | 0.971 | 0.948 | 0.977 | 0.849 | 0.789 | 0.922 |
| Ogrenilen sabit agirlik, bozuk veriyle | **0.980** | 0.970 | **0.976** | 0.962 | 0.980 | **0.854** | **0.804** | 0.935 |
| Kaliteye duyarli agirlik | 0.977 | **0.971** | 0.974 | **0.973** | **0.982** | 0.821 | 0.747 | **0.939** |

Saha metrigi (alarm esigi temiz veride yanlis alarm %1'e bir kez sabitlenir, ortam degisince
degismez) -> tespit orani / yanlis alarm orani:

| Yontem | temiz | gece-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal kontrast-3 |
|---|---|---|---|---|---|
| Yalniz ses | 0.79 / 0.010 | 0.79 / 0.010 | 0.09 / 0.012 | 0.09 / 0.012 | 0.79 / 0.010 |
| Sabit agirlik, bozuk veriyle | 0.86 / 0.018 | 0.72 / 0.004 | 0.44 / 0.037 | 0.34 / 0.028 | 0.60 / 0.003 |
| Kaliteye duyarli agirlik | 0.84 / 0.019 | 0.82 / 0.014 | 0.64 / **0.098** | 0.59 / **0.129** | 0.80 / 0.011 |

Grafikler: `experiments/results/real_fusion/fusion_curves_adapted.png`,
`fusion_weights_adapted.png`. Tum tablolar: `fusion_report_adapted*.md`.

### 3. Durust yorum

- **Fuzyonun asil faydasi baskin sensor bozuldugunda ortaya cikiyor.** Bu veride en guclu sensor
  ses (yakin mesafe kayitlari, uyarlanmis model). Ruzgarda ses tek basina AUC 0.98 -> 0.77'ye,
  sabit esikte tespit 0.79 -> 0.09'a dusuyor; fuzyon 0.85 AUC ve 0.44-0.64 tespitle sistemi
  ayakta tutuyor.
- **Fuzyonu bozuk orneklerle egitmek her senaryoda temiz veriyle egitmekten iyi** (or. kamera
  gurultusunde 0.948 -> 0.962). Basit ama olculmus bir tasarim kurali.
- **Kaliteye duyarli agirliklar yorumlanabilir ve dogru yone gidiyor** (bozulma adi verilmeden):
  sis arttikca kameranin agirligi 0.39 -> 0.23 -> 0.18 -> 0.15, gece/gurultude ~0.03-0.05;
  termal kontrast kaybinda termal 0.38 -> 0.17; ruzgarda ses 0.91 -> 0.27.
- **Ama AUC'de sabit agirliga gore anlamli kazanc yok** (fark -0.06 ile +0.01 arasi; ruzgarda
  geride). Senaryoya ozel egitilmis ust sinir da sabit agirligi gecemiyor: dedektorlerin
  olasiliklari bozulmayi zaten kismen yansitiyor (bozuk sensor dusuk guven veriyor), kaliteye
  kalan pay kucuk.
- **Sabit esikte takas:** kaliteye duyarli model karanlik/kontrast kaybinda tespiti koruyor
  (0.60 -> 0.80) ama ruzgarda yanlis alarmi 3-4 kat artiriyor (0.037 -> 0.098). Bu haliyle
  sahaya hazir DEGIL; esigin de ortama gore kalibre edilmesi gerekiyor.
- **Kamera + termal tek basina zayif** (ses olmadan en iyi fuzyon AUC ~0.78, kamera tek basina
  0.80): kare duzeyinde uzak hedefler ve kus/ucak yanlis alarmlari yuzunden. Bkz.
  `fusion_report_adapted_noaudio.md`.

### 4. Sinirlar
- Sanal eslestirme (yukarida). Ses verisi kucuk: fuzyon testinde sinif basina ~7-8 kayit.
- Bozulmalar basit goruntu/ses islemleri; gercek sis/gece/ruzgar kaydi degil.
- Ucak/kus videolari arka plan sesiyle eslendi (Svanstrom'da bu siniflarin sesi yok).
- Dogrulama videolari dedektor egitiminde en iyi donemi secmek icin kullanilmisti.

### Gercek esli dogrulama: Anti-UAV-RGBT (Kasim 2026)

Sanal eslestirmeyi gercek veriyle kontrol etmek icin Anti-UAV-RGBT (Jiang ve ark., 318 es zamanli
RGB + termal video; her dizide GERCEK kosul etiketi: termal crossover TC-EASY/MID/HARD, dusuk isik LI)
kullanildi. Modeller bu veri setinde EGITILMEDI (capraz veri seti testi). Dogrulama + test
bolumlerinden her 10. kare: 14.755 kare cifti. Kod: `experiments/real_fusion/extract_scores_antiuav.py`,
`antiuav_eval.py`; sonuc: `experiments/results/real_fusion_antiuav/antiuav_eval.csv`.

**1. Sanal eslestirme varsayimi gercek eslerde buyuk olcude tutuyor.** Iki kamerada da drone olan
13.753 karede (guven esigi 0.25):

| Kosul | Kamera yakalar | Termal yakalar | Ikisi birden kacirir (gozlenen) | Bagimsizlik tahmini | Korelasyon |
|---|---|---|---|---|---|
| Hepsi | 0.55 | 0.36 | 0.305 | 0.291 | 0.06 |
| Termal crossover yok | 0.64 | 0.50 | 0.178 | 0.179 | 0.00 |
| TC-EASY | 0.62 | 0.29 | 0.253 | 0.266 | -0.06 |
| TC-MID | 0.46 | 0.29 | 0.403 | 0.388 | 0.06 |
| TC-HARD | 0.36 | 0.18 | 0.539 | 0.521 | 0.10 |
| Dusuk isik (LI) | 0.58 | 0.62 | 0.179 | 0.161 | 0.08 |

Hatalar neredeyse bagimsiz; zor kosullarda hafif pozitif iliski var (ikisinin birden kacirmasi
bagimsizlik tahmininden 1-2 puan fazla). Yani sanal eslestirme sonuclari kabaca gecerli, zor
kosullarda biraz IYIMSER.

**2. Gercek termal crossover termali yariya indiriyor** (0.50 -> 0.18); kamera ile birlikte "en az
biri yakalar" orani 0.82 -> 0.46. Dusuk isikta termal kameradan iyi (0.62 vs 0.58).

**3. Esikler veri setleri arasinda tasinmiyor.** Svanstrom'un kus/ucak/helikopter karelerinde yanlis
alarm %1'e ayarlanan esiklerle Anti-UAV test kareleri: kamera 0.085, termal 0.00, noisy-OR 0.145
yakalama (%5'te: kamera 0.37, noisy-OR 0.30). Termal model Svanstrom'da kus/ucaga yuksek guven
verdigi icin esigi 0.70'e cikiyor, Anti-UAV'daki dronelara ise dusuk guven veriyor. Bu, ortama ve
sahaya gore esik kalibrasyonunun (CFAR fikri) neden gerekli oldugunu gercek veriyle gosteriyor.

Sinirlar: Anti-UAV'da drone'suz kare cok az (202), yanlis alarm burada olculemez; ses yok.
Sonraki adim: modelleri Anti-UAV egitim bolumuyle ince ayarlamak ve ayni olcumu tekrarlamak.

## Planli (henuz yok)

- Kamera ve termal modellerin egitilip sonuclarinin bu README'ye eklenmesi (hatlar hazir)
- Kus/ucak/helikopter gibi karistiricilarla yanlis alarm testi (ornegin Svanstrom video verisi)
- Akustik CNN'in sistemin kendi mikrofonuyla sahada denenmesi
- Cok mikrofonlu dizi ile TDOA'nin gercek donanimda testi
- Iz eslestirme (veri iliskilendirme); sensor saatlerinin senkronizasyonu (siralama tamponu ayni saati varsayar)
- Sensor gecikmelerinin olculmesi ve tampon penceresinin buna gore ayari
- Guvenilirlik modelinin gercek etiketli (sisli/acik, gurultulu/sessiz) kayitlarla egitilmesi ve ortam
  ozelliklerinin (gorus mesafesi, ortam gurultusu) sahada olculup `env_context` olarak verilmesi
- Radar kodunda periyodik HEARTBEAT satiri (C++ tarafi; `scripts/simulate_radar_log.py` ayni formati simule eder)
- Radar simulasyonunda kontrollu baglanti kaybi senaryosu (su an "ILETISIM KESINTISI" mesaji hemen her zaman aktif)
- Gercek RF/baglanti bozulmasi ile saha testi
- Gercek kayitlarla tek sensor / fuzyon karsilastirmasi

## Calistirma

    pip install -r requirements.txt
    powershell -ExecutionPolicy Bypass -File scripts\run_orchestrator_demo.ps1


Radar baglanti kaybi senaryosunu ROS2 olmadan denemek icin (ayri bir pencerede, orkestratorle birlikte):

    python scripts\simulate_radar_log.py --out data\integration\radar_output.log --beat 30 --silence 30 --with-target
