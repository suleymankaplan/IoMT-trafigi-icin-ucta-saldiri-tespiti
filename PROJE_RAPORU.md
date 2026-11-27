# Giyilebilir ve Tıbbi IoT (IoMT) Trafiği İçin Uçta 1D-CNN Tabanlı Saldırı Tespiti — Proje ve Deney Raporu

## Özet

Giyilebilir ve tıbbi Nesnelerin İnterneti (IoMT) cihazları sınırlı hesaplama, bellek ve enerji kaynaklarına sahip olmalarına karşın hasta güvenliği açısından kritik veriler taşırlar. Bu çalışmada, **CIC-IoMT2024** benchmark veri seti kullanılarak Wi-Fi ve MQTT tabanlı IoMT ağ geçidi (edge gateway) trafiğinde gerçek zamanlı saldırı tespiti yapabilen hafif bir **Depthwise-Separable 1D-CNN (`EdgeIoMT1DCNN`)** geliştirilmiş, hiperparametre optimizasyonu (HPO), INT8 nicemleme, iki aşamalı hibrit uç mimarisi, klasik referans model karşılaştırmaları ve öznitelik ablasyonlarıyla kapsamlı biçimde değerlendirilmiştir.

Resmi ve dokunulmamış **739.887 akışlık test seti** üzerinde; ikili saldırı tespitinde (`binary`) **%99.78 doğruluk / %98.87 Macro-F1 / 0.9999 ROC-AUC** (`90 KB INT8 Static`, `0.0178 ms/akış`), 6 ana saldırı kategorisinde (`6class`) 34 temiz öznitelikle **%85.70 Macro-F1 / %86.82 Balanced Accuracy**, 12 alt sınıfta (`12class`) ise **%79.43 Macro-F1** elde edilmiştir. Önerilen **INT8 Dynamic 1D-CNN (`229 KB`)**, aynı veri setinde HistGradientBoosting ile neredeyse eşdeğer Macro-F1'i (`%85.24` vs `%85.75`) **331× daha düşük gecikmeyle** (`0.049 ms` vs `16.32 ms`) ve **6.1× daha küçük boyutla** sağlamıştır.

---

## 1. Amaç ve Kapsam

- **Problem:** Tıbbi sensörler ve giyilebilir sağlık monitörlerinden ağ geçidine akan Wi-Fi/MQTT trafiğinde DoS, DDoS, MQTT protokol istismarları, keşif (Reconnaissance) ve ARP Spoofing saldırılarını buluta göndermeden **uç cihaz üzerinde milisaniye altında** tespit etmek.
- **Kapsam Netliği:** Kullanılan 24 CSV dosyası CIC-IoMT2024'ün **Wi-Fi ve MQTT** bölümünü kapsamaktadır (BLE/Bluetooth trafiği farklı öznitelik şemasına sahip olduğundan bu çalışmada ağ geçidi düzeyindeki IP/MQTT trafiğine odaklanılmıştır).

---

## 2. Veri Seti Analizi ve Sızıntı Önleme

### 2.1 Veri Seti Yapısı
- **Kaynak:** CIC-IoMT2024 (UNB Canadian Institute for Cybersecurity) — 12 eğitim ve 12 resmi test dosyası (toplam **1.949.587 satır**, **45 ham sayısal öznitelik**, `0` eksik/`NaN` değer).
- **Sınıf Kapsamı (12 Alt Sınıf / 6 Ana Kategori):**
  - `Benign` (Normal trafik)
  - `DDoS`: `TCP_IP-DDoS-SYN`, `TCP_IP-DDoS-UDP`
  - `DoS`: `TCP_IP-DoS-SYN`, `TCP_IP-DoS-UDP`
  - `MQTT`: `MQTT-DDoS-Connect_Flood`, `MQTT-DoS-Connect_Flood`, `MQTT-DDoS-Publish_Flood`, `MQTT-DoS-Publish_Flood`, `MQTT-Malformed_Data` (CIC-IoMT2024'teki 5 MQTT saldırısının tamamı)
  - `Recon`: `Recon-Port_Scan`
  - `Spoofing`: `ARP_Spoofing`
- **Resmi Train–Test Ayrımı:** Eğitim ve test dosyaları arasında birebir örtüşen satır oranı yalnızca **%0.026** (195 satır) olarak ölçülmüştür. Dosya adlarındaki parça numaraları (`SYN1_train` ↔ `SYN_test`, `UDP1_train` ↔ `UDP_test`) regex ile normalize edilerek 1'e 1 etiket eşleşmesi sağlanmıştır.

### 2.2 Ön İşlemede Tespit Edilen Kritik Bulgular
1. **Fazlalık Sütunlar:** `Drate` tüm 1.95M satırda `0.0` (sıfır varyans); `Srate` ise tüm 24 dosyada `Rate` ile %100 birebir aynıdır → her ikisi de çıkarılmıştır.
2. **`IAT` Zaman Damgası Sızıntısı (Önemli Bilimsel Bulgu):** Ham `IAT` sütunu gerçek paketler arası süre yerine Eylül 2023 Unix epoch zamanının pencere boyutuna bölümünü (`~1.694e8` ve `~8.47e7`) içermektedir. Her saldırı farklı zaman diliminde kaydedildiği için `IAT` oturum saatini sızdırmakta; ayrıca `ARP_Spoofing_train` (`1.694e8`, `Number=5.5`) ile `ARP_Spoofing_test` (`8.47e7`, `Number=9.0`) arasında 2 kat dağılım kayması oluşturmaktadır. Gerçekçi uç genellemesi için `IAT` varsayılan olarak çıkarılmıştır (**45 → 42 öznitelik**).
3. **`float64` Hassasiyetinde Tekrar Temizliği ve Ölçekleme:** Yüksek dinamik aralıklı (`Header_Length`, `Rate`, `Tot sum`, vb.) sütunlar için `signed-log1p` (`sign(x) * log1p(|x|)`) ve `StandardScaler` uygulanmıştır. Ölçekleyici yalnızca `X_train` üzerinde fit edilerek doğrulama ve test setlerine aktarılmıştır.
4. **Değerlendirme Metriği Seçimi:** Resmi test setinin %83.02'si 4 büyük TCP/IP flood sınıfından oluştuğu (`Benign` %5.08, `ARP_Spoofing` %0.24) için yanıltıcı olabilen tek başına `Accuracy` yerine **Macro-F1**, **Balanced Accuracy** ve **sınıf bazlı Precision/Recall/F1** esas alınmıştır.

---

## 3. Önerilen Uç 1D-CNN Mimarisi (`EdgeIoMT1DCNN`)

Tablo yapısındaki akış öznitelikleri CIC-IoMT2024'te anlamsal bölgeler halinde (akış başlığı, TCP bayrak oranları, bayrak sayıları, protokol göstergeleri, paket uzunluk istatistikleri) gruplandığı için **1D-CNN** mimarisi seçilmiştir:

- **Stem:** `Conv1d(1 → C, k)` + `BatchNorm1d` + `ReLU`
- **3 Adet Depthwise-Separable 1D Evrişim Bloğu:** `C → 2C → 3C → 2C` (düşük FLOP ve parametre maliyeti) + `MaxPool1d(2)` + `OnnxSafeAdaptiveMaxPool1d(5)`
- **Konum Koruyucu Sınıflandırıcı Başlığı:** `GlobalAveragePooling` yerine 5 öznitelik bölgesinin konum bilgisini koruyan `Flatten (2C × 5)` → `Linear → BN → ReLU → Dropout → Linear`
- **ONNX ve Nicemleme Uyumluluğu:** Yalnızca `ReLU` aktivasyonu ve her girdi uzunluğunda (34, 42, 43) sorunsuz çalışan `OnnxSafeAdaptiveMaxPool1d` kullanılarak tek dosyalık ONNX çıktısı (`PyTorch–ONNX farkı < 1.5e-5`) sağlanmıştır.
- **Kayıp Fonksiyonu:** Yumuşatılmış ters-frekans ağırlıklı **Focal Loss** (`w_c ∝ (N / (C · n_c))^p`).

---

## 4. Hiperparametre Optimizasyonu (HPO) ve `ARP_Spoofing` Analizi

`6class` görevinde **sıfır test sızıntısı** ilkesiyle (tüm seçimler yalnızca `X_val` üzerinde) 8 hedefli konfigürasyon denenmiştir.

### 4.1 Doğrulama Sıralaması (`6class`, 12 Epoch)

| Deneme | `Spoofing` Ağırlığı | Mimari (`ch/k/fc`) | Val Macro-F1 | Val BalAcc | Val `Spoofing` F1 | Val `Spoofing` Recall |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **T6_precision_focus_k5** | **1.92** (`wp=0.35`) | `48 / 5 / 128` | **0.9078** | 0.9101 | **0.7661** | 0.8040 |
| **T4_wider_k5_arp1.5x** | 3.01 (`×1.5`) | `48 / 5 / 128` | 0.8982 | 0.9200 | 0.7180 | 0.8847 |
| T5_k5_wce_smooth | 3.11 (`×1.6`) | `40 / 5 / 128` | 0.8915 | 0.9176 | 0.6842 | 0.8868 |
| T1_arp_boost_1.8x | 3.29 (`×1.8`) | `32 / 3 / 96` | 0.8897 | 0.9206 | 0.6720 | 0.9064 |
| T8_fine_bs1024_arp2x | 3.61 (`×2.0`) | `48 / 3 / 128` | 0.8891 | **0.9250** | 0.6675 | 0.9331 |
| T3_balanced_wp075 | 3.64 (`wp=0.75`) | `32 / 3 / 96` | 0.8842 | 0.9230 | 0.6451 | 0.9298 |
| T7_ultra_edge_k5_arp1.8x | 3.46 (`25K param`) | `24 / 5 / 64` | 0.8828 | 0.9185 | 0.6444 | 0.9143 |
| T2_arp_boost_2.5x_focal2 | 4.08 (`×2.5`) | `32 / 3 / 96` | 0.8792 | 0.9226 | 0.6207 | **0.9465** |

### 4.2 Resmi Test Karşılaştırması (Baz vs `T6` vs `T4`)

| Görev / Model | Accuracy | Balanced Acc | **Macro-F1** | `Spoofing` (P / R / **F1**) | ONNX Boyut | Tek Akış (ms) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| `6class` Baz (`32ch, k=3, wp=0.5`) | %81.72 | %86.82 | %84.54 | 0.514 / 0.756 / 0.612 | 218.4 KB | 0.0347 |
| **`6class` HPO `T6` (`48ch, k=5, wp=0.35`)** | **%81.81** | %86.39 | **%85.29** *(+0.75)* | **0.581** / 0.721 / **0.643** *(+3.1)* | 413.8 KB | 0.0512 |
| **`6class` ARP-Boost `T4` (`×1.5`)** | %81.68 | **%87.06** | %84.20 | 0.473 / **0.778** / 0.588 | 413.8 KB | 0.0512 |
| `12class` Baz (`32ch, k=3, wp=0.5`) | %80.35 | **%81.30** | %79.25 | 0.611 / 0.755 / 0.675 | 220.7 KB | 0.0292 |
| **`12class` Optimize `T6` (`48ch, k=5, wp=0.35`)** | **%80.71** | %80.95 | **%79.42** *(+0.17)* | **0.676** / 0.713 / **0.694** *(+1.9)* | 416.8 KB | 0.0515 |

**Ana Bulgu:** En az veriye sahip `ARP_Spoofing` sınıfının ağırlığını aşırı artırmak (`T4`, `T1`, `T2`), Recall'u yükseltirken (`%75.6 → %77.8` testte, `%80.4 → %94.7` doğrulamada) `Benign → Spoofing` yanlış alarmlarını artırdığı için Precision'ı ve F1'i düşürmektedir. Buna karşılık geniş 1D çekirdek (`k=5`) + dengeli ağırlık (`wp=0.35`, `T6`), yanlış `Spoofing` alarmlarını **%27.1 azaltarak** hem `6class`'ta (`+3.1` puan) hem `12class`'ta (`+1.9` puan) en yüksek `Spoofing F1` ve `Macro-F1` skorlarını üretmiştir.

---

## 5. Uç (Edge) Nicemleme (FP32 vs INT8) ve Hibrit İki Aşamalı Mimari

### 5.1 FP32 vs INT8 Dynamic vs INT8 Static (Resmi Test Seti, 1-Thread CPU)

| Model | Varyant | Boyut (KB) | Küçülme | **Macro-F1** | **ΔF1** | Tek Akış (ms) | Batch-64 Akış/sn |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `binary` | FP32 | 216.9 | — | 0.9887 | 0.00 | 0.0291 | 50.477 |
| `binary` | **INT8 Dynamic** | 123.9 | %42.9 | **0.9888** | +0.003 | 0.0287 | 51.358 |
| `binary` | **INT8 Static (QDQ)** | **90.0** | **%58.5** | **0.9844** | -0.435 | **0.0178** | **139.372** *(2.76×)* |
| `6class (T6)` | FP32 | 413.8 | — | 0.8529 | 0.00 | 0.0509 | 24.753 |
| `6class (T6)` | **INT8 Dynamic** | **229.1** | **%44.6** | **0.8524** | **-0.043** | **0.0492** | 25.182 |
| `6class (T6)` | INT8 Static (MinMax) | 142.3 | %65.6 | 0.7713 | -8.155 | 0.0233 | 84.591 |
| `12class (T6)` | FP32 | 416.8 | — | 0.7942 | 0.00 | 0.0510 | 24.863 |
| `12class (T6)` | **INT8 Dynamic** | **229.8** | **%44.9** | **0.7943** | **+0.010** | **0.0497** | 25.242 |
| `12class (T6)` | INT8 Static (MinMax) | 143.1 | %65.7 | 0.6649 | -12.935 | 0.0233 | 84.472 |

**Nicemleme Yorumu:** `INT8 Static` (MinMax PTQ), ikili tespitte neredeyse kayıpsız (**90 KB**, **2.76×** batch hızlanma) çalışırken, Depthwise-Separable 1D-CNN'in çok sınıflı ince karar sınırlarında aktivasyon nicemleme hatası oluşturmaktadır. **`INT8 Dynamic`** ise tüm çok sınıflı modellerde **~%45 boyut küçülmesiyle sıfıra yakın kayıp (`-0.04` / `+0.01` puan)** sağlamıştır.

### 5.2 İki Aşamalı Hibrit Uç Ağ Geçidi Demosu (1.995 Ham Akış, %75 Normal)

| Mod | Toplam ONNX | 2. Aşama Bypass | Uçtan Uca Medyan | Hız (akış/sn) | 6-Sınıf Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Single FP32 (`6class`) | 413.8 KB | %0.0 | 0.1049 ms | 9.349 | %81.90 |
| Cascaded INT8 Static | 232.2 KB | %74.8 | 0.0745 ms | 11.996 | %72.25 |
| **Cascaded Hibrit (`int8_static` + `int8_dynamic`)** | **319.0 KB** | **%74.8** | **0.0742 ms** | **11.120** | **%82.43** |

Hibrit mimari, normal trafiğin **%74.8'ini** Aşama 1'de (`90 KB`, `0.018 ms`) eleyerek tek-model FP32'ye göre **%23 daha küçük boyut**, **%29 daha düşük gecikme** ve **+0.53 puan daha yüksek Macro-F1** elde etmiştir.

---

## 6. Referans Modellerle Karşılaştırma (`6class`, 42 Temiz Öznitelik)

| Model | Accuracy | Balanced Acc | **Macro-F1** | `Spoofing` F1 | Boyut (KB) | Tek Akış (ms) | Akış/sn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting (GBDT) | %81.86 | %87.24 | %85.75 | 0.6626 | 1.405.2 | 16.3155 | 61 |
| **Önerilen 1D-CNN (FP32)** | %81.81 | %86.39 | **%85.29** | 0.6431 | **413.8** | **0.0509** | **19.640** |
| **Önerilen 1D-CNN (INT8 Dynamic)** | %81.78 | %86.32 | **%85.24** | 0.6429 | **229.1** | **0.0492** | **20.339** |
| Compact MLP (94K, eşdeğer bütçe) | %81.23 | %85.61 | %83.51 | 0.6075 | 377.9 | 0.0102 | 98.358 |
| Random Forest (100 ağaç, d=18) | %81.14 | %85.30 | %81.01 | 0.4413 | 20.728.8 | 2.4726 | 404 |
| Logistic Regression | %74.98 | %79.46 | %73.79 | 0.2937 | 1.6 | 0.0465 | 21.505 |

- **Uç Verimliliği (Pareto Üstünlüğü):** GBDT tek çekirdekte yalnızca **61 akış/sn** işleyebilirken önerilen **1D-CNN (`INT8 Dynamic`)** **20.339 akış/sn (331× hız)** ve **6.1× daha küçük boyutla** pratikte aynı Macro-F1'i korumuştur.
- **1D Evrişim Katkısı:** Eşdeğer parametre bütçeli (~95K) MLP'ye kıyasla 1D-CNN, Macro-F1'de **+1.78 puan**, `Spoofing F1`'de **+3.56 puan** üstünlük sağlamıştır.

---

## 7. Ablasyon Çalışmaları (`6class`, `T6` 1D-CNN)

| Varyant | Özellik | Epoch | Accuracy | Balanced Acc | **Macro-F1** | `DoS` F1 | `MQTT` F1 | `Spoofing` F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hafif 34 Özellik (Seyrekler Yok)** | **34** | 12 | %81.73 | **%86.82** | **%85.70** | **0.7031** | **0.9950** | **0.6663** |
| Temiz 42 Özellik (`IAT` Yok) | 42 | 25 | %81.81 | %86.39 | %85.29 | 0.6909 | 0.9937 | 0.6431 |
| Sızıntılı 43 Özellik (`IAT` Dahil) | 43 | 12 | %81.88 | %86.74 | %85.88 | 0.6905 | 0.9944 | 0.6789 |

1. **`IAT` Sızıntı Etkisi:** `signed-log1p` baskılamasına rağmen `IAT` eklendiğinde model yalnızca 12 epochta yapay `+0.59` puan Macro-F1 artışı göstermiştir; bu kazanç gerçek trafik davranışından değil 2023 yakalama saati/pencere farkından kaynaklandığı için üretim ortamında geçersizdir.
2. **34 Öznitelik Kazancı:** Verinin %99.9+'ında sıfır olan 8 seyrek sütunun (`ece_flag_number`, `cwr_flag_number`, `DHCP`, `Telnet`, `SMTP`, `SSH`, `IRC`, `IGMP`) çıkarılması, 1D-CNN'in `k=5` kayan penceresindeki ölü/sıfır bölgeleri kaldırarak öznitelik boyutunu **%19 azaltırken** Macro-F1'i **%85.70'e** (`+0.42` puan) ve `Spoofing F1`'i **0.6663'e** (`+2.32` puan, tüm modeller arasında en yüksek!) yükseltmiştir.

---

## 8. Tartışma ve Gelecek Çalışmalar

- **`DoS vs DDoS` Doğal Sınırı:** `12class` görevinde `MQTT-DDoS-Connect` (`0.998`), `MQTT-DoS-Connect` (`0.986`), `Benign` (`0.977`), `DDoS-SYN` (`0.972`), `Recon-Port_Scan` (`0.966`), `DoS-SYN` (`0.955`) ve `MQTT-Malformed_Data` (`0.882`) çok yüksek doğrulukla ayrışmaktadır. Kalan hata esas olarak **`TCP_IP-DDoS-UDP ↔ TCP_IP-DoS-UDP`** ve **`MQTT-DDoS-Publish ↔ MQTT-DoS-Publish`** çiftlerinden kaynaklanmaktadır; çünkü CIC-IoMT2024 CSV özniteliklerinde kaynak IP (`Src IP`) veya benzersiz kaynak sayısı yer almadığından tek kaynaklı ve çok kaynaklı sel trafiği tek pencere istatistiklerinde örtüşmektedir.
- **Gelecek Çalışmalar:**
  1. **Quantization-Aware Training (QAT):** Çok sınıflı modellerde `INT8 Static` kaybını kapatarak 142 KB ve `0.023 ms` seviyesinde tam doğruluk elde etmek.
  2. **Bluetooth / BLE Kanalı:** Giyilebilir sensörlerin BLE trafiği için ikinci bir hafif uç modeli ekleyerek çoklu-protokol (Wi-Fi + MQTT + BLE) kapsama ulaşmak.
  3. **Gömülü Donanım Testi:** Üretilen `model_int8_static.onnx` (`90 KB`) ve `model_int8_dynamic.onnx` (`229 KB`) modellerini Raspberry Pi / Jetson Nano üzerinde canlı ağ arayüzü (`Scapy`/`CICFlowMeter`) ile test etmek.
