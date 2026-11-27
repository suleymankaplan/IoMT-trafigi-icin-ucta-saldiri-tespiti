# Giyilebilir / Tıbbi IoT (IoMT) Trafiği İçin Uçta 1D-CNN Tabanlı Saldırı Tespiti

Bu proje, **CIC-IoMT2024** veri seti üzerinde giyilebilir ve tıbbi IoT (IoMT) cihazlarının **Wi-Fi ve MQTT** ağ geçidi (edge gateway) trafiğinde gerçek zamanlı saldırı tespiti gerçekleştiren, hafif **Depthwise-Separable 1D-CNN** tabanlı uçtan uca bir makine öğrenmesi ve **ONNX uç dağıtım** hattıdır.

---

## Öne Çıkan Katkılar

- **Veri Kalitesi ve Sızıntı Temizliği:** CIC-IoMT2024'teki sıfır varyanslı `Drate`, kopya `Srate` ve Eylül 2023 yakalama saatini sızdıran **`IAT` zaman damgası sızıntısı** tespit edilip temizlendi; ölçekleyici (`signed-log1p + StandardScaler`) yalnızca eğitim setinde fit edildi.
- **Hafif 1D-CNN + Hibrit İki Aşamalı Uç Mimarisi:** Aşama 1'de **90 KB `INT8 Static` ikili filtre** (`0.0178 ms`, `%99.70` doğruluk) normal trafiğin ~%75'ini eler; Aşama 2'de **229 KB `INT8 Dynamic` çok sınıflı sınıflandırıcı** yalnızca saldırı şüphesinde devreye girer (**toplam 319 KB**, tek çekirdek CPU'da **~11.120 akış/sn**).
- **34 Öznitelikle En Yüksek Performans:** Verinin %99.9+'ında sıfır olan 8 seyrek sütun çıkarıldığında 1D evrişim penceresindeki ölü bölgeler ortadan kalkarak **6-sınıf Macro-F1 `%85.70`** ve **`Spoofing F1 %66.63`** ile en yüksek temiz 1D-CNN skoru elde edildi.
- **Referans Modellerle Adil Karşılaştırma:** Aynı 42 temiz öznitelik ve 739.887 resmi test akışında önerilen 1D-CNN (`INT8 Dynamic`), GBDT ile neredeyse eşdeğer Macro-F1'i **331× daha hızlı** ve **6.1× daha küçük** boyutla; Random Forest'tan **90× daha küçük** ve **+4.23 puan daha yüksek Macro-F1** ile; eşdeğer parametreli MLP'den ise **+1.78 puan daha yüksek Macro-F1** ile yakaladı.

---

## Sistem Mimarisi (İki Aşamalı Hibrit Uç Akışı)

```mermaid
flowchart LR
    A["Ham IoMT Akışı<br/>(Wi-Fi / MQTT)"] --> B["FlowPreprocessor<br/>signed-log1p + StandardScaler"]
    B --> C["Aşama 1: Binary 1D-CNN<br/>INT8 Static · 90 KB · 0.018 ms"]
    C -- "Benign (~%75 Bypass)" --> D["Normal Trafik<br/>İzin Verildi"]
    C -- "Saldırı Şüphesi" --> E["Aşama 2: 6-Sınıf / 12-Sınıf 1D-CNN<br/>INT8 Dynamic · 229 KB · 0.049 ms"]
    E --> F["Öncelikli Uç Alarmı<br/>CRITICAL / HIGH / MEDIUM"]
```

---

## Veri Seti Özeti (CIC-IoMT2024)

- **Toplam:** 24 CSV dosyası (**12 Train + 12 Resmi Test**), **1.949.587 ağ akışı** (`1.209.700` train, `739.887` resmi test).
- **Kapsam:** CIC-IoMT2024'teki **5 ana saldırı kategorisinin tamamı** (`DDoS`, `DoS`, `MQTT`, `Recon`, `Spoofing`) + `Benign`; 12 alt sınıfın her biri resmi test setinde 1'e 1 temsil edilir (Train–Test birebir örtüşme oranı yalnızca `%0.026`).
- **Sınıf Dengesizliği:** Test setinin %83'ü 4 büyük TCP/IP flood sınıfından oluştuğu için ana değerlendirme metriği olarak **Macro-F1** ve **Balanced Accuracy** kullanılmıştır.

---

## Temel Deney Sonuçları (Resmi Test Seti — 739.887 Akış)

### 1. Görevlere Göre Önerilen 1D-CNN Performansı

| Görev | Model | Accuracy | Balanced Acc | **Macro-F1** | ONNX Boyutu | Tek Akış (1-Thread CPU) | Akış/sn |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **2 Sınıf (`binary`)** | 1D-CNN (FP32) | **%99.78** | **%99.52** | **%98.87** | 216.9 KB | 0.0291 ms | 34.384 |
| **2 Sınıf (`binary`)** | 1D-CNN (**INT8 Static**) | %99.70 | %98.80 | %98.44 | **90.0 KB** | **0.0178 ms** | **56.205** |
| **6 Kategori (`6class`)** | HPO `T6` (42 öz., INT8 Dyn) | %81.78 | %86.32 | **%85.24** | **229.1 KB** | **0.0492 ms** | **20.339** |
| **6 Kategori (`6class`)** | HPO `T6` (**34 öz., FP32**) | %81.73 | **%86.82** | **%85.70** | 423.7 KB | 0.0546 ms | 18.307 |
| **6 Kategori (`6class`)** | ARP-Boost `T4` (Yüksek Recall) | %81.68 | **%87.06** | %84.20 | 413.8 KB | 0.0512 ms | 19.512 |
| **12 Alt Sınıf (`12class`)** | Optimize `T6` (INT8 Dyn) | %80.67 | %80.97 | **%79.43** | **229.8 KB** | **0.0497 ms** | **20.101** |

### 2. Referans Modellerle Karşılaştırma (`6class`, 42 Temiz Öznitelik)

| Model | Accuracy | Balanced Acc | **Macro-F1** | `Spoofing` F1 | Boyut (KB) | Tek Akış (ms) | Akış/sn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting (GBDT) | %81.86 | %87.24 | %85.75 | 0.6626 | 1.405.2 | 16.3155 | 61 |
| **Önerilen 1D-CNN (FP32)** | %81.81 | %86.39 | **%85.29** | 0.6431 | **413.8** | **0.0509** | **19.640** |
| **Önerilen 1D-CNN (INT8 Dynamic)** | %81.78 | %86.32 | **%85.24** | 0.6429 | **229.1** | **0.0492** | **20.339** |
| Compact MLP (94K, eşdeğer bütçe) | %81.23 | %85.61 | %83.51 | 0.6075 | 377.9 | 0.0102 | 98.358 |
| Random Forest (100 ağaç, d=18) | %81.14 | %85.30 | %81.01 | 0.4413 | 20.728.8 | 2.4726 | 404 |
| Logistic Regression | %74.98 | %79.46 | %73.79 | 0.2937 | 1.6 | 0.0465 | 21.505 |

### 3. Öznitelik Ablasyonu (`6class`, `T6` 1D-CNN)

| Varyant | Özellik | Accuracy | Balanced Acc | **Macro-F1** | `Spoofing` P / R / **F1** |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Hafif 34 Özellik (IAT + Seyrekler Yok)** | **34** | %81.73 | **%86.82** | **%85.70** | 0.609 / 0.735 / **0.666** |
| Temiz 42 Özellik (IAT Yok) | 42 | %81.81 | %86.39 | %85.29 | 0.581 / 0.721 / 0.643 |
| Sızıntılı 43 Özellik (`IAT` Dahil) | 43 | %81.88 | %86.74 | %85.88 *(yapay)* | 0.625 / 0.743 / 0.679 |

### 4. Canlı Uç Ağ Geçidi Demosu (1.995 Ham Akış, %75 Normal / %25 Saldırı)

| Mod | Toplam ONNX | 2. Aşama Bypass | Uçtan Uca Medyan | Hız (akış/sn) | 6-Sınıf Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Single FP32 (`6class`) | 413.8 KB | %0.0 | 0.1049 ms | 9.349 | %81.90 |
| **Cascaded Hibrit (`int8_static` + `int8_dynamic`)** | **319.0 KB** | **%74.8** | **0.0742 ms** | **11.120** | **%82.43** |

---

## Proje Dosya Yapısı

```text
├── config.py          # Yollar, regex etiketleme, sınıf haritaları ve FlowPreprocessor
├── preprocess.py      # 24 CSV okuma, float64 dedup, IAT/Drate/Srate temizliği ve ölçekleme
├── model.py           # Depthwise-Separable EdgeIoMT1DCNN, OnnxSafeAdaptiveMaxPool1d, FocalLoss
├── train.py           # Apple MPS/CUDA/CPU eğitim döngüsü, sınıf ağırlığı/boost, grafikler
├── evaluate.py        # Resmi test değerlendirmesi, Confusion Matrix, ONNX export ve CPU benchmark
├── run_pipeline.py    # Tek komutla uçtan uca (preprocess -> train -> evaluate) orkestratör
├── hpo.py             # Sıfır test sızıntılı 8 denemelik HPO ve Baz vs Optimize karşılaştırması
├── quantize.py        # FP32 -> INT8 Dynamic & Static (QDQ) nicemleme ve resmi test benchmarkı
├── edge_infer.py      # Gerçek zamanlı ham CSV -> alarm uç ağ geçidi ve hibrit cascaded demo
├── baselines.py       # 1D-CNN vs LogReg, Random Forest, HistGBDT ve eşdeğer MLP karşılaştırması
├── ablation.py        # IAT sızıntısı (43 öz.) ve seyrek eleme (34 öz.) ablasyon deneyleri
├── PROJE_RAPORU.md    # Akademik/sunum formatında detaylı deney ve tartışma raporu
├── requirements.txt   # Python bağımlılıkları
└── .gitignore         # datasets/, processed/, results/, .venv/ hariç tutma kuralları
```

---

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

> CIC-IoMT2024 Wi-Fi & MQTT CSV dosyalarını `datasets/train/` ve `datasets/test/` klasörlerine yerleştirin.

### 2. Veri Ön İşleme ve Uçtan Uca Eğitim
```bash
# Ön işleme (42 temiz özellik; 34 özellik için --drop-sparse ekleyin):
.venv/bin/python preprocess.py

# Tüm görevleri (binary, 6class, 12class) eğitip resmi test setinde değerlendir:
.venv/bin/python run_pipeline.py --task all --epochs 15
```

### 3. Hiperparametre Optimizasyonu (HPO)
```bash
.venv/bin/python hpo.py --task 6class
```

### 4. INT8 Nicemleme ve Hibrit Canlı Uç Demosu
```bash
.venv/bin/python quantize.py
.venv/bin/python edge_infer.py --mode cascaded --stage2-task 6class --precision hybrid --n-flows 2000 --benign-ratio 0.75
```

### 5. Referans Model Karşılaştırması ve Ablasyonlar
```bash
.venv/bin/python baselines.py --task 6class --mlp-epochs 15
.venv/bin/python ablation.py --task 6class --epochs 12
```

Detaylı bilimsel değerlendirme, hata matrisi yorumları ve akademik tartışmalar için [PROJE_RAPORU.md](PROJE_RAPORU.md) dosyasına bakabilirsiniz.
