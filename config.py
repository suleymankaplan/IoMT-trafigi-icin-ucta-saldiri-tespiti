"""Proje genel ayarları, yollar, etiket haritaları ve öznitelik dönüşümleri."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

# Proje dizin yolları (çalışma dizininden bağımsız olarak bu dosyanın konumu esas alınır)
PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
TRAIN_DIR = DATASETS_DIR / "train"
TEST_DIR = DATASETS_DIR / "test"
PROCESSED_DIR = PROJECT_ROOT / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_SEED = 42

# Kesinlikle çıkarılacak fazlalık sütunlar:
# - Drate: Tüm 1.95M satırda 0.0 (sıfır varyans)
# - Srate: Tüm dosyalarda Rate ile %100 birebir aynı
DROP_COLUMNS = ["Drate", "Srate"]

# CIC-IoMT2024 zaman damgası sızıntısı (timestamp leakage) taşıyan sütun:
# IAT sütunu gerçek paketler arası süre yerine Eylül 2023 Unix epoch/pencere değeri (~1.69e8 ve ~8.47e7)
# içerir; saldırıların kayıt saatini sızdırır ve ARP_Spoofing train (1.69e8) ile test (8.47e7) arasında
# dağılım kaymasına yol açar. Gerçekçi uç dağıtımı için varsayılan olarak çıkarılır (--keep-iat ile tutulabilir).
LEAKAGE_COLUMNS = ["IAT"]

# Opsiyonel: Verinin %99.9+'ında sıfır olan çok seyrek sütunlar (--drop-sparse ile çıkarılabilir)
SPARSE_COLUMNS = [
    "ece_flag_number",
    "cwr_flag_number",
    "DHCP",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "IGMP",
]

# Ağır kuyruklu (heavy-tailed) ve geniş aralıklı sürekli sütunlar (signed_log1p uygulanır)
HEAVY_TAILED_COLUMNS = [
    "Header_Length",
    "Rate",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Magnitue",
    "Radius",
    "Covariance",
    "Variance",
    "Weight",
]

# 12 alt sınıfın sabit sıralaması (Benign her zaman 0)
CLASSES_12 = [
    "Benign",
    "ARP_Spoofing",
    "MQTT-DDoS-Connect_Flood",
    "MQTT-DDoS-Publish_Flood",
    "MQTT-DoS-Connect_Flood",
    "MQTT-DoS-Publish_Flood",
    "MQTT-Malformed_Data",
    "Recon-Port_Scan",
    "TCP_IP-DDoS-SYN",
    "TCP_IP-DDoS-UDP",
    "TCP_IP-DoS-SYN",
    "TCP_IP-DoS-UDP",
]

# 6 ana kategori (CIC-IoMT2024'ün 5 saldırı kategorisi + Benign)
CLASSES_6 = [
    "Benign",
    "DDoS",
    "DoS",
    "MQTT",
    "Recon",
    "Spoofing",
]

# 2 sınıf (İkili saldırı tespiti)
CLASSES_BINARY = [
    "Benign",
    "Attack",
]

# 12 alt sınıf -> 6 ana kategori eşlemesi
CLASS12_TO_CLASS6 = {
    "Benign": "Benign",
    "ARP_Spoofing": "Spoofing",
    "MQTT-DDoS-Connect_Flood": "MQTT",
    "MQTT-DDoS-Publish_Flood": "MQTT",
    "MQTT-DoS-Connect_Flood": "MQTT",
    "MQTT-DoS-Publish_Flood": "MQTT",
    "MQTT-Malformed_Data": "MQTT",
    "Recon-Port_Scan": "Recon",
    "TCP_IP-DDoS-SYN": "DDoS",
    "TCP_IP-DDoS-UDP": "DDoS",
    "TCP_IP-DoS-SYN": "DoS",
    "TCP_IP-DoS-UDP": "DoS",
}

TASK_CLASS_NAMES = {
    "binary": CLASSES_BINARY,
    "6class": CLASSES_6,
    "12class": CLASSES_12,
}


def parse_class_from_filename(filename: str) -> str:
    """CIC-IoMT2024 dosya adından standart sınıf etiketini çıkarır.

    Örnekler:
        TCP_IP-DDoS-SYN1_train.pcap.csv -> TCP_IP-DDoS-SYN
        TCP_IP-DDoS-SYN_test.pcap.csv   -> TCP_IP-DDoS-SYN
        TCP_IP-DDoS-UDP1_test.pcap.csv  -> TCP_IP-DDoS-UDP
        Benign_train.pcap.csv           -> Benign
    """
    name = Path(filename).name
    name = re.sub(r"\.pcap\.csv$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\.csv$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"_(train|test)$", "", name, flags=re.IGNORECASE)
    # Train/test dosyalarındaki parça numaralarını (örn. SYN1, UDP1) temizle
    name = re.sub(r"\d+$", "", name)
    return name


def map_labels(y_12: np.ndarray, task: str) -> np.ndarray:
    """12 sınıflı tam sayı etiketlerini seçilen görev (binary/6class/12class) etiketlerine dönüştürür."""
    if task == "12class":
        return y_12.astype(np.int64, copy=False)
    if task == "binary":
        return (y_12 != 0).astype(np.int64)
    if task == "6class":
        lut = np.array(
            [CLASSES_6.index(CLASS12_TO_CLASS6[c]) for c in CLASSES_12],
            dtype=np.int64,
        )
        return lut[y_12]
    raise ValueError(f"Desteklenmeyen görev tipi: {task!r}. Seçenekler: binary, 6class, 12class")


class FlowPreprocessor(BaseEstimator, TransformerMixin):
    """Ağır kuyruklu ağ akışı öznitelikleri için signed-log1p + StandardScaler + kırpma dönüşümü.

    Negatif IAT değerlerini güvenli işler (sign(x) * log1p(|x|)) ve
    yalnızca eğitim setinde fit edilerek veri sızıntısını önler.
    """

    def __init__(
        self,
        log_indices: Sequence[int] | None = None,
        clip_value: float = 20.0,
    ) -> None:
        self.log_indices = list(log_indices) if log_indices is not None else []
        self.clip_value = clip_value
        self.scaler_ = StandardScaler()

    def _apply_signed_log(self, X: np.ndarray) -> np.ndarray:
        X_out = np.asarray(X, dtype=np.float64).copy()
        if self.log_indices:
            vals = X_out[:, self.log_indices]
            X_out[:, self.log_indices] = np.sign(vals) * np.log1p(np.abs(vals))
        return X_out

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FlowPreprocessor":
        X_log = self._apply_signed_log(X)
        self.scaler_.fit(X_log)
        # Sabit/sıfır varyanslı sütun varsa bölme hatasını engelle
        self.scaler_.scale_ = np.where(self.scaler_.scale_ == 0.0, 1.0, self.scaler_.scale_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_log = self._apply_signed_log(X)
        X_scaled = self.scaler_.transform(X_log)
        if self.clip_value is not None and self.clip_value > 0:
            np.clip(X_scaled, -self.clip_value, self.clip_value, out=X_scaled)
        return X_scaled.astype(np.float32)
