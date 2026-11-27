"""CIC-IoMT2024 veri seti ön işleme pipeline'ı.

Adımlar:
1. datasets/train ve datasets/test altındaki tüm CSV'leri okur ve dosya adından etiketler.
2. Train ve test sınıflarının birebir eşleştiğini doğrular.
3. Drate (sabit 0) ve Srate (Rate ile %100 aynı) sütunlarını çıkarır (opsiyonel --drop-sparse).
4. Train dosyalarındaki birebir tekrar eden satırları (örn. Recon-Port_Scan) temizler.
5. Train verisini 12 sınıfa göre tabakalı (stratified) şekilde Train/Val olarak böler.
6. FlowPreprocessor (signed-log1p + StandardScaler) YALNIZCA X_train üzerinde fit edilir.
7. İşlenmiş float32 dizilerini, scaler'ı ve detaylı özet raporunu processed/ klasörüne kaydeder.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CLASSES_12,
    DROP_COLUMNS,
    HEAVY_TAILED_COLUMNS,
    LEAKAGE_COLUMNS,
    PROCESSED_DIR,
    RANDOM_SEED,
    SPARSE_COLUMNS,
    TASK_CLASS_NAMES,
    TEST_DIR,
    TRAIN_DIR,
    FlowPreprocessor,
    map_labels,
    parse_class_from_filename,
)


def compute_class_weights(y: np.ndarray, num_classes: int, power: float = 0.5) -> list[float]:
    """Dengesiz sınıflar için yumuşatılmış ters-frekans ağırlıkları hesaplar.

    power=0.5 (karekök ters frekans): Küçük sınıfların Recall'unu yükseltirken
    Precision'ın çökmesini engeller. power=1.0 tam dengeli ağırlık verir.
    """
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    total = float(len(y))
    raw = np.where(counts > 0, total / (num_classes * np.maximum(counts, 1.0)), 0.0)
    weights = np.power(raw, power)
    # Ortalama ağırlığı 1.0'a normalize et (öğrenme oranı ölçeği sabit kalsın)
    nonzero = weights > 0
    if np.any(nonzero):
        weights[nonzero] /= np.mean(weights[nonzero])
    return [round(float(w), 6) for w in weights]


def load_split(
    split_dir: Path,
    drop_cols: list[str],
    deduplicate: bool,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Belirtilen klasördeki tüm CSV'leri float32 olarak yükler ve etiketler."""
    csv_files = sorted(split_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"{split_dir} içinde hiç CSV dosyası bulunamadı.")

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    feature_names: list[str] | None = None
    per_file_stats: list[dict[str, Any]] = []
    seen_classes: set[str] = set()

    for csv_path in csv_files:
        cls_name = parse_class_from_filename(csv_path.name)
        if cls_name not in CLASSES_12:
            raise ValueError(
                f"Beklenmeyen sınıf adı {cls_name!r} ({csv_path.name}). "
                f"config.py içindeki CLASSES_12 listesini güncelleyin."
            )
        cls_idx = CLASSES_12.index(cls_name)
        seen_classes.add(cls_name)

        df = pd.read_csv(csv_path, dtype=np.float64)
        raw_rows = len(df)

        # Gereksiz sütunları çıkar (Pandas 3+ uyumlu, inplace olmadan)
        cols_to_drop = [c for c in drop_cols if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        if feature_names is None:
            feature_names = list(df.columns)
        elif list(df.columns) != feature_names:
            raise ValueError(f"Sütun uyumsuzluğu: {csv_path.name}")

        # Güvenlik amaçlı NaN / Inf temizliği
        arr = df.to_numpy(dtype=np.float64, copy=False)
        invalid_mask = ~np.isfinite(arr).all(axis=1)
        invalid_rows = int(invalid_mask.sum())
        if invalid_rows > 0:
            df = df.loc[~invalid_mask].reset_index(drop=True)

        # Tekrar eden satır kontrolü (float64 tam hassasiyetle) ve train için temizleme
        dup_mask = df.duplicated(keep="first")
        dup_rows = int(dup_mask.sum())
        if deduplicate and dup_rows > 0:
            df = df.loc[~dup_mask].reset_index(drop=True)

        clean_rows = len(df)
        x_parts.append(df.to_numpy(dtype=np.float64, copy=True))
        y_parts.append(np.full(clean_rows, cls_idx, dtype=np.int64))

        per_file_stats.append(
            {
                "file": csv_path.name,
                "class": cls_name,
                "raw_rows": raw_rows,
                "invalid_rows_removed": invalid_rows,
                "duplicate_rows_found": dup_rows,
                "duplicate_rows_removed": dup_rows if deduplicate else 0,
                "final_rows": clean_rows,
            }
        )
        print(
            f"  [{split_name:<5}] {csv_path.name:<46} -> {cls_name:<25} "
            f"| {raw_rows:>7,} -> {clean_rows:>7,} satır (dup: {dup_rows:,})"
        )
        del df
        gc.collect()

    assert feature_names is not None
    X = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    del x_parts, y_parts
    gc.collect()

    stats = {
        "num_files": len(csv_files),
        "classes": sorted(seen_classes),
        "total_raw_rows": sum(s["raw_rows"] for s in per_file_stats),
        "total_final_rows": int(len(y)),
        "per_file": per_file_stats,
    }
    return X, y, feature_names, stats


def cap_training_samples(
    X: np.ndarray,
    y: np.ndarray,
    max_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """İsteğe bağlı olarak yalnızca X_train içinde sınıf başına maksimum örnek sayısını sınırlar."""
    rng = np.random.default_rng(seed)
    selected_indices: list[np.ndarray] = []
    for cls_idx in range(len(CLASSES_12)):
        idx = np.flatnonzero(y == cls_idx)
        if len(idx) > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        selected_indices.append(idx)
    all_idx = np.concatenate(selected_indices)
    rng.shuffle(all_idx)
    return X[all_idx], y[all_idx]


def run_preprocessing(
    val_ratio: float = 0.15,
    drop_sparse: bool = False,
    keep_iat: bool = False,
    max_per_class: int | None = None,
    output_dir: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Tüm ön işleme akışını çalıştırır ve çıktıları diske kaydeder."""
    output_dir.mkdir(parents=True, exist_ok=True)

    drop_cols = list(DROP_COLUMNS)
    if not keep_iat:
        drop_cols.extend(LEAKAGE_COLUMNS)
    if drop_sparse:
        drop_cols.extend(SPARSE_COLUMNS)

    print("=" * 90)
    print("1/4 | Eğitim (train) CSV dosyaları yükleniyor ve tekrarlar temizleniyor...")
    print("=" * 90)
    X_train_full, y_train_full, feat_train, train_stats = load_split(
        TRAIN_DIR, drop_cols=drop_cols, deduplicate=True, split_name="TRAIN"
    )

    print("\n" + "=" * 90)
    print("2/4 | Resmi test CSV dosyaları yükleniyor (test bütünlüğü korunuyor)...")
    print("=" * 90)
    X_test, y_test, feat_test, test_stats = load_split(
        TEST_DIR, drop_cols=drop_cols, deduplicate=False, split_name="TEST"
    )

    if feat_train != feat_test:
        raise ValueError("Train ve Test öznitelik sütunları eşleşmiyor!")
    if set(train_stats["classes"]) != set(test_stats["classes"]):
        raise ValueError(
            f"Train ve Test sınıfları eşleşmiyor! "
            f"Train: {train_stats['classes']} | Test: {test_stats['classes']}"
        )

    print("\n" + "=" * 90)
    print(f"3/4 | Stratified Train/Val ayrımı (val_ratio={val_ratio:.2f}) ve ölçekleme...")
    print("=" * 90)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_ratio,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )
    del X_train_full, y_train_full
    gc.collect()

    if max_per_class is not None and max_per_class > 0:
        before_cap = len(y_train)
        X_train, y_train = cap_training_samples(X_train, y_train, max_per_class, RANDOM_SEED)
        print(f"  Train undersampling uygulandı (tavan={max_per_class:,}/sınıf): {before_cap:,} -> {len(y_train):,}")

    log_indices = [i for i, col in enumerate(feat_train) if col in HEAVY_TAILED_COLUMNS]
    preprocessor = FlowPreprocessor(log_indices=log_indices, clip_value=20.0)

    # SADECE X_train üzerinde fit!
    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    print(f"  Öznitelik sayısı   : {len(feat_train)} (çıkarılan: {drop_cols})")
    print(f"  signed_log1p sütun : {len(log_indices)} adet")
    print(f"  X_train şekli      : {X_train.shape} | dtype={X_train.dtype}")
    print(f"  X_val şekli        : {X_val.shape} | dtype={X_val.dtype}")
    print(f"  X_test şekli       : {X_test.shape} | dtype={X_test.dtype}")

    print("\n" + "=" * 90)
    print(f"4/4 | İşlenmiş veriler {output_dir} klasörüne kaydediliyor...")
    print("=" * 90)
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "feature_names": feat_train,
            "dropped_columns": drop_cols,
            "classes_12": CLASSES_12,
        },
        output_dir / "preprocessor.joblib",
    )

    # Görev bazlı dağılım ve önerilen sınıf ağırlıklarını kaydet
    task_summaries: dict[str, Any] = {}
    for task_name, cls_names in TASK_CLASS_NAMES.items():
        yt = map_labels(y_train, task_name)
        yv = map_labels(y_val, task_name)
        yte = map_labels(y_test, task_name)
        n_cls = len(cls_names)
        task_summaries[task_name] = {
            "class_names": cls_names,
            "train_counts": {c: int(np.sum(yt == i)) for i, c in enumerate(cls_names)},
            "val_counts": {c: int(np.sum(yv == i)) for i, c in enumerate(cls_names)},
            "test_counts": {c: int(np.sum(yte == i)) for i, c in enumerate(cls_names)},
            "weights_sqrt": compute_class_weights(yt, n_cls, power=0.5),
            "weights_balanced": compute_class_weights(yt, n_cls, power=1.0),
        }

    metadata = {
        "random_seed": RANDOM_SEED,
        "val_ratio": val_ratio,
        "drop_sparse": drop_sparse,
        "keep_iat": keep_iat,
        "max_per_class": max_per_class,
        "num_features": len(feat_train),
        "feature_names": feat_train,
        "dropped_columns": drop_cols,
        "log_transformed_columns": [feat_train[i] for i in log_indices],
        "splits": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "train_load_stats": train_stats,
        "test_load_stats": test_stats,
        "tasks": task_summaries,
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2, ensure_ascii=False)

    print("Ön işleme başarıyla tamamlandı!")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIC-IoMT2024 veri ön işleme aracı")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Train içinden doğrulama oranı (varsayılan: 0.15)")
    parser.add_argument(
        "--drop-sparse",
        action="store_true",
        help="Verinin %%99.9+'ında sıfır olan 8 seyrek sütunu da çıkar (42 -> 34 özellik)",
    )
    parser.add_argument(
        "--keep-iat",
        action="store_true",
        help="IAT sütununu tut (uyarı: CIC-IoMT2024 oturum zaman damgası sızıntısı içerir)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="İsteğe bağlı: Yalnızca train setinde sınıf başına maksimum örnek sayısı",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_preprocessing(
        val_ratio=args.val_ratio,
        drop_sparse=args.drop_sparse,
        keep_iat=args.keep_iat,
        max_per_class=args.max_per_class,
    )
