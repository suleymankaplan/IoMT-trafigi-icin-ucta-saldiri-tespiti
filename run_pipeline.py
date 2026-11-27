"""Uçtan uca IoMT 1D-CNN saldırı tespiti pipeline'ı (Ön İşleme -> Eğitim -> Değerlendirme).

Örnek kullanımlar:
    python run_pipeline.py --task 6class
    python run_pipeline.py --task all --epochs 15
    python run_pipeline.py --task 12class --skip-preprocess
"""

from __future__ import annotations

import argparse
import json

from config import PROCESSED_DIR, RESULTS_DIR
from evaluate import evaluate_model
from preprocess import run_preprocessing
from train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="CIC-IoMT2024 uçta 1D-CNN saldırı tespiti pipeline")
    parser.add_argument(
        "--task",
        choices=["binary", "6class", "12class", "all"],
        default="all",
        help="Çalıştırılacak sınıflandırma görevi (varsayılan: all)",
    )
    parser.add_argument("--skip-preprocess", action="store_true", help="Mevcut processed/ klasörünü kullan")
    parser.add_argument("--drop-sparse", action="store_true", help="8 aşırı seyrek sütunu da çıkar (42 -> 34)")
    parser.add_argument("--keep-iat", action="store_true", help="IAT sütununu tut (ablation/karşılaştırma için)")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-power", type=float, default=0.5)
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    args = parser.parse_args()

    if not args.skip_preprocess or not (PROCESSED_DIR / "X_train.npy").exists():
        run_preprocessing(
            val_ratio=args.val_ratio,
            drop_sparse=args.drop_sparse,
            keep_iat=args.keep_iat,
            max_per_class=args.max_per_class,
        )

    tasks = ["binary", "6class", "12class"] if args.task == "all" else [args.task]
    summary = {}

    for task in tasks:
        train_model(
            task=task,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_power=args.weight_power,
            focal_gamma=args.focal_gamma,
            patience=args.patience,
            device_name=args.device,
        )
        metrics = evaluate_model(task=task, device_name=args.device)
        summary[task] = {
            "accuracy": round(metrics["accuracy"], 4),
            "balanced_accuracy": round(metrics["balanced_accuracy"], 4),
            "macro_f1": round(metrics["macro_f1"], 4),
            "weighted_f1": round(metrics["weighted_f1"], 4),
            "params": metrics["model_params"],
            "onnx_size_kb": metrics["edge_benchmark"]["onnx_size_kb"],
            "single_flow_median_ms": metrics["edge_benchmark"]["cpu_1thread_single_flow_median_ms"],
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print("GENEL ÖZET TABLOSU (Resmi Test Seti + Uç Performansı)")
    print("=" * 90)
    print(f"{'Görev':<10} {'Accuracy':>10} {'BalAcc':>10} {'Macro-F1':>10} {'Param':>9} {'ONNX(KB)':>10} {'ms/akış':>10}")
    print("-" * 75)
    for task, s in summary.items():
        print(
            f"{task:<10} {s['accuracy']:>10.4f} {s['balanced_accuracy']:>10.4f} "
            f"{s['macro_f1']:>10.4f} {s['params']:>9,} {s['onnx_size_kb']:>10.1f} "
            f"{s['single_flow_median_ms']:>10.4f}"
        )


if __name__ == "__main__":
    main()
