"""Aşama 2 — Bilimsel Ablasyon Deneyleri (IAT Zaman Damgası Sızıntısı + 34 Öznitelik Seyrek Eleme).

Mevcut temiz 42 öznitelikli processed/ klasörüne HİÇ dokunmadan iki kontrollü deney yürütür:
1. IAT Sızıntı Ablasyonu (43 özellik, --keep-iat):
   - CIC-IoMT2024'teki IAT sütununun Eylül 2023 oturum zaman damgasını sızdırarak skorları
     nasıl yapay şişirdiğini (ve ARP_Spoofing_test pencere kayması etkisini) sayısal kanıtlar.
2. Seyrek Öznitelik Elemesi (34 özellik, --drop-sparse):
   - Verinin %99.9+'ında sıfır olan 8 sütunu çıkararak uç cihaz için daha küçük öznitelik
     vektörünün doğruluk/hız etkisini ölçer.

Çıktılar:
    results/stage2/ablation_report_<task>.json
    results/stage2/ablation_summary_<task>.png

Örnek kullanım:
    .venv/bin/python ablation.py --task 6class --epochs 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PROCESSED_DIR, RESULTS_DIR
from evaluate import evaluate_model
from preprocess import run_preprocessing
from train import train_model


def load_clean_42_reference(task: str) -> dict[str, Any] | None:
    """Mevcut temiz 42 öznitelikli (IAT yok) T6 modelinin sonuçlarını yükler."""
    cand = (
        RESULTS_DIR / "hpo" / "6class" / "best_optimized" / "test_metrics.json"
        if task == "6class"
        else RESULTS_DIR / task / "test_metrics.json"
    )
    if not cand.exists():
        return None
    with open(cand, "r", encoding="utf-8") as fp:
        return json.load(fp)


def run_ablation_variant(
    slug: str,
    title: str,
    task: str,
    keep_iat: bool,
    drop_sparse: bool,
    epochs: int,
    device_name: str,
    force: bool = False,
) -> dict[str, Any]:
    """Ayrı processed/ablation_<slug> dizininde ön işleme + T6 1D-CNN eğitim + resmi test yapar."""
    proc_dir = PROCESSED_DIR / f"ablation_{slug}"
    out_dir = RESULTS_DIR / "stage2" / f"ablation_{task}_{slug}"

    print("\n" + "#" * 95)
    print(f"ABLASYON DENEYİ: {title} (keep_iat={keep_iat}, drop_sparse={drop_sparse})")
    print("#" * 95)

    if force or not (proc_dir / "X_train.npy").exists():
        run_preprocessing(
            val_ratio=0.15,
            drop_sparse=drop_sparse,
            keep_iat=keep_iat,
            output_dir=proc_dir,
        )

    metrics_path = out_dir / "test_metrics.json"
    ckpt_path = out_dir / "best_model.pt"

    if not force and metrics_path.exists():
        print(f"  Mevcut değerlendirme bulundu, yeniden kullanılıyor: {metrics_path}")
        with open(metrics_path, "r", encoding="utf-8") as fp:
            metrics = json.load(fp)
        metrics["ablation_title"] = title
        return metrics

    if force or not ckpt_path.exists():
        train_model(
            task=task,
            epochs=epochs,
            batch_size=2048,
            lr=1.5e-3,
            weight_decay=1e-4,
            weight_power=0.35,
            focal_gamma=1.5,
            dropout=0.15,
            base_channels=48,
            kernel_size=5,
            fc_dim=128,
            patience=5,
            device_name=device_name,
            processed_dir=proc_dir,
            out_dir=out_dir,
            save_plots=True,
            verbose=True,
        )
    else:
        print(f"  Eğitilmiş model bulundu, doğrudan değerlendiriliyor: {ckpt_path}")

    metrics = evaluate_model(
        task=task,
        device_name=device_name,
        processed_dir=proc_dir,
        out_dir=out_dir,
    )
    metrics["ablation_title"] = title
    return metrics


def plot_ablation(entries: list[tuple[str, dict[str, Any]]], out_path: Path, task: str) -> None:
    """Temiz 42 vs IAT Sızıntılı 43 vs Seyrek-Elenmiş 34 karşılaştırma grafiği."""
    class_names = entries[0][1]["class_names"]
    fig, axes = plt.subplots(1, 2, figsize=(max(14, len(class_names) * 1.4), 5.2))

    # Sol: Genel Metrikler
    m_keys = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Acc"), ("macro_f1", "Macro-F1")]
    x = np.arange(len(m_keys))
    w = 0.78 / len(entries)
    for i, (lbl, m) in enumerate(entries):
        vals = [m[k] * 100.0 for k, _ in m_keys]
        off = (i - (len(entries) - 1) / 2.0) * w
        bars = axes[0].bar(x + off, vals, width=w, label=lbl)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([t for _, t in m_keys])
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Skor (%)")
    axes[0].set_title(f"Ablasyon: Genel Resmi Test Metrikleri ({task})")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Sağ: Sınıf Bazlı F1
    xc = np.arange(len(class_names))
    wc = 0.80 / len(entries)
    for i, (lbl, m) in enumerate(entries):
        f1s = [m["per_class_report"][c]["f1-score"] * 100.0 for c in class_names]
        off = (i - (len(entries) - 1) / 2.0) * wc
        axes[1].bar(xc + off, f1s, width=wc, label=lbl)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(class_names, rotation=25, ha="right", fontsize=9)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("F1-Skoru (%)")
    axes[1].set_title(f"Ablasyon: Sınıf Bazlı F1 ({task})")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="IAT Sızıntı ve 34-Öznitelik Ablasyon Deneyleri")
    parser.add_argument("--task", choices=["binary", "6class", "12class"], default="6class")
    parser.add_argument("--epochs", type=int, default=12, help="Her ablasyon modeli için epoch (varsayılan: 12)")
    parser.add_argument("--skip-iat", action="store_true", help="IAT sızıntı deneyini atla")
    parser.add_argument("--skip-sparse", action="store_true", help="34-öznitelik deneyini atla")
    parser.add_argument("--force", action="store_true", help="Mevcut ablasyon modellerini sıfırdan yeniden eğit")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    args = parser.parse_args()

    out_dir = RESULTS_DIR / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[tuple[str, dict[str, Any]]] = []
    clean_ref = load_clean_42_reference(args.task)
    if clean_ref is not None:
        entries.append(("Temiz 42 Özellik (IAT Yok)", clean_ref))

    if not args.skip_iat:
        iat_res = run_ablation_variant(
            slug="with_iat_43",
            title="43 Özellik (IAT Zaman Damgası Dahil — Sızıntılı)",
            task=args.task,
            keep_iat=True,
            drop_sparse=False,
            epochs=args.epochs,
            device_name=args.device,
            force=args.force,
        )
        entries.append(("Sızıntılı 43 Özellik (IAT Dahil)", iat_res))

    if not args.skip_sparse:
        sparse_res = run_ablation_variant(
            slug="drop_sparse_34",
            title="34 Özellik (IAT + 8 Seyrek Sütun Çıkarılmış)",
            task=args.task,
            keep_iat=False,
            drop_sparse=True,
            epochs=args.epochs,
            device_name=args.device,
            force=args.force,
        )
        entries.append(("Hafif 34 Özellik (Seyrekler Yok)", sparse_res))

    arp_key = "Spoofing" if args.task == "6class" else ("ARP_Spoofing" if args.task == "12class" else None)
    print("\n" + "=" * 108)
    print(f"ABLASYON ÖZET TABLOSU — Resmi Test Seti ({args.task})")
    print("=" * 108)
    arp_hdr = f"{arp_key} P/R/F1" if arp_key else "-"
    print(f"{'Varyant':<36} {'Özellik':>8} {'Acc':>7} {'BalAcc':>8} {'MacroF1':>9} {arp_hdr:>22} {'ms/akış':>9}")
    print("-" * 108)
    for lbl, m in entries:
        if arp_key and arp_key in m["per_class_report"]:
            a = m["per_class_report"][arp_key]
            arp_s = f"{a['precision']:.3f}/{a['recall']:.3f}/{a['f1-score']:.3f}"
        else:
            arp_s = "-"
        lat = m["edge_benchmark"]["cpu_1thread_single_flow_median_ms"]
        print(
            f"{lbl:<36} {m['num_features']:>8d} {m['accuracy']:>7.4f} {m['balanced_accuracy']:>8.4f} "
            f"{m['macro_f1']:>9.4f} {arp_s:>22} {lat:>9.4f}"
        )
    print("=" * 108)

    report = {"task": args.task, "variants": {lbl: m for lbl, m in entries}}
    json_path = out_dir / f"ablation_report_{args.task}.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    if len(entries) >= 2:
        png_path = out_dir / f"ablation_summary_{args.task}.png"
        plot_ablation(entries, png_path, task=args.task)
        print(f"Ablasyon Raporu: {json_path}\nAblasyon Grafiği: {png_path}")


if __name__ == "__main__":
    main()
