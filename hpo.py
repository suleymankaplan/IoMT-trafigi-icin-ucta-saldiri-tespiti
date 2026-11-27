"""EdgeIoMT1DCNN için sistematik Hiperparametre Optimizasyonu (HPO) ve Baz vs Optimize karşılaştırması.

Bilimsel Metodoloji (Sıfır Test Sızıntısı):
1. Tüm hiperparametre denemeleri YALNIZCA doğrulama (X_val / y_val) setindeki
   Val Macro-F1 ve azınlık sınıf (ARP_Spoofing / Spoofing) F1 skorlarıyla karşılaştırılır.
2. En yüksek Val Macro-F1'i veren konfigürasyon (ve karşılaştırma için en iyi ARP-boostlu
   konfigürasyon farklıysa o da) daha uzun epoch ile tam eğitilir.
3. Yalnızca seçilen final model(ler), dokunulmamış resmi test setinde değerlendirilir ve
   results/<task>/test_metrics.json içindeki baz modelle yan yana karşılaştırılır.

Örnek kullanımlar:
    .venv/bin/python hpo.py --task 6class
    .venv/bin/python hpo.py --task 12class
    .venv/bin/python hpo.py --task all
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PROCESSED_DIR, RESULTS_DIR, TASK_CLASS_NAMES, map_labels
from evaluate import evaluate_model
from train import train_model


def get_search_space(task: str) -> list[dict[str, Any]]:
    """Göreve özel hedefli hiperparametre arama uzayını döndürür.

    Arama eksenleri:
    - Azınlık sınıf ağırlık çarpanı (ARP_Spoofing / Spoofing boost, 12class'ta Malformed & Publish)
    - weight_power (0.35 - 0.75) ve focal_gamma (0.0 - 2.0) + label_smoothing
    - 1D-CNN mimarisi: base_channels (24/32/40/48), kernel_size (3/5), fc_dim (64/96/128), dropout
    - Optimizasyon: lr, batch_size, weight_decay
    """
    arp_key = "Spoofing" if task == "6class" else ("ARP_Spoofing" if task == "12class" else None)

    def make_boost(arp_mult: float, extra_12: dict[str, float] | None = None) -> dict[str, float]:
        b: dict[str, float] = {}
        if arp_key is not None and arp_mult != 1.0:
            b[arp_key] = arp_mult
        if task == "12class" and extra_12:
            b.update(extra_12)
        return b

    return [
        {
            "name": "T1_arp_boost_1.8x",
            "desc": "Baz mimari + ARP_Spoofing/Spoofing ağırlığı x1.8",
            "base_channels": 32,
            "kernel_size": 3,
            "fc_dim": 96,
            "dropout": 0.25,
            "lr": 1.5e-3,
            "batch_size": 2048,
            "weight_decay": 1e-4,
            "weight_power": 0.50,
            "focal_gamma": 1.0,
            "label_smoothing": 0.0,
            "class_boost": make_boost(1.8, {"MQTT-Malformed_Data": 1.4, "MQTT-DDoS-Publish_Flood": 1.4}),
        },
        {
            "name": "T2_arp_boost_2.5x_focal2",
            "desc": "Yüksek azınlık vurgusu (ARP x2.5) + Focal gamma=2.0",
            "base_channels": 32,
            "kernel_size": 3,
            "fc_dim": 96,
            "dropout": 0.20,
            "lr": 1.5e-3,
            "batch_size": 2048,
            "weight_decay": 1e-4,
            "weight_power": 0.60,
            "focal_gamma": 2.0,
            "label_smoothing": 0.0,
            "class_boost": make_boost(2.5, {"MQTT-Malformed_Data": 1.6, "MQTT-DDoS-Publish_Flood": 1.6}),
        },
        {
            "name": "T3_balanced_wp075",
            "desc": "Güçlü ters-frekans dengeleme (weight_power=0.75)",
            "base_channels": 32,
            "kernel_size": 3,
            "fc_dim": 96,
            "dropout": 0.20,
            "lr": 1.2e-3,
            "batch_size": 2048,
            "weight_decay": 1e-4,
            "weight_power": 0.75,
            "focal_gamma": 1.0,
            "label_smoothing": 0.0,
            "class_boost": make_boost(1.3),
        },
        {
            "name": "T4_wider_k5_arp1.5x",
            "desc": "Geniş çekirdek k=5 + 48 kanal + ARP x1.5 + Focal 1.5",
            "base_channels": 48,
            "kernel_size": 5,
            "fc_dim": 128,
            "dropout": 0.20,
            "lr": 1.2e-3,
            "batch_size": 2048,
            "weight_decay": 2e-4,
            "weight_power": 0.50,
            "focal_gamma": 1.5,
            "label_smoothing": 0.0,
            "class_boost": make_boost(1.5, {"MQTT-DDoS-Publish_Flood": 1.5, "TCP_IP-DoS-UDP": 1.2}),
        },
        {
            "name": "T5_k5_wce_smooth",
            "desc": "k=5 + 40 kanal + saf Weighted CE + label_smoothing=0.02 + ARP x1.6",
            "base_channels": 40,
            "kernel_size": 5,
            "fc_dim": 128,
            "dropout": 0.20,
            "lr": 2.0e-3,
            "batch_size": 4096,
            "weight_decay": 1e-4,
            "weight_power": 0.50,
            "focal_gamma": 0.0,
            "label_smoothing": 0.02,
            "class_boost": make_boost(1.6, {"MQTT-DDoS-Publish_Flood": 1.5}),
        },
        {
            "name": "T6_precision_focus_k5",
            "desc": "Daha yumuşak ağırlık (wp=0.35) + k=5 + 48 kanal (Spoofing Precision odaklı)",
            "base_channels": 48,
            "kernel_size": 5,
            "fc_dim": 128,
            "dropout": 0.15,
            "lr": 1.5e-3,
            "batch_size": 2048,
            "weight_decay": 1e-4,
            "weight_power": 0.35,
            "focal_gamma": 1.5,
            "label_smoothing": 0.0,
            "class_boost": make_boost(1.0),
        },
        {
            "name": "T7_ultra_edge_k5_arp1.8x",
            "desc": "Ultra hafif uç modeli (24 kanal, k=5) + ARP x1.8",
            "base_channels": 24,
            "kernel_size": 5,
            "fc_dim": 64,
            "dropout": 0.15,
            "lr": 2.0e-3,
            "batch_size": 2048,
            "weight_decay": 1e-4,
            "weight_power": 0.55,
            "focal_gamma": 1.5,
            "label_smoothing": 0.0,
            "class_boost": make_boost(1.8, {"MQTT-Malformed_Data": 1.4}),
        },
        {
            "name": "T8_fine_bs1024_arp2x",
            "desc": "Küçük batch (1024) + 48 kanal + k=3 + ARP x2.0 + wd=3e-4",
            "base_channels": 48,
            "kernel_size": 3,
            "fc_dim": 128,
            "dropout": 0.20,
            "lr": 1.0e-3,
            "batch_size": 1024,
            "weight_decay": 3e-4,
            "weight_power": 0.55,
            "focal_gamma": 1.5,
            "label_smoothing": 0.0,
            "class_boost": make_boost(2.0, {"MQTT-DDoS-Publish_Flood": 1.5, "TCP_IP-DoS-UDP": 1.2}),
        },
    ]


def plot_comparison(
    baseline: dict[str, Any],
    optimized_runs: dict[str, dict[str, Any]],
    out_path: Path,
    task: str,
) -> None:
    """Baz model ile HPO sonrası en iyi model(ler)in test metriklerini ve sınıf bazlı F1'ini karşılaştırır."""
    labels = ["Baz Model"] + list(optimized_runs.keys())
    all_metrics = [baseline] + list(optimized_runs.values())

    class_names = baseline["class_names"]
    fig, axes = plt.subplots(1, 2, figsize=(max(14, len(class_names) * 1.15), 5.5))

    # Sol grafik: Genel Test Metrikleri
    overall_keys = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Acc"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1")]
    x = np.arange(len(overall_keys))
    width = 0.78 / len(all_metrics)
    for i, (lbl, m) in enumerate(zip(labels, all_metrics)):
        vals = [m[k] * 100.0 for k, _ in overall_keys]
        offset = (i - (len(all_metrics) - 1) / 2.0) * width
        bars = axes[0].bar(x + offset, vals, width=width, label=lbl)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([title for _, title in overall_keys])
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Skor (%)")
    axes[0].set_title(f"Genel Resmi Test Performansı — {task}")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    # Sağ grafik: Sınıf Bazlı F1 Karşılaştırması
    xc = np.arange(len(class_names))
    width_c = 0.80 / len(all_metrics)
    for i, (lbl, m) in enumerate(zip(labels, all_metrics)):
        f1s = [m["per_class_report"][c]["f1-score"] * 100.0 for c in class_names]
        offset = (i - (len(all_metrics) - 1) / 2.0) * width_c
        axes[1].bar(xc + offset, f1s, width=width_c, label=lbl)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(class_names, rotation=35, ha="right", fontsize=8 if len(class_names) > 6 else 9)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("F1-Skoru (%)")
    axes[1].set_title(f"Sınıf Bazlı F1 Karşılaştırması — {task}")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_hpo_for_task(
    task: str,
    search_epochs: int = 12,
    final_epochs: int = 25,
    patience: int = 6,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Belirtilen görev için tüm HPO denemelerini çalıştırır, kazananı eğitir ve baz modelle kıyaslar."""
    hpo_root = RESULTS_DIR / "hpo" / task
    hpo_root.mkdir(parents=True, exist_ok=True)

    # Veriyi bir kez RAM'e yükle (tüm denemeler paylaşsın)
    X_train_np = np.load(PROCESSED_DIR / "X_train.npy")
    y_train_np = map_labels(np.load(PROCESSED_DIR / "y_train.npy"), task)
    X_val_np = np.load(PROCESSED_DIR / "X_val.npy")
    y_val_np = map_labels(np.load(PROCESSED_DIR / "y_val.npy"), task)
    preloaded = (X_train_np, y_train_np, X_val_np, y_val_np)

    arp_key = "Spoofing" if task == "6class" else ("ARP_Spoofing" if task == "12class" else None)
    trials = get_search_space(task)
    trial_records: list[dict[str, Any]] = []

    print("\n" + "#" * 95)
    print(f"HPO BAŞLIYOR | Görev: {task} | Deneme Sayısı: {len(trials)} | Arama Epoch: {search_epochs}")
    print("#" * 95)

    for idx, cfg in enumerate(trials, start=1):
        name = cfg["name"]
        print(f"\n[{idx}/{len(trials)}] Deneme: {name} — {cfg['desc']}")
        trial_dir = hpo_root / "trials" / name
        res = train_model(
            task=task,
            epochs=search_epochs,
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            weight_power=cfg["weight_power"],
            class_boost=cfg["class_boost"],
            focal_gamma=cfg["focal_gamma"],
            label_smoothing=cfg["label_smoothing"],
            dropout=cfg["dropout"],
            base_channels=cfg["base_channels"],
            kernel_size=cfg["kernel_size"],
            fc_dim=cfg["fc_dim"],
            patience=max(4, patience - 1),
            device_name=device_name,
            out_dir=trial_dir,
            preloaded_data=preloaded,
            save_plots=False,
            verbose=True,
        )

        arp_stats = res["best_val_per_class"].get(arp_key, {}) if arp_key else {}
        rec = {
            "name": name,
            "desc": cfg["desc"],
            "val_macro_f1": round(res["best_val_macro_f1"], 5),
            "val_balanced_acc": round(res["best_val_balanced_acc"], 5),
            "val_acc": round(res["best_val_acc"], 5),
            "val_arp_f1": round(arp_stats.get("f1", 0.0), 5),
            "val_arp_precision": round(arp_stats.get("precision", 0.0), 5),
            "val_arp_recall": round(arp_stats.get("recall", 0.0), 5),
            "best_epoch": res["best_epoch"],
            "n_params": res["n_params"],
            "train_seconds": res["total_train_seconds"],
            "config": cfg,
        }
        trial_records.append(rec)

    # Doğrulama Macro-F1'e göre sırala
    trial_records.sort(key=lambda r: r["val_macro_f1"], reverse=True)

    # HPO deneme tablosunu CSV ve JSON olarak kaydet
    with open(hpo_root / "hpo_trials.json", "w", encoding="utf-8") as fp:
        json.dump(trial_records, fp, indent=2, ensure_ascii=False)

    csv_cols = [
        "name",
        "val_macro_f1",
        "val_balanced_acc",
        "val_acc",
        "val_arp_f1",
        "val_arp_precision",
        "val_arp_recall",
        "best_epoch",
        "n_params",
        "train_seconds",
        "desc",
    ]
    with open(hpo_root / "hpo_trials.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=csv_cols)
        w.writeheader()
        for r in trial_records:
            w.writerow({k: r[k] for k in csv_cols})

    print("\n" + "=" * 105)
    print(f"HPO DOĞRULAMA (VAL) SIRALAMASI — {task} (Test setine HİÇ bakılmadı)")
    print("=" * 105)
    print(f"{'Deneme':<28} {'ValMacroF1':>11} {'ValBalAcc':>10} {'ValARP_F1':>10} {'ValARP_R':>9} {'Param':>8} {'Süre(s)':>8}")
    print("-" * 105)
    for r in trial_records:
        print(
            f"{r['name']:<28} {r['val_macro_f1']:>11.4f} {r['val_balanced_acc']:>10.4f} "
            f"{r['val_arp_f1']:>10.4f} {r['val_arp_recall']:>9.4f} {r['n_params']:>8,} {r['train_seconds']:>8.1f}"
        )

    # Final eğitim için en iyi Val Macro-F1 konfigürasyonunu seç.
    # Eğer kazanan konfigürasyon ARP boost (>=1.5x) içermiyorsa, en iyi yüksek ARP-boostlu
    # konfigürasyonu da ikinci aday olarak final teste alıp ARP etkisini doğrudan göster!
    best_overall = trial_records[0]
    selected: list[tuple[str, dict[str, Any]]] = [("HPO En İyi", best_overall["config"])]

    if arp_key is not None:
        best_arp_boosted = next(
            (r for r in trial_records if r["config"]["class_boost"].get(arp_key, 1.0) >= 1.5),
            None,
        )
        if best_arp_boosted is not None and best_arp_boosted["name"] != best_overall["name"]:
            selected.append(("En İyi ARP-Boost", best_arp_boosted["config"]))

    optimized_test_results: dict[str, dict[str, Any]] = {}
    for label, cfg in selected:
        slug = "best_optimized" if label == "HPO En İyi" else "best_arp_boosted"
        final_dir = hpo_root / slug
        print("\n" + "=" * 95)
        print(f"FİNAL EĞİTİM ({final_epochs} epoch) | {label}: {cfg['name']} — {cfg['desc']}")
        print("=" * 95)
        train_model(
            task=task,
            epochs=final_epochs,
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            weight_power=cfg["weight_power"],
            class_boost=cfg["class_boost"],
            focal_gamma=cfg["focal_gamma"],
            label_smoothing=cfg["label_smoothing"],
            dropout=cfg["dropout"],
            base_channels=cfg["base_channels"],
            kernel_size=cfg["kernel_size"],
            fc_dim=cfg["fc_dim"],
            patience=patience,
            device_name=device_name,
            out_dir=final_dir,
            preloaded_data=preloaded,
            save_plots=True,
            verbose=True,
        )
        metrics = evaluate_model(task=task, device_name=device_name, out_dir=final_dir)
        optimized_test_results[f"{label} ({cfg['name']})"] = metrics

    # Baz modelle (results/<task>/test_metrics.json) karşılaştırma
    baseline_path = RESULTS_DIR / task / "test_metrics.json"
    comparison: dict[str, Any] = {
        "task": task,
        "selected_configs": {lbl: cfg for lbl, cfg in selected},
        "optimized_results": optimized_test_results,
    }

    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as fp:
            baseline = json.load(fp)
        comparison["baseline"] = baseline

        plot_comparison(baseline, optimized_test_results, hpo_root / "baseline_vs_optimized.png", task=task)

        print("\n" + "=" * 112)
        print(f"BAZ MODEL vs HPO OPTİMİZE KARŞILAŞTIRMASI — Resmi Test Seti ({task})")
        print("=" * 112)
        arp_hdr = f"{arp_key} P/R/F1" if arp_key else "-"
        print(
            f"{'Model':<38} {'Acc':>7} {'BalAcc':>8} {'MacroF1':>9} "
            f"{arp_hdr:>22} {'ONNX(KB)':>9} {'ms/akış':>8}"
        )
        print("-" * 112)

        def fmt_row(lbl: str, m: dict[str, Any]) -> str:
            if arp_key:
                a = m["per_class_report"][arp_key]
                arp_s = f"{a['precision']:.3f}/{a['recall']:.3f}/{a['f1-score']:.3f}"
            else:
                arp_s = "-"
            eb = m["edge_benchmark"]
            return (
                f"{lbl:<38} {m['accuracy']:>7.4f} {m['balanced_accuracy']:>8.4f} "
                f"{m['macro_f1']:>9.4f} {arp_s:>22} {eb['onnx_size_kb']:>9.1f} "
                f"{eb['cpu_1thread_single_flow_median_ms']:>8.4f}"
            )

        print(fmt_row("Baz Model (results/" + task + ")", baseline))
        for lbl, m in optimized_test_results.items():
            delta_f1 = (m["macro_f1"] - baseline["macro_f1"]) * 100.0
            print(fmt_row(lbl, m) + f"  (ΔMacroF1: {delta_f1:+.2f} puan)")
        print("=" * 112)

    with open(hpo_root / "comparison_report.json", "w", encoding="utf-8") as fp:
        json.dump(comparison, fp, indent=2, ensure_ascii=False)

    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIC-IoMT2024 1D-CNN Hiperparametre Optimizasyonu")
    parser.add_argument(
        "--task",
        choices=["binary", "6class", "12class", "all"],
        default="6class",
        help="HPO yapılacak görev (varsayılan: 6class; all = 6class + 12class)",
    )
    parser.add_argument("--search-epochs", type=int, default=12, help="Her HPO denemesi için epoch sayısı")
    parser.add_argument("--final-epochs", type=int, default=25, help="Kazanan modelin final eğitim epoch sayısı")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    tasks = ["6class", "12class"] if args.task == "all" else [args.task]
    for t in tasks:
        run_hpo_for_task(
            task=t,
            search_epochs=args.search_epochs,
            final_epochs=args.final_epochs,
            patience=args.patience,
            device_name=args.device,
        )
