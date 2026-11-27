"""Aşama 2 — Referans Model Karşılaştırması (1D-CNN vs Logistic Regression, Random Forest, HistGBDT, MLP).

Aynı temiz 42 öznitelik, aynı eğitim ağırlıkları (weight_power=0.35) ve aynı dokunulmamış
739.887 akışlık resmi test seti üzerinde adil karşılaştırma yapar:
- Macro-F1, Balanced Accuracy, Accuracy, Spoofing/ARP_Spoofing F1
- Model dosya boyutu (KB) ve tek çekirdek CPU tek-akış gecikmesi (ms/akış)
- Çıktılar:
    results/stage2/model_comparison_<task>.json
    results/stage2/model_comparison_<task>.png

Örnek kullanım:
    .venv/bin/python baselines.py --task 6class
    .venv/bin/python baselines.py --task 6class --mlp-epochs 15
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from config import PROCESSED_DIR, RANDOM_SEED, RESULTS_DIR, TASK_CLASS_NAMES, map_labels
from model import WeightedFocalLoss, count_parameters
from preprocess import compute_class_weights
from train import select_device, set_seed


class CompactEdgeMLP(nn.Module):
    """EdgeIoMT1DCNN (T6 ~97K param) ile eşdeğer parametre bütçeli (~94K param) MLP referans modeli."""

    def __init__(self, num_features: int, num_classes: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    prec, rec, f1s, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1s[i])}
            for i, c in enumerate(class_names)
        },
    }


def benchmark_sklearn_single_flow(clf: Any, x_single: np.ndarray, runs: int = 200) -> dict[str, float]:
    """Scikit-learn modelinin tek akış (batch=1) CPU tahmin gecikmesini ölçer."""
    for _ in range(15):
        clf.predict(x_single)
    lat = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        clf.predict(x_single)
        lat[i] = (time.perf_counter() - t0) * 1000.0
    med = float(np.median(lat))
    return {
        "single_flow_median_ms": round(med, 4),
        "single_flow_p95_ms": round(float(np.percentile(lat, 95)), 4),
        "single_flow_fps": round(1000.0 / max(med, 1e-6), 1),
    }


def run_sklearn_baseline(
    name: str,
    clf: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    out_dir: Path,
    slug: str,
    latency_runs: int = 200,
) -> dict[str, Any]:
    print("\n" + "=" * 90)
    print(f"REFERANS MODEL EĞİTİLİYOR: {name}")
    print("=" * 90)
    t0 = time.perf_counter()
    clf.fit(X_train, y_train, sample_weight=sample_weight)
    train_s = time.perf_counter() - t0

    # Disk boyutu (sıkıştırılmış joblib — gömülü/uç depolama benzetimi)
    model_path = out_dir / f"{slug}.joblib"
    joblib.dump(clf, model_path, compress=3)
    size_kb = round(model_path.stat().st_size / 1024.0, 2)

    # Resmi test tahmini (batch'li — bellek dostu)
    preds = []
    for start in range(0, len(y_test), 50_000):
        preds.append(clf.predict(X_test[start : start + 50_000]))
    y_pred = np.concatenate(preds)

    # Tek-çekirdekli tek-akış gecikmesi (RF için n_jobs=1 ile uç CPU benzetimi)
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    lat_stats = benchmark_sklearn_single_flow(clf, X_test[:1], runs=latency_runs)
    metrics = compute_eval_metrics(y_test, y_pred, class_names)

    print(
        f"  Süre: {train_s:.1f}s | Boyut: {size_kb:,.1f} KB | Acc: {metrics['accuracy']:.4f} | "
        f"BalAcc: {metrics['balanced_accuracy']:.4f} | Macro-F1: {metrics['macro_f1']:.4f} | "
        f"Gecikme: {lat_stats['single_flow_median_ms']:.4f} ms/akış"
    )
    return {
        "name": name,
        "family": "Classical ML (scikit-learn)",
        "train_seconds": round(train_s, 2),
        "size_kb": size_kb,
        **metrics,
        **lat_stats,
    }


def run_mlp_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    cls_weights: list[float],
    out_dir: Path,
    epochs: int = 15,
    batch_size: int = 2048,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Eşdeğer parametre bütçeli (~94K) MLP modelini eğitir, ONNX'e aktarır ve ölçer."""
    set_seed(RANDOM_SEED)
    device = select_device(device_name)
    num_features = int(X_train.shape[1])
    num_classes = len(class_names)

    model = CompactEdgeMLP(num_features, num_classes, dropout=0.15).to(device)
    n_params = count_parameters(model)

    print("\n" + "=" * 90)
    print(f"REFERANS MODEL EĞİTİLİYOR: Compact Edge MLP ({n_params:,} param, {epochs} epoch, cihaz={device})")
    print("=" * 90)

    X_tr = torch.from_numpy(X_train)
    y_tr = torch.from_numpy(y_train)
    X_va = torch.from_numpy(X_val)
    y_va = torch.from_numpy(y_val)
    on_dev = False
    if device.type in ("mps", "cuda"):
        try:
            X_tr, y_tr = X_tr.to(device), y_tr.to(device)
            X_va, y_va = X_va.to(device), y_va.to(device)
            on_dev = True
        except RuntimeError:
            on_dev = False

    w_t = torch.tensor(cls_weights, dtype=torch.float32, device=device)
    criterion = WeightedFocalLoss(weight=w_t, gamma=1.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)

    best_f1 = -1.0
    best_state = None
    t0 = time.perf_counter()
    n_train = len(y_tr)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=X_tr.device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx] if on_dev else X_tr[idx].to(device)
            yb = y_tr[idx] if on_dev else y_tr[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for s in range(0, len(y_va), batch_size * 2):
                xb = X_va[s : s + batch_size * 2] if on_dev else X_va[s : s + batch_size * 2].to(device)
                val_preds.append(model(xb).argmax(dim=1).cpu().numpy())
        vf1 = float(f1_score(y_val, np.concatenate(val_preds), average="macro", zero_division=0))
        mark = ""
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " <-- EN İYİ"
        if ep in (1, 5, 10, epochs) or mark:
            print(f"  Epoch {ep:02d}/{epochs:02d} | Val Macro-F1: {vf1:.4f}{mark}")

    train_s = time.perf_counter() - t0
    assert best_state is not None
    model_cpu = CompactEdgeMLP(num_features, num_classes, dropout=0.15)
    model_cpu.load_state_dict(best_state)
    model_cpu.eval()

    # ONNX dışa aktarım + 1-thread CPU testi
    onnx_path = out_dir / "mlp_baseline.onnx"
    dummy = torch.from_numpy(X_test[:2].astype(np.float32))
    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(onnx_path),
        input_names=["flow_features"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim.DYNAMIC}},
        opset_version=18,
        external_data=False,
    )
    size_kb = round(onnx_path.stat().st_size / 1024.0, 2)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    preds = []
    for start in range(0, len(y_test), 4096):
        xb = X_test[start : start + 4096].astype(np.float32, copy=False)
        preds.append(np.argmax(sess.run([out_name], {in_name: xb})[0], axis=1))
    y_pred = np.concatenate(preds)
    metrics = compute_eval_metrics(y_test, y_pred, class_names)

    single = X_test[:1].astype(np.float32)
    for _ in range(50):
        sess.run([out_name], {in_name: single})
    lat = np.empty(1000, dtype=np.float64)
    for i in range(1000):
        t_i = time.perf_counter()
        sess.run([out_name], {in_name: single})
        lat[i] = (time.perf_counter() - t_i) * 1000.0
    med = float(np.median(lat))

    del model, X_tr, y_tr, X_va, y_va
    if device.type == "mps":
        torch.mps.empty_cache()

    print(
        f"  Süre: {train_s:.1f}s | ONNX: {size_kb:.1f} KB ({n_params:,} param) | "
        f"Acc: {metrics['accuracy']:.4f} | BalAcc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | Gecikme: {med:.4f} ms/akış"
    )
    return {
        "name": f"Compact MLP ({n_params // 1000}K, ONNX FP32)",
        "family": "Deep Learning (MLP)",
        "n_params": n_params,
        "train_seconds": round(train_s, 2),
        "size_kb": size_kb,
        **metrics,
        "single_flow_median_ms": round(med, 4),
        "single_flow_p95_ms": round(float(np.percentile(lat, 95)), 4),
        "single_flow_fps": round(1000.0 / max(med, 1e-6), 1),
    }


def load_existing_cnn_entries(task: str) -> list[dict[str, Any]]:
    """Daha önce değerlendirilen 1D-CNN FP32 ve INT8 Dynamic sonuçlarını rapora ekler."""
    entries: list[dict[str, Any]] = []
    q_path = RESULTS_DIR / "edge" / "quantization_report.json"
    if q_path.exists():
        with open(q_path, "r", encoding="utf-8") as fp:
            qdata = json.load(fp)
        for m in qdata.get("models", []):
            if m["task"] != task:
                continue
            if task == "6class" and "ARP-Boost" in m["label"]:
                continue
            for v_key, suffix in [("fp32", "FP32"), ("int8_dynamic", "INT8 Dynamic")]:
                v = m[v_key]
                entries.append(
                    {
                        "name": f"Önerilen 1D-CNN ({suffix})",
                        "family": "Deep Learning (1D-CNN)",
                        "size_kb": v["size_kb"],
                        "accuracy": v["accuracy"],
                        "balanced_accuracy": v["balanced_accuracy"],
                        "macro_f1": v["macro_f1"],
                        "weighted_f1": v["weighted_f1"],
                        "per_class": v["per_class"],
                        "single_flow_median_ms": v["single_flow_median_ms"],
                        "single_flow_p95_ms": v["single_flow_p95_ms"],
                        "single_flow_fps": v["single_flow_fps"],
                    }
                )
            break

    if not entries:
        cand = (
            RESULTS_DIR / "hpo" / "6class" / "best_optimized" / "test_metrics.json"
            if task == "6class"
            else RESULTS_DIR / task / "test_metrics.json"
        )
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as fp:
                d = json.load(fp)
            eb = d["edge_benchmark"]
            entries.append(
                {
                    "name": "Önerilen 1D-CNN (FP32)",
                    "family": "Deep Learning (1D-CNN)",
                    "size_kb": eb["onnx_size_kb"],
                    "accuracy": d["accuracy"],
                    "balanced_accuracy": d["balanced_accuracy"],
                    "macro_f1": d["macro_f1"],
                    "weighted_f1": d["weighted_f1"],
                    "per_class": {
                        c: {
                            "precision": d["per_class_report"][c]["precision"],
                            "recall": d["per_class_report"][c]["recall"],
                            "f1": d["per_class_report"][c]["f1-score"],
                        }
                        for c in d["class_names"]
                    },
                    "single_flow_median_ms": eb["cpu_1thread_single_flow_median_ms"],
                    "single_flow_p95_ms": eb["cpu_1thread_single_flow_p95_ms"],
                    "single_flow_fps": eb["cpu_1thread_single_flow_throughput_fps"],
                }
            )
    return entries


def plot_model_comparison(models: list[dict[str, Any]], out_path: Path, task: str) -> None:
    """Macro-F1, Model Boyutu (log KB) ve Tek-Akış Gecikmesi (log ms) 3'lü karşılaştırma grafiği."""
    names = [m["name"] for m in models]
    y_pos = np.arange(len(names))
    colors = ["#1f77b4" if "1D-CNN" in n else ("#ff7f0e" if "MLP" in n else "#7f7f7f") for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(16, max(4.8, len(names) * 0.78)))

    # 1. Macro-F1 (%)
    f1s = [m["macro_f1"] * 100.0 for m in models]
    axes[0].barh(y_pos, f1s, color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 105)
    axes[0].set_xlabel("Macro-F1 (%)")
    axes[0].set_title(f"Resmi Test Macro-F1 ({task})")
    axes[0].grid(True, axis="x", alpha=0.3)
    for i, v in enumerate(f1s):
        axes[0].text(v + 1.0, i, f"{v:.2f}%", va="center", fontsize=8.5)

    # 2. Model Boyutu (KB, log ölçek)
    sizes = [max(m["size_kb"], 1.0) for m in models]
    axes[1].barh(y_pos, sizes, color=colors)
    axes[1].set_xscale("log")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Model Boyutu (KB, log ölçek)")
    axes[1].set_title("Uç Depolama Boyutu (Küçük = Daha İyi)")
    axes[1].grid(True, axis="x", alpha=0.3)
    for i, v in enumerate(sizes):
        axes[1].text(v * 1.12, i, f"{v:,.0f} KB", va="center", fontsize=8.5)
    axes[1].set_xlim(right=max(sizes) * 4.5)

    # 3. Tek-Akış Gecikmesi (ms, log ölçek)
    lats = [max(m["single_flow_median_ms"], 1e-4) for m in models]
    axes[2].barh(y_pos, lats, color=colors)
    axes[2].set_xscale("log")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Tek Akış Gecikmesi (ms, log ölçek)")
    axes[2].set_title("1-Thread CPU Gecikme (Küçük = Daha İyi)")
    axes[2].grid(True, axis="x", alpha=0.3)
    for i, v in enumerate(lats):
        axes[2].text(v * 1.15, i, f"{v:.3f} ms", va="center", fontsize=8.5)
    axes[2].set_xlim(right=max(lats) * 5.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="1D-CNN vs Klasik ML ve MLP Referans Karşılaştırması")
    parser.add_argument("--task", choices=["binary", "6class", "12class"], default="6class")
    parser.add_argument("--mlp-epochs", type=int, default=15)
    parser.add_argument("--weight-power", type=float, default=0.35)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    args = parser.parse_args()

    out_dir = RESULTS_DIR / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = TASK_CLASS_NAMES[args.task]

    print(f"Temizlenmiş 42 öznitelikli veriler yükleniyor (görev={args.task})...")
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = map_labels(np.load(PROCESSED_DIR / "y_train.npy"), args.task)
    X_val = np.load(PROCESSED_DIR / "X_val.npy")
    y_val = map_labels(np.load(PROCESSED_DIR / "y_val.npy"), args.task)
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = map_labels(np.load(PROCESSED_DIR / "y_test.npy"), args.task)

    cls_weights = compute_class_weights(y_train, num_classes=len(class_names), power=args.weight_power)
    cw_arr = np.array(cls_weights, dtype=np.float64)
    sample_weight = cw_arr[y_train]

    results: list[dict[str, Any]] = []
    results.extend(load_existing_cnn_entries(args.task))

    # 1) Logistic Regression (Doğrusal taban)
    lr_clf = LogisticRegression(max_iter=200, C=1.0, random_state=RANDOM_SEED)
    results.append(
        run_sklearn_baseline(
            "Logistic Regression (Doğrusal)",
            lr_clf,
            X_train,
            y_train,
            sample_weight,
            X_test,
            y_test,
            class_names,
            out_dir,
            f"logreg_{args.task}",
            latency_runs=500,
        )
    )
    del lr_clf
    gc.collect()

    # 2) Random Forest (Klasik IDS ağaç topluluğu)
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    results.append(
        run_sklearn_baseline(
            "Random Forest (100 ağaç, d=18)",
            rf_clf,
            X_train,
            y_train,
            sample_weight,
            X_test,
            y_test,
            class_names,
            out_dir,
            f"rf_{args.task}",
            latency_runs=150,
        )
    )
    del rf_clf
    gc.collect()

    # 3) HistGradientBoosting (LightGBM benzeri güçlü GBDT)
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=10,
        learning_rate=0.08,
        random_state=RANDOM_SEED,
    )
    results.append(
        run_sklearn_baseline(
            "HistGradientBoosting (GBDT)",
            hgb_clf,
            X_train,
            y_train,
            sample_weight,
            X_test,
            y_test,
            class_names,
            out_dir,
            f"hgb_{args.task}",
            latency_runs=150,
        )
    )
    del hgb_clf
    gc.collect()

    # 4) Compact Edge MLP (~94K param — 1D-CNN ile eşdeğer bütçe)
    results.append(
        run_mlp_baseline(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            class_names,
            cls_weights,
            out_dir,
            epochs=args.mlp_epochs,
            device_name=args.device,
        )
    )

    # Macro-F1'e göre sırala
    results.sort(key=lambda r: r["macro_f1"], reverse=True)

    arp_key = "Spoofing" if args.task == "6class" else ("ARP_Spoofing" if args.task == "12class" else None)
    print("\n" + "=" * 112)
    print(f"MODEL KARŞILAŞTIRMA TABLOSU — Resmi Test Seti ({args.task}, 739.887 akış, 42 temiz öznitelik)")
    print("=" * 112)
    arp_hdr = f"{arp_key} F1" if arp_key else "-"
    print(
        f"{'Model':<34} {'Acc':>7} {'BalAcc':>8} {'MacroF1':>9} "
        f"{arp_hdr:>12} {'Boyut(KB)':>11} {'ms/akış':>9} {'akış/sn':>10}"
    )
    print("-" * 112)
    for r in results:
        arp_val = f"{r['per_class'][arp_key]['f1']:.4f}" if arp_key and arp_key in r["per_class"] else "-"
        print(
            f"{r['name']:<34} {r['accuracy']:>7.4f} {r['balanced_accuracy']:>8.4f} "
            f"{r['macro_f1']:>9.4f} {arp_val:>12} {r['size_kb']:>11,.1f} "
            f"{r['single_flow_median_ms']:>9.4f} {r['single_flow_fps']:>10,.0f}"
        )
    print("=" * 112)

    json_path = out_dir / f"model_comparison_{args.task}.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump({"task": args.task, "models": results}, fp, indent=2, ensure_ascii=False)

    png_path = out_dir / f"model_comparison_{args.task}.png"
    plot_model_comparison(results, png_path, task=args.task)
    print(f"Rapor: {json_path}\nGrafik: {png_path}")


if __name__ == "__main__":
    main()
