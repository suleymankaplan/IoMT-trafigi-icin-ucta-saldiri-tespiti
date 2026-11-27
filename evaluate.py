"""Resmi CIC-IoMT2024 test seti değerlendirmesi, ONNX dışa aktarımı ve uç (edge) gecikme testi."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import PROCESSED_DIR, RESULTS_DIR, map_labels
from model import EdgeIoMT1DCNN, count_parameters
from train import select_device


def plot_confusion_matrices(
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    task: str,
) -> None:
    """Ham sayıları ve satır-normalize edilmiş yüzdeleri yan yana görselleştirir."""
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    n = len(class_names)
    fig_w = max(12, n * 1.45)
    fig_h = max(5.5, n * 0.72)

    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))
    annot_size = 8 if n >= 10 else 10

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
        cbar=False,
        annot_kws={"size": annot_size},
    )
    axes[0].set_title(f"Confusion Matrix (Ham Sayılar) — {task}")
    axes[0].set_xlabel("Tahmin")
    axes[0].set_ylabel("Gerçek")
    axes[0].tick_params(axis="x", rotation=45)

    sns.heatmap(
        cm_norm * 100.0,
        annot=True,
        fmt=".1f",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
        vmin=0.0,
        vmax=100.0,
        cbar_kws={"label": "%"},
        annot_kws={"size": annot_size},
    )
    axes[1].set_title(f"Confusion Matrix (Recall %) — {task}")
    axes[1].set_xlabel("Tahmin")
    axes[1].set_ylabel("Gerçek")
    axes[1].tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def export_and_benchmark_onnx(
    model_cpu: EdgeIoMT1DCNN,
    sample_X: np.ndarray,
    onnx_path: Path,
) -> dict[str, Any]:
    """Modeli ONNX'e aktarır, PyTorch ile sayısal tutarlılığını doğrular ve tek-çekirdek CPU gecikmesini ölçer."""
    model_cpu.eval()
    dummy = torch.from_numpy(sample_X[:2].astype(np.float32))

    # Eski varsa temizle (yan .data dosyası kalmasın)
    data_sidecar = onnx_path.with_suffix(".onnx.data")
    if data_sidecar.exists():
        data_sidecar.unlink()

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

    # Uç cihaz (edge gateway) benzetimi: tek iş parçacığı CPU yürütme
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # PyTorch vs ONNX sayısal tutarlılık kontrolü
    check_batch = sample_X[:128].astype(np.float32)
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(check_batch)).numpy()
    ort_out = sess.run(["logits"], {"flow_features": check_batch})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Tek-akış (batch=1) gecikme ölçümü
    single_in = sample_X[:1].astype(np.float32)
    for _ in range(50):  # warmup
        sess.run(["logits"], {"flow_features": single_in})

    n_runs = 1000
    latencies_ms = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        t0 = time.perf_counter()
        sess.run(["logits"], {"flow_features": single_in})
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    # Mikro-batch (batch=64) hız ölçümü
    batch64 = sample_X[:64].astype(np.float32)
    for _ in range(20):
        sess.run(["logits"], {"flow_features": batch64})
    n_batch_runs = 300
    t0 = time.perf_counter()
    for _ in range(n_batch_runs):
        sess.run(["logits"], {"flow_features": batch64})
    batch_total_s = time.perf_counter() - t0
    batch64_ms = (batch_total_s / n_batch_runs) * 1000.0
    batch64_throughput = (n_batch_runs * 64) / batch_total_s

    return {
        "onnx_file": str(onnx_path),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "pytorch_vs_onnx_max_abs_diff": max_abs_diff,
        "cpu_1thread_single_flow_median_ms": round(float(np.median(latencies_ms)), 4),
        "cpu_1thread_single_flow_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "cpu_1thread_single_flow_p99_ms": round(float(np.percentile(latencies_ms, 99)), 4),
        "cpu_1thread_single_flow_throughput_fps": round(float(1000.0 / np.median(latencies_ms)), 1),
        "cpu_1thread_batch64_ms": round(float(batch64_ms), 4),
        "cpu_1thread_batch64_throughput_fps": round(float(batch64_throughput), 1),
    }


@torch.no_grad()
def evaluate_model(
    task: str = "6class",
    batch_size: int = 4096,
    device_name: str = "auto",
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Eğitilmiş modeli resmi test setinde değerlendirir ve uç performansını ölçer."""
    target_dir = out_dir if out_dir is not None else (results_dir / task)
    ckpt_path = target_dir / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model bulunamadı: {ckpt_path}. Önce 'python train.py --task {task}' çalıştırın.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    num_features: int = int(ckpt["num_features"])
    num_classes: int = int(ckpt["num_classes"])
    dropout: float = float(ckpt.get("dropout", 0.25))
    base_channels: int = int(ckpt.get("base_channels", 32))
    kernel_size: int = int(ckpt.get("kernel_size", 3))
    fc_dim: int = int(ckpt.get("fc_dim", 96))

    device = select_device(device_name)
    model = EdgeIoMT1DCNN(
        num_features=num_features,
        num_classes=num_classes,
        dropout=dropout,
        base_channels=base_channels,
        kernel_size=kernel_size,
        fc_dim=fc_dim,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    X_test_np = np.load(processed_dir / "X_test.npy")
    y_test_12 = np.load(processed_dir / "y_test.npy")
    y_true = map_labels(y_test_12, task)

    X_test_t = torch.from_numpy(X_test_np)
    probs_list: list[np.ndarray] = []
    preds_list: list[np.ndarray] = []

    for start in range(0, len(y_true), batch_size):
        xb = X_test_t[start : start + batch_size].to(device, non_blocking=True)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        preds_list.append(probs.argmax(dim=1).cpu().numpy())
        if task == "binary":
            probs_list.append(probs[:, 1].cpu().numpy())

    y_pred = np.concatenate(preds_list)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    report_txt = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Binary modda ek IDS metrikleri (ROC-AUC, PR-AUC, False Positive Rate)
    extra_binary: dict[str, float] = {}
    if task == "binary":
        y_prob_pos = np.concatenate(probs_list)
        tn, fp, fn, tp = cm.ravel()
        fpr = float(fp / max(fp + tn, 1))
        fnr = float(fn / max(fn + tp, 1))
        extra_binary = {
            "roc_auc": float(roc_auc_score(y_true, y_prob_pos)),
            "pr_auc": float(average_precision_score(y_true, y_prob_pos)),
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
        }

    # Confusion matrix grafiği
    cm_path = target_dir / "confusion_matrix.png"
    plot_confusion_matrices(cm, class_names, cm_path, task=task)

    # ONNX dışa aktarımı ve uç cihaz tek-çekirdek CPU gecikme testi
    model_cpu = model.to("cpu")
    onnx_stats = export_and_benchmark_onnx(model_cpu, X_test_np, target_dir / "model.onnx")

    n_params = count_parameters(model_cpu)
    metrics = {
        "task": task,
        "num_test_samples": int(len(y_true)),
        "num_features": num_features,
        "num_classes": num_classes,
        "class_names": class_names,
        "model_params": n_params,
        "pytorch_weights_fp32_kb": round(n_params * 4 / 1024.0, 2),
        "best_epoch": int(ckpt.get("best_epoch", -1)),
        "hyperparams": ckpt.get("hyperparams", {}),
        "class_weights": ckpt.get("class_weights", {}),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        **extra_binary,
        "per_class_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "edge_benchmark": onnx_stats,
    }

    with open(target_dir / "test_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print(f"RESMİ TEST SONUÇLARI — Görev: {task} ({len(y_true):,} örnek)")
    print("=" * 90)
    print(f"  Accuracy          : {acc:.4f}")
    print(f"  Balanced Accuracy : {bal_acc:.4f}")
    print(f"  Macro-F1 (ANA)    : {macro_f1:.4f}")
    print(f"  Weighted-F1       : {weighted_f1:.4f}")
    if extra_binary:
        print(f"  ROC-AUC / PR-AUC  : {extra_binary['roc_auc']:.4f} / {extra_binary['pr_auc']:.4f}")
        print(
            f"  FPR / FNR         : {extra_binary['false_positive_rate']:.4f} / "
            f"{extra_binary['false_negative_rate']:.4f}"
        )
    print("\nSınıf Bazlı Performans:")
    print(report_txt)
    print("Uç (Edge) Dağıtım Benchmarkı (ONNX Runtime, 1-Thread CPU):")
    print(f"  Parametre sayısı  : {n_params:,} ({metrics['pytorch_weights_fp32_kb']:.1f} KB FP32)")
    print(f"  ONNX dosya boyutu : {onnx_stats['onnx_size_kb']:.1f} KB")
    print(
        f"  Tek akış gecikme  : medyan {onnx_stats['cpu_1thread_single_flow_median_ms']:.4f} ms | "
        f"p95 {onnx_stats['cpu_1thread_single_flow_p95_ms']:.4f} ms "
        f"(~{onnx_stats['cpu_1thread_single_flow_throughput_fps']:,.0f} akış/sn)"
    )
    print(
        f"  Batch-64 gecikme  : {onnx_stats['cpu_1thread_batch64_ms']:.4f} ms "
        f"(~{onnx_stats['cpu_1thread_batch64_throughput_fps']:,.0f} akış/sn)"
    )
    print(f"  PyTorch-ONNX fark : {onnx_stats['pytorch_vs_onnx_max_abs_diff']:.2e}")
    print(f"  Kayıt klasörü     : {target_dir}")
    print("=" * 90)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resmi test seti değerlendirme ve uç benchmark aracı")
    parser.add_argument("--task", choices=["binary", "6class", "12class"], default="6class")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(task=args.task, batch_size=args.batch_size, device_name=args.device)
