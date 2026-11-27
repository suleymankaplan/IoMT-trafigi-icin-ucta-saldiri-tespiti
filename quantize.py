"""Uç (Edge) dağıtımı için ONNX INT8 Nicemleme (Quantization) ve FP32 vs INT8 Karşılaştırması.

Özellikler:
1. Eğitim setinden (X_train) tabakalı (stratified) kalibrasyon alt kümesi seçer (sıfır test sızıntısı).
2. Her model için iki nicemleme yöntemi uygular:
   - Static QDQ INT8 (Conv1d + Linear tüm katmanlar, per-channel ağırlık nicemleme)
   - Dynamic INT8 (MatMul/Gemm katmanları)
3. Resmi 739.887 akışlık test setinde FP32 vs Dynamic INT8 vs Static INT8 karşılaştırması yapar:
   - Dosya boyutu (KB) ve sıkıştırma oranı (%)
   - Accuracy, Balanced Accuracy, Macro-F1 ve FP32'ye göre ΔMacro-F1
   - Tek çekirdek CPU (uç cihaz benzetimi) tek-akış ve Batch-64 gecikme/hız ölçümleri
4. results/edge/quantization_report.json ve results/edge/fp32_vs_int8.png üretir.

Örnek kullanım:
    .venv/bin/python quantize.py
    .venv/bin/python quantize.py --calib-samples 4096
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
try:
    from onnxruntime.quantization.shape_inference import quant_pre_process
except ImportError:
    try:
        from onnxruntime.quantization import quant_pre_process  # type: ignore[attr-defined]
    except ImportError:
        quant_pre_process = None
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from config import PROCESSED_DIR, RANDOM_SEED, RESULTS_DIR, TASK_CLASS_NAMES, map_labels


class FlowCalibrationReader(CalibrationDataReader):
    """Static INT8 kalibrasyonu için X_train'den tabakalı akış batch'leri sağlar."""

    def __init__(self, X_calib: np.ndarray, input_name: str, batch_size: int = 64) -> None:
        super().__init__()
        self.input_name = input_name
        self.batches = [
            X_calib[i : i + batch_size].astype(np.float32)
            for i in range(0, len(X_calib), batch_size)
        ]
        self._iter = iter(self.batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self._iter, None)
        if batch is None:
            return None
        return {self.input_name: batch}

    def rewind(self) -> None:
        self._iter = iter(self.batches)


def sample_stratified_calibration(
    X_train: np.ndarray,
    y_train_12: np.ndarray,
    n_samples: int,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """12 sınıftan dengeli (stratified) kalibrasyon örnekleri seçer (yalnızca train setinden)."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y_train_12)
    per_cls = max(1, n_samples // len(classes))
    indices: list[np.ndarray] = []
    for c in classes:
        cls_idx = np.flatnonzero(y_train_12 == c)
        take = min(len(cls_idx), per_cls)
        indices.append(rng.choice(cls_idx, size=take, replace=False))
    chosen = np.concatenate(indices)
    rng.shuffle(chosen)
    return X_train[chosen].astype(np.float32, copy=True)


def create_edge_session(onnx_path: Path) -> ort.InferenceSession:
    """Tek çekirdekli uç cihaz CPU oturumu oluşturur."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_onnx_model(
    onnx_path: Path,
    X_test: np.ndarray,
    y_true: np.ndarray,
    task: str,
    batch_size: int = 4096,
    latency_runs: int = 1000,
) -> dict[str, Any]:
    """ONNX modelini resmi test setinde değerlendirir ve 1-thread CPU gecikmesini ölçer."""
    sess = create_edge_session(onnx_path)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    # Resmi test seti tahminleri
    preds_list: list[np.ndarray] = []
    for start in range(0, len(y_true), batch_size):
        xb = X_test[start : start + batch_size].astype(np.float32, copy=False)
        logits = sess.run([output_name], {input_name: xb})[0]
        preds_list.append(np.argmax(logits, axis=1))
    y_pred = np.concatenate(preds_list)

    class_names = TASK_CLASS_NAMES[task]
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    prec, rec, f1s, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    per_class = {
        c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1s[i])}
        for i, c in enumerate(class_names)
    }

    # Tek-akış (batch=1) gecikme ölçümü
    single = X_test[:1].astype(np.float32)
    for _ in range(50):
        sess.run([output_name], {input_name: single})
    lat_ms = np.empty(latency_runs, dtype=np.float64)
    for i in range(latency_runs):
        t0 = time.perf_counter()
        sess.run([output_name], {input_name: single})
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0

    # Batch-64 gecikme ve akış hızı ölçümü
    b64 = X_test[:64].astype(np.float32)
    for _ in range(20):
        sess.run([output_name], {input_name: b64})
    n_b64 = 300
    t0 = time.perf_counter()
    for _ in range(n_b64):
        sess.run([output_name], {input_name: b64})
    b64_total = time.perf_counter() - t0
    b64_ms = (b64_total / n_b64) * 1000.0

    return {
        "onnx_path": str(onnx_path),
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "single_flow_median_ms": round(float(np.median(lat_ms)), 4),
        "single_flow_p95_ms": round(float(np.percentile(lat_ms, 95)), 4),
        "single_flow_fps": round(float(1000.0 / np.median(lat_ms)), 1),
        "batch64_ms": round(float(b64_ms), 4),
        "batch64_fps": round(float((n_b64 * 64) / b64_total), 1),
    }


def preprocess_for_quantization(src_onnx: Path, tmp_prep: Path) -> Path:
    """ONNX modelini nicemleme öncesinde şekil çıkarımı ile hazırlar (güvenli yedekli)."""
    if quant_pre_process is None:
        return src_onnx
    try:
        quant_pre_process(str(src_onnx), str(tmp_prep), skip_symbolic_shape=False)
        return tmp_prep
    except Exception:
        try:
            quant_pre_process(str(src_onnx), str(tmp_prep), skip_symbolic_shape=True)
            return tmp_prep
        except Exception:
            return src_onnx


def quantize_single_target(
    label: str,
    task: str,
    fp32_path: Path,
    X_calib: np.ndarray,
    X_test: np.ndarray,
    y_test_12: np.ndarray,
    latency_runs: int = 1000,
) -> dict[str, Any]:
    """Bir FP32 ONNX modelini Static INT8 ve Dynamic INT8'e dönüştürüp değerlendirir."""
    out_dir = fp32_path.parent
    static_path = out_dir / "model_int8_static.onnx"
    dynamic_path = out_dir / "model_int8_dynamic.onnx"

    y_true = map_labels(y_test_12, task)
    is_arm = platform.machine().lower() in ("arm64", "aarch64")
    reduce_range = not is_arm

    print("\n" + "=" * 95)
    print(f"NİCEMLEME (INT8) | Hedef: {label} ({task}) | Kaynak: {fp32_path.name}")
    print("=" * 95)

    # Girdi tensör adını oku
    tmp_sess = create_edge_session(fp32_path)
    input_name = tmp_sess.get_inputs()[0].name
    del tmp_sess

    with tempfile.TemporaryDirectory() as td:
        prep_path = preprocess_for_quantization(fp32_path, Path(td) / "prep.onnx")

        # 1) Static QDQ INT8 (Conv1d + Linear tüm katmanlar, per-channel öncelikli)
        try:
            reader = FlowCalibrationReader(X_calib, input_name=input_name, batch_size=64)
            quantize_static(
                model_input=str(prep_path),
                model_output=str(static_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                reduce_range=reduce_range,
                calibrate_method=CalibrationMethod.MinMax,
            )
        except Exception:
            reader = FlowCalibrationReader(X_calib, input_name=input_name, batch_size=64)
            quantize_static(
                model_input=str(prep_path),
                model_output=str(static_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=False,
                reduce_range=reduce_range,
                calibrate_method=CalibrationMethod.MinMax,
            )

        # 2) Dynamic INT8 (Linear / MatMul / Gemm katmanları)
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(dynamic_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )

    fp32_res = evaluate_onnx_model(fp32_path, X_test, y_true, task, latency_runs=latency_runs)
    dyn_res = evaluate_onnx_model(dynamic_path, X_test, y_true, task, latency_runs=latency_runs)
    stat_res = evaluate_onnx_model(static_path, X_test, y_true, task, latency_runs=latency_runs)

    for variant_name, res in [("int8_dynamic", dyn_res), ("int8_static", stat_res)]:
        res["size_reduction_pct"] = round((1.0 - res["size_kb"] / fp32_res["size_kb"]) * 100.0, 2)
        res["delta_macro_f1"] = round((res["macro_f1"] - fp32_res["macro_f1"]) * 100.0, 4)
        res["delta_accuracy"] = round((res["accuracy"] - fp32_res["accuracy"]) * 100.0, 4)

    print(f"{'Varyant':<16} {'Boyut(KB)':>10} {'Küçülme':>9} {'Accuracy':>9} {'BalAcc':>8} {'MacroF1':>9} {'ΔF1(puan)':>10} {'ms/akış':>9}")
    print("-" * 90)
    print(
        f"{'FP32 (Baz)':<16} {fp32_res['size_kb']:>10.1f} {'—':>9} "
        f"{fp32_res['accuracy']:>9.4f} {fp32_res['balanced_accuracy']:>8.4f} "
        f"{fp32_res['macro_f1']:>9.4f} {'0.000':>10} {fp32_res['single_flow_median_ms']:>9.4f}"
    )
    for tag, r in [("INT8 Dynamic", dyn_res), ("INT8 Static", stat_res)]:
        print(
            f"{tag:<16} {r['size_kb']:>10.1f} {r['size_reduction_pct']:>8.1f}% "
            f"{r['accuracy']:>9.4f} {r['balanced_accuracy']:>8.4f} "
            f"{r['macro_f1']:>9.4f} {r['delta_macro_f1']:>+10.3f} {r['single_flow_median_ms']:>9.4f}"
        )

    return {
        "label": label,
        "task": task,
        "fp32": fp32_res,
        "int8_dynamic": dyn_res,
        "int8_static": stat_res,
    }


def discover_targets() -> list[tuple[str, str, Path]]:
    """Mevcut en iyi FP32 ONNX modellerini otomatik bulur."""
    candidates: list[tuple[str, str, Path]] = []

    bin_onnx = RESULTS_DIR / "binary" / "model.onnx"
    if bin_onnx.exists():
        candidates.append(("binary", "binary", bin_onnx))

    hpo_6_best = RESULTS_DIR / "hpo" / "6class" / "best_optimized" / "model.onnx"
    base_6 = RESULTS_DIR / "6class" / "model.onnx"
    if hpo_6_best.exists():
        candidates.append(("6class (HPO T6)", "6class", hpo_6_best))
    elif base_6.exists():
        candidates.append(("6class (Baz)", "6class", base_6))

    hpo_6_arp = RESULTS_DIR / "hpo" / "6class" / "best_arp_boosted" / "model.onnx"
    if hpo_6_arp.exists():
        candidates.append(("6class (ARP-Boost T4)", "6class", hpo_6_arp))

    cls12_onnx = RESULTS_DIR / "12class" / "model.onnx"
    if cls12_onnx.exists():
        candidates.append(("12class (Optimize T6)", "12class", cls12_onnx))

    return candidates


def plot_quantization_comparison(results: list[dict[str, Any]], out_path: Path) -> None:
    """FP32 vs INT8 Dynamic vs INT8 Static için Boyut, Macro-F1 ve Gecikme karşılaştırma grafiği."""
    labels = [r["label"] for r in results]
    x = np.arange(len(labels))
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(max(15, len(labels) * 3.8), 4.8))

    # 1. Dosya Boyutu (KB)
    for i, (key, title) in enumerate([("fp32", "FP32"), ("int8_dynamic", "INT8 Dynamic"), ("int8_static", "INT8 Static")]):
        vals = [r[key]["size_kb"] for r in results]
        bars = axes[0].bar(x + (i - 1) * w, vals, width=w, label=title)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("ONNX Model Boyutu (KB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("KB")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    # 2. Macro-F1 (%)
    for i, (key, title) in enumerate([("fp32", "FP32"), ("int8_dynamic", "INT8 Dynamic"), ("int8_static", "INT8 Static")]):
        vals = [r[key]["macro_f1"] * 100.0 for r in results]
        bars = axes[1].bar(x + (i - 1) * w, vals, width=w, label=title)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_title("Resmi Test Macro-F1 (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    # 3. Tek-Akış Gecikmesi (ms, 1-Thread CPU)
    for i, (key, title) in enumerate([("fp32", "FP32"), ("int8_dynamic", "INT8 Dynamic"), ("int8_static", "INT8 Static")]):
        vals = [r[key]["single_flow_median_ms"] for r in results]
        bars = axes[2].bar(x + (i - 1) * w, vals, width=w, label=title)
        for b, v in zip(bars, vals):
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_title("Tek Akış Gecikmesi (ms, 1-Thread CPU)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylabel("ms / akış")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX INT8 nicemleme ve uç benchmark aracı")
    parser.add_argument("--calib-samples", type=int, default=4096, help="Kalibrasyon örnek sayısı (yalnızca X_train)")
    parser.add_argument("--latency-runs", type=int, default=1000, help="Gecikme ölçüm tekrar sayısı")
    args = parser.parse_args()

    targets = discover_targets()
    if not targets:
        raise FileNotFoundError("Hiç model.onnx bulunamadı. Önce evaluate.py veya hpo.py çalıştırın.")

    print("Veriler yükleniyor (kalibrasyon için X_train, değerlendirme için resmi X_test)...")
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train_12 = np.load(PROCESSED_DIR / "y_train.npy")
    X_calib = sample_stratified_calibration(X_train, y_train_12, n_samples=args.calib_samples)
    del X_train, y_train_12

    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test_12 = np.load(PROCESSED_DIR / "y_test.npy")
    print(f"Kalibrasyon alt kümesi: {X_calib.shape} | Resmi test seti: {X_test.shape}")

    all_results: list[dict[str, Any]] = []
    for label, task, path in targets:
        res = quantize_single_target(
            label=label,
            task=task,
            fp32_path=path,
            X_calib=X_calib,
            X_test=X_test,
            y_test_12=y_test_12,
            latency_runs=args.latency_runs,
        )
        all_results.append(res)

    edge_dir = RESULTS_DIR / "edge"
    edge_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "calibration_samples": int(len(X_calib)),
        "test_samples": int(len(y_test_12)),
        "models": all_results,
    }
    report_path = edge_dir / "quantization_report.json"
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    plot_path = edge_dir / "fp32_vs_int8.png"
    plot_quantization_comparison(all_results, plot_path)

    print("\n" + "=" * 95)
    print(f"INT8 NİCEMLEME RAPORU KAYDEDİLDİ: {report_path}")
    print(f"KARŞILAŞTIRMA GRAFİĞİ KAYDEDİLDİ: {plot_path}")
    print("=" * 95)


if __name__ == "__main__":
    main()
