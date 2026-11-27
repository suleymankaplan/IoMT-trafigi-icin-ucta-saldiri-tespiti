"""Gerçek Zamanlı IoMT Uç Ağ Geçidi (Edge Gateway) Saldırı Tespit Simülasyonu.

Özellikler:
- Ham CSV ağ akışlarını doğrudan datasets/test/ (veya özel --csv) üzerinden okur.
- preprocessor.joblib + tek çekirdek CPU ONNX Runtime kullanarak uçtan uca (ön işleme + çıkarım)
  gerçek zamanlı saldırı tespiti yapar ve milisaniye bazında gecikme ile bellek (RSS) ölçer.
- İki çalışma modu destekler:
  1. cascaded (varsayılan): İki aşamalı uç mimarisi
       Aşama 1: Ultra hızlı binary ONNX modeli her akışı tarar.
       Aşama 2: Yalnızca saldırı şüphesinde 6class veya 12class ONNX sınıflandırıcı tetiklenir.
       -> Normal hastanede/giyilebilir trafikte CPU yükünü büyük ölçüde azaltır!
  2. single: Doğrudan seçilen tek model (binary / 6class / 12class) ile sınıflandırma.

Örnek kullanımlar:
    .venv/bin/python edge_infer.py --mode cascaded --stage2-task 6class --precision int8_static
    .venv/bin/python edge_infer.py --mode cascaded --stage2-task 6class --precision fp32 --n-flows 2000 --benign-ratio 0.80
    .venv/bin/python edge_infer.py --mode single --task 12class --precision int8_static --n-flows 1000
    .venv/bin/python edge_infer.py --csv datasets/test/ARP_Spoofing_test.pcap.csv --n-flows 500
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from config import (
    CLASS12_TO_CLASS6,
    PROCESSED_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TASK_CLASS_NAMES,
    TEST_DIR,
    parse_class_from_filename,
)

# Saldırı şiddet seviyeleri (uç ağ geçidi alarm önceliklendirmesi için)
SEVERITY_MAP = {
    "Benign": "SAFE",
    "Recon": "MEDIUM",
    "Recon-Port_Scan": "MEDIUM",
    "Spoofing": "CRITICAL",
    "ARP_Spoofing": "CRITICAL",
    "MQTT": "HIGH",
    "MQTT-Malformed_Data": "CRITICAL",
    "MQTT-DDoS-Connect_Flood": "HIGH",
    "MQTT-DoS-Connect_Flood": "HIGH",
    "MQTT-DDoS-Publish_Flood": "HIGH",
    "MQTT-DoS-Publish_Flood": "HIGH",
    "DoS": "HIGH",
    "DDoS": "CRITICAL",
    "TCP_IP-DDoS-SYN": "CRITICAL",
    "TCP_IP-DDoS-UDP": "CRITICAL",
    "TCP_IP-DoS-SYN": "HIGH",
    "TCP_IP-DoS-UDP": "HIGH",
    "Attack": "HIGH",
}


def get_rss_mb() -> float:
    """İşlemin tepe RAM kullanımını (MB) döndürür (macOS: byte, Linux: KB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


def resolve_onnx_path(task: str, precision: str) -> Path:
    """Seçilen görev ve hassasiyet (fp32 / int8_static / int8_dynamic) için en iyi ONNX yolunu bulur."""
    fname = {
        "fp32": "model.onnx",
        "int8_static": "model_int8_static.onnx",
        "int8_dynamic": "model_int8_dynamic.onnx",
    }[precision]

    if task == "6class":
        hpo_best = RESULTS_DIR / "hpo" / "6class" / "best_optimized" / fname
        if hpo_best.exists():
            return hpo_best
        fallback = RESULTS_DIR / "6class" / fname
        if fallback.exists():
            return fallback
        raise FileNotFoundError(
            f"6class için {fname} bulunamadı. INT8 için önce '.venv/bin/python quantize.py' çalıştırın."
        )

    path = RESULTS_DIR / task / fname
    if not path.exists():
        raise FileNotFoundError(
            f"{task} için {fname} bulunamadı ({path}). "
            f"INT8 için önce '.venv/bin/python quantize.py' çalıştırın."
        )
    return path


def load_edge_session(onnx_path: Path) -> tuple[ort.InferenceSession, str, str]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name


def build_realistic_stream(
    feature_names: list[str],
    n_flows: int,
    benign_ratio: float,
    csv_path: Path | None,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, list[str]]:
    """Ham test CSV dosyalarından gerçekçi bir canlı IoMT akış simülasyonu oluşturur."""
    rng = np.random.default_rng(seed)

    if csv_path is not None:
        df = pd.read_csv(csv_path, usecols=feature_names, dtype=np.float64)
        cls_name = parse_class_from_filename(csv_path.name)
        take = min(len(df), n_flows)
        idx = rng.choice(len(df), size=take, replace=False) if take < len(df) else np.arange(len(df))
        X_raw = df.iloc[idx][feature_names].to_numpy(dtype=np.float64)
        labels = [cls_name] * len(X_raw)
        return X_raw, labels

    test_files = sorted(TEST_DIR.glob("*.csv"))
    if not test_files:
        raise FileNotFoundError(f"{TEST_DIR} içinde test CSV dosyası bulunamadı.")

    benign_files = [f for f in test_files if parse_class_from_filename(f.name) == "Benign"]
    attack_files = [f for f in test_files if parse_class_from_filename(f.name) != "Benign"]

    n_benign = int(round(n_flows * benign_ratio))
    n_attack_total = max(0, n_flows - n_benign)
    per_attack = max(1, n_attack_total // max(1, len(attack_files)))

    x_chunks: list[np.ndarray] = []
    y_labels: list[str] = []

    if benign_files and n_benign > 0:
        df_b = pd.read_csv(benign_files[0], usecols=feature_names, dtype=np.float64)
        take = min(len(df_b), n_benign)
        idx = rng.choice(len(df_b), size=take, replace=False)
        x_chunks.append(df_b.iloc[idx][feature_names].to_numpy(dtype=np.float64))
        y_labels.extend(["Benign"] * take)

    for af in attack_files:
        if n_attack_total <= 0:
            break
        df_a = pd.read_csv(af, usecols=feature_names, dtype=np.float64)
        cls_name = parse_class_from_filename(af.name)
        take = min(len(df_a), per_attack)
        idx = rng.choice(len(df_a), size=take, replace=False)
        x_chunks.append(df_a.iloc[idx][feature_names].to_numpy(dtype=np.float64))
        y_labels.extend([cls_name] * take)

    X_raw = np.concatenate(x_chunks, axis=0)
    y_arr = np.array(y_labels)
    perm = rng.permutation(len(X_raw))
    return X_raw[perm], y_arr[perm].tolist()


def true_label_for_task(label_12: str, task: str) -> str:
    if task == "binary":
        return "Benign" if label_12 == "Benign" else "Attack"
    if task == "6class":
        return CLASS12_TO_CLASS6.get(label_12, label_12)
    return label_12


def run_edge_demo(
    mode: str = "cascaded",
    task: str = "6class",
    stage2_task: str = "6class",
    precision: str = "fp32",
    n_flows: int = 2000,
    benign_ratio: float = 0.75,
    attack_threshold: float = 0.50,
    show_alerts: int = 12,
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """Ham IoMT akışları üzerinde gerçek zamanlı tek-akış uç tahmin simülasyonunu çalıştırır."""
    prep_bundle = joblib.load(PROCESSED_DIR / "preprocessor.joblib")
    preprocessor = prep_bundle["preprocessor"]
    feature_names: list[str] = prep_bundle["feature_names"]

    print("=" * 96)
    print(f"IoMT UÇ AĞ GEÇİDİ (EDGE GATEWAY) CANLI SALDIRI TESPİT SİMÜLASYONU | Mod: {mode.upper()} | Hassasiyet: {precision}")
    print("=" * 96)

    X_raw, true_12_labels = build_realistic_stream(
        feature_names=feature_names,
        n_flows=n_flows,
        benign_ratio=benign_ratio,
        csv_path=csv_path,
    )
    total_flows = len(X_raw)
    print(f"Akış kuyruğu hazır: {total_flows:,} ham ağ akışı ({len(feature_names)} öznitelik)")

    if mode == "cascaded":
        s1_prec = "int8_static" if precision == "hybrid" else precision
        s2_prec = "int8_dynamic" if precision == "hybrid" else precision
        s1_path = resolve_onnx_path("binary", s1_prec)
        s2_path = resolve_onnx_path(stage2_task, s2_prec)
        s1_sess, s1_in, s1_out = load_edge_session(s1_path)
        s2_sess, s2_in, s2_out = load_edge_session(s2_path)
        eval_task = stage2_task
        s2_names = TASK_CLASS_NAMES[stage2_task]
        total_model_kb = (s1_path.stat().st_size + s2_path.stat().st_size) / 1024.0
        print(
            f"  Aşama 1 (Binary Filtre) : {s1_path.name} [{s1_prec}] "
            f"({s1_path.stat().st_size / 1024:.1f} KB) | eşik={attack_threshold:.2f}"
        )
        print(
            f"  Aşama 2 ({stage2_task:<7} Tür)   : {s2_path.name} [{s2_prec}] "
            f"({s2_path.stat().st_size / 1024:.1f} KB)"
        )
        print(f"  Toplam ONNX Ayak İzi    : {total_model_kb:.1f} KB")
    else:
        single_prec = "int8_dynamic" if precision == "hybrid" else precision
        m_path = resolve_onnx_path(task, single_prec)
        m_sess, m_in, m_out = load_edge_session(m_path)
        eval_task = task
        m_names = TASK_CLASS_NAMES[task]
        total_model_kb = m_path.stat().st_size / 1024.0
        print(f"  Tek Model ({task:<7})     : {m_path.name} [{single_prec}] ({total_model_kb:.1f} KB)")

    # Isınma (warmup)
    warm_x = preprocessor.transform(X_raw[:1])
    if mode == "cascaded":
        for _ in range(30):
            s1_sess.run([s1_out], {s1_in: warm_x})
            s2_sess.run([s2_out], {s2_in: warm_x})
    else:
        for _ in range(30):
            m_sess.run([m_out], {m_in: warm_x})

    prep_ms = np.empty(total_flows, dtype=np.float64)
    infer_ms = np.empty(total_flows, dtype=np.float64)
    e2e_ms = np.empty(total_flows, dtype=np.float64)

    pred_labels: list[str] = []
    stage2_calls = 0
    alerts_shown = 0
    alert_counts: Counter[str] = Counter()

    print(f"\nCanlı Alarm Akışı (ilk {show_alerts} saldırı alarmı):")
    print(f"{'Akış#':>6}  {'Seviye':<9} {'Tahmin Edilen Saldırı':<25} {'Güven':>7}  {'Gerçek Etiket':<25} {'Uçtan Uca':>10}")
    print("-" * 96)

    t_stream_start = time.perf_counter()
    for i in range(total_flows):
        row = X_raw[i : i + 1]

        t0 = time.perf_counter()
        x_scaled = preprocessor.transform(row)
        t1 = time.perf_counter()

        if mode == "cascaded":
            logits1 = s1_sess.run([s1_out], {s1_in: x_scaled})[0][0]
            probs1 = softmax_1d(logits1)
            attack_prob = float(probs1[1])

            if attack_prob < attack_threshold:
                pred_cls = "Benign"
                conf = float(probs1[0])
            else:
                stage2_calls += 1
                logits2 = s2_sess.run([s2_out], {s2_in: x_scaled})[0][0]
                probs2 = softmax_1d(logits2)
                # Aşama 1 saldırı dediyse, Aşama 2'nin saldırı sınıfları arasından en güçlüsünü seç
                if int(np.argmax(probs2)) == 0 and len(probs2) > 1:
                    atk_idx = 1 + int(np.argmax(probs2[1:]))
                    pred_cls = s2_names[atk_idx]
                    conf = float(probs2[atk_idx])
                else:
                    idx2 = int(np.argmax(probs2))
                    pred_cls = s2_names[idx2]
                    conf = float(probs2[idx2])
        else:
            logits = m_sess.run([m_out], {m_in: x_scaled})[0][0]
            probs = softmax_1d(logits)
            idx_p = int(np.argmax(probs))
            pred_cls = m_names[idx_p]
            conf = float(probs[idx_p])

        t2 = time.perf_counter()
        prep_ms[i] = (t1 - t0) * 1000.0
        infer_ms[i] = (t2 - t1) * 1000.0
        e2e_ms[i] = (t2 - t0) * 1000.0
        pred_labels.append(pred_cls)

        if pred_cls != "Benign":
            alert_counts[pred_cls] += 1
            if alerts_shown < show_alerts:
                sev = SEVERITY_MAP.get(pred_cls, "HIGH")
                gt_mapped = true_label_for_task(true_12_labels[i], eval_task)
                print(
                    f"#{i + 1:>5}  [{sev:<7}] {pred_cls:<25} {conf * 100:>6.1f}%  "
                    f"{gt_mapped:<25} {e2e_ms[i]:>7.3f} ms"
                )
                alerts_shown += 1

    stream_total_s = time.perf_counter() - t_stream_start

    # Gerçek etiketlerle doğrulama (bilinen test sınıfları için)
    y_true_mapped = [true_label_for_task(lbl, eval_task) for lbl in true_12_labels]
    valid_classes = TASK_CLASS_NAMES[eval_task]
    metrics_summary: dict[str, Any] = {}
    if all(lbl in valid_classes for lbl in y_true_mapped):
        y_t_idx = np.array([valid_classes.index(lbl) for lbl in y_true_mapped])
        y_p_idx = np.array([valid_classes.index(lbl) for lbl in pred_labels])

        # İkili (Saldırı vs Benign) performans
        yt_bin = (y_t_idx != 0).astype(int)
        yp_bin = (y_p_idx != 0).astype(int)
        fp = int(np.sum((yt_bin == 0) & (yp_bin == 1)))
        tn = int(np.sum((yt_bin == 0) & (yp_bin == 0)))
        fn = int(np.sum((yt_bin == 1) & (yp_bin == 0)))
        tp = int(np.sum((yt_bin == 1) & (yp_bin == 1)))

        metrics_summary = {
            "overall_accuracy": round(float(accuracy_score(y_t_idx, y_p_idx)), 4),
            "overall_balanced_accuracy": round(float(balanced_accuracy_score(y_t_idx, y_p_idx)), 4),
            "overall_macro_f1": round(float(f1_score(y_t_idx, y_p_idx, average="macro", zero_division=0)), 4),
            "binary_detection_accuracy": round(float((tp + tn) / max(1, total_flows)), 4),
            "binary_attack_recall": round(float(tp / max(1, tp + fn)), 4),
            "binary_false_positive_rate": round(float(fp / max(1, fp + tn)), 4),
        }

    bypass_rate = (1.0 - stage2_calls / total_flows) * 100.0 if mode == "cascaded" else 0.0
    rss_mb = get_rss_mb()

    report = {
        "mode": mode,
        "eval_task": eval_task,
        "precision": precision,
        "total_flows": total_flows,
        "total_model_size_kb": round(total_model_kb, 2),
        "stage2_invoked_flows": stage2_calls if mode == "cascaded" else total_flows,
        "stage2_bypass_rate_pct": round(bypass_rate, 2),
        "latency_ms": {
            "preprocess_median": round(float(np.median(prep_ms)), 4),
            "inference_median": round(float(np.median(infer_ms)), 4),
            "end_to_end_median": round(float(np.median(e2e_ms)), 4),
            "end_to_end_p95": round(float(np.percentile(e2e_ms, 95)), 4),
            "end_to_end_p99": round(float(np.percentile(e2e_ms, 99)), 4),
        },
        "throughput_e2e_flows_per_sec": round(float(total_flows / stream_total_s), 1),
        "peak_process_rss_mb": round(rss_mb, 1),
        "alert_distribution": dict(alert_counts),
        "metrics": metrics_summary,
    }

    edge_dir = RESULTS_DIR / "edge"
    edge_dir.mkdir(parents=True, exist_ok=True)
    out_json = edge_dir / f"edge_demo_{mode}_{eval_task}_{precision}.json"
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print("UÇ AĞ GEÇİDİ PERFORMANS ÖZETİ (1-Thread CPU, Ham Akış -> Alarm)")
    print("=" * 96)
    print(f"  İşlenen akış sayısı       : {total_flows:,} akış ({stream_total_s:.2f} sn)")
    print(f"  Toplam ONNX model boyutu  : {total_model_kb:.1f} KB")
    if mode == "cascaded":
        print(
            f"  2. Aşama Atlanma (Bypass) : %{bypass_rate:.1f} "
            f"({total_flows - stage2_calls:,} normal akış yalnızca Aşama 1'de filtrelendi)"
        )
    print(
        f"  Gecikme (medyan)          : Ön işleme {report['latency_ms']['preprocess_median']:.4f} ms + "
        f"ONNX {report['latency_ms']['inference_median']:.4f} ms = "
        f"Uçtan uca {report['latency_ms']['end_to_end_median']:.4f} ms (p95: {report['latency_ms']['end_to_end_p95']:.4f} ms)"
    )
    print(f"  Uçtan uca işleme hızı     : ~{report['throughput_e2e_flows_per_sec']:,.0f} akış/sn")
    print(f"  Tepe bellek (Process RSS) : {rss_mb:.1f} MB")
    if metrics_summary:
        print(
            f"  Tespit Performansı        : İkili Doğruluk %{metrics_summary['binary_detection_accuracy'] * 100:.2f} | "
            f"Saldırı Yakalama %{metrics_summary['binary_attack_recall'] * 100:.2f} | "
            f"Yanlış Alarm (FPR) %{metrics_summary['binary_false_positive_rate'] * 100:.2f}"
        )
        print(
            f"  Çok Sınıflı ({eval_task:<7})     : Accuracy %{metrics_summary['overall_accuracy'] * 100:.2f} | "
            f"BalAcc %{metrics_summary['overall_balanced_accuracy'] * 100:.2f} | "
            f"Macro-F1 %{metrics_summary['overall_macro_f1'] * 100:.2f}"
        )
    print(f"  Rapor kaydı               : {out_json}")
    print("=" * 96)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IoMT Gerçek Zamanlı Uç Ağ Geçidi Saldırı Tespit Demosu")
    parser.add_argument("--mode", choices=["cascaded", "single"], default="cascaded")
    parser.add_argument("--task", choices=["binary", "6class", "12class"], default="6class", help="single mod için görev")
    parser.add_argument("--stage2-task", choices=["6class", "12class"], default="6class", help="cascaded mod 2. aşama görevi")
    parser.add_argument(
        "--precision",
        choices=["fp32", "int8_static", "int8_dynamic", "hybrid"],
        default="hybrid",
        help="hybrid: Aşama 1 int8_static (90 KB, 0.018 ms) + Aşama 2 int8_dynamic (sıfır F1 kaybı)",
    )
    parser.add_argument("--n-flows", type=int, default=2000, help="Simüle edilecek ham akış sayısı")
    parser.add_argument("--benign-ratio", type=float, default=0.75, help="Normal trafik oranı (gerçekçi ağ için 0.75-0.85)")
    parser.add_argument("--attack-threshold", type=float, default=0.50, help="Cascaded 1. aşama saldırı eşiği")
    parser.add_argument("--show-alerts", type=int, default=12, help="Ekrana yazdırılacak canlı alarm sayısı")
    parser.add_argument("--csv", type=Path, default=None, help="Opsiyonel: Belirli bir ham CSV dosyasında canlı test")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_edge_demo(
        mode=args.mode,
        task=args.task,
        stage2_task=args.stage2_task,
        precision=args.precision,
        n_flows=args.n_flows,
        benign_ratio=args.benign_ratio,
        attack_threshold=args.attack_threshold,
        show_alerts=args.show_alerts,
        csv_path=args.csv,
    )
