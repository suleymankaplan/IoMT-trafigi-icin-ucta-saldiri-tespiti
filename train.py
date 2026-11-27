"""Hafif 1D-CNN modelinin eğitimi (Apple MPS / CUDA / CPU destekli, sınıf ağırlık boostlu)."""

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
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from config import PROCESSED_DIR, RANDOM_SEED, RESULTS_DIR, TASK_CLASS_NAMES, map_labels
from model import EdgeIoMT1DCNN, WeightedFocalLoss, count_parameters
from preprocess import compute_class_weights


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_class_boost(spec: str | None) -> dict[str, float]:
    """'Spoofing=2.0,MQTT=1.2' biçimindeki CLI stringini sözlüğe çevirir."""
    if not spec:
        return {}
    boost: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Geçersiz --class-boost biçimi: {item!r}. Örnek: 'Spoofing=2.0'")
        k, v = item.split("=", 1)
        boost[k.strip()] = float(v.strip())
    return boost


def build_final_class_weights(
    y: np.ndarray,
    class_names: list[str],
    weight_power: float = 0.5,
    class_boost: dict[str, float] | None = None,
) -> list[float]:
    """Karekök/ters-frekans ağırlıkları üzerine opsiyonel sınıf bazlı çarpan uygular."""
    weights = np.array(
        compute_class_weights(y, num_classes=len(class_names), power=weight_power),
        dtype=np.float64,
    )
    if class_boost:
        for cls_name, mult in class_boost.items():
            if cls_name in class_names:
                weights[class_names.index(cls_name)] *= float(mult)
    # Ortalama ağırlığı tekrar 1.0'a normalize et (lr ölçeği bozulmasın)
    nonzero = weights > 0
    if np.any(nonzero):
        weights[nonzero] /= np.mean(weights[nonzero])
    return [round(float(w), 6) for w in weights]


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    X_t: torch.Tensor,
    y_t: torch.Tensor,
    criterion: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Doğrulama setinde kayıp, genel ve sınıf bazlı metrikleri hesaplar."""
    model.eval()
    n = len(y_t)
    total_loss = 0.0
    preds_list: list[np.ndarray] = []
    preloaded = X_t.device.type == device.type

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X_t[start:end] if preloaded else X_t[start:end].to(device, non_blocking=True)
        yb = y_t[start:end] if preloaded else y_t[start:end].to(device, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * (end - start)
        preds_list.append(logits.argmax(dim=1).cpu().numpy())

    y_true = y_t.cpu().numpy() if y_t.device.type != "cpu" else y_t.numpy()
    y_pred = np.concatenate(preds_list)
    res: dict[str, Any] = {
        "loss": total_loss / n,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if class_names is not None:
        prec, rec, f1s, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            zero_division=0,
        )
        res["per_class"] = {
            name: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1s[i]),
            }
            for i, name in enumerate(class_names)
        }
    return res


def save_training_curves(history: list[dict[str, Any]], out_path: Path, task: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title(f"Kayıp (Loss) — {task}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], marker="o", label="Val Macro-F1")
    axes[1].plot(epochs, [h["val_balanced_acc"] for h in history], marker="^", label="Val Balanced Acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], marker="s", alpha=0.6, label="Val Accuracy")
    axes[1].set_title(f"Doğrulama Metrikleri — {task}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Skor")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_model(
    task: str = "6class",
    epochs: int = 20,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    weight_power: float = 0.5,
    class_boost: dict[str, float] | None = None,
    focal_gamma: float = 1.0,
    label_smoothing: float = 0.0,
    dropout: float = 0.25,
    base_channels: int = 32,
    kernel_size: int = 3,
    fc_dim: int = 96,
    patience: int = 6,
    device_name: str = "auto",
    seed: int = RANDOM_SEED,
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    out_dir: Path | None = None,
    preloaded_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    save_plots: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Seçilen görev ve hiperparametrelerle 1D-CNN modelini eğitir ve özet sözlük döndürür."""
    set_seed(seed)
    device = select_device(device_name)

    class_names = TASK_CLASS_NAMES[task]
    num_classes = len(class_names)

    target_dir = out_dir if out_dir is not None else (results_dir / task)
    target_dir.mkdir(parents=True, exist_ok=True)

    if preloaded_data is not None:
        X_train_np, y_train_np, X_val_np, y_val_np = preloaded_data
    else:
        if not (processed_dir / "X_train.npy").exists():
            raise FileNotFoundError(
                f"{processed_dir} içinde işlenmiş veri bulunamadı. Önce 'python preprocess.py' çalıştırın."
            )
        X_train_np = np.load(processed_dir / "X_train.npy")
        y_train_np = map_labels(np.load(processed_dir / "y_train.npy"), task)
        X_val_np = np.load(processed_dir / "X_val.npy")
        y_val_np = map_labels(np.load(processed_dir / "y_val.npy"), task)

    num_features = int(X_train_np.shape[1])

    X_train_t = torch.from_numpy(X_train_np)
    y_train_t = torch.from_numpy(y_train_np)
    X_val_t = torch.from_numpy(X_val_np)
    y_val_t = torch.from_numpy(y_val_np)

    # Apple MPS / CUDA bellek kopyalama darboğazını kaldırmak için tensörleri doğrudan cihaza al
    on_device = False
    if device.type in ("mps", "cuda"):
        try:
            X_train_t = X_train_t.to(device)
            y_train_t = y_train_t.to(device)
            X_val_t = X_val_t.to(device)
            y_val_t = y_val_t.to(device)
            on_device = True
        except RuntimeError:
            on_device = False

    cls_weights_list = build_final_class_weights(
        y_train_np,
        class_names=class_names,
        weight_power=weight_power,
        class_boost=class_boost,
    )
    cls_weights_t = torch.tensor(cls_weights_list, dtype=torch.float32, device=device)

    model = EdgeIoMT1DCNN(
        num_features=num_features,
        num_classes=num_classes,
        dropout=dropout,
        base_channels=base_channels,
        kernel_size=kernel_size,
        fc_dim=fc_dim,
    ).to(device)
    n_params = count_parameters(model)

    criterion = WeightedFocalLoss(
        weight=cls_weights_t,
        gamma=focal_gamma,
        label_smoothing=label_smoothing,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    if verbose:
        print("=" * 90)
        print(
            f"EĞİTİM BAŞLIYOR | Görev: {task} ({num_classes} sınıf) | Cihaz: {device} (preloaded={on_device}) | "
            f"Parametre: {n_params:,} (~{n_params * 4 / 1024:.1f} KB FP32)"
        )
        print(
            f"Mimari: base_ch={base_channels}, k={kernel_size}, fc={fc_dim}, drop={dropout} | "
            f"Opt: bs={batch_size}, lr={lr}, wd={weight_decay}, wp={weight_power}, "
            f"gamma={focal_gamma}, ls={label_smoothing}"
        )
        if class_boost:
            print(f"Sınıf boost çarpanları: {class_boost}")
        for c_name, w_val in zip(class_names, cls_weights_list):
            print(f"  - {c_name:<26}: {w_val:.4f}")
        print("=" * 90)

    best_macro_f1 = -1.0
    best_val_snapshot: dict[str, Any] = {}
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    ckpt_path = target_dir / "best_model.pt"

    n_train = len(y_train_t)
    t_start_all = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()

        perm = torch.randperm(n_train, device=X_train_t.device)
        running_loss = 0.0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_train_t[idx] if on_device else X_train_t[idx].to(device, non_blocking=True)
            yb = y_train_t[idx] if on_device else y_train_t[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(idx)

        scheduler.step()
        val_metrics = evaluate_split(
            model,
            X_val_t,
            y_val_t,
            criterion,
            batch_size * 2,
            device,
            class_names=class_names,
        )
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
        train_loss = running_loss / n_train
        cur_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_balanced_acc": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "seconds": round(elapsed, 2),
        }
        history.append(row)

        marker = ""
        if val_metrics["macro_f1"] > best_macro_f1 + 1e-4:
            best_macro_f1 = val_metrics["macro_f1"]
            best_val_snapshot = val_metrics
            best_epoch = epoch
            no_improve = 0
            marker = "  <-- EN İYİ"
            torch.save(
                {
                    "task": task,
                    "class_names": class_names,
                    "num_features": num_features,
                    "num_classes": num_classes,
                    "dropout": dropout,
                    "base_channels": base_channels,
                    "kernel_size": kernel_size,
                    "fc_dim": fc_dim,
                    "n_params": n_params,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_macro_f1,
                    "hyperparams": {
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "weight_power": weight_power,
                        "class_boost": class_boost or {},
                        "focal_gamma": focal_gamma,
                        "label_smoothing": label_smoothing,
                        "dropout": dropout,
                        "base_channels": base_channels,
                        "kernel_size": kernel_size,
                        "fc_dim": fc_dim,
                    },
                    "class_weights": dict(zip(class_names, cls_weights_list)),
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:4.1f}s) | "
                f"TrainLoss: {train_loss:.4f} | ValLoss: {val_metrics['loss']:.4f} | "
                f"ValAcc: {val_metrics['accuracy']:.4f} | ValBalAcc: {val_metrics['balanced_accuracy']:.4f} | "
                f"ValMacroF1: {val_metrics['macro_f1']:.4f}{marker}"
            )

        if no_improve >= patience:
            if verbose:
                print(f"Erken durdurma (Early Stopping): {patience} epoch boyunca Val Macro-F1 artmadı.")
            break

    total_time = time.perf_counter() - t_start_all
    summary = {
        "task": task,
        "device": str(device),
        "total_train_seconds": round(total_time, 2),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
        "best_val_balanced_acc": best_val_snapshot.get("balanced_accuracy", 0.0),
        "best_val_acc": best_val_snapshot.get("accuracy", 0.0),
        "best_val_per_class": best_val_snapshot.get("per_class", {}),
        "n_params": n_params,
        "ckpt_path": str(ckpt_path),
        "class_weights": dict(zip(class_names, cls_weights_list)),
        "epochs": history,
    }

    with open(target_dir / "history.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    if save_plots and history:
        save_training_curves(history, target_dir / "training_curves.png", task=task)

    # Cihaz belleğini temizle (ardışık HPO denemelerinde bellek sızıntısını önle)
    del model, optimizer, criterion, X_train_t, y_train_t, X_val_t, y_val_t
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    if verbose:
        print(
            f"\nEğitim tamamlandı ({total_time:.1f}s). "
            f"En iyi model (Epoch {best_epoch}, Val Macro-F1={best_macro_f1:.4f}): {ckpt_path}"
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EdgeIoMT1DCNN model eğitimi")
    parser.add_argument("--task", choices=["binary", "6class", "12class"], default="6class")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--weight-power", type=float, default=0.5, help="Sınıf ağırlığı kuvveti (0=yok, 0.5=karekök, 1.0=tam)")
    parser.add_argument("--class-boost", type=str, default=None, help="Ek sınıf ağırlık çarpanları (örn: 'Spoofing=2.0')")
    parser.add_argument("--focal-gamma", type=float, default=1.0, help="Focal Loss gamma (0=standart Weighted CE)")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--kernel-size", type=int, default=3, choices=[3, 5])
    parser.add_argument("--fc-dim", type=int, default=96)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        task=args.task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        weight_power=args.weight_power,
        class_boost=parse_class_boost(args.class_boost),
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        dropout=args.dropout,
        base_channels=args.base_channels,
        kernel_size=args.kernel_size,
        fc_dim=args.fc_dim,
        patience=args.patience,
        device_name=args.device,
    )
