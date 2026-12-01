"""Five-fold stratified cross-validation for the MediaPipe pose temporal CNN."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)

from model import PoseTemporalCNN
from data import load_pose_sequences


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def standardize(train_x: np.ndarray, other_x: np.ndarray):
    """Fit feature normalization on training data only, then transform both sets."""
    flat = train_x.reshape(-1, train_x.shape[-1])
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    train_z = ((train_x - mean[None, :, :]) / std[None, :, :]).astype(np.float32)
    other_z = ((other_x - mean[None, :, :]) / std[None, :, :]).astype(np.float32)
    return train_z, other_z, mean.squeeze(0), std.squeeze(0)


def predict(model, x: np.ndarray, device: torch.device, batch_size: int = 16):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size]).to(device)
            outputs.append(model(batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(outputs)


def train_fold(x_train, y_train, x_val, y_val, args, device):
    model = PoseTemporalCNN(
        input_features=x_train.shape[-1], num_classes=args.classes
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    train_ds = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True
    )
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(x_val_t), y_val_t).item())
        scheduler.step(val_loss)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    return model, best_epoch, best_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("MP_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("pose_cnn/results"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    seed_everything(args.seed)
    x, y, class_names = load_pose_sequences(args.data_dir)
    args.classes = len(class_names)
    counts = {name: int((y == i).sum()) for i, name in enumerate(class_names)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Loaded {len(x)} sequences: {counts}; "
        f"sequence shape={tuple(x.shape[1:])}; device={device}"
    )

    splitter = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    oof_predictions = np.full(len(y), -1, dtype=np.int64)
    fold_results = []

    for fold, (outer_train, outer_test) in enumerate(splitter.split(x, y), start=1):
        inner_train, inner_val = train_test_split(
            outer_train,
            test_size=0.20,
            random_state=args.seed + fold,
            stratify=y[outer_train],
        )
        x_train, x_val, mean, std = standardize(
            x[inner_train], x[inner_val]
        )
        x_outer_test = (
            (x[outer_test] - mean[None, None, :]) / std[None, None, :]
        ).astype(np.float32)

        model, best_epoch, best_val_loss = train_fold(
            x_train, y[inner_train], x_val, y[inner_val], args, device
        )
        predictions = predict(model, x_outer_test, device)
        oof_predictions[outer_test] = predictions
        fold_accuracy = float(accuracy_score(y[outer_test], predictions))
        fold_results.append({
            "fold": fold,
            "inner_train_sequences": int(len(inner_train)),
            "inner_validation_sequences": int(len(inner_val)),
            "held_out_sequences": int(len(outer_test)),
            "best_epoch": int(best_epoch),
            "best_validation_loss": float(best_val_loss),
            "held_out_accuracy": fold_accuracy,
        })
        print(
            f"Fold {fold}/{args.folds}: held_out_accuracy={fold_accuracy:.4f}, "
            f"best_epoch={best_epoch}"
        )

    if (oof_predictions < 0).any():
        raise RuntimeError("Some samples were not evaluated by cross-validation")

    precision, recall, f1, _ = precision_recall_fscore_support(
        y, oof_predictions, average="macro", zero_division=0
    )
    fold_accuracies = [row["held_out_accuracy"] for row in fold_results]
    results = {
        "experiment": "MediaPipe Holistic landmark temporal CNN",
        "status": "cross_validation_completed",
        "dataset": {
            "source": "MP_Data: custom-recorded landmark sequences",
            "num_sequences": int(len(x)),
            "num_classes": int(len(class_names)),
            "class_names": class_names,
            "sequences_per_class": counts,
            "frames_per_sequence": int(x.shape[1]),
            "features_per_frame": int(x.shape[2]),
        },
        "method": {
            "model": "1D temporal CNN over 1,662-dimensional MediaPipe Holistic frame features",
            "folds": int(args.folds),
            "stratified": True,
            "normalization": "per-feature mean/std fitted only on each fold's inner training subset",
            "seed": int(args.seed),
            "device": str(device),
        },
        "metrics": {
            "out_of_fold_accuracy": float(accuracy_score(y, oof_predictions)),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
            "fold_accuracy_mean": float(np.mean(fold_accuracies)),
            "fold_accuracy_std": (
                float(np.std(fold_accuracies, ddof=1))
                if len(fold_accuracies) > 1 else 0.0
            ),
            "confusion_matrix": confusion_matrix(
                y, oof_predictions, labels=list(range(len(class_names)))
            ).tolist(),
            "classification_report": classification_report(
                y, oof_predictions,
                labels=list(range(len(class_names))),
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            ),
        },
        "fold_results": fold_results,
        "limitations": [
            "Small custom dataset; cross-validation does not establish performance on unseen people.",
            "The retained samples may come from a limited number of performers; person-independent testing needs additional participants.",
            "Metrics apply only to this landmark dataset and are not UCF101 results.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "metrics.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["metrics"], indent=2))
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
