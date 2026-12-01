"""Stratified CV for the TensorFlow MediaPipe landmark temporal CNN.

Gaussian landmark noise is applied only to training examples, after fold-specific
normalization. Validation and held-out examples remain untouched.
"""
from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from data import load_pose_sequences
from model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def standardize(train_x, other_x):
    flat = train_x.reshape(-1, train_x.shape[-1])
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (
        ((train_x - mean[None, :, :]) / std[None, :, :]).astype(np.float32),
        ((other_x - mean[None, :, :]) / std[None, :, :]).astype(np.float32),
        mean.squeeze(0), std.squeeze(0),
    )


def add_training_noise(x, noise_std, seed):
    """Perturb normalized training landmarks only; never validation/test data."""
    if noise_std <= 0:
        return x
    rng = np.random.default_rng(seed)
    return (x + rng.normal(0.0, noise_std, size=x.shape)).astype(np.float32)


def make_callbacks(patience):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("MP_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("pose_cnn/results"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=0.03,
                        help="Gaussian std in normalized feature units; applied to training only")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.folds < 2 or args.noise_std < 0:
        raise ValueError("folds must be >=2 and noise-std must be >=0")
    seed_everything(args.seed)

    x, y, class_names = load_pose_sequences(args.data_dir)
    counts = {name: int((y == i).sum()) for i, name in enumerate(class_names)}
    print(f"Loaded {len(x)} sequences: {counts}; shape={tuple(x.shape[1:])}")

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.full(len(y), -1, dtype=np.int64)
    fold_results = []

    for fold, (outer_train, outer_test) in enumerate(splitter.split(x, y), start=1):
        inner_train, inner_val = train_test_split(
            outer_train, test_size=0.20, random_state=args.seed + fold,
            stratify=y[outer_train],
        )
        x_train, x_val, mean, std = standardize(x[inner_train], x[inner_val])
        x_test = ((x[outer_test] - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

        # Augmentation affects training only; validation and outer test stay clean.
        x_train_aug = add_training_noise(x_train, args.noise_std, args.seed + fold)
        tf.keras.backend.clear_session()
        seed_everything(args.seed + fold)
        model = build_model(input_shape=x.shape[1:], num_classes=len(class_names))
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        history = model.fit(
            x_train_aug, y[inner_train],
            validation_data=(x_val, y[inner_val]),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=make_callbacks(args.patience),
            verbose=0,
        )
        probs = model.predict(x_test, batch_size=args.batch_size, verbose=0)
        pred = probs.argmax(axis=1)
        oof[outer_test] = pred
        fold_acc = float(accuracy_score(y[outer_test], pred))
        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
        fold_results.append({
            "fold": fold,
            "inner_train_sequences": int(len(inner_train)),
            "inner_validation_sequences": int(len(inner_val)),
            "held_out_sequences": int(len(outer_test)),
            "best_epoch": best_epoch,
            "held_out_accuracy": fold_acc,
        })
        print(f"Fold {fold}/{args.folds}: held_out_accuracy={fold_acc:.4f}; best_epoch={best_epoch}")

    if (oof < 0).any():
        raise RuntimeError("Some sequences did not receive an out-of-fold prediction")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, oof, average="macro", zero_division=0
    )
    fold_accs = [r["held_out_accuracy"] for r in fold_results]
    results = {
        "experiment": "TensorFlow MediaPipe Holistic landmark temporal CNN",
        "status": "cross_validation_completed",
        "dataset": {
            "source": "MP_Data: custom-recorded landmark sequences",
            "num_sequences": int(len(x)), "num_classes": int(len(class_names)),
            "class_names": class_names, "sequences_per_class": counts,
            "frames_per_sequence": int(x.shape[1]), "features_per_frame": int(x.shape[2]),
        },
        "method": {
            "framework": f"TensorFlow {tf.__version__}",
            "model": "1D temporal CNN over normalized 1,662-feature MediaPipe Holistic sequences",
            "folds": int(args.folds), "stratified": True,
            "normalization": "per-feature mean/std fitted on inner training subset only",
            "augmentation": {
                "type": "independent Gaussian noise on normalized landmark features",
                "noise_std": float(args.noise_std),
                "applied_to": "training subset only; validation and held-out test subsets remain unmodified",
            },
            "seed": int(args.seed), "device": "CPU (GitHub Actions runner)",
        },
        "metrics": {
            "out_of_fold_accuracy": float(accuracy_score(y, oof)),
            "macro_precision": float(precision), "macro_recall": float(recall),
            "macro_f1": float(f1), "fold_accuracy_mean": float(np.mean(fold_accs)),
            "fold_accuracy_std": float(np.std(fold_accs, ddof=1)),
            "confusion_matrix": confusion_matrix(y, oof, labels=list(range(len(class_names)))).tolist(),
            "classification_report": classification_report(
                y, oof, labels=list(range(len(class_names))), target_names=class_names,
                output_dict=True, zero_division=0,
            ),
        },
        "fold_results": fold_results,
        "limitations": [
            "Only 90 custom-recorded sequences across three gesture classes.",
            "Sequence-level folds are not performer-independent; unseen-person generalization is untested.",
            "Noise augmentation is a training regularizer, not a substitute for collecting more participants or recordings.",
            "Results are not UCF101 results and do not establish general-purpose action recognition.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "metrics.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["metrics"], indent=2))
    print(f"Saved metrics to {out}")


if __name__ == "__main__":
    main()
