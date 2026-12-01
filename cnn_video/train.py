"""Train the lightweight MobileNetV2 + temporal CNN video classifier.

Expected layout:
data/videos/
  train/<class_name>/*.(mp4|avi|mov|mkv)
  val/<class_name>/*.(mp4|avi|mov|mkv)
  test/<class_name>/*.(mp4|avi|mov|mkv)  # optional until evaluation
"""
import argparse
import json
from pathlib import Path
import tensorflow as tf

from model import build_video_classifier
from video_data import VideoSequence, get_class_names


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN video action classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/videos"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/cnn_video"))
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames < 3 or args.image_size < 96 or args.batch_size < 1:
        raise ValueError("--frames must be >= 3, --image-size >= 96, and batch size positive")

    tf.keras.utils.set_random_seed(args.seed)
    train_dir, val_dir = args.data_dir / "train", args.data_dir / "val"
    class_names = get_class_names(train_dir)
    val_classes = get_class_names(val_dir)
    if class_names != val_classes:
        raise ValueError(
            "Train/validation class folders must match exactly. "
            f"Train={class_names}, val={val_classes}"
        )

    train_data = VideoSequence(
        train_dir, class_names, args.batch_size, args.frames,
        args.image_size, shuffle=True,
    )
    val_data = VideoSequence(
        val_dir, class_names, args.batch_size, args.frames,
        args.image_size, shuffle=False,
    )

    weights = None if args.weights == "none" else "imagenet"
    model, _ = build_video_classifier(
        len(class_names), args.frames, args.image_size, weights
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "classes.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    (args.output_dir / "config.json").write_text(
        json.dumps({
            "num_frames": args.frames,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "weights": args.weights,
            "seed": args.seed,
        }, indent=2),
        encoding="utf-8",
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            args.output_dir / "best_model.keras",
            monitor="val_accuracy", mode="max", save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6,
        ),
        tf.keras.callbacks.CSVLogger(args.output_dir / "training_history.csv"),
    ]
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    model.save(args.output_dir / "last_model.keras")
    print(f"Training complete. Artifacts saved to: {args.output_dir.resolve()}")
    print("Run evaluate.py on a held-out test split before reporting any metric.")


if __name__ == "__main__":
    main()
