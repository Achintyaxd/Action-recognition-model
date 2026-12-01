"""Evaluate the CNN video classifier on a held-out test directory."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from video_data import VideoSequence, get_class_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/videos"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/cnn_video"))
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    classes = json.loads((args.model_dir / "classes.json").read_text(encoding="utf-8"))
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    test_dir = args.data_dir / "test"
    if get_class_names(test_dir) != classes:
        raise ValueError("Test class folders must match the training class order.")

    test_data = VideoSequence(
        test_dir, classes, args.batch_size,
        config["num_frames"], config["image_size"], shuffle=False,
    )
    model = tf.keras.models.load_model(args.model_dir / "best_model.keras")
    probabilities = model.predict(test_data, verbose=1)
    predictions = np.argmax(probabilities, axis=1)
    actual = np.concatenate([test_data[i][1] for i in range(len(test_data))])

    print("Held-out test samples:", len(actual))
    print(classification_report(
        actual, predictions, labels=range(len(classes)),
        target_names=classes, zero_division=0,
    ))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(actual, predictions, labels=range(len(classes))))


if __name__ == "__main__":
    main()
