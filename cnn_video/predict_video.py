"""Run clip-level CNN inference on a video file or webcam."""
import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from video_data import preprocess_frame, sample_video


def predict_file(model, path, classes, config):
    clip = sample_video(path, config["num_frames"], config["image_size"])
    probabilities = model.predict(clip[None, ...], verbose=0)[0]
    order = np.argsort(probabilities)[::-1]
    for index in order[:min(3, len(classes))]:
        print(f"{classes[index]}: {probabilities[index]:.3f}")


def run_webcam(model, classes, config, every_n_frames=5):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions.")
    buffer = deque(maxlen=config["num_frames"])
    frame_number = 0
    current_label = "Collecting frames..."
    current_confidence = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_number += 1
            if frame_number % every_n_frames == 0:
                buffer.append(preprocess_frame(frame, config["image_size"]))
                if len(buffer) == config["num_frames"]:
                    batch = np.stack(buffer).astype(np.float32)[None, ...]
                    probabilities = model.predict(batch, verbose=0)[0]
                    predicted = int(np.argmax(probabilities))
                    current_label = classes[predicted]
                    current_confidence = float(probabilities[predicted])

            display = frame.copy()
            cv2.putText(
                display, f"{current_label} ({current_confidence:.2f})",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (40, 220, 40), 2, cv2.LINE_AA,
            )
            cv2.imshow("CNN video action recognition - press Q to quit", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Video path or webcam index (default: 0)")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/cnn_video"))
    parser.add_argument("--every", type=int, default=5, help="Webcam frames between samples")
    args = parser.parse_args()

    classes = json.loads((args.model_dir / "classes.json").read_text(encoding="utf-8"))
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(args.model_dir / "best_model.keras")

    if args.source.isdigit():
        run_webcam(model, classes, config, max(1, args.every))
    else:
        path = Path(args.source)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        predict_file(model, path, classes, config)


if __name__ == "__main__":
    main()
