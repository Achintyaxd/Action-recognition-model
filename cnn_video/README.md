# CNN Video Classification Experiment

This folder contains a new, reproducible CNN-based video-classification experiment, separate from the original MediaPipe-Holistic/LSTM gesture recognizer in this repository.

It uses a shared MobileNetV2 image encoder to extract visual features from uniformly sampled video frames, followed by temporal 1D convolutions over the ordered frame features and a classification head.

> Architecture note: This is a CNN with temporal convolutions. It is not an LRCN, CNN-LSTM, or 3D CNN.

> Status: Code scaffold / experiment implementation. This addition has not yet been trained or evaluated. No accuracy, training-time improvement, or benchmark result is claimed for it.

## Architecture

1. OpenCV samples a fixed number of frames from each video.
2. Frames are resized and preprocessed for MobileNetV2.
3. A shared, ImageNet-pretrained MobileNetV2 extracts frame-level visual features.
4. Two 1D convolutional layers model local patterns across the ordered sequence of frame features.
5. Temporal pooling, dense layers, and Softmax produce class probabilities.

The defaults (8 frames, 160 x 160 pixels, batch size 2) are deliberately conservative for a laptop GPU. Reduce the batch size, frame count, or image dimensions if memory is limited. ImageNet weights are downloaded by Keras on the first run; pass --weights none to initialize the backbone without pretrained weights when offline.

## Dataset format

Arrange video files into class folders with fixed train/validation/test splits:

```text
data/videos/
  train/
    walking/
      clip_001.mp4
    jumping/
      clip_002.mp4
  val/
    walking/
    jumping/
  test/
    walking/
    jumping/
```

Supported formats: .mp4, .avi, .mov, .mkv.

Use the same class names in all splits. Keep videos from the same recording session/person in only one split wherever possible. Do not put adjacent clips from the same source recording across train and test; that can inflate evaluation results. The test split is only used by evaluate.py.

The code does not redistribute UCF101 or any other dataset. Obtain datasets from their official source and check their terms before use. You may also use your own recorded videos.

## Setup

From the repository root:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r cnn_video/requirements.txt
```

## Train

```bash
python cnn_video/train.py --data-dir data/videos --epochs 20 --batch-size 2 --frames 8 --image-size 160
```

To run without downloading ImageNet weights:

```bash
python cnn_video/train.py --weights none
```

The best model, class order, configuration, and training history are saved under artifacts/cnn_video/.

## Evaluate

After training, evaluate only on the held-out test split:

```bash
python cnn_video/evaluate.py --data-dir data/videos
```

This prints per-class precision, recall, F1-score, sample support, and a confusion matrix. Report measured results only after this step.

## Inference

On a video file:

```bash
python cnn_video/predict_video.py --source path/to/video.mp4
```

On the default webcam:

```bash
python cnn_video/predict_video.py --source 0
```

Press Q to close the webcam window.

## Resource notes

- The pipeline decodes only the selected frames for each clip rather than processing every frame. This is uniform frame sampling; no training-time reduction is claimed until measured.
- Start with a small batch size (1-2) and 6-8 frames on a GPU with limited VRAM.
- Training speed depends on video length, codec, storage, GPU, CPU decoding, and dataset size. Record actual wall-clock time on your hardware.
- MobileNetV2's ImageNet weights are frozen in this baseline. Fine-tuning can be added after establishing a reproducible baseline.

## Relationship to the original project

The root-level notebook and Pycharm Action Recognition/Final.py contain the original MediaPipe-Holistic/LSTM gesture-recognition work. That model classifies the project's recorded hello, thanks, and iloveyou gestures from landmark sequences.

The CNN experiment here is separate and should be described as a later implementation, not as evidence for any historical UCF101 result.