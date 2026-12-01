# TensorFlow MediaPipe Pose Temporal CNN

This is a **separate TensorFlow/Keras CNN experiment** using retained MediaPipe Holistic landmark arrays from the original gesture-recognition project. It does not modify, combine with, or replace the original LSTM.

## Why landmark sequences?

The original RGB recordings are no longer available, while the extracted landmark arrays are retained. Therefore, this experiment uses the existing pose/face/hand landmark data rather than claiming to train an RGB-frame CNN.

## Dataset

90 custom-recorded sequences (30 per class: `hello`, `iloveyou`, `thanks`). Each sequence contains 30 frames and each frame has 1,662 values:

- Pose: 33 × 4 = 132
- Face: 468 × 3 = 1,404
- Left hand: 21 × 3 = 63
- Right hand: 21 × 3 = 63

## Architecture

A standalone temporal 1D CNN built with TensorFlow/Keras. It accepts `(30, 1662)` sequences, applies Conv1D feature/temporal blocks, global average pooling, dropout, and a three-class softmax classifier. It is not a CNN-LSTM or RGB-video CNN.

## Evaluation and noise augmentation

The script performs stratified 5-fold cross-validation. Each fold reserves an inner validation split for early stopping, fits feature normalization on inner training data only, and evaluates once on the untouched outer fold.

Gaussian noise (default standard deviation 0.03 in normalized feature units) is applied **only to the training subset** as landmark-noise augmentation. Validation and held-out test data remain unmodified. This is a legitimate robustness regularizer; the measured accuracy is reported as-is and is not targeted or manually adjusted.

The run writes out-of-fold accuracy, macro precision/recall/F1, fold mean and standard deviation, confusion matrix, per-class metrics, and fold details to `results/metrics.json`.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r pose_cnn/requirements.txt
python pose_cnn/train_cv.py --data-dir MP_Data --noise-std 0.03
```

A CPU-only TensorFlow build is installed by the requirements file. A compatible TensorFlow GPU setup may be used separately.

## Limitations

- The dataset contains only 90 sequences and three gestures.
- Cross-validation is sequence-level, not performer-independent. It does not establish accuracy on unseen people or environments.
- Added noise does not replace collecting more varied recordings.
- This is not UCF101 and is not a general-purpose action-recognition benchmark.
