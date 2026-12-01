# TensorFlow MediaPipe Landmark Experiments

This folder contains two separate TensorFlow/Keras sequence models evaluated on the retained MediaPipe Holistic landmark arrays:

1. The original stacked LSTM architecture (64, 128, 64 units), recreated in the evaluation script for comparison.
2. A separate 2D CNN that processes each sequence as a single-channel time-by-feature map.

The original notebook and its saved LSTM model are not modified. The 2D CNN is not an RGB-frame model and is not a CNN-LSTM hybrid.

## Dataset

90 custom-recorded sequences (30 per class: `hello`, `iloveyou`, `thanks`). Each sequence contains 30 frames and each frame has 1,662 values:

- Pose: 33 × 4 = 132
- Face: 468 × 3 = 1,404
- Left hand: 21 × 3 = 63
- Right hand: 21 × 3 = 63

## 2D representation

Each sequence is reshaped from (30, 1662) to (30, 1662, 1). The 30 time steps form one spatial dimension, the concatenated landmark feature vector forms the other, and the final dimension is the single input channel. Conv2D layers learn local patterns across this time-feature plane.

## Paired evaluation protocol

Run `train_cv.py` to evaluate the original LSTM and 2D CNN on identical stratified 5-fold outer splits. Each outer training partition is further divided into training and validation subsets for early stopping. Normalization statistics are fitted only on the inner training subset.

Gaussian noise (default standard deviation 0.03 in normalized feature units) is applied only to training examples. Validation and held-out test examples remain clean. The measured results are written to `results/metrics.json` for both architectures, including out-of-fold accuracy, macro precision/recall/F1, fold mean and standard deviation, confusion matrices, per-class reports, and fold details.

The 2D CNN evaluation completed on the 90-sequence dataset using five stratified folds, no noise augmentation, and up to 100 epochs per fold (early-stopping patience 12). The same outer folds were used for the LSTM baseline.

| Model | Out-of-fold accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Original LSTM | 52.22% | 52.67% | 52.22% | 52.37% |
| 2D CNN | 62.22% | 79.07% | 62.22% | 55.61% |

[View the completed GitHub Actions run](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46626247758).

The 2D CNN correctly classified 56 of 90 sequences. Its class-wise recall was 80% for `hello`, 10% for `iloveyou`, and 96.67% for `thanks`, so the overall accuracy hides a substantial weakness on the `iloveyou` class. The earlier 1D CNN results in the root README are historical and must not be interpreted as measurements of this 2D CNN.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r pose_cnn/requirements.txt
python pose_cnn/train_cv.py --data-dir MP_Data --noise-std 0.03
```

## Limitations

- Only 90 custom-recorded sequences across three gesture classes.
- Sequence-level folds are not performer-independent; unseen-person generalization is untested.
- The feature axis follows the concatenated MediaPipe representation; it is not a conventional image with naturally uniform spatial neighborhoods.
- Noise augmentation is a training regularizer, not a replacement for more participants and recordings.
