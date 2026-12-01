# TensorFlow MediaPipe Landmark Experiments

This folder contains two **separate** TensorFlow/Keras sequence models evaluated on the retained MediaPipe Holistic landmark arrays:

1. The original stacked LSTM architecture (64, 128, 64 units), recreated from `Final code.ipynb`.
2. A separate temporal 1D CNN built for this follow-up experiment.

The CNN is not an RGB-frame model and neither architecture is a CNN-LSTM hybrid.

## Dataset

90 custom-recorded sequences (30 per class: `hello`, `iloveyou`, `thanks`). Each sequence contains 30 frames and each frame has 1,662 values:

- Pose: 33 × 4 = 132
- Face: 468 × 3 = 1,404
- Left hand: 21 × 3 = 63
- Right hand: 21 × 3 = 63

## Paired evaluation protocol

Run `train_cv.py` to evaluate both models on identical stratified 5-fold outer splits. Each outer training partition is further divided into training and validation subsets for early stopping. Normalization statistics are fitted only on the inner training subset.

Gaussian noise (default standard deviation 0.03 in normalized feature units) is applied only to training examples. Validation and held-out test examples remain clean. The measured results are written to `results/metrics.json` for both architectures, including out-of-fold accuracy, macro precision/recall/F1, fold mean and standard deviation, confusion matrices, per-class reports, and fold details.

This is a newly run cross-validation evaluation, not a value reconstructed from the original notebook's five-example holdout. The original notebook's saved result (5/5 correct) is reported separately in the root README.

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
- Noise augmentation is a training regularizer, not a replacement for more participants and recordings.
- These are not UCF101 results or general-purpose action-recognition benchmarks.
