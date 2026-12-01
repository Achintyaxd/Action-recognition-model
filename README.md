# Gesture Recognition with MediaPipe and Deep Learning

Final-year project work exploring two independent sequence-classification architectures for three custom-recorded gestures: `hello`, `thanks`, and `iloveyou`.

The original MediaPipe Holistic + TensorFlow/Keras stacked LSTM remains preserved. A separate TensorFlow/Keras temporal 1D CNN experiment uses the retained landmark sequences.

## Project structure

| Component | Purpose |
|---|---|
| [Final code.ipynb](Final%20code.ipynb) | Original landmark collection, LSTM training, and original holdout evaluation |
| [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py) | Original Streamlit webcam inference application |
| [action.h5](action.h5) | Saved original LSTM model |
| [MP_Data/](MP_Data/) | Extracted MediaPipe Holistic landmark sequences |
| [pose_cnn/](pose_cnn/) | Independent TensorFlow/Keras CNN and paired LSTM/CNN cross-validation scripts/results |

## Dataset and features

90 custom-recorded sequences (30 per gesture class), each containing 30 frames and 1,662 values per frame:

- Pose: 33 landmarks × 4 = 132
- Face: 468 landmarks × 3 = 1,404
- Left hand: 21 landmarks × 3 = 63
- Right hand: 21 landmarks × 3 = 63

## Model 1 — Original stacked LSTM

The original TensorFlow/Keras architecture uses LSTM layers with 64, 128, and 64 units, followed by Dense layers (64 and 32) and a three-class Softmax output. The Streamlit application supports webcam-based inference.

### Original notebook holdout result

| Evaluation | Test samples | Correct | Accuracy |
|---|---:|---:|---:|
| Original notebook split (5% holdout) | 5 | 5 | 100% |

This is the actual saved notebook result, but the holdout is only five samples and is not a robust estimate of generalization. It is not a cross-validation score.

## Model 2 — Separate temporal CNN

A standalone TensorFlow/Keras Conv1D model classifies the same MediaPipe landmark sequences. It does not combine CNN and LSTM layers and is not an RGB-video CNN because the original raw video recordings are no longer available.

## Paired cross-validation

The evaluation script now evaluates **both** architectures using the same stratified 5-fold outer splits:

- Original stacked LSTM (64–128–64), matching the notebook's architecture
- Separate temporal 1D CNN
- Each outer training partition has an inner stratified validation split for early stopping
- Feature normalization is fitted on inner training data only
- Gaussian landmark-noise augmentation is applied to training subsets only; validation and held-out folds remain unmodified

The measured results for both models are written to [pose_cnn/results/metrics.json](pose_cnn/results/metrics.json), including out-of-fold accuracy, macro precision/recall/F1, fold mean and standard deviation, confusion matrices, per-class reports, and fold-level scores. The table below is populated from that run; no accuracy is manually targeted or edited.

| Model | Cross-validation | OOF accuracy | Macro F1 |
|---|---|---:|---:|
| Original stacked LSTM (64–128–64) | Stratified 5-fold | Pending run | Pending run |
| Separate temporal 1D CNN | Same stratified 5-fold splits | Pending run | Pending run |

## Important limitations

The dataset is small and self-recorded. The cross-validation is sequence-level, not performer-independent, so it does not establish performance on unseen people, cameras, or environments. Added noise is a training regularizer, not a substitute for collecting more varied recordings. These are three-gesture landmark experiments, not UCF101 results or general-purpose action-recognition benchmarks.

## Reproducing the paired evaluation

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r pose_cnn/requirements.txt
python pose_cnn/train_cv.py --data-dir MP_Data --noise-std 0.03
```

See [pose_cnn/README.md](pose_cnn/README.md) for implementation details.

## Technologies

Python, TensorFlow/Keras, OpenCV, MediaPipe Holistic, NumPy, scikit-learn, and Streamlit.
