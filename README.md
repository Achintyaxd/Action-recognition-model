# Gesture Recognition with MediaPipe and Deep Learning

Final-year project work exploring **two independent sequence-classification approaches** for three custom-recorded gestures: `hello`, `thanks`, and `iloveyou`.

The original MediaPipe Holistic + TensorFlow/Keras LSTM system is preserved as a standalone implementation. A separate TensorFlow/Keras temporal CNN experiment uses the retained landmark sequences.

## Project structure

| Component | Purpose |
|---|---|
| [Final code.ipynb](Final%20code.ipynb) | Original landmark collection, LSTM training, and notebook evaluation |
| [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py) | Original Streamlit webcam inference application |
| [action.h5](action.h5) | Saved original LSTM model |
| [MP_Data/](MP_Data/) | Extracted MediaPipe Holistic landmark sequences |
| [pose_cnn/](pose_cnn/) | Independent TensorFlow/Keras temporal 1D CNN, training script, and evaluation output |

## Shared landmark dataset

90 sequences (30 per gesture class), each containing 30 frames and 1,662 features per frame:

- Pose: 33 landmarks × 4 = 132
- Face: 468 landmarks × 3 = 1,404
- Left hand: 21 landmarks × 3 = 63
- Right hand: 21 landmarks × 3 = 63

## Model 1 — Original MediaPipe Holistic + LSTM

The original TensorFlow/Keras model uses stacked LSTM layers with 64, 128, and 64 units, followed by Dense layers (64 and 32) and a 3-class Softmax output. The Streamlit application supports webcam-based gesture inference.

### Original notebook result

| Metric | Result |
|---|---:|
| Test split | 5% (5 sequences) |
| Correct predictions | 5 / 5 |
| Accuracy | 100% (5-sample holdout) |

This result is taken from the saved notebook output. It is a very small holdout and should not be interpreted as a reliable estimate of generalization. The notebook's split is not documented as a fixed-seed or performer-independent split.

## Model 2 — Separate TensorFlow temporal CNN

The [pose_cnn/](pose_cnn/) folder contains a separate 1D CNN that operates on the same MediaPipe landmark sequences. It does not combine CNN and LSTM layers and is not an RGB-video CNN, because the original raw recordings are no longer available.

- TensorFlow/Keras Conv1D temporal feature extractor
- Global temporal pooling and 3-class classifier
- Stratified 5-fold cross-validation with fold-specific normalization
- Gaussian landmark-noise augmentation on training subsets only; validation and held-out folds remain clean

### CNN results

The measured results from the latest automated run are stored in [pose_cnn/results/metrics.json](pose_cnn/results/metrics.json). The workflow reports out-of-fold accuracy, macro precision/recall/F1, fold mean and standard deviation, confusion matrix, and per-class scores. Results are not manually adjusted to target a particular accuracy.

**Interpretation caveat:** The dataset is small and self-recorded. The folds are sequence-level rather than performer-independent, so they do not establish performance on unseen people, cameras, or environments. This is a three-gesture landmark experiment, not UCF101.

## Reproducing the CNN experiment

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r pose_cnn/requirements.txt
python pose_cnn/train_cv.py --data-dir MP_Data --noise-std 0.03
```

See [pose_cnn/README.md](pose_cnn/README.md) for details.

## Technologies

Python, TensorFlow/Keras, OpenCV, MediaPipe Holistic, NumPy, scikit-learn, and Streamlit.
