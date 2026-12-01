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
| [pose_cnn/](pose_cnn/) | Independent TensorFlow/Keras CNN and paired LSTM/CNN cross-validation scripts |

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

## Paired cross-validation results

Both architectures were evaluated using the same stratified 5-fold outer splits, with Gaussian landmark-noise augmentation (standard deviation 0.03) applied to training subsets only. Validation and held-out fold samples were not augmented. Normalization statistics were fitted on each fold's inner training subset only.

| Model | OOF accuracy | Macro precision | Macro recall | Macro F1 | Fold accuracy (mean ± SD) |
|---|---:|---:|---:|---:|---:|
| Original stacked LSTM (64–128–64) | 45.56% | 45.32% | 45.56% | 44.25% | 45.56% ± 7.24% |
| Separate temporal 1D CNN | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% ± 0.00% |

The paired run used TensorFlow 2.16.1, 90 sequences, three balanced classes, 30 frames per sequence, and seed 42. The workflow's measured metrics artifact is attached to [GitHub Actions run #46589430873](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46589430873).

**Interpretation:** The CNN achieved a perfect score on these sequence-level folds, while the recreated LSTM scored 45.56%. This unusually strong CNN result should be treated cautiously: the dataset contains only 90 sequences and the folds are not performer-independent. If sequences from the same recording session or performer share highly distinctive patterns, sequence-level cross-validation can overestimate performance. The result does not establish generalization to new people, cameras, or environments and should not be presented as a broad real-world accuracy claim.

## Evaluation protocol

- Both architectures use identical stratified 5-fold outer splits.
- Each outer training partition has an inner stratified validation split for early stopping.
- Feature normalization is fitted on inner training data only.
- Gaussian noise is applied to training subsets only; validation and held-out folds remain unmodified.
- The run reports out-of-fold accuracy, macro precision/recall/F1, fold mean and standard deviation, confusion matrices, class reports, and fold-level scores.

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
