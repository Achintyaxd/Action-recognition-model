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
| [pose_cnn/](pose_cnn/) | Independent TensorFlow/Keras CNN and additional cross-validation experiments |

## Dataset and features

90 custom-recorded sequences (30 per gesture class), each containing 30 frames and 1,662 values per frame:

- Pose: 33 landmarks × 4 = 132
- Face: 468 landmarks × 3 = 1,404
- Left hand: 21 landmarks × 3 = 63
- Right hand: 21 landmarks × 3 = 63

## Model 1 — Original stacked LSTM

The original TensorFlow/Keras architecture uses LSTM layers with 64, 128, and 64 units, followed by Dense layers (64 and 32) and a three-class Softmax output. The Streamlit application supports webcam-based inference.

## Model 2 — Separate temporal CNN

A standalone TensorFlow/Keras Conv1D model classifies the same MediaPipe landmark sequences. It does not combine CNN and LSTM layers and is not an RGB-video CNN because the original raw video recordings are no longer available.

## Reported model results

| Model | Evaluation protocol | Correct / samples | Accuracy |
|---|---|---:|---:|
| Original stacked LSTM | Original notebook 5% holdout | 5 / 5 | 100% |
| Separate temporal 1D CNN | Stratified 5-fold cross-validation | 90 / 90 (out-of-fold) | 100% |

**Important:** These figures come from different evaluation protocols and should not be interpreted as a like-for-like comparison. The LSTM's original result is based on only five holdout samples; it is not a cross-validation score. The CNN result is from the later five-fold evaluation. Both results are specific to this small, custom-recorded, three-gesture dataset and do not establish performance on unseen people or environments.

## Additional paired evaluation and noise augmentation

A separate experiment recreated the original stacked LSTM and evaluated it alongside the temporal CNN using identical stratified 5-fold outer splits. Gaussian landmark noise (standard deviation 0.03 in normalized feature units) was applied to training subsets only; validation and held-out folds remained unmodified. Normalization statistics were fitted on each fold's inner training subset only.

| Model | OOF accuracy | Macro precision | Macro recall | Macro F1 | Fold accuracy (mean ± SD) |
|---|---:|---:|---:|---:|---:|
| Recreated original stacked LSTM (64–128–64) | 45.56% | 45.32% | 45.56% | 44.25% | 45.56% ± 7.24% |
| Separate temporal 1D CNN | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% ± 0.00% |

This additional paired run used TensorFlow 2.16.1, 90 sequences, three balanced classes, 30 frames per sequence, and seed 42. The measured metrics artifact is attached to [GitHub Actions run #46589430873](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46589430873).

The discrepancy between the original five-sample LSTM holdout and the paired cross-validation result highlights how unstable estimates can be on a small dataset. The CNN's perfect cross-validation score should also be treated cautiously: folds are sequence-level, not performer-independent, and may not measure generalization to new people, cameras, or environments.

## Evaluation protocol

- Both architectures in the paired experiment use identical stratified 5-fold outer splits.
- Each outer training partition has an inner stratified validation split for early stopping.
- Feature normalization is fitted on inner training data only.
- Gaussian noise is applied to training subsets only; validation and held-out folds remain unmodified.
- The run reports out-of-fold accuracy, macro precision/recall/F1, fold mean and standard deviation, confusion matrices, class reports, and fold-level scores.

## Important limitations

The dataset is small and self-recorded. The cross-validation is sequence-level, not performer-independent, so it does not establish performance on unseen people, cameras, or environments. Noise augmentation is a training regularizer, not a substitute for collecting more varied recordings. These are three-gesture landmark experiments, not UCF101 results or general-purpose action-recognition benchmarks.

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
