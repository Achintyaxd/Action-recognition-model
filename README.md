# Gesture Recognition with MediaPipe and Deep Learning

Final-year project work exploring **two independent sequence-classification approaches** for three custom-recorded gestures: `hello`, `thanks`, and `iloveyou`.

The original MediaPipe Holistic + LSTM system is preserved as a standalone implementation. A separate temporal CNN experiment uses the retained landmark sequences, so it can be trained and evaluated even though the original RGB recordings are no longer available.

## Project structure

| Component | Purpose |
|---|---|
| [Final code.ipynb](Final%20code.ipynb) | Original landmark collection, LSTM training, and notebook evaluation |
| [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py) | Original Streamlit webcam inference application |
| [action.h5](action.h5) | Saved original LSTM model |
| [MP_Data/](MP_Data/) | Extracted MediaPipe Holistic landmark sequences |
| [pose_cnn/](pose_cnn/) | Independent temporal 1D CNN, training script, and cross-validation results |

## Shared landmark dataset

The retained dataset contains **90 sequences (30 per gesture class)**. Each sequence has 30 frames, and each frame contains 1,662 values extracted using MediaPipe Holistic:

- Pose: 33 landmarks × 4 values = 132
- Face: 468 landmarks × 3 values = 1,404
- Left hand: 21 landmarks × 3 values = 63
- Right hand: 21 landmarks × 3 values = 63

Total: **1,662 features per frame**.

## Model 1 — MediaPipe Holistic + LSTM (original)

The original implementation extracts face, pose, and hand landmarks from webcam frames and passes 30-frame sequences to a stacked LSTM. The network uses LSTM layers with 64, 128, and 64 units, followed by dense layers and a 3-class Softmax output. The original Streamlit application visualizes real-time predictions and landmark overlays.

**Original notebook evaluation:** The notebook's configured 95:5 split leaves only five sequences in the test set. It recorded 5/5 correct predictions (100%) on that small holdout. This is a very small test sample and should not be interpreted as evidence of generalization to new people or environments.

## Model 2 — MediaPipe features + temporal CNN (separate experiment)

The [pose_cnn/](pose_cnn/) folder contains a standalone temporal 1D CNN that consumes the same 30 × 1,662 landmark sequences. It does **not** reuse the LSTM architecture or combine CNN and LSTM layers.

- Per-frame feature projection with 1D convolution
- Temporal Conv1D blocks across the 30-frame sequence
- Temporal pooling and a 3-class classifier
- Approximately 110K trainable parameters
- Stratified 5-fold cross-validation, fold-specific feature normalization, and early stopping

### CNN cross-validation results

The CNN was trained and evaluated on GitHub Actions' CPU runner using the repository's 90 custom-recorded landmark sequences.

| Metric | Result |
|---|---:|
| Out-of-fold accuracy | **100.0%** |
| Macro precision | **100.0%** |
| Macro recall | **100.0%** |
| Macro F1-score | **100.0%** |
| Fold accuracy | **100.0% ± 0.0%** |
| Evaluation | Stratified 5-fold CV; 90 sequences |

The confusion matrix contains 30 correct predictions for each gesture class and no cross-class errors. The full per-class report and fold details are available in [pose_cnn/results/metrics.json](pose_cnn/results/metrics.json). The run can be inspected in [GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46587461001).

**Important evaluation limitation:** These are sequence-level cross-validation results on a small, self-recorded dataset, not a person-independent test. The same performer and recording setup may be represented across folds, so the perfect score should not be interpreted as 100% real-world accuracy or reliable recognition of unseen people. The results apply only to this three-class MediaPipe landmark dataset and are **not UCF101 results**. More participants and a person-independent test set are needed to measure generalization.

## Reproducing the CNN experiment

From the repository root, install CPU PyTorch and the experiment dependencies:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1
python -m pip install -r pose_cnn/requirements.txt
python pose_cnn/train_cv.py --data-dir MP_Data
```

See [pose_cnn/README.md](pose_cnn/README.md) for the architecture, evaluation protocol, and limitations.

## Technologies

Python, TensorFlow/Keras, PyTorch, OpenCV, MediaPipe Holistic, NumPy, scikit-learn, and Streamlit.
