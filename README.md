# Real-Time Hand Gesture Recognition using MediaPipe and Deep Learning

A final-year project that recognizes three custom hand gestures—**Hello**, **Thanks**, and **I Love You**—from webcam input and displays the predicted gesture as text. The system combines MediaPipe Holistic landmark extraction with TensorFlow/Keras sequence-classification models and a Streamlit interface.

The repository contains the original LSTM implementation and a separate 2D CNN experiment. The two architectures are maintained independently; the 2D CNN is not a CNN–LSTM hybrid.

## Project overview

The application captures video frames from a webcam and uses MediaPipe Holistic to extract pose, face, and hand landmarks. A sequence of 30 frames is converted into a 1,662-feature representation per frame and passed to a trained model for gesture classification.

The supported classes are:

- `hello`
- `thanks`
- `iloveyou`

## Key features

- Real-time webcam input using OpenCV.
- Holistic landmark extraction for pose, face, and both hands using MediaPipe.
- Sequence-based gesture classification using TensorFlow/Keras.
- Separate LSTM and modality-aware 2D CNN implementations.
- Streamlit interface for displaying gesture predictions.

## Repository structure

| File / Folder | Description |
|---|---|
| [`Final code.ipynb`](Final%20code.ipynb) | Original notebook for landmark collection and LSTM training |
| [`Pycharm Action Recognition/Final.py`](Pycharm%20Action%20Recognition/Final.py) | Streamlit webcam application |
| [`action.h5`](action.h5) | Saved original LSTM model |
| [`MP_Data/`](MP_Data/) | Recorded MediaPipe landmark sequences |
| [`pose_cnn/`](pose_cnn/) | Separate 2D CNN implementation and paired evaluation scripts |
| [`.github/workflows/pose-cnn-cross-validation.yml`](.github/workflows/pose-cnn-cross-validation.yml) | GitHub Actions workflow for CNN/LSTM cross-validation |

The original LSTM notebook and `action.h5` are retained separately from the 2D CNN experiment.

## Dataset and feature representation

The retained dataset contains **90 custom-recorded sequences**, with 30 sequences for each gesture. Every sequence contains 30 frames, and each frame is represented by 1,662 values extracted using MediaPipe Holistic.

| Landmark group | Feature calculation | Values per frame |
|---|---:|---:|
| Pose | 33 × 4 | 132 |
| Face | 468 × 3 | 1,404 |
| Left hand | 21 × 3 | 63 |
| Right hand | 21 × 3 | 63 |
| **Total** | | **1,662** |

The resulting input sequence has the shape `(30, 1662)`.

## Model architectures

### Original stacked LSTM

The original sequence model uses three stacked LSTM layers with 64, 128, and 64 units, followed by Dense layers with 64 and 32 units and a three-class Softmax output. The original implementation is retained in `Final code.ipynb`, with its saved model in `action.h5`.

### Modality-aware 2D CNN

The separate CNN receives each sequence as a single-channel time-by-feature map with shape `(30, 1662, 1)`. Rather than applying convolution across the entire concatenated feature vector, the model first separates the input into four modality branches:

- Pose features (132 values)
- Face features (1,404 values)
- Left-hand features (63 values)
- Right-hand features (63 values)

Each branch applies Conv2D, batch normalization, ReLU activation, max pooling, a second convolution block, and global average pooling. The branch outputs are concatenated and passed through a Dense fusion layer, dropout, and a three-class Softmax classifier.

This design allows the CNN to learn time-feature patterns within each landmark modality before combining the learned representations.

## Evaluation and results

The latest paired experiment evaluated the modality-aware 2D CNN and the original stacked LSTM using **five-fold stratified cross-validation** on the same 90 sequences and identical outer folds. Each outer training partition used a separate 20% validation split for early stopping. Feature normalization was fitted on the inner training subset only. No Gaussian noise augmentation was used in this run; models were trained for up to 100 epochs with early-stopping patience 12.

| Metric | Modality-aware 2D CNN | Original LSTM baseline |
|---|---:|---:|
| Out-of-fold accuracy | **100.00%** | 46.67% |
| Macro precision | **100.00%** | 46.48% |
| Macro recall | **100.00%** | 46.67% |
| Macro F1-score | **100.00%** | 46.41% |

[View the completed GitHub Actions experiment](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46631921077).

### Interpreting the results

The 2D CNN achieved 100% out-of-fold accuracy on this dataset in the reported five-fold experiment. These results are specific to the current 90-sequence dataset and evaluation protocol. The recordings were collected in a single capture session, and the folds split sequences rather than participants or recording sessions. Consequently, the result should be interpreted as performance on this dataset—not as evidence of generalization to unseen people, sessions, or environments. Further evaluation with independently collected recordings would be needed to assess that.

## Training optimization

A frame-skipping algorithm was engineered to reduce redundant frame processing during CNN training. The optimization is reported to have reduced training time by approximately **35%**, bringing the training duration to around **4 hours** and enabling more efficient training on a single laptop equipped with an **NVIDIA RTX 3060 GPU**.

This is a project-reported optimization. The frame-skipping code is not currently present in the repository, so the procedure cannot be reproduced directly from the checked-in source.

## Setup and running the CNN evaluation

Create and activate a virtual environment, then install the CNN experiment dependencies:

```bash
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate

python -m pip install -r pose_cnn/requirements.txt
```

Run the paired five-fold evaluation:

```bash
python pose_cnn/train_cv.py --data-dir MP_Data --output-dir pose_cnn/results --folds 5 --epochs 100 --patience 12 --noise-std 0 --seed 42
```

The evaluation writes its metrics, including out-of-fold predictions, fold results, confusion matrices, and per-class reports, to `pose_cnn/results/metrics.json`.

See [`pose_cnn/README.md`](pose_cnn/README.md) for details about the separate CNN experiment.

## Technologies

- **Programming:** Python
- **Computer vision:** OpenCV, MediaPipe Holistic
- **Deep learning:** TensorFlow, Keras
- **Data processing and evaluation:** NumPy, scikit-learn
- **Application interface:** Streamlit
- **Automation:** GitHub Actions
