# MediaPipe Pose Temporal CNN

This is a **separate CNN experiment** that uses the retained MediaPipe Holistic landmark arrays from the original gesture-recognition project. It does not modify, merge with, or replace the original LSTM implementation.

## Why this approach?

The original project retained the extracted pose/face/hand landmark sequences, but not the raw RGB recordings. An image-based CNN would require the missing videos. This experiment instead trains a temporal 1D CNN directly on the available landmark sequences, making the experiment reproducible from the data already in this repository.

## Input data

The loader reads the existing repository structure:

```text
MP_Data/
  hello/
    0/  0.npy ... 29.npy
    1/  0.npy ... 29.npy
    ...
  iloveyou/
  thanks/
```

Each sequence contains 30 frames. Each frame has 1,662 values extracted by MediaPipe Holistic:

- Pose: 33 landmarks x 4 values (x, y, z, visibility) = 132
- Face: 468 landmarks x 3 values = 1,404
- Left hand: 21 landmarks x 3 values = 63
- Right hand: 21 landmarks x 3 values = 63

The three recorded classes in the original data are `hello`, `thanks`, and `iloveyou`. The loader validates frame count, feature dimensionality, and finite values before training.

## Model

The temporal CNN is independent from the original stacked LSTM. It accepts a tensor shaped `(batch, 30 frames, 1,662 features)`, projects per-frame features, applies temporal Conv1D blocks across the 30-frame axis, pools the temporal representation, and predicts one of the gesture classes.

The CNN contains approximately 110K trainable parameters. It is a **pose-feature temporal CNN**, not an RGB-video CNN, LRCN, or CNN-LSTM.

## Evaluation protocol

`train_cv.py` performs stratified 5-fold cross-validation. In each fold:

1. The held-out fold is set aside for out-of-fold prediction.
2. A further stratified validation subset is split from the remaining training data.
3. Feature normalization statistics are fitted only on the inner training subset to avoid leakage.
4. Early stopping selects the checkpoint using validation loss.
5. The held-out fold is evaluated once.

The script aggregates out-of-fold accuracy, macro precision/recall/F1, fold accuracy mean and standard deviation, a confusion matrix, and per-class scores into `pose_cnn/results/metrics.json`.

## Run locally

From the repository root, create an environment and install CPU PyTorch plus the experiment requirements:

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

A CUDA-enabled PyTorch build can be used instead when a compatible NVIDIA driver/CUDA environment is available. The defaults are intentionally small for this dataset.

## Results

The cross-validation script writes the measured results to `results/metrics.json`. The GitHub Actions workflow in `.github/workflows/pose-cnn-cross-validation.yml` runs the evaluation on pushes to the feature branch and uploads the metrics as a build artifact. When repository permissions allow, it also commits the generated JSON to this folder.

**Do not add a CNN accuracy to the resume until `metrics.json` has been generated successfully and the evaluation has been reviewed.**

## Limitations

- The retained dataset is small (90 sequences: 30 per class) and appears to represent a limited set of performers.
- Stratified cross-validation estimates performance on held-out sequences from this dataset; it does not establish performance on new people, cameras, or environments.
- A person-independent test set requires recordings from additional participants.
- These metrics are specific to the custom MediaPipe landmark data and must not be described as UCF101 results.
- Cross-validation results for this CNN are not directly comparable with the original LSTM notebook's 5-sample holdout result because the evaluation protocols differ.
