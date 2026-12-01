# MediaPipe Pose Temporal CNN

This is a **separate CNN experiment** using the retained MediaPipe Holistic landmark arrays from the original gesture-recognition project. It does not modify, merge with, or replace the original LSTM implementation.

## Why this approach?

The original project retained the extracted pose/face/hand landmark sequences, but not the raw RGB recordings. An RGB-frame CNN would require those missing videos. This experiment therefore trains a temporal 1D CNN directly on the available landmark sequences.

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

The retained dataset contains 90 sequences (30 per class). Each sequence contains 30 frames, with 1,662 values per frame:

- Pose: 33 landmarks × 4 values (x, y, z, visibility) = 132
- Face: 468 landmarks × 3 values = 1,404
- Left hand: 21 landmarks × 3 values = 63
- Right hand: 21 landmarks × 3 values = 63

The loader validates frame count, feature dimensionality, and finite values before training.

## Model

The temporal CNN is independent from the original stacked LSTM. It accepts a tensor shaped `(batch, 30 frames, 1,662 features)`, projects per-frame features, applies temporal Conv1D blocks across the 30-frame axis, pools the temporal representation, and predicts one of three gesture classes.

The CNN has approximately **110K trainable parameters**. It is a **pose-feature temporal CNN**, not an RGB-video CNN, LRCN, or CNN-LSTM.

## Evaluation protocol

`train_cv.py` performs stratified 5-fold cross-validation. In each fold:

1. One fifth of the sequences is held out for out-of-fold evaluation.
2. A stratified validation subset is split from the remaining training data.
3. Feature normalization statistics are fitted only on the inner training subset to avoid leakage.
4. Early stopping selects the checkpoint using validation loss.
5. The held-out fold is evaluated once.

Each of the 90 sequences receives exactly one out-of-fold prediction. The script aggregates out-of-fold accuracy, macro precision/recall/F1, fold accuracy mean and standard deviation, a confusion matrix, and per-class metrics.

## Measured results

The five-fold run completed successfully on the GitHub Actions CPU runner.

| Metric | Result |
|---|---:|
| Out-of-fold accuracy | **100.0% (90/90)** |
| Macro precision | **100.0%** |
| Macro recall | **100.0%** |
| Macro F1-score | **100.0%** |
| Mean fold accuracy | **100.0%** |
| Standard deviation across folds | **0.0 percentage points** |

All five folds achieved 100% held-out accuracy. The confusion matrix, per-class report, fold sizes, best epochs, and validation losses are stored in [results/metrics.json](results/metrics.json).

**Interpretation caveat:** This dataset is small and self-recorded. The folds are sequence-level, not performer-independent, so the same performer and recording conditions may occur in both training and held-out folds. The perfect score is evidence of separation on this dataset, not proof of generalization to unseen people, cameras, backgrounds, or arbitrary human actions. The result is not from UCF101.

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

A compatible CUDA-enabled PyTorch build can be used on an NVIDIA GPU. The default model is small and the repository workflow also runs it on CPU.

## Automated evaluation

The [Pose CNN cross-validation workflow](../.github/workflows/pose-cnn-cross-validation.yml) runs the five-fold evaluation on pushes affecting the pose CNN code or landmark dataset, and on manual workflow dispatch. It uploads the generated metrics as a workflow artifact. The checked-in `results/metrics.json` is the measured run included with this repository revision.

## Limitations and next steps

- The dataset has only 90 sequences across three classes.
- Cross-validation does not establish performance on unseen people because the split is not grouped by performer.
- Additional participants and a person-independent test set are needed to measure real-world generalization.
- The model recognizes only the three recorded gesture classes; it is not a general-purpose action-recognition model.
- These results are specific to the custom MediaPipe landmark dataset and must not be described as UCF101 results.
- The original LSTM notebook's five-sample holdout and this CNN's five-fold CV use different evaluation protocols; their metrics should not be directly compared.
