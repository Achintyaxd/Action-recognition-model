# Gesture Recognition with MediaPipe and Deep Learning

Final-year project exploring **two independent sequence-classification approaches** for recognizing three custom-recorded gestures: `hello`, `thanks`, and `iloveyou`.

The original MediaPipe-Holistic/LSTM implementation is preserved. A separate temporal CNN experiment uses the same retained landmark sequences so the CNN can be evaluated without the original RGB videos.

## Project structure

| Component | Purpose |
|---|---|
| [Final code.ipynb](Final%20code.ipynb) | Original landmark collection, LSTM training, and notebook evaluation |
| [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py) | Original Streamlit webcam inference application |
| [action.h5](action.h5) | Saved original LSTM model |
| [MP_Data/](MP_Data/) | Extracted MediaPipe Holistic landmark sequences |
| [pose_cnn/](pose_cnn/) | Separate temporal 1D CNN implementation and cross-validation |
 
## Shared landmark dataset

The retained dataset contains 90 sequences (30 per gesture class). Each sequence has 30 frames, and each frame contains 1,662 values extracted using MediaPipe Holistic:

- Pose: 33 landmarks x 4 values = 132
- Face: 468 landmarks x 3 values = 1,404
- Left hand: 21 landmarks x 3 values = 63
- Right hand: 21 landmarks x 3 values = 63

Total: 1,662 features per frame.

## Model 1 — MediaPipe Holistic + LSTM (original)

The original implementation extracts face, pose, and hand landmarks from webcam frames and passes 30-frame sequences to a stacked LSTM. The network uses LSTM layers with 64, 128, and 64 units, followed by dense layers and a 3-class Softmax output. The original Streamlit application displays predictions and landmark visualizations in real time.

**Notebook evaluation note:** The notebook's configured 95:5 split leaves only five sequences in the test set. Its recorded result is 5/5 correct (100%) on that small holdout. This is a very small evaluation sample and should not be presented as evidence of reliable generalization to new people or environments.

## Model 2 — MediaPipe features + temporal CNN (separate experiment)

The [pose_cnn/](pose_cnn/) folder contains an independent temporal 1D CNN that consumes the same 30 x 1,662 landmark sequences. It does not reuse the LSTM architecture or combine CNN and LSTM layers.

- Per-frame feature projection with 1D convolution
- Temporal Conv1D blocks over the 30-frame sequence
- Temporal pooling and a 3-class classifier
- Approximately 110K trainable parameters
- Stratified 5-fold cross-validation with training-only feature normalization, early stopping, and out-of-fold metrics

See [pose_cnn/README.md](pose_cnn/README.md) for setup and evaluation instructions.

### CNN metrics

The CNN has been implemented, but its cross-validation run has not yet produced a verified metrics file. The GitHub Actions workflow is configured to run the evaluation and save measured results to [pose_cnn/results/metrics.json](pose_cnn/results/metrics.json), with a workflow artifact as a backup. Until that file exists, no CNN accuracy or F1-score is claimed.

## Evaluation limitations

- The dataset is small: 90 sequences across three classes.
- Cross-validation evaluates held-out sequences from the retained dataset; it does not establish performance on unseen people.
- More participants and a person-independent test set are needed to measure generalization.
- Results are specific to the custom MediaPipe landmark dataset and are not UCF101 results.
- The original LSTM's five-sample holdout and the CNN's five-fold cross-validation are different protocols; their metrics should not be compared directly.

## Environment

The original application uses Python, TensorFlow/Keras, OpenCV, MediaPipe, NumPy, and Streamlit. The separate pose CNN uses PyTorch, NumPy, and scikit-learn. See [pose_cnn/requirements.txt](pose_cnn/requirements.txt).
