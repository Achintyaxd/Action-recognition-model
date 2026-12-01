# Action Recognition

Final-year project work exploring two separate approaches to video-based gesture/action recognition.

## Implementations

### 1. MediaPipe Holistic + LSTM (original project)

The original implementation is in [Final code.ipynb](Final%20code.ipynb) and [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py).

- Custom-recorded gesture sequences: `hello`, `thanks`, and `iloveyou`.
- MediaPipe Holistic extracts pose, face, and hand landmarks.
- Each frame is represented by 1,662 landmark values.
- A stacked LSTM classifies 30-frame sequences.
- The Streamlit application visualizes real-time webcam predictions.

The saved original model is [action.h5](action.h5).

### 2. CNN video-classification experiment (new)

The separate [cnn_video](cnn_video/) folder contains a lightweight RGB-video CNN experiment.

- OpenCV uniformly samples a fixed number of frames per clip.
- MobileNetV2 extracts frame-level image features.
- Temporal 1D convolutions process the ordered frame features.
- Training, held-out evaluation, and video/webcam inference scripts are included.

See the [CNN experiment README](cnn_video/README.md) for dataset layout and commands.

**Important:** The CNN code is a new experiment scaffold and has not yet been trained or evaluated. It does not reproduce or substantiate the historical 92.87% result or any UCF101 experiment. Do not report metrics until you have run the training and held-out evaluation scripts.

## Environment

The original notebook and Streamlit application use Python, TensorFlow/Keras, OpenCV, MediaPipe, NumPy, and Streamlit. The CNN experiment has its own dependency file at [cnn_video/requirements.txt](cnn_video/requirements.txt).

## Repository contents

- `Final code.ipynb` — original data collection, feature extraction, LSTM training, and evaluation notebook.
- `Pycharm Action Recognition/Final.py` — original Streamlit webcam application.
- `MP_Data/` — original extracted landmark training data.
- `action.h5` — saved original LSTM model.
- `cnn_video/` — separate CNN video experiment.
