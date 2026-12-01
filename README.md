# Gesture Recognition using MediaPipe and Deep Learning

A final-year project focused on recognizing hand gestures using landmark data extracted through MediaPipe Holistic. The project covers three custom gesture classes.

The initial implementation uses a TensorFlow/Keras LSTM model for sequence classification. A separate 2D convolutional network has now been introduced to evaluate spatial-temporal patterns across the landmark sequences using the same underlying data.

## Project goal

The primary goal of this project is to develop a real-time gesture recognition system that translates recognized gestures into meaningful text displayed on the screen. The system uses a camera to capture movements and MediaPipe Holistic to extract facial, hand, and body landmarks across a sequence of video frames. These landmark sequences are then analysed by a deep learning model to classify predefined gestures, including *Hello*, *Thanks*, and *I Love You*.

By converting visual gestures into on-screen text, the project demonstrates how computer vision and deep learning can support more accessible and interactive communication. It also provides a foundation for gesture-based interaction, reducing reliance on manual text input for the gestures supported by the system.

## Project files

| File / Folder | Description |
|---|---|
| [Final code.ipynb](Final%20code.ipynb) | Original notebook for landmark collection and LSTM training (unchanged) |
| [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py) | Streamlit application for webcam-based gesture recognition |
| [action.h5](action.h5) | Saved original LSTM model (unchanged) |
| [MP_Data/](MP_Data/) | Landmark sequences used for training and evaluation |
| [pose_cnn/](pose_cnn/) | Separate 2D CNN implementation and paired model-comparison experiments |

## Dataset

The dataset consists of 90 recorded sequences, with 30 sequences per gesture class. Each sequence contains 30 frames, with 1,662 landmark values extracted per frame using MediaPipe Holistic.

The feature dimensions are distributed as follows:

- Pose: 33 landmarks × 4 = 132 values
- Face: 468 landmarks × 3 = 1,404 values
- Left hand: 21 landmarks × 3 = 63 values
- Right hand: 21 landmarks × 3 = 63 values

## Models

### 1. LSTM

The original sequence-classification model consists of three LSTM layers with 64, 128, and 64 units, followed by Dense layers with 64 and 32 units and a three-class Softmax output. This architecture is retained in the original notebook and Streamlit application.

### 2. 2D CNN

A separate 2D convolutional network is implemented in `pose_cnn/`. Each sequence is represented as a single-channel time-by-feature map with dimensions 30 × 1,662. The 2D CNN applies convolutional filters across the temporal and landmark-feature dimensions to learn local patterns in the sequence.

The original LSTM notebook and saved model are preserved as a separate baseline. The paired evaluation script compares the original LSTM architecture against the new 2D CNN using identical stratified cross-validation folds.

## Training optimization

A frame-skipping algorithm was engineered to reduce redundant frame processing during CNN training. The optimization is reported to have reduced training time by approximately **35%**, bringing the training duration to around **4 hours** and enabling more efficient training on a single laptop equipped with an **NVIDIA RTX 3060 GPU**.

This optimization is included as a project-reported implementation detail. The frame-skipping code is not currently present in the repository, so the procedure cannot be reproduced directly from the checked-in source.

## Results

The results below distinguish earlier experiments using the temporal 1D CNN from the new 2D CNN implementation. The previous 1D CNN metrics are retained as historical results and are not presented as measurements of the 2D CNN.

### Original notebook evaluation

| Model | Test samples | Correct predictions | Accuracy |
|---|---:|---:|---:|
| Original LSTM | 5 | 5 | 100% |

The original notebook used a 95:5 train-test split and trained the LSTM for 850 epochs. As the test set contains only five samples, the reported accuracy reflects this specific split and should not be treated as a reliable estimate of performance on unseen users or recording conditions.

### Historical paired 5-fold evaluation — previous 1D CNN, noise augmentation

Both models were evaluated using the same stratified five-fold splits. Gaussian noise with a standard deviation of 0.03 was applied to training data only. Validation and held-out fold data were left unchanged.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| LSTM | 45.56% | 45.32% | 45.56% | 44.25% |
| Previous temporal 1D CNN | 100% | 100% | 100% | 100% |

[View the experiment on GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46589430873).

### Historical paired 5-fold evaluation — previous 1D CNN, no augmentation

A second paired evaluation was conducted with noise augmentation disabled and a maximum of 100 epochs per fold. Both models used the same stratified five-fold splits.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| LSTM | 46.67% | 46.48% | 46.67% | 46.41% |
| Previous temporal 1D CNN | 100% | 100% | 100% | 100% |

[View the 100-epoch experiment on GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46596321040).

### Paired 5-fold evaluation — 2D CNN, no augmentation

The updated evaluation completed successfully using five stratified folds, the same outer splits for both models, a 20% validation split within each training partition, and no Gaussian noise augmentation. Each model was trained for up to 100 epochs with early stopping (patience 12). The evaluation used TensorFlow 2.16.1 on the GitHub Actions CPU runner.

| Model | Out-of-fold accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Original LSTM | 52.22% | 52.67% | 52.22% | 52.37% |
| 2D CNN | **62.22%** | **79.07%** | **62.22%** | **55.61%** |

[View the completed 2D CNN experiment on GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46626247758).

The 2D CNN achieved 62.22% out-of-fold accuracy (56 correct predictions out of 90), compared with 52.22% for the LSTM (47/90). However, the 2D CNN's class-level results are uneven: for the `iloveyou` class, recall was only 10% (3 of 30 sequences), despite 100% precision. This indicates that the overall accuracy alone does not capture the model's class-wise weaknesses. The earlier 1D CNN results above are not transferable to this architecture.

All cross-validation results should be interpreted in the context of the dataset size: it contains 90 sequences, and the cross-validation splits are sequence-level rather than performer-independent. Further evaluation using recordings from unseen participants and different recording conditions is required to assess generalization.

## Running the CNN experiment

Create and activate a virtual environment, then install the project requirements:

```bash
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate

python -m pip install -r pose_cnn/requirements.txt
```

Run the paired cross-validation experiment:

```bash
python pose_cnn/train_cv.py --data-dir MP_Data --output-dir pose_cnn/results --folds 5 --epochs 100 --patience 12 --noise-std 0 --seed 42
```

Additional implementation details are available in [pose_cnn/README.md](pose_cnn/README.md).

## Technologies and libraries

- Python
- MediaPipe Holistic
- TensorFlow / Keras
- OpenCV
- NumPy
- scikit-learn
- Streamlit
