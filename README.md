# Gesture Recognition using MediaPipe and Deep Learning

A final-year project focused on recognizing hand gestures using landmark data extracted through MediaPipe Holistic. The project covers custom gesture classes.

The initial implementation uses a TensorFlow/Keras LSTM model for sequence classification. A separate temporal 1D CNN was subsequently implemented to evaluate an alternative approach using the same landmark data. 

## Project goal

The primary goal of this project is to develop a real-time gesture recognition system that translates recognized gestures into meaningful text displayed on the screen. The system uses a camera to capture movements and MediaPipe Holistic to extract facial, hand, and body landmarks across a sequence of video frames. These landmark sequences are then analysed by a deep learning model to classify predefined gestures, including *Hello*, *Thanks*, and *I Love You*.

By converting visual gestures into on-screen text, the project demonstrates how computer vision and deep learning can support more accessible and interactive communication. It also provides a foundation for gesture-based interaction, reducing reliance on manual text input for the gestures supported by the system.

## Project files

| File / Folder | Description |
|---|---|
| [Final code.ipynb](Final%20code.ipynb) | Original notebook for landmark collection and LSTM training |
| [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py) | Streamlit application for webcam-based gesture recognition |
| [action.h5](action.h5) | Saved LSTM model |
| [MP_Data/](MP_Data/) | Landmark sequences used for training and evaluation |
| [pose_cnn/](pose_cnn/) | Implementation of the separate 1D CNN and model comparison experiments |

## Dataset

The dataset consists of 90 recorded sequences, with 30 sequences per gesture class. Each sequence contains 30 frames, with 1,662 landmark values extracted per frame using MediaPipe Holistic.

The feature dimensions are distributed as follows:

- Pose: 33 landmarks × 4 = 132 values
- Face: 468 landmarks × 3 = 1,404 values
- Left hand: 21 landmarks × 3 = 63 values
- Right hand: 21 landmarks × 3 = 63 values

## Models

### 1. LSTM

The original sequence-classification model consists of three LSTM layers with 64, 128, and 64 units, followed by Dense layers with 64 and 32 units and a three-class Softmax output. This architecture is used in the original notebook and Streamlit application.

### 2. Temporal 1D CNN

A separate temporal CNN based on Conv1D layers was implemented to classify the same landmark sequences. This model provides an alternative approach to learning temporal patterns and is independent of the LSTM architecture.

## Results

The models were evaluated using different experimental setups. Results are reported separately to distinguish the original notebook evaluation from the later paired cross-validation experiments.

### Original notebook evaluation

| Model | Test samples | Correct predictions | Accuracy |
|---|---:|---:|---:|
| Original LSTM | 5 | 5 | 100% |

The original notebook used a 95:5 train-test split and trained the LSTM for 850 epochs. As the test set contains only five samples, the reported accuracy reflects this specific split and should not be treated as a reliable estimate of performance on unseen users or recording conditions.

### Paired 5-fold evaluation — noise augmentation

Both models were evaluated using the same stratified five-fold splits. Gaussian noise with a standard deviation of 0.03 was applied to training data only. Validation and held-out fold data were left unchanged.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| LSTM | 45.56% | 45.32% | 45.56% | 44.25% |
| Temporal 1D CNN | 100% | 100% | 100% | 100% |

[View the experiment on GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46589430873).

### Paired 5-fold evaluation — no augmentation

A second paired evaluation was conducted with noise augmentation disabled and a maximum of 100 epochs per fold. Both models used the same stratified five-fold splits.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| LSTM | 46.67% | 46.48% | 46.67% | 46.41% |
| Temporal 1D CNN | 100% | 100% | 100% | 100% |

[View the 100-epoch experiment on GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46596321040).

Across both paired experiments, the temporal CNN achieved higher scores than the LSTM on the available dataset. These results should be interpreted in the context of the dataset size: it contains 90 sequences, and the cross-validation splits are sequence-level rather than performer-independent. Further evaluation using recordings from unseen participants and different recording conditions is required to assess generalization.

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
