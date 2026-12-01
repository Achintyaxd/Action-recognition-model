# Gesture Recognition using MediaPipe and Deep Learning

This is my final-year project on recognizing a few hand gestures using landmark data from MediaPipe Holistic. I worked with three gestures: `hello`, `thanks`, and `iloveyou`.

I first built the gesture recognition system using an LSTM model. Later, I added a separate 1D CNN model and ran experiments to compare the two approaches. The original LSTM notebook and webcam application are still kept as they were.

## Project files

| File / Folder | What it contains |
|---|---|
| [Final code.ipynb](Final%20code.ipynb) | My original notebook for collecting landmarks and training the LSTM |
| [Pycharm Action Recognition/Final.py](Pycharm%20Action%20Recognition/Final.py) | Streamlit application for webcam-based gesture recognition |
| [action.h5](action.h5) | Saved LSTM model |
| [MP_Data/](MP_Data/) | Landmark data used for training and testing |
| [pose_cnn/](pose_cnn/) | Code for the separate 1D CNN and model comparison experiments |

## Dataset

I recorded 30 sequences for each gesture, giving me 90 sequences in total. Each sequence has 30 frames, and each frame contains 1,662 landmark values extracted using MediaPipe Holistic.

The features are made up of:

- Pose: 33 landmarks (132 values)
- Face: 468 landmarks (1,404 values)
- Left hand: 21 landmarks (63 values)
- Right hand: 21 landmarks (63 values)

## Models

### 1. LSTM

The first model uses three LSTM layers with 64, 128 and 64 units. These are followed by Dense layers with 64 and 32 units, and a Softmax output for the three gestures. This is the model used in my original notebook and Streamlit application.

### 2. 1D CNN

I also implemented a separate temporal 1D CNN using Conv1D layers to classify the landmark sequences. This is a separate model, not a combination of CNN and LSTM.

## Results

I ran the models using a few different evaluation setups. The results are listed separately because the training and evaluation settings were not the same in every experiment.

### Original notebook result

| Model | Test samples | Correct | Accuracy |
|---|---:|---:|---:|
| Original LSTM | 5 | 5 | 100% |

The original notebook used an 95:5 train-test split and trained for 850 epochs. Since the test set contains only five samples, this result should be viewed as the result of that particular split rather than a measure of how well the model will work on new users.

### Paired 5-fold evaluation — noise augmentation

For this experiment, I evaluated both models on the same stratified five folds. Gaussian noise was added to the training data only, with a standard deviation of 0.03. The validation and test folds were kept unchanged.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| LSTM | 45.56% | 45.32% | 45.56% | 44.25% |
| 1D CNN | 100% | 100% | 100% | 100% |

[View this experiment on GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46589430873).

### Paired 5-fold evaluation — no augmentation

I ran the comparison again with augmentation turned off and a maximum of 100 epochs per fold. Both models used the same five folds.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| LSTM | 46.67% | 46.48% | 46.67% | 46.41% |
| 1D CNN | 100% | 100% | 100% | 100% |

[View the 100-epoch experiment on GitHub Actions](https://github.com/Achintyaxd/Action-recognition-model/actions/runs/46596321040).

In these two paired experiments, the CNN performed better than the LSTM on the sequences in this dataset. However, the dataset has only 90 sequences, and the folds are split by sequence rather than by person. So I still need to test with recordings from people who were not part of the original dataset before making claims about how well it generalizes.

## Running the CNN experiment

Create and activate a virtual environment, then install the requirements:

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

More details about the CNN implementation are in [pose_cnn/README.md](pose_cnn/README.md).

## Tools and libraries

- Python
- MediaPipe Holistic
- TensorFlow / Keras
- OpenCV
- NumPy
- scikit-learn
- Streamlit
