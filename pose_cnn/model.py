"""TensorFlow 2D CNN for MediaPipe Holistic landmark sequences.

Each sequence is represented as a 30 x 1662 single-channel feature map:
time steps form the height and the concatenated landmark feature vector forms
the width. This is a 2D convolutional model over the time-feature plane.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(input_shape=(30, 1662, 1), num_classes=3):
    inputs = keras.Input(shape=input_shape, name="landmark_time_feature_map")

    x = layers.Conv2D(32, (3, 7), padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = layers.Conv2D(64, (3, 5), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = layers.Conv2D(96, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="mediapipe_2d_cnn")
