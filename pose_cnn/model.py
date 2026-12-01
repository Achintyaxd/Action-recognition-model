"""TensorFlow temporal 1D CNN for MediaPipe Holistic landmark sequences."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(input_shape=(30, 1662), num_classes=3):
    inputs = keras.Input(shape=input_shape, name="landmark_sequence")
    x = layers.Conv1D(48, 1, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Conv1D(64, 5, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Conv1D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mediapipe_temporal_cnn")
