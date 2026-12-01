"""Modality-aware 2D CNN for MediaPipe Holistic landmark sequences.

The feature vector is split into its original modalities before convolution:
pose (132), face (1404), left hand (63), and right hand (63). Each branch
learns time-feature patterns within one modality, avoiding convolution across
artificial boundaries between concatenated landmark groups.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def _branch(inputs, start, stop, filters, name):
    x = layers.Lambda(
        lambda t: t[:, :, start:stop, :],
        name=f"{name}_slice",
    )(inputs)
    x = layers.Conv2D(
        filters, (3, 3), padding="same", use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_conv1",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), padding="same", name=f"{name}_pool")(x)
    x = layers.Conv2D(
        filters * 2, (3, 3), padding="same", use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_conv2",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_relu2")(x)
    return layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)


def build_model(input_shape=(30, 1662, 1), num_classes=3):
    inputs = keras.Input(shape=input_shape, name="landmark_time_feature_map")

    # MediaPipe Holistic concatenation order: pose, face, left hand, right hand.
    pose = _branch(inputs, 0, 132, 16, "pose")
    face = _branch(inputs, 132, 1536, 16, "face")
    left_hand = _branch(inputs, 1536, 1599, 16, "left_hand")
    right_hand = _branch(inputs, 1599, 1662, 16, "right_hand")

    x = layers.Concatenate(name="modality_fusion")(
        [pose, face, left_hand, right_hand]
    )
    x = layers.Dense(
        96, activation="relu", kernel_regularizer=regularizers.l2(1e-4),
        name="fusion_dense",
    )(x)
    x = layers.Dropout(0.40, name="fusion_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="gesture_output")(x)
    return keras.Model(inputs, outputs, name="mediapipe_modality_aware_2d_cnn")
