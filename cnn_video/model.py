"""Lightweight CNN video classifier with temporal convolutions.

A shared MobileNetV2 encodes each frame. 1D convolutions then model the
ordered sequence of frame features. This is a CNN-only design, not an LSTM
or an LRCN.
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def build_video_classifier(num_classes, num_frames=8, image_size=160, weights="imagenet"):
    if num_classes < 2:
        raise ValueError("At least two classes are required")
    frame_encoder = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights=weights,
    )
    frame_encoder.trainable = False

    video_input = layers.Input(
        shape=(num_frames, image_size, image_size, 3), name="video_frames"
    )
    features = layers.TimeDistributed(
        frame_encoder, name="shared_frame_cnn"
    )(video_input)
    features = layers.TimeDistributed(
        layers.GlobalAveragePooling2D(), name="frame_feature_pooling"
    )(features)
    # Temporal convolutions preserve frame order and learn short motion patterns.
    x = layers.Conv1D(128, kernel_size=3, padding="same", use_bias=False,
                      name="temporal_conv_1")(features)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu",
                      name="temporal_conv_2")(x)
    x = layers.GlobalAveragePooling1D(name="temporal_feature_pooling")(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu", name="classifier_features")(x)
    x = layers.Dropout(0.25)(x)
    output = layers.Dense(
        num_classes, activation="softmax", name="class_probabilities"
    )(x)

    model = models.Model(video_input, output, name="mobilenetv2_temporal_cnn")
    return model, frame_encoder
