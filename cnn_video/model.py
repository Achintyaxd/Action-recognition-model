"""Lightweight CNN video classifier using a shared MobileNetV2 frame encoder."""
import tensorflow as tf
from tensorflow.keras import layers, models

def build_video_classifier(num_classes, num_frames=8, image_size=160, weights="imagenet"):
    """Encode each sampled frame with MobileNetV2, then pool across time.

    This is a CNN with temporal feature aggregation, not an LRCN or CNN-LSTM.
    """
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
    frame_features = layers.TimeDistributed(
        frame_encoder, name="shared_frame_cnn"
    )(video_input)
    frame_features = layers.TimeDistributed(
        layers.GlobalAveragePooling2D(), name="frame_feature_pooling"
    )(frame_features)
    video_features = layers.GlobalAveragePooling1D(
        name="temporal_average_pooling"
    )(frame_features)
    x = layers.Dropout(0.35)(video_features)
    x = layers.Dense(128, activation="relu", name="classifier_features")(x)
    x = layers.Dropout(0.25)(x)
    output = layers.Dense(
        num_classes, activation="softmax", name="class_probabilities"
    )(x)
    model = models.Model(video_input, output, name="mobilenetv2_video_classifier")
    return model, frame_encoder
