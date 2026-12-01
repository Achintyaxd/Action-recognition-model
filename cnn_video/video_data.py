"""Video sampling and Keras input pipeline for the CNN experiment."""
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

def get_class_names(split_dir):
    split_path = Path(split_dir)
    if not split_path.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_path}")
    names = sorted(p.name for p in split_path.iterdir() if p.is_dir())
    if not names:
        raise ValueError(f"No class folders found in {split_path}")
    return names

def collect_video_paths(split_dir, class_names):
    split_path = Path(split_dir)
    items = []
    for label, class_name in enumerate(class_names):
        class_dir = split_path / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        videos = sorted(p for p in class_dir.rglob("*")
                        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
        items.extend((p, label) for p in videos)
    if not items:
        raise ValueError(f"No supported video files found under {split_path}")
    return items

def preprocess_frame(frame_bgr, image_size):
    if frame_bgr is None:
        raise ValueError("Cannot preprocess an empty video frame")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return preprocess_input(resized.astype(np.float32))

def sample_video(video_path, num_frames=8, image_size=160):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise RuntimeError(f"Video contains no readable frames: {video_path}")
    indices = np.linspace(0, max(frame_count - 1, 0), num_frames, dtype=np.int64)
    frames, last_good = [], None
    for frame_index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()
        if ok and frame is not None:
            last_good = frame
        if last_good is not None:
            frames.append(preprocess_frame(last_good, image_size))
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not decode any frames from: {video_path}")
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    return np.stack(frames[:num_frames]).astype(np.float32)

class VideoSequence(tf.keras.utils.Sequence):
    """Loads videos batch-by-batch to avoid holding the full dataset in RAM."""
    def __init__(self, split_dir, class_names, batch_size=2, num_frames=8,
                 image_size=160, shuffle=False, **kwargs):
        super().__init__(**kwargs)
        self.items = collect_video_paths(split_dir, class_names)
        self.batch_size, self.num_frames = batch_size, num_frames
        self.image_size, self.shuffle = image_size, shuffle
        self.indices = np.arange(len(self.items))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.items) / self.batch_size))

    def __getitem__(self, batch_index):
        batch_ids = self.indices[batch_index * self.batch_size:
                                 (batch_index + 1) * self.batch_size]
        batch_items = [self.items[i] for i in batch_ids]
        x = np.empty((len(batch_items), self.num_frames, self.image_size,
                      self.image_size, 3), dtype=np.float32)
        y = np.empty((len(batch_items),), dtype=np.int32)
        for row, (video_path, label) in enumerate(batch_items):
            x[row] = sample_video(video_path, self.num_frames, self.image_size)
            y[row] = label
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
