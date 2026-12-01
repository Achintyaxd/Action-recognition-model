"""Load MP_Data/<class>/<sequence>/<frame>.npy MediaPipe feature files."""
from pathlib import Path
from typing import List, Tuple
import numpy as np


def _numeric_key(path: Path):
    try:
        return (0, int(path.stem))
    except ValueError:
        return (1, path.stem)


def load_pose_sequences(
    data_dir: str | Path,
    expected_frames: int = 30,
    expected_features: int = 1662,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Pose data directory not found: {root}")
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least two class directories under {root}")

    clips, labels = [], []
    class_names = [p.name for p in class_dirs]
    for label, class_dir in enumerate(class_dirs):
        sequence_dirs = sorted(
            (p for p in class_dir.iterdir() if p.is_dir()), key=_numeric_key
        )
        for sequence_dir in sequence_dirs:
            frame_files = sorted(sequence_dir.glob("*.npy"), key=_numeric_key)
            if not frame_files:
                continue
            frames = [
                np.load(f, allow_pickle=False).astype(np.float32)
                for f in frame_files
            ]
            if len(frames) != expected_frames:
                raise ValueError(
                    f"{sequence_dir}: expected {expected_frames} frames, found {len(frames)}"
                )
            if any(frame.shape != (expected_features,) for frame in frames):
                bad = [frame.shape for frame in frames if frame.shape != (expected_features,)]
                raise ValueError(
                    f"{sequence_dir}: expected {expected_features} features/frame; got {bad[:3]}"
                )
            clip = np.stack(frames)
            if not np.isfinite(clip).all():
                raise ValueError(f"Non-finite values found in {sequence_dir}")
            clips.append(clip)
            labels.append(label)

    if not clips:
        raise ValueError(f"No .npy pose sequences found under {root}")
    counts = {name: int(sum(y == i for y in labels)) for i, name in enumerate(class_names)}
    if any(value < 5 for value in counts.values()):
        raise ValueError(
            f"5-fold stratified validation needs >=5 sequences/class; found {counts}"
        )
    return np.stack(clips), np.asarray(labels, dtype=np.int64), class_names
