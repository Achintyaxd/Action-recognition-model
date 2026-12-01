"""Temporal 1D CNN for MediaPipe Holistic landmark sequences."""
import torch
from torch import nn


class PoseTemporalCNN(nn.Module):
    """Classify a sequence shaped (batch, frames, landmark_features)."""

    def __init__(self, input_features: int = 1662, num_classes: int = 3):
        super().__init__()
        self.feature_projection = nn.Sequential(
            nn.Conv1d(input_features, 48, kernel_size=1, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )
        self.temporal_blocks = nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, F) -> (B, F, T), so temporal convolutions operate on T.
        x = x.transpose(1, 2)
        x = self.feature_projection(x)
        x = self.temporal_blocks(x)
        x = self.pool(x)
        return self.classifier(x)
