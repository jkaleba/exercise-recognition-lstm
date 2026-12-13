import numpy as np
import torch
from torch import nn

from .data import CLASSES, FEATURES


ARCHITECTURES = ("mean_mlp", "pose_lstm", "deep_lstm")


class ExerciseModel(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.encoder = (nn.Identity() if architecture == "pose_lstm" else
                        nn.Sequential(nn.Linear(FEATURES, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU()))
        if architecture == "mean_mlp":
            self.recurrent = None
            self.dropout = nn.Identity()
        else:
            self.recurrent = nn.LSTM(FEATURES if architecture == "pose_lstm" else 64,
                                     64, batch_first=True)
            self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(64, len(CLASSES))

    def forward(self, poses):
        encoded = self.encoder(poses)
        if self.recurrent is None:
            pooled = encoded.mean(dim=1)
        else:
            # PyTorch initializes the hidden and cell states to zero on every call.
            _, (hidden, _) = self.recurrent(encoded)
            pooled = hidden[-1]
        return self.head(self.dropout(pooled))


@torch.inference_mode()
def predict(model, windows, device, batch_size=64):
    model.eval()
    if not len(windows):
        return np.empty(0, dtype=np.int64)
    return torch.cat([model(batch.to(device)).argmax(dim=1).cpu()
                      for batch in torch.as_tensor(windows).split(batch_size)]).numpy() + 1
