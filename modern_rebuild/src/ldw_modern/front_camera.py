"""Causal ego-lane predictors operating on frozen ResNet-18 feature maps."""

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SIZE = (224, 128)
HEIGHTS = np.linspace(0.46, 0.94, 13)
N = len(HEIGHTS) * 2
RECT = (0.52, 0.55, 0.85, 0.91)


def encoder():
    network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    return nn.Sequential(*list(network.children())[:-2]).eval().requires_grad_(False)


def preprocess(frame):
    small = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def normalize(batch):
    x = batch.float() / 255
    return (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]


def cover(batch):
    out = batch.clone()
    x1, y1, x2, y2 = RECT
    w, h = SIZE
    out[:, :, int(y1 * h) : int(y2 * h), int(x1 * w) : int(x2 * w)] = 110
    return out


class SingleFrame(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(512, 16, 1), nn.ReLU())
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 4 * 7, 128), nn.ReLU(), nn.Linear(128, 2 * N)
        )

    def forward(self, x):
        return self.head(self.project(x))


class Temporal(nn.Module):
    """Apply a ConvGRU correction to the current-frame spatial features."""

    def __init__(self, single):
        super().__init__()
        self.single = single.requires_grad_(False)
        self.gates = nn.Conv2d(32, 32, 3, padding=1)
        self.candidate = nn.Conv2d(32, 16, 3, padding=1)
        self.correction = nn.Conv2d(16, 16, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, sequence):
        batch, steps = sequence.shape[:2]
        projected = self.single.project(sequence.flatten(0, 1)).reshape(batch, steps, 16, 4, 7)
        state = torch.zeros_like(projected[:, 0])
        for current in projected.unbind(dim=1):
            reset, update = self.gates(torch.cat([current, state], dim=1)).sigmoid().chunk(2, dim=1)
            proposal = self.candidate(torch.cat([current, reset * state], dim=1)).tanh()
            state = (1 - update) * state + update * proposal
        return self.single.head(current + self.correction(state))


def track(sequence, weight):
    """Blend A's probabilities with a bounded extrapolation in normalized coordinates."""
    older, previous, current = sequence[:, -3:].unbind(dim=1)
    velocity = (previous[:, :N] - older[:, :N]).clamp(-0.04, 0.04)
    forecast = (previous[:, :N] + velocity).clamp(0, 1)
    blend = weight * previous[:, N:] * older[:, N:]
    x = current[:, :N] * (1 - blend) + forecast * blend
    confidence = current[:, N:] * (1 - weight) + weight * previous[:, N:]
    return torch.cat([x, confidence], dim=1)
