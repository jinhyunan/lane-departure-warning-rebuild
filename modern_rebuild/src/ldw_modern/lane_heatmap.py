"""Predict a lateral position distribution at each camera-image anchor height."""

import cv2
import numpy as np
import torch
from torch import nn

from ldw_modern.front_camera import HEIGHTS

WIDTH, HEIGHT = 192, 128
ROWS = np.rint(HEIGHTS * (HEIGHT - 1)).astype(int)
OFFSETS = np.arange(-4, 5)


def strips(frame):
    rgb = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    yellow = cv2.subtract(rgb[:, :, 1], rgb[:, :, 0])
    return torch.from_numpy(
        np.concatenate([gray[ROWS + d][None] for d in OFFSETS] + [yellow[ROWS][None]])
    )


class LaneHeatmap(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("columns", torch.linspace(-1, 1, WIDTH).view(1, 1, 1, -1))
        self.register_buffer("rows", torch.linspace(-1, 1, len(ROWS)).view(1, 1, -1, 1))
        self.initial = nn.Sequential(
            nn.Conv2d(12, 24, (3, 7), padding=(1, 3), stride=(1, 2)), nn.BatchNorm2d(24), nn.ReLU()
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(24, 24, 3, padding=(1, d), dilation=(1, d)),
                    nn.BatchNorm2d(24),
                    nn.ReLU(),
                )
                for d in (1, 2, 4, 8)
            ]
        )
        self.position = nn.Conv2d(24, 2, 1)
        self.absence = nn.Conv2d(24, 2, 1)

    def forward(self, x):
        b, _, h, w = x.shape
        x = torch.cat(
            (x.float() / 255, self.columns.expand(b, 1, h, w), self.rows.expand(b, 1, h, w)), 1
        )
        x = self.initial(x)
        for block in self.blocks:
            x = x + block(x)
        logits = self.position(x)
        missing = self.absence(x.mean(-1, keepdim=True))
        return torch.cat((logits, missing), dim=-1).flatten(1, 2)

    def decode(self, logits):
        prob = logits.softmax(-1)
        loc = prob[:, :, :-1]
        peak = loc.argmax(-1, keepdim=True)
        grid = torch.arange(loc.shape[-1], device=loc.device)
        local = loc * ((grid - peak).abs() <= 2)
        x = (local * grid).sum(-1) / local.sum(-1).clamp_min(1e-10)
        return torch.cat((x * 2 / WIDTH, 1 - prob[:, :, -1]), 1)
