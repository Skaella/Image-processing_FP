import torch
import torch.nn as nn

class SimpleDenoiser(nn.Module):
    def __init__(self):
        super().__init__()

        layers = []
        layers.append(nn.Conv2d(3, 64, 3, padding=1))
        layers.append(nn.ReLU(inplace=True))

        for _ in range(10):  # deeper network
            layers.append(nn.Conv2d(64, 64, 3, padding=1))
            layers.append(nn.BatchNorm2d(64))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(64, 3, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        noise = self.net(x)
        return x - noise
