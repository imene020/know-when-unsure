"""CNN with three heads: species (4), image quality (good/poor) and tick vs not-a-tick."""
import torch
import torch.nn as nn


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class TickNet(nn.Module):
    def __init__(self, p_drop=0.2):
        super().__init__()
        self.f = nn.Sequential(conv(3, 24), conv(24, 48), conv(48, 96), conv(96, 128),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop))
        self.species = nn.Linear(128, 4); self.quality = nn.Linear(128, 1); self.is_tick = nn.Linear(128, 1)

    def forward(self, x):
        z = self.f(x)
        return self.species(z), self.quality(z).squeeze(1), self.is_tick(z).squeeze(1)
