"""Small MLP classifier for the 8x8 digit images (64 input features, 10 classes)."""

import torch
import torch.nn as nn


class DigitClassifier(nn.Module):
    def __init__(self, in_features: int = 64, hidden: int = 64, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    """Flatten all model parameters into a single 1D tensor (for storing updates)."""
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def set_flat_params(model: nn.Module, flat: torch.Tensor):
    """Load a flat parameter vector back into a model."""
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[offset:offset + n].view_as(p))
        offset += n


def clone_flat(model: nn.Module) -> torch.Tensor:
    return get_flat_params(model).clone()
