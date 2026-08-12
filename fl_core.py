"""
Simulated federated averaging (FedAvg) training loop.

The key design choice for this PoC: the server keeps every client's
per-round update (delta from the pre-round global model). This is what
makes "calibration-based" unlearning (FedEraser-style, Liu et al. 2021)
possible without a full retrain -- we can later re-aggregate a round
while excluding one client's stored update, rather than needing to
re-run training from scratch.

Storing full update history has a real storage-overhead cost -- this is
exactly the limitation the SLR notes for FedEraser (Table 1). This PoC
accepts that tradeoff since the point is verifiability, not minimizing
storage.
"""

import copy
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import DigitClassifier, get_flat_params, set_flat_params, clone_flat


@dataclass
class ClientData:
    client_id: str
    X: torch.Tensor
    y: torch.Tensor


@dataclass
class TrainingHistory:
    """Everything the server retains after federated training."""
    global_states: dict[int, torch.Tensor] = field(default_factory=dict)     # round -> flat params BEFORE agg
    updates: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)  # round -> {client_id: delta}
    client_sizes: dict[str, int] = field(default_factory=dict)               # client_id -> n_samples
    participants: dict[int, list[str]] = field(default_factory=dict)         # round -> [client_ids]


def local_train(model: nn.Module, X: torch.Tensor, y: torch.Tensor, epochs: int, lr: float) -> torch.Tensor:
    """Train a local copy for `epochs` and return its flat parameter vector."""
    local_model = copy.deepcopy(model)
    opt = torch.optim.SGD(local_model.parameters(), lr=lr)
    local_model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = local_model(X)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    return get_flat_params(local_model)


def federated_train(
    clients: list[ClientData],
    n_rounds: int,
    local_epochs: int = 3,
    lr: float = 0.1,
    seed: int = 0,
) -> tuple[nn.Module, TrainingHistory]:
    torch.manual_seed(seed)
    global_model = DigitClassifier()
    history = TrainingHistory()
    for c in clients:
        history.client_sizes[c.client_id] = len(c.X)

    for r in range(n_rounds):
        pre_round_flat = clone_flat(global_model)
        history.global_states[r] = pre_round_flat
        history.updates[r] = {}
        history.participants[r] = [c.client_id for c in clients]

        weighted_sum = torch.zeros_like(pre_round_flat)
        total_n = sum(history.client_sizes[c.client_id] for c in clients)

        for c in clients:
            local_flat = local_train(global_model, c.X, c.y, local_epochs, lr)
            delta = local_flat - pre_round_flat
            history.updates[r][c.client_id] = delta.clone()
            n_i = history.client_sizes[c.client_id]
            weighted_sum += (n_i / total_n) * delta

        new_flat = pre_round_flat + weighted_sum
        set_flat_params(global_model, new_flat)

    return global_model, history


def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(X)
        preds = logits.argmax(dim=1)
        return (preds == y).float().mean().item()


def per_client_loss(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Used as a cheap completeness proxy: loss on the forgotten client's own data."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
        return F.cross_entropy(logits, y).item()
