"""
Data loading and client partitioning for the VeriFed proof-of-concept.

Uses sklearn's `digits` dataset (1797 8x8 grayscale digit images, 10 classes)
as a stand-in for MNIST -- fully offline, no external download required.
Behaviourally it plays the same role MNIST does in the reviewed literature
(Liu et al. 2021/2022, Che et al. 2023, etc.): a small, well-understood
image classification benchmark.
"""

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_dataset(test_size: float = 0.2, seed: int = 42):
    digits = load_digits()
    X = digits.data.astype(np.float32) / 16.0  # scale pixel range [0,16] -> [0,1]
    y = digits.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return (
        torch.tensor(X_train), torch.tensor(y_train),
        torch.tensor(X_test), torch.tensor(y_test),
    )


def partition_iid(X, y, n_clients: int, seed: int = 42):
    """Split data evenly and randomly across clients (IID)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    shards = np.array_split(idx, n_clients)
    return [(X[s], y[s]) for s in shards]


def partition_non_iid(X, y, n_clients: int, classes_per_client: int = 3, seed: int = 42):
    """
    Split data so each client only sees a subset of classes (label-skew
    non-IID), which is the setting the SLR flagged as under-tested in most
    federated unlearning papers.
    """
    rng = np.random.default_rng(seed)
    n_classes = int(y.max().item()) + 1
    class_indices = {c: np.where(y.numpy() == c)[0] for c in range(n_classes)}
    for c in class_indices:
        rng.shuffle(class_indices[c])

    client_classes = [
        rng.choice(n_classes, size=classes_per_client, replace=False)
        for _ in range(n_clients)
    ]

    client_idx = [[] for _ in range(n_clients)]
    ptrs = {c: 0 for c in range(n_classes)}
    for ci, classes in enumerate(client_classes):
        for c in classes:
            pool = class_indices[c]
            take = max(1, len(pool) // (n_clients // max(1, classes_per_client) + 1))
            start = ptrs[c]
            chunk = pool[start:start + take]
            if len(chunk) == 0:
                chunk = pool[:take]  # wrap if we ran out
            client_idx[ci].extend(chunk.tolist())
            ptrs[c] = start + take

    return [(X[idx], y[idx]) for idx in client_idx if len(idx) > 0]
