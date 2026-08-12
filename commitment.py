"""
Cryptographic commitment layer.

Every training round, the server commits to the *set* of client updates that
went into that round by building a Merkle tree over per-client update
hashes and publishing only the root. Nobody outside the server ever needs
the raw update tensors to verify a claim about the tree -- only hashes.

When a client is unlearned, the server rebuilds the tree for every round
that client participated in, this time *excluding* their leaf, and
publishes a new root. A verifier -- who has no access to model weights,
gradients, or raw data -- can check two things from hashes alone:

  1. The OLD root really was built from a leaf set that included the
     target client's update hash for that round.
  2. The NEW root really is built from exactly (old leaf set - target
     client's leaf), i.e. nothing else silently changed.

That is the "proof of exclusion" this PoC produces. It does not (and
cannot, without much heavier crypto like zk-SNARKs) prove properties about
the *model weights themselves* -- see LIMITATIONS.md for what this PoC
does and doesn't guarantee.
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional

import torch


def hash_update(client_id: str, round_num: int, flat_update: torch.Tensor) -> str:
    """Hash one client's update for one round into a commitment leaf."""
    h = hashlib.sha256()
    h.update(client_id.encode())
    h.update(str(round_num).encode())
    h.update(flat_update.numpy().tobytes())
    return h.hexdigest()


def _hash_pair(a: str, b: str) -> str:
    return hashlib.sha256((a + b).encode()).hexdigest()


class MerkleTree:
    """Minimal Merkle tree. Leaves are (client_id, leaf_hash) pairs."""

    def __init__(self, leaves: dict[str, str]):
        # leaves: {client_id: hash}
        self.leaves = dict(sorted(leaves.items()))  # deterministic order
        self.levels = self._build()

    def _build(self):
        if not self.leaves:
            return [[hashlib.sha256(b"EMPTY").hexdigest()]]
        level = list(self.leaves.values())
        levels = [level]
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level), 2):
                left = level[i]
                right = level[i + 1] if i + 1 < len(level) else level[i]
                nxt.append(_hash_pair(left, right))
            level = nxt
            levels.append(level)
        return levels

    @property
    def root(self) -> str:
        return self.levels[-1][0]

    def proof_for(self, client_id: str) -> Optional[list[tuple[str, str]]]:
        """Return the Merkle authentication path for a client's leaf."""
        if client_id not in self.leaves:
            return None
        keys = list(self.leaves.keys())
        idx = keys.index(client_id)
        path = []
        level = list(self.leaves.values())
        for _ in range(len(self.levels) - 1):
            pair_idx = idx ^ 1
            if pair_idx < len(level):
                side = "R" if pair_idx > idx else "L"
                path.append((level[pair_idx], side))
            nxt = []
            for i in range(0, len(level), 2):
                left = level[i]
                right = level[i + 1] if i + 1 < len(level) else level[i]
                nxt.append(_hash_pair(left, right))
            level = nxt
            idx //= 2
        return path


def verify_membership(leaf_hash: str, proof: list[tuple[str, str]], root: str) -> bool:
    """Recompute the root from a leaf + its authentication path."""
    cur = leaf_hash
    for sibling, side in proof:
        cur = _hash_pair(cur, sibling) if side == "R" else _hash_pair(sibling, cur)
    return cur == root


@dataclass
class RoundCommitment:
    round_num: int
    root: str
    leaf_hashes: dict[str, str]  # client_id -> hash, kept by server for audit


@dataclass
class CommitmentLedger:
    """Server-side append-only record of per-round Merkle roots."""
    commitments: dict[int, RoundCommitment] = field(default_factory=dict)

    def commit_round(self, round_num: int, leaf_hashes: dict[str, str]) -> str:
        tree = MerkleTree(leaf_hashes)
        self.commitments[round_num] = RoundCommitment(round_num, tree.root, dict(leaf_hashes))
        return tree.root

    def to_json(self) -> str:
        return json.dumps(
            {r: {"root": c.root, "leaves": c.leaf_hashes} for r, c in self.commitments.items()},
            indent=2,
        )
