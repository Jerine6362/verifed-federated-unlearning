"""
Unlearning + proof generation.

Two things happen when a client requests to be forgotten:

1. MODEL-SIDE (calibration-based recalibration, FedEraser-style):
   For every round the target client participated in, re-aggregate that
   round's global update using only the *other* clients' stored updates,
   then replay the remaining rounds forward. This is much cheaper than a
   full retrain because we reuse the other clients' already-stored deltas
   instead of re-running local training.

   NOTE ON FIDELITY: real FedEraser also *calibrates* the direction/
   magnitude of retained clients' updates against a small number of
   fresh calibration steps to correct for the removed client's absence
   in later rounds. This PoC implements the simpler "exclude and
   re-aggregate" version without that calibration correction step, which
   is a known simplification -- see LIMITATIONS.md.

2. COMMITMENT-SIDE (the actual verifiable claim):
   Rebuild the Merkle tree for every affected round without the target
   client's leaf, and package up a proof object containing:
     - the OLD root + membership proof (proves the client WAS committed)
     - the NEW root + the new leaf set (proves the client is now absent)
   A verifier checks both without ever seeing model weights or raw data.
"""

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from model import DigitClassifier, set_flat_params
from fl_core import TrainingHistory
from commitment import CommitmentLedger, MerkleTree, hash_update, verify_membership


@dataclass
class RoundProof:
    round_num: int
    old_root: str
    new_root: str
    target_leaf_hash: str
    membership_proof: list[tuple[str, str]]   # proves target WAS in old tree
    new_leaf_hashes: dict[str, str]            # full new leaf set, for recompute check


@dataclass
class UnlearningCertificate:
    target_client: str
    rounds_affected: list[int]
    round_proofs: dict[int, RoundProof] = field(default_factory=dict)


def recalibrate_model(
    history: TrainingHistory,
    target_client: str,
    n_rounds: int,
) -> nn.Module:
    """
    Rebuild the global model round-by-round, excluding target_client's
    stored update wherever they participated. Uses only stored history --
    no re-training of the remaining clients is needed.
    """
    model = DigitClassifier()
    set_flat_params(model, history.global_states[0])

    for r in range(n_rounds):
        pre_round_flat = history.global_states[r] if r == 0 else set_flat_and_get(model)
        updates = history.updates[r]
        remaining = {cid: d for cid, d in updates.items() if cid != target_client}

        total_n = sum(
            history.client_sizes[cid] for cid in remaining
        )
        weighted_sum = torch.zeros_like(pre_round_flat)
        for cid, delta in remaining.items():
            n_i = history.client_sizes[cid]
            weighted_sum += (n_i / total_n) * delta

        new_flat = pre_round_flat + weighted_sum
        set_flat_params(model, new_flat)

    return model


def set_flat_and_get(model: nn.Module) -> torch.Tensor:
    from model import get_flat_params
    return get_flat_params(model)


def generate_unlearning_certificate(
    history: TrainingHistory,
    ledger: CommitmentLedger,
    target_client: str,
) -> UnlearningCertificate:
    """
    For every round the target client participated in, rebuild the
    Merkle tree without them and package a proof of exclusion.
    """
    rounds_affected = [
        r for r, cids in history.participants.items() if target_client in cids
    ]
    cert = UnlearningCertificate(target_client=target_client, rounds_affected=rounds_affected)

    for r in rounds_affected:
        old_commit = ledger.commitments[r]
        old_leaves = old_commit.leaf_hashes
        target_hash = old_leaves[target_client]

        old_tree = MerkleTree(old_leaves)
        membership_proof = old_tree.proof_for(target_client)
        assert verify_membership(target_hash, membership_proof, old_tree.root), \
            "internal error: target client not provably in old tree"

        new_leaves = {cid: h for cid, h in old_leaves.items() if cid != target_client}
        new_tree = MerkleTree(new_leaves)

        cert.round_proofs[r] = RoundProof(
            round_num=r,
            old_root=old_tree.root,
            new_root=new_tree.root,
            target_leaf_hash=target_hash,
            membership_proof=membership_proof,
            new_leaf_hashes=new_leaves,
        )

    return cert
