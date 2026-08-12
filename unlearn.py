"""
Unlearning + proof generation.

Two things happen when a client requests to be forgotten:

1. MODEL-SIDE: this module implements THREE unlearning strategies so they
   can be compared empirically rather than asserted:

   (a) naive_recalibrate_model() -- exclude-and-re-aggregate using only
       stored history, no correction. Fast, but degrades badly under
       non-IID data (see results in evaluate_research.py).

   (b) calibrated_recalibrate_model() -- adds FedEraser's actual
       calibration-correction step (Liu et al. 2021): at each affected
       round, retained clients run ONE cheap local epoch from the
       current recalibrated global model to get a fresh update
       direction/magnitude estimate, blended with the stored historical
       update. Costs a small amount of retained-client compute per round
       (unlike (a), which is pure history replay) but is still far
       cheaper than a full retrain -- this is what closes most of the
       non-IID gap.

   (c) gradient_ascent_unlearn() -- a single-shot baseline from the
       "amnesiac"/gradient-ascent unlearning literature: take the fully
       trained global model and run a few steps of gradient ASCENT on
       the target client's own data. No history needed, cheapest of the
       three, weakest utility retention -- included as a literature
       comparison point, not as this project's proposed method.

2. COMMITMENT-SIDE (the actual verifiable claim, unchanged by which
   model-side strategy is used above): rebuild the Merkle tree for every
   affected round without the target client's leaf, and package a proof
   of exclusion that an independent verifier can check using only hashes.
"""

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import DigitClassifier, set_flat_params, get_flat_params, clone_flat
from fl_core import TrainingHistory, ClientData, local_train
from commitment import CommitmentLedger, MerkleTree, hash_update, verify_membership

EPS = 1e-8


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


# ---------------------------------------------------------------------------
# (a) Naive exclude-and-reaggregate -- history-only, no correction
# ---------------------------------------------------------------------------

def naive_recalibrate_model(history: TrainingHistory, target_client: str, n_rounds: int) -> nn.Module:
    """Rebuild the global model using only stored history, excluding target_client."""
    model = DigitClassifier()
    set_flat_params(model, history.global_states[0])

    for r in range(n_rounds):
        pre_round_flat = clone_flat(model)
        updates = history.updates[r]
        remaining = {cid: d for cid, d in updates.items() if cid != target_client}
        total_n = sum(history.client_sizes[cid] for cid in remaining)

        weighted_sum = torch.zeros_like(pre_round_flat)
        for cid, delta in remaining.items():
            n_i = history.client_sizes[cid]
            weighted_sum += (n_i / total_n) * delta

        set_flat_params(model, pre_round_flat + weighted_sum)

    return model


# ---------------------------------------------------------------------------
# (b) Calibration-corrected recalibration -- FedEraser-style
# ---------------------------------------------------------------------------

def calibrated_recalibrate_model(
    clients: list[ClientData],
    history: TrainingHistory,
    target_client: str,
    n_rounds: int,
    calibration_epochs: int = 3,
    calibration_lr: float = 0.1,
) -> nn.Module:
    """
    FedEraser-style calibration: at each affected round, retained clients
    each run `calibration_epochs` of cheap local training from the CURRENT
    recalibrated global model. The resulting fresh update's magnitude is
    combined with the stored historical update's direction:

        calibrated_delta = ||fresh_delta|| * (historical_delta / ||historical_delta||)

    Intuition: the direction a client's gradient points in is fairly
    stable round to round, so the expensive part to get right is
    magnitude, which drifts once the recalibrated trajectory diverges
    from the original training run. A single cheap local epoch is enough
    to re-estimate magnitude without redoing full local training.
    """
    client_lookup = {c.client_id: c for c in clients if c.client_id != target_client}
    model = DigitClassifier()
    set_flat_params(model, history.global_states[0])

    for r in range(n_rounds):
        pre_round_flat = clone_flat(model)
        old_updates = history.updates[r]
        remaining_ids = [cid for cid in old_updates if cid != target_client]
        total_n = sum(history.client_sizes[cid] for cid in remaining_ids)

        weighted_sum = torch.zeros_like(pre_round_flat)
        for cid in remaining_ids:
            old_delta = old_updates[cid]
            old_norm = old_delta.norm().item()

            if cid in client_lookup and old_norm > EPS:
                c = client_lookup[cid]
                fresh_flat = local_train(model, c.X, c.y, calibration_epochs, calibration_lr)
                fresh_delta = fresh_flat - pre_round_flat
                fresh_norm = fresh_delta.norm().item()
                direction = old_delta / old_norm
                calibrated_delta = fresh_norm * direction
            else:
                calibrated_delta = old_delta  # fallback: no data available, use history as-is

            n_i = history.client_sizes[cid]
            weighted_sum += (n_i / total_n) * calibrated_delta

        set_flat_params(model, pre_round_flat + weighted_sum)

    return model


# ---------------------------------------------------------------------------
# (c) Gradient-ascent unlearning -- single-shot baseline, no history needed
# ---------------------------------------------------------------------------

def gradient_ascent_unlearn(
    trained_model: nn.Module,
    target_client: ClientData,
    epochs: int = 5,
    lr: float = 0.01,
) -> nn.Module:
    """
    Take the fully-trained global model and push it AWAY from fitting the
    target client's data via gradient ascent (negative gradient steps).
    Cheapest possible approach -- no stored history required -- but
    tends to damage overall utility more than calibration-based methods
    since it has no mechanism to preserve what other clients contributed.
    """
    import copy
    model = copy.deepcopy(trained_model)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(target_client.X)
        loss = F.cross_entropy(logits, target_client.y)
        (-loss).backward()  # ascend: maximize loss on target's data
        opt.step()
    return model


# ---------------------------------------------------------------------------
# Commitment-side: proof of exclusion (unchanged regardless of method above)
# ---------------------------------------------------------------------------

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
