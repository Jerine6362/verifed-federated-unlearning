# Limitations — read this before citing results anywhere

This is a proof-of-concept built to demonstrate the *mechanism* of
verifiable federated unlearning, scoped for a 2–3 week build. It is not
a publishable benchmark as-is. Concretely:

## 1. Dataset
Uses sklearn's `digits` dataset (1797 8x8 images), not MNIST, because the
sandbox this was built in can't reach the MNIST download mirrors. Same
role in the pipeline (small image classification benchmark), smaller and
easier than MNIST, so absolute accuracy numbers won't match literature —
swap in `torchvision.datasets.MNIST` once you're somewhere with a real
network and the numbers will look like Table 2's IID entries.

## 2. Unlearning fidelity
The SLR's FedEraser (Liu et al. 2021) does calibration-based
re-aggregation *plus* a correction step that adjusts retained clients'
update direction/magnitude to compensate for the removed client's absence
in later rounds. This PoC implements only the "exclude and re-aggregate"
half — no calibration correction. That's *why* the non-IID run shows a
sharp accuracy drop (0.87 → 0.31 in the run in this repo) rather than the
smaller degradation FedEraser reports. This isn't a bug — it's a faithful
demonstration of exactly the gap the SLR identified (Section 8:
"tolerance to non-IID distribution... not consistently assessed"). Adding
the calibration-correction step is the natural Phase 2 extension.

## 3. What the proof actually proves
The Merkle commitment proves a **bookkeeping claim**: the target client's
update hash was present in the pre-unlearning commitment and is absent
from the post-unlearning one, and nothing else in the leaf set was
silently altered. It does **not** cryptographically prove that the
model's *weights* no longer encode any information derived from that
client's data — that would require something much heavier (e.g.
zero-knowledge proofs over the training computation itself, or formal
differential-privacy-style guarantees). The `loss_before` /
`loss_after` numbers in `evaluate.py` are a cheap *empirical proxy* for
influence removal, not a proof. Real membership-inference-attack-style
evaluation (as proposed in Section 10 of the SLR) would be a stronger
next step.

## 4. Threat model
The commitment/verification scheme assumes an honest-but-untrusted
server (it might make mistakes or lie about what it did, but isn't
actively adversarial at the cryptographic-primitives level — e.g. it
can't find SHA-256 collisions). It does not defend against a fully
malicious server that forges the entire ledger from round 0, since there's
no external anchoring (blockchain, timestamping authority) of the roots
in this PoC. Anchoring `ledger.commitments[r].root` externally each round
would close that gap.

## 5. Scale
Single machine, simulated clients, in-memory storage of every round's
update tensors (the same storage-overhead tradeoff FedEraser has, per
Table 1 of the SLR). Fine for 8 clients / 25 rounds; would need disk-backed
storage and probably a real Merkle-tree library (not this ~80-line one)
before scaling to hundreds of clients or thousands of rounds.
