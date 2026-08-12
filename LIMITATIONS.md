# Limitations — read this before citing results anywhere

This document reflects the multi-seed research study (`evaluate_research.py`,
5 seeds x 4 severities x 3 methods = 60 runs). It supersedes the single-run
claims in earlier versions of this project.

## 1. Dataset
Uses sklearn's `digits` dataset (1,797 8x8 images), not MNIST, because the
build sandbox can't reach MNIST's download mirrors. Same role in the
pipeline (small image classification benchmark), smaller and easier than
MNIST — swap in `torchvision.datasets.MNIST` for literature-comparable
absolute numbers once network access allows it. The dataset's small size
(1,797 total samples split across 8 clients and a test set) is also why
variance across seeds is high — see §3.

## 2. What the calibration-correction study actually found
FedEraser's calibration-correction step was implemented and compared
against naive exclude-and-reaggregate and a gradient-ascent baseline
across 5 seeds and 4 non-IID severities. The honest result:

- Calibration improved mean accuracy retention over naive reaggregation
  at 3 of 4 severities (IID: 0.887 vs 0.858; severe non-IID: 0.690 vs
  0.611; mild non-IID: 0.544 vs 0.502) but was *worse* at moderate
  severity (0.557 vs 0.585).
- **None of these differences were statistically significant** at
  n=5 seeds (paired t-test, all p > 0.18). The largest effect (severe
  non-IID) had p = 0.187.
- Calibration costs roughly 70-100x more wall-clock time than naive
  reaggregation (retained clients must run real local training each
  round, calibration_epochs=3) — it is still faster than a full retrain
  (~1.5x), but far closer in cost to retraining than to the near-free
  naive method.

**Honest conclusion: at this scale (8 clients, 1,797 samples, 5 seeds),
calibration correction shows a directionally positive but statistically
inconclusive effect, at a real compute cost.** This is a genuine,
reportable finding — not a failure of the study — but it means the
original hypothesis ("calibration correction closes the non-IID gap")
is only partially supported and needs a larger-scale study (more seeds,
more clients, real MNIST) to confirm or reject with confidence. Section
6 of the companion research report treats this as the primary open
question rather than a settled result.

## 3. Statistical power
5 seeds is a minimum, not an ideal, sample size — standard deviations in
`results_summary.csv` are large relative to the between-method
differences, which is exactly why the t-tests come back non-significant.
Scaling to 15-20 seeds is the single highest-value next step for turning
the directional trend into a defensible claim either way.

## 4. Completeness metric (MIA proxy)
`completeness.py` implements a simplified, shadow-model-free confidence-
threshold membership inference attack. Across all conditions, attack
accuracy stayed close to chance (0.41-0.57) both before AND after
unlearning — meaning this particular attack is too weak to reliably
distinguish member from non-member data on this small, easy dataset even
when the model DID recently train on that data. This is a limitation of
the metric on this dataset, not evidence that unlearning is unnecessary.
A stronger MIA (shadow models, per-sample loss trajectories, or a larger/
harder dataset where models memorize more distinctly) would be needed for
this metric to carry real evidentiary weight.

## 5. What the cryptographic proof actually proves
Unchanged from earlier versions: the Merkle commitment proves a
bookkeeping claim (the target client's update hash is verifiably absent
from the post-unlearning commitment ledger), not a formal guarantee that
the model weights themselves retain no trace of that client's data. All
60 experimental runs' certificates verified correctly, and the
tamper-detection test (a forged certificate) was correctly rejected in
every case — that part of the mechanism is solid and consistent.

## 6. Threat model
Assumes an honest-but-untrusted server (it might make mistakes, but can't
forge SHA-256 collisions) with no external anchoring of commitment roots.
A fully malicious server could still forge the whole ledger from round 0.

## 7. Scale
8 simulated clients, 20 rounds, single machine, in-memory storage of every
round's update tensors. Fine for the current study; would need disk-backed
storage and a faster (non-Python-loop) Merkle tree implementation before
scaling to hundreds of clients or thousands of rounds.
