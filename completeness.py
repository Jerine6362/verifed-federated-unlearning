"""
Completeness metric: a confidence-based membership inference attack (MIA).

The loss-based proxy in fl_core.per_client_loss() is a cheap signal but not
a real completeness check (SLR Section 10 names MIA-style evaluation as the
correct tool for this). This module implements a lightweight, standard MIA
baseline: a simple threshold attack on prediction confidence.

Idea: a model tends to be MORE confident on data it was trained on than on
unseen data. An "attacker" who wants to guess whether the target client's
data was used in training can threshold on the model's max softmax
confidence for each sample. If unlearning worked, the target client's data
should look statistically more like "unseen" data afterwards, so the
attack's success rate at correctly calling their samples "members" should
drop toward chance (50%) after unlearning.

This is a simplified, shadow-model-free MIA (no need to train shadow
models to calibrate the threshold) -- it uses the model's OWN confidence
distribution over a held-out non-member set to set the decision threshold,
which is a standard simplification for lightweight completeness checks.
"""

import torch
import torch.nn.functional as F


def _max_confidences(model, X: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(X), dim=1)
        return probs.max(dim=1).values


def confidence_attack_accuracy(
    model,
    member_X: torch.Tensor,
    nonmember_X: torch.Tensor,
) -> dict:
    """
    Runs a threshold-based membership inference attack.

    Returns the attack's accuracy at distinguishing member (target
    client's own data) from non-member (held-out test data) samples,
    plus the threshold used. Attack accuracy near 0.5 = attacker can't
    do better than a coin flip = strong evidence the client's data no
    longer stands out to the model (i.e. unlearning "worked" by this
    proxy). Attack accuracy near 1.0 = the client's data is still
    clearly distinguishable = weak evidence of removal.
    """
    member_conf = _max_confidences(model, member_X)
    nonmember_conf = _max_confidences(model, nonmember_X)

    # Threshold = midpoint between the two population means; a simple,
    # shadow-model-free calibration choice appropriate for a lightweight check.
    threshold = ((member_conf.mean() + nonmember_conf.mean()) / 2).item()

    member_pred_member = (member_conf > threshold).float().mean().item()      # true positive rate
    nonmember_pred_member = (nonmember_conf > threshold).float().mean().item()  # false positive rate

    n_member = len(member_X)
    n_nonmember = len(nonmember_X)
    correct = member_pred_member * n_member + (1 - nonmember_pred_member) * n_nonmember
    attack_accuracy = correct / (n_member + n_nonmember)

    return {
        "attack_accuracy": attack_accuracy,
        "threshold": threshold,
        "member_mean_confidence": member_conf.mean().item(),
        "nonmember_mean_confidence": nonmember_conf.mean().item(),
    }
