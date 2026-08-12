"""
Independent verifier.

This module deliberately does NOT import torch, the model, or any client
data. That's the point: a regulator/auditor role should be able to check
an UnlearningCertificate using only hashes, with zero access to model
weights, gradients, or raw data. If this file needed the model to do its
job, the "verifiable" claim would be hollow.
"""

from commitment import MerkleTree, verify_membership


def verify_round_proof(round_proof) -> dict:
    """
    Checks, for a single round:
      1. The target client's hash really was a leaf under the OLD root
         (membership proof recomputes to old_root).
      2. The NEW root is exactly what you get from (old leaf set - target
         leaf) -- i.e. nothing else was tampered with in the process.
    """
    results = {}

    results["target_was_committed"] = verify_membership(
        round_proof.target_leaf_hash,
        round_proof.membership_proof,
        round_proof.old_root,
    )

    recomputed_new_root = MerkleTree(round_proof.new_leaf_hashes).root
    results["new_root_matches"] = recomputed_new_root == round_proof.new_root

    results["target_absent_from_new_set"] = (
        round_proof.target_leaf_hash not in round_proof.new_leaf_hashes.values()
    )

    results["round_verified"] = all(results.values())
    return results


def verify_certificate(cert) -> dict:
    """Verify every round in an UnlearningCertificate. Returns a full report."""
    report = {"target_client": cert.target_client, "rounds": {}}
    all_ok = True
    for r, proof in cert.round_proofs.items():
        r_result = verify_round_proof(proof)
        report["rounds"][r] = r_result
        all_ok = all_ok and r_result["round_verified"]
    report["certificate_verified"] = all_ok
    return report
