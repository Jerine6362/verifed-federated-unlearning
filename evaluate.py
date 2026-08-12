"""
End-to-end run: train -> commit -> unlearn -> prove -> verify -> measure.

This produces the metrics table referenced in the build plan:
  - unlearning speed vs. full retrain
  - model utility before/after unlearning
  - verification result (and a tamper-detection sanity check)
  - completeness proxy (loss on the forgotten client's own data)
  - a non-IID robustness spot-check
"""

import time
import copy

import torch

from data import load_dataset, partition_iid, partition_non_iid
from fl_core import ClientData, federated_train, evaluate, per_client_loss
from commitment import CommitmentLedger, hash_update
from unlearn import naive_recalibrate_model, generate_unlearning_certificate
from verify import verify_certificate


N_CLIENTS = 8
N_ROUNDS = 25
LOCAL_EPOCHS = 5
LR = 0.2
TARGET_CLIENT = "client_3"


def make_clients(X, y, n_clients, non_iid=False):
    shards = (
        partition_non_iid(X, y, n_clients, classes_per_client=3)
        if non_iid else
        partition_iid(X, y, n_clients)
    )
    return [ClientData(f"client_{i}", sx, sy) for i, (sx, sy) in enumerate(shards)]


def build_commitment_ledger(history, participants_per_round) -> CommitmentLedger:
    ledger = CommitmentLedger()
    for r, client_updates in history.updates.items():
        leaf_hashes = {
            cid: hash_update(cid, r, delta) for cid, delta in client_updates.items()
        }
        ledger.commit_round(r, leaf_hashes)
    return ledger


def run(non_iid: bool = False, tamper_test: bool = True):
    tag = "NON-IID" if non_iid else "IID"
    print(f"\n{'=' * 60}\nRUN: {tag} client data, {N_CLIENTS} clients, {N_ROUNDS} rounds\n{'=' * 60}")

    X_train, y_train, X_test, y_test = load_dataset()
    clients = make_clients(X_train, y_train, N_CLIENTS, non_iid=non_iid)
    print(f"Client shard sizes: {[len(c.X) for c in clients]}")

    # --- 1. Federated training (baseline, full participation) ---
    t0 = time.time()
    global_model, history = federated_train(clients, N_ROUNDS, LOCAL_EPOCHS, LR)
    train_time = time.time() - t0
    acc_before = evaluate(global_model, X_test, y_test)
    print(f"[train]      time={train_time:.2f}s  test_acc={acc_before:.4f}")

    target_idx = int(TARGET_CLIENT.split("_")[1])
    target_client_data = clients[target_idx]
    loss_before = per_client_loss(global_model, target_client_data.X, target_client_data.y)
    print(f"[before]     loss on {TARGET_CLIENT}'s own data = {loss_before:.4f}")

    # --- 2. Commitment ledger built alongside training history ---
    ledger = build_commitment_ledger(history, history.participants)
    print(f"[commit]     committed {len(ledger.commitments)} rounds, "
          f"round-0 root = {ledger.commitments[0].root[:16]}...")

    # --- 3. TRUE baseline for comparison: full retrain without target client ---
    remaining_clients = [c for c in clients if c.client_id != TARGET_CLIENT]
    t0 = time.time()
    retrained_model, _ = federated_train(remaining_clients, N_ROUNDS, LOCAL_EPOCHS, LR)
    retrain_time = time.time() - t0
    acc_retrain = evaluate(retrained_model, X_test, y_test)
    print(f"[full retrain] time={retrain_time:.2f}s  test_acc={acc_retrain:.4f}  (ground-truth baseline)")

    # --- 4. Calibration-based unlearning (cheap, reuses stored history) ---
    t0 = time.time()
    unlearned_model = naive_recalibrate_model(history, TARGET_CLIENT, N_ROUNDS)
    unlearn_time = time.time() - t0
    acc_after = evaluate(unlearned_model, X_test, y_test)
    loss_after = per_client_loss(unlearned_model, target_client_data.X, target_client_data.y)
    print(f"[unlearn]    time={unlearn_time:.2f}s  test_acc={acc_after:.4f}  "
          f"speedup vs retrain = {retrain_time / max(unlearn_time, 1e-6):.1f}x")
    print(f"[after]      loss on {TARGET_CLIENT}'s own data = {loss_after:.4f} "
          f"({'increased' if loss_after > loss_before else 'decreased'} vs before -> "
          f"{'plausible removal of influence' if loss_after > loss_before else 'weak evidence of removal'})")

    # --- 5. Generate + verify the proof of exclusion ---
    cert = generate_unlearning_certificate(history, ledger, TARGET_CLIENT)
    report = verify_certificate(cert)
    print(f"[verify]     rounds checked={len(cert.rounds_affected)}  "
          f"certificate_verified={report['certificate_verified']}")

    # --- 6. Tamper-detection sanity check: verifier must catch a forged proof ---
    if tamper_test:
        forged_cert = copy.deepcopy(cert)
        # attacker claims exclusion happened but leaves the target's hash in the new set
        r0 = cert.rounds_affected[0]
        forged_cert.round_proofs[r0].new_leaf_hashes[TARGET_CLIENT] = \
            forged_cert.round_proofs[r0].target_leaf_hash
        forged_report = verify_certificate(forged_cert)
        print(f"[tamper-test] forged certificate_verified={forged_report['certificate_verified']} "
              f"(expected False -> verifier {'correctly rejected it' if not forged_report['certificate_verified'] else 'FAILED to catch tampering'})")

    return {
        "acc_before": acc_before,
        "acc_after_unlearn": acc_after,
        "acc_full_retrain": acc_retrain,
        "train_time": train_time,
        "retrain_time": retrain_time,
        "unlearn_time": unlearn_time,
        "speedup": retrain_time / max(unlearn_time, 1e-6),
        "loss_before": loss_before,
        "loss_after": loss_after,
        "certificate_verified": report["certificate_verified"],
    }


if __name__ == "__main__":
    iid_results = run(non_iid=False)
    non_iid_results = run(non_iid=True)

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    print(f"{'metric':<28}{'IID':>15}{'Non-IID':>15}")
    for key in ["acc_before", "acc_after_unlearn", "acc_full_retrain", "speedup", "certificate_verified"]:
        v1, v2 = iid_results[key], non_iid_results[key]
        if isinstance(v1, float):
            print(f"{key:<28}{v1:>15.4f}{v2:>15.4f}")
        else:
            print(f"{key:<28}{str(v1):>15}{str(v2):>15}")
