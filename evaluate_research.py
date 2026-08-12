"""
Research-grade experiment runner.

Compares FOUR unlearning outcomes against a full-retrain ground truth,
across MULTIPLE random seeds and MULTIPLE non-IID severities:

  1. full_retrain          -- ground truth (ceiling for utility, floor for speed)
  2. naive_reaggregate     -- exclude-and-reaggregate, no correction
  3. calibrated_reaggregate-- FedEraser-style calibration correction (this project's method)
  4. gradient_ascent       -- single-shot ascent baseline (no history needed)

For every (seed, severity) combination it records: test accuracy, wall-clock
time, speedup vs. retrain, MIA attack accuracy on the target client's data
before/after (completeness proxy), and certificate verification status.

Run:  python3 evaluate_research.py
Output: results_raw.csv (one row per run), results_summary.csv (mean/std
        grouped by method x severity), a matplotlib figure, and a paired
        t-test comparing naive vs. calibrated accuracy retention.
"""

import time
import copy
import itertools

import numpy as np
import pandas as pd
import torch
from scipy import stats

from data import load_dataset, partition_iid, partition_non_iid
from fl_core import ClientData, federated_train, evaluate, per_client_loss
from commitment import CommitmentLedger, hash_update
from unlearn import (
    naive_recalibrate_model,
    calibrated_recalibrate_model,
    gradient_ascent_unlearn,
    generate_unlearning_certificate,
)
from verify import verify_certificate
from completeness import confidence_attack_accuracy


N_CLIENTS = 8
N_ROUNDS = 20
LOCAL_EPOCHS = 5
LR = 0.2
TARGET_CLIENT = "client_3"
SEEDS = [0, 1, 2, 3, 4]
SEVERITIES = {
    "IID": None,                     # None => IID partition
    "non-IID (severe, k=2)": 2,      # classes_per_client
    "non-IID (moderate, k=4)": 4,
    "non-IID (mild, k=7)": 7,
}


def make_clients(X, y, n_clients, classes_per_client, seed):
    if classes_per_client is None:
        shards = partition_iid(X, y, n_clients, seed=seed)
    else:
        shards = partition_non_iid(X, y, n_clients, classes_per_client=classes_per_client, seed=seed)
    return [ClientData(f"client_{i}", sx, sy) for i, (sx, sy) in enumerate(shards)]


def build_commitment_ledger(history) -> CommitmentLedger:
    ledger = CommitmentLedger()
    for r, client_updates in history.updates.items():
        leaf_hashes = {cid: hash_update(cid, r, delta) for cid, delta in client_updates.items()}
        ledger.commit_round(r, leaf_hashes)
    return ledger


def run_one(severity_name, classes_per_client, seed):
    X_train, y_train, X_test, y_test = load_dataset(seed=seed)
    clients = make_clients(X_train, y_train, N_CLIENTS, classes_per_client, seed)
    target_idx = int(TARGET_CLIENT.split("_")[1])
    target_data = clients[target_idx]

    if len(target_data.X) < 2:
        return []  # degenerate shard, skip

    # 1. Baseline federated training
    global_model, history = federated_train(clients, N_ROUNDS, LOCAL_EPOCHS, LR, seed=seed)
    acc_before = evaluate(global_model, X_test, y_test)
    ledger = build_commitment_ledger(history)
    mia_before = confidence_attack_accuracy(global_model, target_data.X, X_test[:len(target_data.X)])

    # 2. Ground-truth full retrain (excludes target client from scratch)
    remaining_clients = [c for c in clients if c.client_id != TARGET_CLIENT]
    t0 = time.time()
    retrained_model, _ = federated_train(remaining_clients, N_ROUNDS, LOCAL_EPOCHS, LR, seed=seed)
    retrain_time = time.time() - t0
    acc_retrain = evaluate(retrained_model, X_test, y_test)

    cert = generate_unlearning_certificate(history, ledger, TARGET_CLIENT)
    report = verify_certificate(cert)

    rows = []

    # 3. naive exclude-and-reaggregate
    t0 = time.time()
    naive_model = naive_recalibrate_model(history, TARGET_CLIENT, N_ROUNDS)
    naive_time = time.time() - t0
    acc_naive = evaluate(naive_model, X_test, y_test)
    mia_naive = confidence_attack_accuracy(naive_model, target_data.X, X_test[:len(target_data.X)])
    rows.append(dict(
        method="naive_reaggregate", severity=severity_name, seed=seed,
        acc=acc_naive, acc_retrain=acc_retrain, acc_before=acc_before,
        time=naive_time, retrain_time=retrain_time,
        speedup=retrain_time / max(naive_time, 1e-6),
        mia_before=mia_before["attack_accuracy"], mia_after=mia_naive["attack_accuracy"],
        certificate_verified=report["certificate_verified"],
    ))

    # 4. calibrated (FedEraser-style) reaggregate -- this project's method
    t0 = time.time()
    calib_model = calibrated_recalibrate_model(clients, history, TARGET_CLIENT, N_ROUNDS,
                                                calibration_epochs=3, calibration_lr=LR)
    calib_time = time.time() - t0
    acc_calib = evaluate(calib_model, X_test, y_test)
    mia_calib = confidence_attack_accuracy(calib_model, target_data.X, X_test[:len(target_data.X)])
    rows.append(dict(
        method="calibrated_reaggregate", severity=severity_name, seed=seed,
        acc=acc_calib, acc_retrain=acc_retrain, acc_before=acc_before,
        time=calib_time, retrain_time=retrain_time,
        speedup=retrain_time / max(calib_time, 1e-6),
        mia_before=mia_before["attack_accuracy"], mia_after=mia_calib["attack_accuracy"],
        certificate_verified=report["certificate_verified"],
    ))

    # 5. gradient-ascent baseline
    t0 = time.time()
    ga_model = gradient_ascent_unlearn(global_model, target_data, epochs=5, lr=0.05)
    ga_time = time.time() - t0
    acc_ga = evaluate(ga_model, X_test, y_test)
    mia_ga = confidence_attack_accuracy(ga_model, target_data.X, X_test[:len(target_data.X)])
    rows.append(dict(
        method="gradient_ascent", severity=severity_name, seed=seed,
        acc=acc_ga, acc_retrain=acc_retrain, acc_before=acc_before,
        time=ga_time, retrain_time=retrain_time,
        speedup=retrain_time / max(ga_time, 1e-6),
        mia_before=mia_before["attack_accuracy"], mia_after=mia_ga["attack_accuracy"],
        certificate_verified=None,  # gradient-ascent has no commitment history to verify
    ))

    return rows


def main():
    all_rows = []
    combos = list(itertools.product(SEVERITIES.items(), SEEDS))
    print(f"Running {len(combos)} (severity x seed) combinations x 3 methods = {len(combos) * 3} experiments...")
    for i, ((severity_name, classes_per_client), seed) in enumerate(combos):
        rows = run_one(severity_name, classes_per_client, seed)
        all_rows.extend(rows)
        print(f"  [{i+1}/{len(combos)}] {severity_name}, seed={seed}: "
              f"{len(rows)} method-results collected")

    df = pd.DataFrame(all_rows)
    df["acc_retention"] = df["acc"] / df["acc_retrain"]  # 1.0 = matches full retrain exactly
    df.to_csv("results_raw.csv", index=False)

    summary = df.groupby(["method", "severity"]).agg(
        acc_retention_mean=("acc_retention", "mean"),
        acc_retention_std=("acc_retention", "std"),
        speedup_mean=("speedup", "mean"),
        mia_after_mean=("mia_after", "mean"),
        mia_before_mean=("mia_before", "mean"),
    ).reset_index()
    summary.to_csv("results_summary.csv", index=False)
    print("\n=== SUMMARY (mean over seeds) ===")
    print(summary.to_string(index=False))

    # Paired t-test: calibrated vs naive accuracy retention, per severity
    print("\n=== PAIRED T-TEST: calibrated vs naive (accuracy retention) ===")
    ttest_rows = []
    for severity_name in SEVERITIES:
        naive_vals = df[(df.method == "naive_reaggregate") & (df.severity == severity_name)] \
            .sort_values("seed")["acc_retention"].values
        calib_vals = df[(df.method == "calibrated_reaggregate") & (df.severity == severity_name)] \
            .sort_values("seed")["acc_retention"].values
        if len(naive_vals) == len(calib_vals) and len(naive_vals) > 1:
            t_stat, p_val = stats.ttest_rel(calib_vals, naive_vals)
            print(f"  {severity_name:<24} naive={naive_vals.mean():.4f}  "
                  f"calibrated={calib_vals.mean():.4f}  t={t_stat:.3f}  p={p_val:.4f}"
                  f"{'  *significant (p<0.05)*' if p_val < 0.05 else ''}")
            ttest_rows.append(dict(severity=severity_name, naive_mean=naive_vals.mean(),
                                    calibrated_mean=calib_vals.mean(), t_stat=t_stat, p_value=p_val))
    pd.DataFrame(ttest_rows).to_csv("results_ttest.csv", index=False)

    make_plot(summary)
    return df, summary


def make_plot(summary: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    severities_order = list(SEVERITIES.keys())
    methods = summary["method"].unique()
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(severities_order))
    width = 0.25
    colors = {"naive_reaggregate": "#c0504d", "calibrated_reaggregate": "#1f4e79", "gradient_ascent": "#9bbb59"}
    labels = {"naive_reaggregate": "Naive reaggregate", "calibrated_reaggregate": "Calibrated (FedEraser-style)",
              "gradient_ascent": "Gradient ascent"}

    for i, method in enumerate(["naive_reaggregate", "calibrated_reaggregate", "gradient_ascent"]):
        sub = summary[summary.method == method].set_index("severity").reindex(severities_order)
        ax.bar(x + (i - 1) * width, sub["acc_retention_mean"], width,
               yerr=sub["acc_retention_std"], capsize=3,
               label=labels[method], color=colors[method])

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, label="Full retrain (ceiling)")
    ax.set_xticks(x)
    ax.set_xticklabels(severities_order, rotation=15, ha="right")
    ax.set_ylabel("Accuracy retention (unlearned / full retrain)")
    ax.set_title("Unlearning method vs. non-IID severity (mean ± std over 5 seeds)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("accuracy_retention_by_severity.png", dpi=150)
    print("\nSaved plot: accuracy_retention_by_severity.png")


if __name__ == "__main__":
    main()
