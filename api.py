"""
FastAPI wrapper around the VeriFed prototype.

Run with:  uvicorn api:app --reload --port 8000
Then visit /docs for interactive Swagger UI.

Endpoints:
  POST /train                   -> run federated training, returns a run_id
  GET  /runs/{run_id}/clients   -> list clients + their shard sizes
  POST /runs/{run_id}/unlearn   -> unlearn a client, returns metrics + certificate summary
  GET  /runs/{run_id}/verify/{client_id} -> re-verify a stored certificate
"""

import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from data import load_dataset, partition_iid, partition_non_iid
from fl_core import ClientData, federated_train, evaluate, per_client_loss
from commitment import CommitmentLedger, hash_update
from unlearn import calibrated_recalibrate_model, generate_unlearning_certificate
from verify import verify_certificate

app = FastAPI(title="VeriFed API")

# in-memory store of runs -- fine for a PoC, would be a DB in a real system
RUNS: dict[str, dict] = {}


class TrainRequest(BaseModel):
    n_clients: int = 8
    n_rounds: int = 20
    local_epochs: int = 5
    lr: float = 0.2
    non_iid: bool = False


class UnlearnRequest(BaseModel):
    client_id: str


@app.post("/train")
def train(req: TrainRequest):
    X_train, y_train, X_test, y_test = load_dataset()
    shards = (
        partition_non_iid(X_train, y_train, req.n_clients, classes_per_client=3)
        if req.non_iid else
        partition_iid(X_train, y_train, req.n_clients)
    )
    clients = [ClientData(f"client_{i}", sx, sy) for i, (sx, sy) in enumerate(shards)]

    model, history = federated_train(clients, req.n_rounds, req.local_epochs, req.lr)
    acc = evaluate(model, X_test, y_test)

    ledger = CommitmentLedger()
    for r, updates in history.updates.items():
        leaf_hashes = {cid: hash_update(cid, r, d) for cid, d in updates.items()}
        ledger.commit_round(r, leaf_hashes)

    run_id = str(uuid.uuid4())[:8]
    RUNS[run_id] = {
        "clients": clients,
        "history": history,
        "ledger": ledger,
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "n_rounds": req.n_rounds,
        "certificates": {},
    }
    return {
        "run_id": run_id,
        "n_clients": req.n_clients,
        "n_rounds": req.n_rounds,
        "non_iid": req.non_iid,
        "test_accuracy": acc,
        "committed_rounds": len(ledger.commitments),
    }


@app.get("/runs/{run_id}/clients")
def list_clients(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return [
        {"client_id": c.client_id, "n_samples": len(c.X)}
        for c in run["clients"]
    ]


@app.post("/runs/{run_id}/unlearn")
def unlearn(run_id: str, req: UnlearnRequest):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(404, "run not found")

    history = run["history"]
    ledger = run["ledger"]
    target = req.client_id
    if target not in [c.client_id for c in run["clients"]]:
        raise HTTPException(400, f"unknown client_id {target}")

    target_data = next(c for c in run["clients"] if c.client_id == target)
    loss_before = per_client_loss(run["model"], target_data.X, target_data.y)

    unlearned_model = calibrated_recalibrate_model(run["clients"], history, target, run["n_rounds"])
    acc_after = evaluate(unlearned_model, run["X_test"], run["y_test"])
    loss_after = per_client_loss(unlearned_model, target_data.X, target_data.y)

    cert = generate_unlearning_certificate(history, ledger, target)
    report = verify_certificate(cert)
    run["certificates"][target] = cert

    return {
        "target_client": target,
        "rounds_affected": cert.rounds_affected,
        "test_accuracy_after_unlearn": acc_after,
        "loss_on_target_data_before": loss_before,
        "loss_on_target_data_after": loss_after,
        "certificate_verified": report["certificate_verified"],
    }


@app.get("/runs/{run_id}/verify/{client_id}")
def reverify(run_id: str, client_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    cert = run["certificates"].get(client_id)
    if not cert:
        raise HTTPException(404, "no certificate found for this client -- call /unlearn first")
    report = verify_certificate(cert)
    return report
