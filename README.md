# VeriFed: A Verifiable Federated Unlearning Framework

A small working system demonstrating the core idea from the "Proposed
Research Direction" (Section 10) of the SLR *"Federated Unlearning for
Privacy-Preserving Data Sharing"*: when a client is unlearned from a
federated model, the server should be able to produce a **cryptographic
proof of exclusion** that an independent verifier can check without ever
seeing model weights, gradients, or raw data.

## The idea in one sentence

Instead of the server saying "trust me, I retrained without client 3,"
it hands over a proof — like a receipt — that an auditor can check in
milliseconds using only hashes.

## Architecture

```
data.py        -> loads + partitions data across simulated clients (IID or non-IID)
model.py       -> small MLP classifier + flat-parameter helpers
fl_core.py     -> FedAvg training loop; stores every client's per-round update
commitment.py  -> Merkle-tree commitment scheme over per-round update hashes
unlearn.py     -> calibration-based unlearning (FedEraser-style) + proof generation
verify.py      -> independent verifier (imports NO model/data code, only hashes)
evaluate.py    -> end-to-end script: train -> commit -> unlearn -> prove -> verify -> measure
api.py         -> FastAPI wrapper exposing /train, /unlearn, /verify as HTTP endpoints
```

## Why the server retains per-round update history

Calibration-based unlearning (Liu et al. 2021, "FedEraser") re-aggregates
past rounds using the *other* clients' already-stored updates instead of
re-running local training from scratch. That's what makes it ~100-150x
faster than a full retrain in the results below — but it costs storage,
which is exactly the tradeoff Table 1 of the SLR notes for this technique.

## Running it

```bash
pip install torch scikit-learn fastapi "uvicorn[standard]" --break-system-packages

# Full experiment (IID + non-IID), prints a metrics summary:
python3 evaluate.py

# Or run it as a live API:
uvicorn api:app --reload --port 8000
# then POST /train, POST /runs/{run_id}/unlearn, GET /runs/{run_id}/verify/{client_id}
# interactive docs at http://127.0.0.1:8000/docs
```

## Results from the reference run (8 clients, 25 rounds)

| Metric | IID | Non-IID |
|---|---|---|
| Test accuracy before unlearning | 0.897 | 0.644 |
| Test accuracy after full retrain (ground truth) | 0.914 | 0.692 |
| Test accuracy after calibration-based unlearning | 0.869 | 0.308 |
| Speedup vs. full retrain | ~150x | ~132x |
| Certificate verified | ✅ True | ✅ True |
| Tamper-test (forged proof correctly rejected) | ✅ True | ✅ True |

**Read this alongside `LIMITATIONS.md`.** The IID result is the headline:
unlearning is ~150x faster than retraining and lands within ~2-4 points
of the ground-truth retrain, with a cryptographic proof of exclusion that
verifies correctly and that a forged version of correctly fails to
verify. The non-IID result is a genuine (and useful) negative finding: a
naive calibration step without heterogeneity-aware correction breaks
badly under non-IID data — which is *precisely* the gap the SLR
identified as under-addressed in the literature (Section 8). That's your
evidence for why the "heterogeneity-aware calibration" pillar of VeriFed
(Section 10 of the SLR) is actually necessary, not just a nice-to-have.

## What the proof does and doesn't guarantee

Short version: it proves a bookkeeping claim about the commitment
ledger (the client's update hash is verifiably absent from the
post-unlearning commitment), not a formal guarantee about the model
weights themselves. Full explanation in `LIMITATIONS.md` — read it before
presenting or writing up these results anywhere.

## Natural next steps (in priority order)

1. Add FedEraser's calibration-correction step and re-run the non-IID
   experiment — this should close most of the 0.69 → 0.31 gap.
2. Add the malicious-client anomaly screening module (idea #2 from the
   original brainstorm) — reuse the correlation-before-verdict pattern
   from LOCKDOWN.
3. Swap in a real membership-inference-style completeness metric instead
   of the simple loss-based proxy.
4. Anchor commitment roots externally (e.g. a public timestamping
   service) to remove the "honest-but-untrusted server" assumption.
5. Swap sklearn digits for real MNIST or a tabular dataset (Adult/health
   records) once running somewhere with unrestricted network access.
