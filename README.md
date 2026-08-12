# VeriFed: A Verifiable Federated Unlearning Framework

A federated learning + unlearning research testbed with a built-in
cryptographic proof-of-exclusion mechanism, built to empirically test
ideas from the SLR *"Federated Unlearning for Privacy-Preserving Data
Sharing."* This is a controlled empirical study comparing three
unlearning strategies (naive reaggregation, FedEraser-style calibration
correction, and gradient-ascent) across multiple non-IID severities and
random seeds, with statistical significance testing — not just a single
demo run.

## The idea in one sentence

Instead of the server saying "trust me, I retrained without client 3,"
it hands over a proof — like a receipt — that an auditor can check in
milliseconds using only hashes. This project also asks a second
question: does the extra machinery of calibration-corrected unlearning
actually pay for itself, or is naive reaggregation good enough? The
answer, honestly, is "it's directionally better but not statistically
proven at this scale" — see Results below.

## Architecture

```
data.py             -> loads + partitions data across simulated clients (IID or non-IID, seeded)
model.py            -> small MLP classifier + flat-parameter helpers
fl_core.py          -> FedAvg training loop; stores every client's per-round update
commitment.py       -> Merkle-tree commitment scheme over per-round update hashes
unlearn.py          -> THREE unlearning strategies: naive, calibrated (FedEraser-style), gradient-ascent
completeness.py     -> confidence-threshold membership inference attack (completeness proxy)
verify.py           -> independent verifier (imports NO model/data code, only hashes)
evaluate.py         -> single-run demo script (train -> unlearn -> prove -> verify)
evaluate_research.py-> multi-seed, multi-severity study with statistical testing (the main result)
api.py              -> FastAPI wrapper exposing /train, /unlearn, /verify as HTTP endpoints
```

## Running it

```bash
pip install torch scikit-learn scipy pandas matplotlib fastapi "uvicorn[standard]" --break-system-packages

# Quick single-run demo:
python3 evaluate.py

# Full research study (5 seeds x 4 severities x 3 methods = 60 runs, ~1 minute):
python3 evaluate_research.py
# outputs: results_raw.csv, results_summary.csv, results_ttest.csv,
#          accuracy_retention_by_severity.png

# Or run it as a live API:
uvicorn api:app --reload --port 8000
```

## Results (5 seeds x 4 non-IID severities, 8 clients, 20 rounds)

| Method | IID | non-IID k=7 (mild) | k=4 (moderate) | k=2 (severe) |
|---|---|---|---|---|
| Naive reaggregate | 0.858 ± 0.143 | 0.502 ± 0.115 | 0.585 ± 0.125 | 0.611 ± 0.095 |
| **Calibrated (FedEraser-style)** | **0.887 ± 0.113** | **0.544 ± 0.112** | 0.557 ± 0.141 | **0.690 ± 0.049** |
| Gradient ascent | 0.787 ± 0.191 | 0.175 ± 0.048 | 0.472 ± 0.264 | 0.356 ± 0.196 |

*Values are accuracy retention = (unlearned model accuracy) / (full-retrain ground-truth accuracy), mean ± std over 5 seeds. Higher is better; 1.0 = matches full retrain exactly.*

**Paired t-test, calibrated vs. naive:** all four severities gave p > 0.18 — the
directional improvement (calibration wins 3 of 4 severities) is **not
statistically significant** at n=5 seeds. This is reported honestly
rather than smoothed over; see `LIMITATIONS.md` §2-3 for the full
discussion and what it would take to resolve it (more seeds, larger
client pool, real MNIST).

**What's solid:** certificate verification succeeded in all 60 runs, and
tamper-detection correctly rejected every forged certificate tested.
Gradient-ascent is consistently and often severely worse than either
reaggregation method — a clear, well-supported finding.

**Cost:** calibration correction is ~1.5x faster than a full retrain,
but ~70-100x *slower* than naive reaggregation (naive and gradient-ascent
are both ~110-160x faster than retrain). The compute cost of calibration
is a real tradeoff, not a free upgrade.

See `accuracy_retention_by_severity.png` for the full picture across
severities and methods.

## What the proof does and doesn't guarantee

The cryptographic proof establishes a bookkeeping claim (the client's
update hash is verifiably absent from the post-unlearning commitment),
not a formal guarantee about the model weights themselves. Full
explanation in `LIMITATIONS.md`.

## Honest assessment: is this research-worthy?

As a course project or portfolio piece: yes, clearly — it's a working
system with a real, pre-registered-style comparison (three methods,
multiple seeds, a stated hypothesis, and a statistical test that came
back inconclusive rather than being cherry-picked to look clean).

As a publishable result: not yet, but it's now positioned correctly to
become one. The missing pieces are named explicitly in `LIMITATIONS.md`:
more seeds (15-20) to get statistical power, a second dataset (ideally
real MNIST or a tabular dataset) to check the finding generalizes, and
a stronger completeness metric than the current confidence-threshold MIA
(which turned out to be too weak on this dataset to carry real
evidentiary weight — also reported honestly rather than hidden).

## Natural next steps (in priority order)

1. Re-run `evaluate_research.py` with 15-20 seeds to get real statistical
   power on the calibration-vs-naive question — the current 5-seed result
   is directionally suggestive but underpowered.
2. Swap in real MNIST (`torchvision.datasets.MNIST`) once running
   somewhere with unrestricted network access, and confirm the pattern
   holds at larger scale.
3. Replace the confidence-threshold MIA in `completeness.py` with a
   shadow-model-based attack for a completeness metric that actually has
   discriminative power on this dataset.
4. Add the malicious-client anomaly screening module (reusing the
   correlation-before-verdict pattern from LOCKDOWN) as a fourth
   comparison arm.
5. Anchor commitment roots externally (e.g. a public timestamping
   service) to remove the "honest-but-untrusted server" assumption.
