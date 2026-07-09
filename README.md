# Semiconductor Quality ML — Structure-Driven Method Selection

Three public manufacturing datasets, three data structures, three deliberately
different strategies. The claim this portfolio makes: **method choice should
follow data structure**, not fashion.

| Layer | Dataset | Data structure | Strategy |
|---|---|---|---|
| L1 static | SECOM | one wafer = one static snapshot | imbalanced classification + drift monitoring |
| L2 temporal | PHM 2016 CMP | one wafer = an in-process time trajectory | time-series virtual metrology (regression) |
| L3 graph | Bosch | one product = a path across stations | process flow graph analysis + GNN |

Shared engineering principles (enforced in every sub-project):

1. **Business framing first** — every README opens with the problem and a cost
   number, not a dataset description.
2. **Cost asymmetry** — thresholds derived from expected-cost curves, never 0.5.
3. **SPC before ML** — Hotelling T² / EWMA / CUSUM baselines first.
4. **No leakage** — temporal & group-aware splits; imputation/scaling/oversampling
   fit inside training folds only.
5. **Explainability → actionability** — every analysis ends in "what should the
   engineer do next", not an AUC.
6. **Drift & retraining** — each sub-project defines PSI/KS monitoring and a
   retraining trigger.

## Layout

```
common/          # shared metrics, splits, SPC baselines, drift monitoring
01_secom/        # L1: imbalanced classification (UCI SECOM)
02_phm_cmp/      # L2: virtual metrology regression (PHM Society 2016)
03_bosch/        # L3: process flow graph + GNN (Kaggle Bosch)
tests/           # unit tests for common/
reports/         # rendered HTML/PDF reports
slides/          # interview deck
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

*Method-transfer note: the network analyses (sensor correlation networks,
station-graph centrality) transfer directly from fMRI functional-connectivity
/ degree-centrality work — same math, different domain.*
