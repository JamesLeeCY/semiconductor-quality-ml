# Bosch — From Predicting Failures to Locating Them (L3: process graph)

> ⚠️ **Honest framing:** Bosch is automotive, not semiconductor. It is used
> here because it is the public dataset whose schema encodes a complete
> production-line structure, which is what makes graph methods demonstrable
> at all. A wafer fab's process flow has the same shape — stations, routes,
> per-station metrology — so the method transfers even though the parts
> don't. Public semiconductor data is almost always anonymized (see SECOM),
> which is precisely why the graph story has to be told here.

## Business problem

1.18M products cross up to 23 of 52 stations on 4 production lines. **0.58%**
fail final quality control. Catching them matters, but knowing *where* they
were damaged matters more: a prediction tells you to scrap one part, an
attribution tells you which station to go fix. The cost asymmetry (an escaped
defect reaching a customer vs. pulling a good part for inspection) is taken
as 50:1.

## The graph is reconstructed, not given

Nothing in the data says "these stations are connected". The structure comes
from two places:

- **Column names** — `L3_S36_F3939` = line 3, station 36, feature 3939. Parsed
  in [structure.py](structure.py) (unit-tested in
  [tests/test_bosch_structure.py](../tests/test_bosch_structure.py)).
- **Date columns** — the timestamp at each station gives the *order* a product
  visited them, and therefore the edges.

That yields **52 stations, 243 distinct transitions, and 7,927 distinct
production paths**, with a median of 13 stations visited per product.

![process flow graph](figures/process_flow_graph.png)

## Result 1 — attribution works, and it points at one station

**L3_S32 fails at 4.51%, 7.8× the 0.58% overall rate**, across 24,543
products. No other station exceeds 1.5×. That is a concrete, checkable,
send-an-engineer-tomorrow finding, and it comes from the graph, not the model
(`outputs/station_attribution.csv`).

Path-level attribution agrees: products routed `L1_S24 → L3_S29` (skipping
the L2 inspection stations entirely) fail at 1.28%, roughly double the 0.67%
of the otherwise-identical route that passes through L2_S26
(`outputs/paths_highest_fail_rate.csv`).

## The SPC baseline, and why it cannot work on a multi-route plant

Before claiming ML is needed, run the chart a process engineer would reach
for. Hotelling T² compares a unit's measurement vector to an in-control mean
and covariance — which presumes **every unit is measured the same way**. With
7,927 distinct routes, most measurement slots are empty for most products,
and those blanks are stations never visited, not readings that went missing.

So [spc_baseline.py](spc_baseline.py) runs the chart twice:

| baseline | n test | recall @UCL | false alarms | PR-AUC | random |
|---|---|---|---|---|---|
| T² over all products (median-imputed) | 354,950 | 46.1% | **35.9%** | 0.0047 | 0.0039 |
| T² within the largest route family | 8,755 | 6.5% | 5.2% | 0.0051 | 0.0035 |
| *XGBoost model A, for comparison* | 354,950 | — | — | **0.0244** | 0.0039 |

The naive chart's 46% recall is an illusion: it comes from alarming on
**more than a third of all good products**, and its PR-AUC is 1.2× random —
essentially no ranking power. Imputation made routing differences look like
process excursions.

Restricted to the largest route family (58,379 products sharing 24
measurement columns), where the assumption genuinely holds, T² is legitimate
and scores 1.5× random. Still negligible.

**That is the honest bar: SPC runs at 1.2–1.5× random here, ML at 6.2×.**
And the reason SPC fails is structural rather than statistical — the plant
does not have one process to chart, it has 7,927 of them. Which is precisely
the argument for modelling the routing explicitly.

## Result 2 — the graph features do *not* improve prediction, and that is the interesting part

Ablation under one temporal split (fit 650,740 / val 177,475 / test 354,950,
split on each product's first timestamp; 582 products with no timestamp at
all are dropped rather than silently sorted into test):

| model | MCC @val thr | MCC @oracle thr | PR-AUC | capture@20% | capture@5% | recall@1%FPR |
|---|---|---|---|---|---|---|
| A: station aggregates + routing | 0.069 | **0.112** | **0.024** | **0.287** | **0.165** | **0.129** |
| B: + path & graph features | **0.099** | 0.102 | 0.018 | 0.272 | 0.144 | 0.107 |
| C: GNN on routing subgraphs | 0.062 | 0.095 | 0.018 | 0.260 | 0.122 | 0.086 |

Read only the first column and the graph features look like a 43% MCC win.
They are not. MCC depends on a threshold, and at the **oracle** threshold —
the best any of them could possibly achieve on test — model A is *ahead*
(0.112 vs 0.102 vs 0.095). Model B's apparent gain was its validation
threshold happening to land closer to its test optimum. Every threshold-free
metric (PR-AUC, capture, recall@1%FPR) says the plain tabular model A ranks
best.

Model C ([run_gnn.py](run_gnn.py)) injects the structure a second, entirely
different way: each product becomes a subgraph whose nodes are the stations
it visited, with that station's readings as node features and its route as
the edges, so message passing can combine a reading with its neighbours'
along the route. It lands with model B, behind A. **Two independent ways of
adding the graph, same answer.**

That gap between MCC@val (0.069) and MCC@oracle (0.112) for model A is worth
its own note: even the *threshold* does not transfer across time here,
because prevalence moves (0.75% → 0.33% → 0.40% across the three windows).

XGBoost *loves* the graph block — `path_risk` ranks **first** by gain, ahead
of every station measurement (`figures/attribution_importance.png`). Yet it
makes the model worse. Importance measures what a model leaned on, not
whether leaning helped.

![GNN vs tabular capture curves](figures/gnn_vs_tabular.png)

One fairness note that changed the GNN's numbers materially: training is
subsampled (25 negatives per failure — 1.18M products is far more than a CPU
GNN needs), but **validation and test are kept at full prevalence**. An
earlier run picked thresholds on a subsampled validation set at 3.85%
positives and they did not transfer to a 0.40% test set, inflating cost per
part 5×. Thresholds have to be chosen at the prevalence they will face.

The diagnosis is in [diagnose_encoding.py](diagnose_encoding.py):

![path risk stability](figures/path_risk_stability.png)

- Of 108 path families with ≥200 products in both windows, the correlation
  between a family's training fail rate and its test fail rate is
  **Pearson r = 0.23, Spearman ρ = 0.09 (p = 0.36 — not significant)**.
- This is not a cold-start problem: **99.2%** of test products belong to a
  path family seen in training.
- The whole factory drifts: overall fail rate falls **0.66% → 0.40%** between
  the two windows — the same yield-ramp pattern SECOM shows.
- And it is not only the labels. Running the same PSI monitor SECOM uses
  (`common/drift.py`) over the 50 station-level means: median PSI 0.183, with
  **20 of 50 in the action band** (L3_S44, L3_S43, L0_S4 worst). The
  retraining trigger fires here too (`outputs/feature_drift_psi.csv`).

So a path's historical fail rate is a *level* the model memorises, not a
*property* of the route. Target-encoding it looks brilliant in cross-validated
importance and quietly degrades out-of-time ranking. The graph earns its keep
as an **attribution instrument**, not as a feature generator — which is the
honest answer to "what does the graph give you that a tabular model doesn't?"

## Deliberately not done: the "magic features"

Public Bosch solutions reach MCC ≈ 0.4+ largely via leakage artefacts — row
`Id` ordering correlates with the response because the file was sorted with
label-adjacent information. Those features are excluded here. The numbers
below are what the process data actually supports; the point of this
sub-project is method, not leaderboard position.

## Reproducing

```bash
python 03_bosch/download_data.py    # needs ~/.kaggle/kaggle.json + accepted rules
python 03_bosch/prepare.py          # chunked reduction, ~6 min, writes cache/
python 03_bosch/build_graph.py      # graph, attribution tables, flagship figure
python 03_bosch/run_model.py        # A/B ablation
python 03_bosch/diagnose_encoding.py
```

`train_numeric.csv` and `train_date.csv` total 4.7 GB, so `prepare.py` reads
them in 100k-row chunks and collapses ~2,100 columns to per-station
aggregates before anything is held in memory at once.

## Traps avoided

- **Missing ≠ missing measurement.** A null usually means "this product never
  visited this station", which is routing information, not a gap to impute.
  It is preserved as `{station}__n` (readings taken) and left as NaN for
  XGBoost to split on natively — never imputed.
- **No random splitting.** Split on the product's first timestamp.
- **No label leakage into encodings.** Station- and path-risk encodings are
  computed on the fit window only, smoothed toward the prior.
- **No accuracy, ever.** At 0.58% positives, predicting "all pass" scores
  99.4%. Reported: MCC (competition metric), PR-AUC, and decile capture.
