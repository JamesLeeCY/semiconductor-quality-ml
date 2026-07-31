# PHM 2016 CMP — Virtual Metrology (L2: in-process time series)

## Business problem

Chemical-mechanical planarization polishes material off a wafer surface.
Measuring how much came off — the **material removal rate (MRR)** — is slow,
needs dedicated metrology capacity, and happens after the fact. Every wafer
that has to be physically measured is a wafer occupying a metrology slot and
a polishing result you learn too late to act on.

If the in-process sensor trace predicts MRR, that measurement can be skipped
for most wafers and a bad polish can be caught during the run rather than
after it. This is **virtual metrology**, and this is the one sub-project that
is 100% semiconductor with genuine in-process time series.

## Result

Evaluated on the **official 424-run competition test set** (not a self-made
holdout — see "Recovering the withheld labels" below):

| model | test MSE | RMSE | MAE | R² |
|---|---|---|---|---|
| Baseline: training mean | 846.4 | 29.1 | 21.7 | 0.00 |
| Baseline: per-stage mean | 785.7 | 28.0 | 22.0 | 0.07 |
| Ridge (standardised) | 25.2 | 5.02 | 3.67 | 0.970 |
| RandomForest | 7.64 | 2.76 | 1.94 | 0.991 |
| **XGBoost** | **6.24** | **2.50** | **1.82** | **0.993** |

MSE is the competition's official metric, so these are directly comparable to
the published 2016 results. A mean absolute error of **1.8** on removal rates
spanning 57–160 is roughly **2% error** — inside the range where virtual
metrology can genuinely displace physical measurement for routine wafers.

![virtual metrology performance](figures/vm_performance.png)

### The R² is partly an illusion, and here is the honest number

MRR is strongly **bimodal**: a dense cluster around 75 and a separate cluster
around 150, with almost nothing between (`figures/eda_mrr_and_wear.png`).
Telling those two clusters apart is easy, and it inflates R² across the full
range. Restricted to the main cluster (MRR < 120, 351 of 424 test runs), the
same model scores **R² = 0.897, MSE 6.80, MAE 1.93**. That is the number that
reflects actual metrology precision, and it is the one worth quoting.

## Recovering the withheld labels

The challenge closed in 2016 with test labels withheld — the official
`CMP-test-removalrate.csv` ships with `?` in every row — and
`phmsociety.org` now 404s on its own download links. Two steps unblocked it:

1. **The data itself** is preserved in the Internet Archive; `download_data.py`
   falls back to the archived snapshots automatically.
2. **The test labels** were separately published on Kaggle as
   [`markshizhe/cmp-data-set`](https://www.kaggle.com/datasets/markshizhe/cmp-data-set).
   That file is 5.6 KB and useless on its own — no trajectories, no training
   data — but its 424 `(WAFER_ID, STAGE)` keys match the official test key set
   **exactly, 100%**, with real numeric MRR values in place of the `?`.

Joining the two gives an honest evaluation on the real competition test set.

## Method

- **Assembly** (`prepare.py`) — 185 CSVs → 672,744 trajectory rows → 1,981
  runs, each a `(WAFER_ID, STAGE)` pair with a few hundred samples of 19
  process signals. Test: 156,262 rows → 424 runs.
- **Data quality** — 4 training runs report MRR of 200–4,326 against a median
  of 79 and a 99.5th percentile of 160. They are dropped as corrupt. The bound
  is set from the **training** distribution alone; the test range was not
  consulted, so this is not test peeking.
- **Features** (`features.py`) — per signal: level, spread, extremes, trend
  (slope), shape (skew/kurtosis), endpoints, plus frequency-domain descriptors
  (spectral centroid, low-band energy share, spectral entropy). Runs vary in
  length, so every feature is length-invariant. Consumable-usage channels are
  summarised by level — they are the tool-wear state, not a trajectory.
  208 features from 19 signals.
- **Split** — `group_temporal_split` on `WAFER_ID`, ordered by run start time.
  A wafer's stage A and stage B runs always land on the same side; the split
  asserts wafer-disjointness rather than trusting it.

![sensor trajectories](figures/sensor_trajectories.png)

The trajectories are what justify the whole L2 layer: runs are multi-phase
polishing recipes with distinct step structure, and stage A and stage B have
visibly different phase patterns. If runs were flat, per-run averages would
suffice and this would just be another tabular problem.

## Tool ageing: the hypothesis is not supported, and that is reported

The spec's expectation was that error grows as the polishing pad and dresser
wear, motivating a retraining trigger. Stratifying test error by
polishing-table usage quartile:

| wear quartile | n | MSE | bias | MAE |
|---|---|---|---|---|
| Q1 fresh | 106 | 8.93 | +0.47 | 2.16 |
| Q2 | 106 | 5.27 | −0.12 | 1.79 |
| Q3 | 106 | 7.43 | +0.62 | 1.90 |
| Q4 worn | 106 | 3.32 | +0.15 | 1.44 |

**Error does not grow with wear — the worn quartile is the most accurate.**
Because usage is an input feature, the model has already learned the wear
effect rather than being degraded by it. The retraining trigger for this
process should therefore watch for *novel* operating conditions (usage values
outside the trained range, recipe changes), not accumulated hours. Per stage,
errors are comparable (A: 6.00, B: 6.53).

This is the opposite of what SECOM and Bosch show, and the contrast is the
point: drift is not automatic. Here the degradation axis was measured and fed
to the model, so it stopped being drift.

## Reproducing

```bash
python 02_phm_cmp/download_data.py     # falls back to Internet Archive
python 02_phm_cmp/prepare.py
python 02_phm_cmp/plot_trajectories.py
python 02_phm_cmp/run_model.py
python 02_phm_cmp/sequence_models.py   # ~40 min on CPU
```

`download_data.py` retrieves the trajectories, but the recovered test labels
must be placed at `02_phm_cmp/data/CMP-test-removalrate_recovered.csv`
(columns `WAFER_ID, STAGE, AVG_REMOVAL_RATE`) from the Kaggle dataset above.

## Traps avoided

- **A wafer never straddles the split.** Its stage A and stage B runs share a
  wafer and much of their context; splitting rows at random would leak.
- **No global scaling.** Ridge's imputer and scaler sit inside a pipeline fit
  on training folds only.
- **Length-invariant features.** Runs differ in sample count; raw
  concatenation or fixed-index features would encode run length as signal.
- **R² reported twice.** Once across the full bimodal range, once within the
  main cluster, because the first number flatters the model.

## Hand-crafted features vs learned representations (M4)

Track 2 ([sequence_models.py](sequence_models.py)) puts a 1D-CNN and a
bidirectional GRU on the raw trajectories, resampled onto a common 0–1
progress axis. Everything else is held identical to track 1 — same
group-aware split, same official test set, same metric, same static inputs
(tool wear, stage, chamber, run length). Only the trajectory encoding
differs. Each architecture is run with 3 seeds and ensembled, because at this
sample size a single run is a coin flip.

| model | track | val MSE | **test MSE** | test MAE | test R² |
|---|---|---|---|---|---|
| **XGBoost** | hand-crafted | 31.98 | **6.24** | 1.82 | 0.993 |
| RandomForest | hand-crafted | 29.57 | 7.64 | 1.94 | 0.991 |
| BiGRU (3 seeds) | learned | 27.63 | 14.45 | 2.80 | 0.983 |
| Ridge | hand-crafted | 44.47 | 25.17 | 3.67 | 0.970 |
| 1D-CNN (3 seeds) | learned | **18.01** | 28.59 | 3.23 | 0.966 |

![hand-crafted vs learned](figures/track_comparison.png)

**Hand-crafted features win by 2.3×** (6.24 vs 14.45). At n ≈ 1,600 training
runs, compressing a trajectory into ~200 physically-motivated descriptors and
letting a tree model sort them out beats asking a network to discover the
same structure from scratch.

The sharper lesson is in the validation column. **The 1D-CNN has the best
validation MSE of any model here (18.01) and the worst test MSE of any
non-baseline model (28.59).** Its ranking is exactly inverted between the two.
Its seed spread is 26.7–39.8 — a 49% swing — while the GRU's is 14.9–15.8.
That is what overfitting to a 398-run validation set looks like: had I
selected on validation and reported a single seed, I would have shipped the
worst model and called it the best.

So the answer to "which would you choose?" is not a preference, it is a
sample-size argument: **below a few thousand runs, hand-crafted time and
frequency features plus a tree are the safer bet, and the deep model's
apparent validation win is exactly the signal you should distrust.**
