# SECOM — Catching Rare Bad Wafers Under Severe Drift (L1: static snapshot)

## Business problem

A wafer test station records ~590 sensor readings per wafer; only **6.6%**
of wafers fail. Every escaped bad wafer costs roughly **100× more** than
needlessly re-inspecting a good one (scrap downstream, RMA, customer risk vs
one extra metrology slot). The job: rank wafers by risk so that limited
re-inspection capacity is spent where fails actually are — and know **when
the model itself has gone stale**.

Narrative order: problem → cost → method → decision. Never data → model → AUC.

## What was done

1. **EDA** — missingness across sensors, weekly fail rate over time
   (`figures/eda_missingness_and_fail_over_time.png`).
2. **Preprocessing, fit on train only** — drop sensors >40% missing or
   near-constant (590 → 444), median impute, standardize. All statistics
   fit on the training window and only *applied* to test.
3. **SPC baseline first** — Hotelling T² on PCA scores of in-control wafers,
   UCL at α=0.01 (`figures/spc_hotelling_t2.png`). This is what a fab
   engineer tries first, so it is the bar ML has to clear.
4. **Temporal split** — first 70% (Jul–Sep 2008) train, last 30% (Oct) test.
   The last 30% of *train* is a validation window used only to choose the
   operating threshold; the final model is refit on the full training period.
5. **Models** — L1 logistic (class-weighted) and XGBoost
   (`scale_pos_weight`), both cost-sensitive.
6. **Threshold from the cost curve, never 0.5** —
   (`figures/cost_vs_threshold.png`).
7. **Drift monitoring** — PSI of each test segment against the training
   window, with a retraining trigger (`figures/drift_psi_segments.png`).

Run it:

```bash
python 01_secom/download_data.py && python 01_secom/run_pipeline.py
python 01_secom/sensor_network.py      # correlation network + feature selection
python 01_secom/rolling_retrain.py     # deployment simulation, ~12 min
```

Tables land in `outputs/`.

## Results (test period, Oct 2008)

| model | PR-AUC | recall | FPR | cost/wafer | capture@20% |
|---|---|---|---|---|---|
| Policy: pass all | — | 0.00 | 0.00 | 5.53 | 0.00 |
| Policy: inspect everything | — | 1.00 | 1.00 | 0.94 | 0.20 (random) |
| SPC Hotelling T² | 0.060 | 0.08 | 0.11 | 5.21 | 0.19 |
| Logistic L1 (balanced) | 0.085 | 0.42 | 0.34 | 3.52 | 0.19 |
| XGBoost (cost-sensitive) | 0.072 | 0.38 | 0.37 | 3.75 | 0.27 |

Test-period fail prevalence is 5.5%, so a random ranker scores PR-AUC ≈ 0.055.

## The honest headline: drift dominates

The models' edge over random is modest — **and the drift analysis says
exactly why**. Two independent drifts are visible over the 3-month span:

- **Label drift (the yield ramp).** Weekly fail rate falls from ~23% in late
  July to ~1–5% by mid-October (right panel of the EDA figure). This is a
  process being brought under control — exactly the ramp a new product line
  goes through. Train fail rate is 8.7%, test is 5.5%: the model is
  calibrated to a factory that no longer exists by the time it is scored.
- **Feature drift.** In all three test segments, 55–66% of sensors exceed
  PSI 0.25 (the "action" band) against the training window, and the
  retraining trigger fires in every one (`outputs/drift_segments.csv`).

Most published SECOM scores use random splits (future leaks into train) and
SMOTE applied outside CV. Under an honest temporal split the problem is much
harder — the gap between the two *is* the leakage.

The obvious next move is a monitor-and-retrain loop, and this sub-project
originally claimed one would dominate any single model choice. That claim is
now tested below, and it did not survive.

## Does retraining actually help? Measured, not assumed

[rolling_retrain.py](rolling_retrain.py) simulates deployment: train on the
first 600 wafers, then walk forward through 8 evaluation windows of ~120
wafers, comparing four policies at identical windows. Every retrain refits
the column selection, imputation medians, scaler, model and decision
threshold — nothing at window *w* may touch data from *w* onward.

![rolling retraining](figures/rolling_retrain.png)

| policy | PR-AUC (pooled) | capture@20% | retrains | failures in training block | vs frozen |
|---|---|---|---|---|---|
| **frozen** (train once, never again) | **0.093** | 0.346 | 0 | 63 of 600 | — |
| triggered (retrain on all history when PSI fires) | 0.088 | 0.337 | 7 | 79 of 1023 | −4.6% |
| expanding (retrain on all history every window) | 0.088 | 0.337 | 8 | 79 of 1023 | −4.6% |
| sliding (retrain on the most recent 600) | 0.054 | 0.224 | 8 | 33 of 600 | −41.3% |

**No retraining policy beats leaving the model frozen.** And the −41% on the
sliding window is *not* a finding — it is an artefact of pooling. Window 2
alone accounts for **75%** of that gap and contains **5 failures**. Compared
window by window with seeds averaged, sliding is 3–4 against frozen with
**Wilcoxon p = 0.47**; expanding and triggered are 2–5 with **p = 0.30**.
Nothing here is significant (`outputs/rolling_retrain_paired_test.csv`).

The honest conclusion is that **SECOM cannot answer the retraining question**.
The deployment period holds 41 failures spread across 8 windows; that is not
enough resolution to separate four policies. Reporting the pooled −41% as
"retraining hurts" would have been exactly the mistake this repo keeps
catching elsewhere.

Two things the experiment *does* establish:

- **The PSI trigger fires in 7 of 8 windows.** At a 10% action-band
  threshold the drift is so pervasive that "retrain when drift is detected"
  is operationally identical to "retrain every time" — it saves one retrain
  out of eight. A drift trigger buys no economy on this process.
- **The policies differ enormously in how many failures they get to learn
  from** — 33 (sliding) vs 63 (frozen) vs 79 (expanding). That is a
  plausible mechanism for the trend, and it suggests that under a rare
  positive class you should *grow* the training window rather than slide it.
  It is a hypothesis, not a result: the paired test cannot confirm it here.

**What would answer the question:** more failures per window. Either a longer
deployment record or a process with a higher fail rate. The experiment is
written to be re-pointed at either.

## Decision guidance (explainability → actionability)

- With FN:FP = 100:1 at 6% prevalence, "inspect everything" is the cost
  floor — so the real constraint is **inspection capacity**, reported as
  capture@20%: fails caught if only the riskiest 20% of wafers can be
  re-inspected (XGBoost: 27% vs 20% random; modest, for the drift reasons
  above).
- SPC T² catches only 8% of fails at 11% false alarms: the fails are not
  global multivariate outliers, which justifies supervised ML over pure SPC.
- Threshold sits at the cost-curve minimum chosen on validation (dashed
  lines in `figures/cost_vs_threshold.png`), not at 0.5.

## Why these metrics

- **PR-AUC** not ROC-AUC: at 6% prevalence ROC-AUC is inflated by the easy
  negatives. **Accuracy is banned** — predicting "all pass" scores 94%.
- **Expected cost** turns the confusion matrix into money, making threshold
  choice a business decision.
- **capture@20%** answers the operator's actual question: "I can re-check
  N wafers per shift — how many fails does that catch?"

## Sensor correlation network (M4) — and why it changes nothing

[sensor_network.py](sensor_network.py) builds a correlation network over the
444 surviving sensors using the standard fMRI functional-connectivity recipe:
correlate every pair, keep the strongest 5% of edges (proportional
thresholding), rank nodes by degree centrality, call the top ones hubs. Fit
on the training window only, since the network is part of the model.

![sensor correlation network](figures/sensor_correlation_network.png)

**This is a data-driven correlation network, not a process flow graph.** The
sensors are anonymized; nothing here says which process step any of them
belongs to. The genuine process-flow story lives in [03_bosch](../03_bosch/).

The network is real — s103, s058, s059 and s062 sit at 76–83 connections
each, far above the rest. The useful question is whether hub-ness makes them
*better features*, tested against mutual-information top-k and, critically,
against **randomly chosen subsets of the same size**:

![feature selection comparison](figures/feature_selection_comparison.png)

| k | network hubs | mutual info top-k | random control (mean ± sd) |
|---|---|---|---|
| 10 | 0.053 | 0.045 | 0.069 ± 0.019 |
| 20 | 0.070 | 0.051 | 0.069 ± 0.024 |
| 30 | 0.053 | 0.054 | 0.068 ± 0.019 |
| 50 | 0.058 | 0.091 | 0.067 ± 0.016 |
| 80 | 0.057 | 0.064 | 0.094 ± 0.048 |
| 120 | 0.062 | 0.066 | 0.071 ± 0.013 |

(PR-AUC on the test period; all 444 features scores 0.074.)

**Neither principled method beats picking sensors at random.** At every k,
both sit inside ±1 sd of the random control, and nothing beats simply keeping
all 444 features. The k=50 mutual-information value of 0.091 looks like a win
until you notice the random control reaches 0.094 on its own at k=80.

Without the random control this section would have reported "network hub
selection beats mutual information at k=20" and been wrong. With ~26 positive
cases in the test window and the drift documented above, differences of this
size are noise. The honest conclusion is that on SECOM the network is a
description of the measurement system, not a feature-selection tool.
