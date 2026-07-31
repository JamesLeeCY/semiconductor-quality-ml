# PHM 2016 CMP — Virtual Metrology (L2: in-process time series)

> **Status: blocked on data acquisition.** Pipeline not yet built (M3).

## Business problem (planned)

Chemical-mechanical planarization removes material from a wafer surface.
Measuring the actual material removal rate (MRR) is slow and expensive, so
only a fraction of wafers get measured. If the in-process sensor trajectory
can predict MRR, physical metrology steps can be skipped and bad polishing
caught during the run rather than after it. This is the one sub-project that
is 100% semiconductor **and** carries genuine in-process time series.

## Data acquisition status

The Kaggle dataset [`markshizhe/cmp-data-set`](https://www.kaggle.com/datasets/markshizhe/cmp-data-set)
was evaluated and **rejected as insufficient**:

- 5.6 KB, a single file `CMP-test-removalrate_V3.csv`
- 424 rows, 3 columns: `WAFER_ID`, `STAGE`, `AVG_REMOVAL_RATE`

That is only the held-out **test-set MRR ground truth**. It contains none of
the ~670k rows of 25-variable sensor trajectories, and no training data — so
there is nothing to engineer features from. A Kaggle-wide search for CMP /
PHM-2016 mirrors turned up no complete copy.

It is, however, worth keeping: the official challenge never published test
labels, so this file would let a future run score against the real
competition test set rather than a self-made holdout.

**To unblock:** obtain the official challenge archive from the
[PHM Society 2016 Data Challenge page](https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2016/phm-data-challenge-4/)
(registration may be required). The expected contents are `CMP-training-*.csv`
trajectory files plus a training removal-rate target file. Drop them in
`02_phm_cmp/data/` and M3 can proceed.

## Planned approach (unchanged from spec)

- Assemble trajectories by wafer id + stage; align to the MRR target.
- **Group-aware temporal split** — a wafer's many trajectory rows must never
  straddle train/test.
- Two tracks compared under one split and one metric: hand-crafted
  time/frequency-domain features + GBT, versus 1D-CNN / LSTM on raw
  trajectories. The interesting question is which wins at this sample size,
  not whether an LSTM can be run.
- Error stratified by stage A/B and by pad/dresser wear — the tool-ageing
  story that motivates a retraining trigger.
- Metric: MSE, to stay comparable with the competition.
