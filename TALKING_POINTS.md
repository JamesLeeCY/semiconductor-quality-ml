# Interview talking points

Every number here is reproducible from the scripts in this repo. Where a
result is negative or weaker than hoped, it is stated as such — the reasoning
is the deliverable, not the score.

---

## The one-minute version

> I took three public manufacturing datasets that expose three different data
> structures — a static snapshot, an in-process time series, and a routing
> graph — and picked the method each structure calls for, rather than
> applying one technique three times. What came out of it was a single
> cross-cutting finding: **drift is not automatic. It is what happens to the
> part of the process you did not measure.**

Two of the three projects fail out-of-time; one does not. The difference is
whether the degradation axis was itself an input feature.

---

## Q: What is the single result you are proudest of?

The Bosch ablation, because it says the thing I built **did not work as a
predictor** and explains why.

Adding path and graph features raised MCC from 0.069 to 0.099 — a 43% gain,
and `path_risk` ranked first of 263 features by gain. It would have been easy
to stop there. But MCC depends on a threshold, so I also computed MCC at the
oracle threshold, the best either model could reach on test: model **without**
graph features wins (0.112 vs 0.102), and every threshold-free metric agrees
(PR-AUC 0.024 vs 0.018, capture@20% 0.287 vs 0.272).

Then I diagnosed it: a path family's historical fail rate does not carry
forward. Across 108 families with ≥200 products in both windows, train-vs-test
fail-rate correlation is Pearson 0.23, **Spearman 0.09 (p = 0.36, not
significant)**, while overall prevalence drifts 0.66% → 0.40%. The encoding
memorised a level, not a property.

Conclusion I'd defend: **the process graph is an attribution instrument, not
a feature generator.** Which is fine, because attribution is what the fab
actually wants.

---

## Q: Has your own analysis ever proven you wrong?

Yes, on this project's headline claim.

I built the SECOM sub-project around the argument that under drift, a
monitor-and-retrain loop matters more than model choice. Then I wrote the
experiment that tests it: a walk-forward deployment simulation comparing four
policies — frozen, expanding-window retrain, sliding-window retrain, and
retrain-only-when-PSI-fires — at identical evaluation windows, refitting
preprocessing, model and threshold on every retrain.

**No policy beat leaving the model frozen.**

The first pooled numbers looked dramatic in the other direction: sliding-window
retraining scored 41% worse. I nearly had a finding. Then I checked how
concentrated it was — **one 121-wafer window with 5 failures carried 75% of
that gap.** Paired window by window, sliding is 3–4 against frozen with
Wilcoxon p = 0.47; expanding and triggered are 2–5 with p = 0.30. Nothing is
significant.

So the reportable result is: **this dataset cannot answer the question.** 41
failures across 8 windows does not resolve four policies. I rewrote the
sub-project's conclusion rather than keeping the claim the experiment failed
to support.

Two things it *did* establish. The PSI trigger fires in 7 of 8 windows, so at
a 10% action threshold "retrain when drift is detected" is operationally the
same as "retrain always" — the trigger buys no economy here. And the policies
differ hugely in how many failures they train on (33 sliding / 63 frozen / 79
expanding), which is a plausible mechanism for the trend and an argument for
growing the window rather than sliding it — but I label it a hypothesis,
because the test can't confirm it.

## Q: Why not accuracy?

At SECOM's 6.6% fail rate, "all pass" scores 93%. At Bosch's 0.58%, it scores
99.4%. I report PR-AUC (threshold-free ranking), MCC (Bosch's official
metric), expected cost under an asymmetric cost matrix, and **decile capture** —
the fraction of failures caught if only the top X% of units can be inspected,
because inspection capacity is the real constraint on a fab floor.

## Q: Why temporal splits everywhere?

All three datasets carry timestamps and all three drift. A random split leaks
the future into training. SECOM demonstrates the cost concretely: weekly fail
rate falls from ~23% in July to 1–5% by October, so a randomly split model is
scored on a factory it was partly trained on.

I treat three things as leakage red lines: random splitting of timestamped
data, oversampling outside the CV loop, and any statistic — imputation
values, scalers, target encodings — fit on data the model shouldn't see.

## Q: How do you know your good result isn't leakage?

PHM CMP scores R² = 0.993, which should make anyone suspicious. Three checks:

1. **The test set is the official competition test set** (424 runs), not a
   holdout I drew myself.
2. **Group-aware split** — a wafer's stage A and stage B runs never straddle
   the internal validation boundary, asserted in code, not assumed.
3. **I report the deflated number too.** MRR is bimodal (clusters near 75 and
   150); separating clusters is easy and inflates R². Within the main cluster
   it is **R² = 0.897, MAE 1.93**. That is the number I quote.

---

## Per project

### L1 — SECOM (static snapshot): imbalanced classification under drift

| | |
|---|---|
| Data | 1,567 wafers × 590 sensors, 6.6% fail, 3 months of timestamps |
| SPC baseline | Hotelling T² on PCA scores: recall 0.08 at 11% false alarms |
| Best model | L1 logistic PR-AUC 0.085 (random = 0.055); XGBoost capture@20% 0.27 |
| Headline | Drift dominates: 55–66% of sensors exceed PSI 0.25 in every test segment; the retraining trigger fires in all three |
| Deployment sim | Four retraining policies, walk-forward: **none beats frozen**, and the dataset lacks the resolution to separate them (p = 0.30–0.47) |

**Talking point — why the SPC baseline matters.** A fab engineer's first
instinct is a control chart. T² catches 8% of failures at 11% false alarms,
so the failures are not global multivariate outliers. That is what justifies
supervised ML here, and I'd rather show the bar than assert it.

**Talking point — the negative result on feature selection.** I built the
sensor correlation network (5% edge density, degree centrality, hubs at
s103/s058/s059/s062) and tested hub-based selection against mutual-information
top-k **and against random subsets of the same size**. Neither principled
method beats random at any k; nothing beats keeping all 444 features. Without
the random control I would have reported a spurious win at k=20.

**Honest limitation:** the sensors are anonymized, so this is a correlation
network, not a process flow graph. The process-flow story is Bosch's.

### L2 — PHM 2016 CMP (in-process time series): virtual metrology

| | |
|---|---|
| Data | 1,981 runs, 672,744 trajectory rows, 19 process signals, real physical names |
| Task | Predict AVG_REMOVAL_RATE per (wafer, stage) — regression, official metric MSE |
| Result | XGBoost **MSE 6.24 / MAE 1.82 / R² 0.993** on the official 424-run test set (within main cluster: R² 0.897) |
| Two tracks | hand-crafted features 6.24 vs BiGRU 14.45 vs 1D-CNN 28.59, same split and metric |

**Talking point — I recovered a dataset everyone treats as lost.**
`phmsociety.org` now 404s its own download links, and the official test labels
ship as `?`. I pulled the trajectories from the Internet Archive and found the
withheld test labels published separately on Kaggle — 424 `(WAFER_ID, STAGE)`
keys matching the official test key set exactly. So the evaluation runs on the
real competition test set instead of a holdout I invented.

**Talking point — hand-crafted features beat learned ones, by 2.3×.** Under
one split and one metric: XGBoost on ~200 time/frequency descriptors scores
MSE 6.24; a bidirectional GRU on the raw trajectories scores 14.45; a 1D-CNN
scores 28.59. At ~1,600 training runs, compressing a trajectory into
physically-motivated descriptors beats asking a network to rediscover them.

**And the sharper version of that point:** the 1D-CNN has the **best
validation MSE of any model in the comparison (18.01) and the worst test MSE
of any non-baseline model (28.59)** — the ranking inverts. Its spread across
three seeds is 26.7–39.8, a 49% swing, against the GRU's 14.9–15.8. Had I
selected on validation and reported a single seed, I would have shipped the
worst model and called it the best. That is why both architectures are run
with three seeds and reported with their spread.

**Talking point — the tool-ageing hypothesis failed, and that is the finding.**
I expected error to grow as the polishing pad and dresser wear. Stratified by
polishing-table usage quartile, MSE goes 8.93 / 5.27 / 7.43 / **3.32** — the
most-worn quartile is the *most* accurate. Because consumable usage is an
input feature, the model learned the wear effect instead of decaying with it.
The retraining trigger for this process should therefore watch for operating
conditions outside the trained range, not accumulated hours.

### L3 — Bosch (routing graph): attribution, not just prediction

| | |
|---|---|
| Data | 1,183,687 products, 0.58% fail, 4.7 GB across ~2,100 sparse columns |
| Structure | Rebuilt from column names (`L3_S36_F3939`) + date ordering: **52 stations, 243 transitions, 7,927 production paths** |
| Attribution | **L3_S32 fails at 4.51% — 7.8× the overall rate** across 24,543 products; no other station exceeds 1.5× |
| Prediction | Graph features do not help (see the proudest-result answer above) |

**Talking point — how a table becomes a graph.** Nothing in the data says the
stations are connected. The column names encode line/station, the date columns
encode the order a product visited them, and those two together are the edge
list. A wafer fab's process flow has the same shape, so the method transfers
even though the parts are automotive.

**Talking point — routing itself is a risk factor.** Products routed
`L1_S24 → L3_S29`, skipping the L2 inspection stations, fail at 1.28% versus
0.67% on the otherwise identical route through L2_S26. That is a routing
policy question, not a model question.

**Talking point — the engineering.** 4.7 GB does not fit comfortably in
memory, so `prepare.py` reads in 100k-row chunks and collapses ~2,100 columns
to per-station aggregates first. Missing values are *routing information*
("never visited this station"), not gaps to impute, so they are preserved as
visit counts and left as NaN for XGBoost to split on natively.

**Deliberately excluded:** the well-known Bosch "magic features" (row-`Id`
ordering leaks the response). Public solutions reach MCC ≈ 0.4+ largely
through them. My numbers are what the process data actually supports.

---

## Q: What would you do differently with more time?

1. **SECOM**: the retraining simulation is under-powered, not inconclusive by
   nature. I would re-point it at a dataset with more failures per window —
   the code takes any timestamped frame — and add a prevalence-shift
   correction, since the model trains at 10.5% fail rate and is scored at
   4.2%.
2. **Bosch**: use raw per-feature measurements instead of per-station
   aggregates for the tabular baseline; the aggregation was a memory
   decision and it costs signal.
3. **PHM**: the hand-crafted features assume a normalised progress axis; for
   runs with unusual step structure, a phase-segmentation step before
   featurising would likely help more than a bigger model — and the sequence
   models' failure suggests the same, since a network given the raw axis had
   to learn that alignment itself from 1,600 examples.

## Q: Where does the fMRI background actually come in?

Two places, both concrete and neither oversold. The SECOM sensor network uses
the standard functional-connectivity pipeline — correlate all channel pairs,
proportionally threshold, rank by degree centrality, identify hubs. The Bosch
station graph uses degree and betweenness centrality to find process
bottlenecks. Same mathematics, different network. The transferable part is
knowing when a correlation structure is worth treating as a graph — and, as
SECOM shows, being willing to conclude that it is not.
