# Semiconductor Quality ML — Structure-Driven Method Selection

Three public manufacturing datasets, three data structures, three deliberately
different strategies. The claim this portfolio makes: **method choice should
follow data structure**, not fashion.

| Layer | Dataset | Data structure | Strategy | Headline result |
|---|---|---|---|---|
| L1 static | [SECOM](01_secom/) | one wafer = one static snapshot | imbalanced classification + drift monitoring | drift dominates: fail rate falls 23%→2% over 3 months, retraining trigger fires in every test segment |
| L2 temporal | [PHM 2016 CMP](02_phm_cmp/) | one wafer = an in-process time trajectory | time-series virtual metrology (regression) | MSE 6.24 / MAE 1.82 on the **official competition test set** |
| L3 graph | [Bosch](03_bosch/) | one product = a path across stations | process flow graph analysis + GNN | station L3_S32 fails at **7.8× the overall rate**; graph helps attribution, not prediction |

## The finding that ties the three together

All three ask the same question in the end — *does what I learned still hold
next month?* — and they answer it differently, which is the actual thesis:

- **SECOM**: no. Both the labels and the features move. But a walk-forward
  deployment simulation shows **no retraining policy beats leaving the model
  frozen** — and says why: 41 failures across 8 windows cannot resolve four
  policies. Detecting drift is not the same as being able to fix it.
- **Bosch**: no, and seductively so. A path's historical fail rate ranks first
  by feature importance and still degrades out-of-time ranking (Spearman ρ =
  0.09 between train and test windows).
- **PHM CMP**: yes — because the degradation axis (consumable wear) is an
  *input feature*, so the model learned it instead of decaying with it.
  Error is lowest in the most-worn quartile.

Drift is not automatic. It is what happens to the part of the process you
did not measure.

## The second thread: six times the obvious reading was wrong

Including, at the bottom of the table, this repo's own headline claim.

Each sub-project has a place where the numbers said one thing and a single
extra diagnostic said another. Those diagnostics are the actual work.

| what looked true | the check | what was true |
|---|---|---|
| Graph features lift Bosch MCC 43% | MCC at the **oracle** threshold | Plain tabular ranks best; the gain was threshold luck. A GNN, added independently, agrees |
| Network-hub feature selection beats mutual information on SECOM | **Random subsets** of the same size | Neither beats random at any *k*; nothing beats keeping all 444 features |
| CMP virtual metrology reaches R² 0.993 | Fit **within the main MRR cluster** | R² 0.897 — the bimodal label distribution was inflating it |
| Model error grows as CMP tooling wears | Error **stratified by wear quartile** | It does not; the most-worn quartile is the most accurate |
| The 1D-CNN is the best CMP model (best validation MSE of all) | **Held-out test** + seed spread | Worst test MSE of any non-baseline model; 49% swing across seeds |
| Sliding-window retraining is 41% worse than frozen (pooled PR-AUC) | **Paired per-window Wilcoxon** | One window with 5 failures carries 75% of that gap; window-by-window it is 3–4, p = 0.47. Nothing is significant |
| Retraining under drift will recover performance — this repo's own original claim | **Walk-forward simulation of four policies** | It does not, measurably. The dataset cannot resolve the question, and saying so beats picking the flattering number |

## Reading order

**→ Start here: [jamesleecy.github.io/semiconductor-quality-ml](https://jamesleecy.github.io/semiconductor-quality-ml/)**

| | |
|---|---|
| [▶ 10-minute deck](https://jamesleecy.github.io/semiconductor-quality-ml/slides/interview_deck.html) | 12 slides; arrow keys to navigate, `P` to print |
| [📄 Full report](https://jamesleecy.github.io/semiconductor-quality-ml/reports/index.html) | all six write-ups, figures and tables in one page |
| [TALKING_POINTS.md](TALKING_POINTS.md) | interview index, every claim traced to a script |
| [產業技術報告](docs/產業技術報告.md) | technical report in Traditional Chinese for process/yield engineers and manufacturing DS teams — results, deployment considerations and limitations |
| [白話技術文件](docs/白話技術文件.md) | plain-language explainer in Traditional Chinese — everyday analogies, no prior ML knowledge assumed |

Those two HTML pages are served by GitHub Pages, so the links render as
pages rather than source. `python build_report.py` regenerates the report
from the READMEs, which stay the single source of truth.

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

## Status

| milestone | state |
|---|---|
| M0 shared modules + tests | done (20 tests) |
| M1 SECOM | done |
| M2 Bosch graph + attribution + ablation | done |
| M3 PHM CMP hand-crafted feature track | done |
| M4 sensor network · sequence models · GNN · SPC | done |
| M5 talking points · deck · HTML report | done |

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

Each sub-project downloads its own data (`*/download_data.py`) and is
reproducible end to end; see its README. Bosch needs a Kaggle API token.

## Data and licence

The code is MIT licensed. **No dataset files are included here.** SECOM (UCI),
PHM 2016 CMP (PHM Society) and Bosch Production Line Performance (Kaggle) are
fetched by the download scripts and remain under their original providers'
terms — including Kaggle's competition rules, which require accepting them
before the Bosch data can be downloaded.

*Method-transfer note: the network analyses (sensor correlation networks,
station-graph centrality) transfer directly from fMRI functional-connectivity
/ degree-centrality work — same math, different domain.*
