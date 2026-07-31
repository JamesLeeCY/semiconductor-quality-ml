"""SECOM end-to-end pipeline (sub-project A, L1 static snapshot).

Order of operations mirrors the spec:
EDA -> preprocessing (train-fit only) -> SPC baseline -> temporal split ->
models -> cost-based threshold -> drift monitoring.

Run:  python 01_secom/run_pipeline.py
Outputs figures to 01_secom/figures/ and tables to 01_secom/outputs/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import drift, metrics, spc, splits  # noqa: E402

DATA = Path(__file__).parent / "data"
FIGS = Path(__file__).parent / "figures"
OUT = Path(__file__).parent / "outputs"

# --- cost matrix (spec 1.2): an escaped bad wafer costs ~100x a needless
# re-inspection of a good one. Absolute units are arbitrary; the ratio is
# what shapes the operating threshold.
COST_FN = 100.0
COST_FP = 1.0

MISSING_DROP_THRESHOLD = 0.40   # drop sensors missing in >40% of wafers
NZV_DOMINANCE = 0.99            # drop sensors where one value covers >99%
FIXED_FPR = 0.01                # recall@1% FPR reporting point


def load() -> pd.DataFrame:
    X = pd.read_csv(DATA / "secom.data", sep=r"\s+", header=None)
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]
    # labels file: `-1 "19/07/2008 11:55:00"` — quoted datetime is one field
    labels = pd.read_csv(DATA / "secom_labels.data", sep=r"\s+", header=None,
                         names=["label", "datetime"], quotechar='"')
    df = X.copy()
    # UCI labels: -1 = pass, 1 = fail  ->  0/1 with 1 = fail
    df["y"] = (labels["label"] == 1).astype(int)
    df["timestamp"] = pd.to_datetime(labels["datetime"],
                                     format="%d/%m/%Y %H:%M:%S")
    assert df["timestamp"].notna().all(), "timestamp parsing failed"
    return df.sort_values("timestamp").reset_index(drop=True)


def eda(df: pd.DataFrame, sensor_cols: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    miss = df[sensor_cols].isna().mean()
    axes[0].hist(miss, bins=50, color="steelblue")
    axes[0].axvline(MISSING_DROP_THRESHOLD, color="crimson", ls="--",
                    label=f"drop threshold ({MISSING_DROP_THRESHOLD:.0%})")
    axes[0].set(xlabel="fraction missing per sensor", ylabel="# sensors",
                title="Missingness across 590 sensors")
    axes[0].legend()

    monthly = df.set_index("timestamp")["y"].resample("W")
    rate = monthly.mean()
    axes[1].plot(rate.index, rate.values, marker="o", ms=3, color="steelblue")
    axes[1].axhline(df["y"].mean(), color="gray", ls=":", label="overall fail rate")
    axes[1].set(xlabel="week", ylabel="fail rate", title="Fail rate over time (drift check)")
    axes[1].legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGS / "eda_missingness_and_fail_over_time.png", dpi=150)
    plt.close(fig)


def preprocess_fit(train: pd.DataFrame, sensor_cols: list[str]) -> dict:
    """Fit preprocessing decisions on TRAIN only (spec red line 1.4)."""
    miss = train[sensor_cols].isna().mean()
    keep = miss[miss <= MISSING_DROP_THRESHOLD].index
    # near-zero variance: most frequent value dominates
    dominance = train[keep].apply(
        lambda s: s.value_counts(normalize=True, dropna=True).iloc[0]
        if s.notna().any() else 1.0)
    keep = dominance[dominance < NZV_DOMINANCE].index.tolist()
    medians = train[keep].median()
    scaler = StandardScaler().fit(train[keep].fillna(medians))
    return {"cols": keep, "medians": medians, "scaler": scaler}


def preprocess_apply(df: pd.DataFrame, prep: dict) -> np.ndarray:
    X = df[prep["cols"]].fillna(prep["medians"])
    return prep["scaler"].transform(X)


def spc_baseline(X_tr: np.ndarray, y_tr: np.ndarray,
                 X_te: np.ndarray, y_te: np.ndarray) -> dict:
    """Hotelling T2 on PCA scores, fit on in-control (pass) training wafers."""
    pca = PCA(n_components=0.6, svd_solver="full").fit(X_tr[y_tr == 0])
    chart = spc.HotellingT2().fit(pca.transform(X_tr[y_tr == 0]))
    t2 = chart.score(pca.transform(X_te))
    ucl = chart.ucl(alpha=0.01)
    pred = (t2 > ucl).astype(int)
    rep = metrics.classification_report_at(y_te, t2 / t2.max(),  # scores for PR-AUC
                                           threshold=ucl / t2.max(),
                                           cost_fn=COST_FN, cost_fp=COST_FP)
    rep["model"] = f"SPC Hotelling T2 (PCA {pca.n_components_} comps, UCL alpha=0.01)"
    rep["threshold"] = float(ucl)
    rep["recall_at_1pct_fpr"] = metrics.recall_at_fpr(y_te, t2, FIXED_FPR)
    rep["capture_at_20pct"] = metrics.decile_capture(y_te, t2, 0.2)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t2, lw=0.8, color="steelblue", label="T² (test period)")
    ax.axhline(ucl, color="crimson", ls="--", label="UCL (α=0.01)")
    fail_idx = np.where(y_te == 1)[0]
    ax.scatter(fail_idx, t2[fail_idx], color="crimson", s=18, zorder=3,
               label="true fails")
    ax.set(xlabel="wafer (time order, test period)", ylabel="Hotelling T² (log scale)",
           yscale="log",
           title="SPC baseline: most true fails hide below the control limit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "spc_hotelling_t2.png", dpi=150)
    plt.close(fig)
    return rep


def evaluate_model(name: str, model, X_tr, y_tr, X_val, y_val, X_te, y_te) -> dict:
    """Fit on the early train window, choose the cost-minimising threshold on
    the later validation window (never on test), then refit on the full
    training period and report on test at that frozen threshold."""
    model.fit(X_tr, y_tr)
    val_score = model.predict_proba(X_val)[:, 1]
    thr, _ = metrics.best_threshold(y_val, val_score, COST_FN, COST_FP)
    # refit on fit+val so the final model sees the data closest to test
    model.fit(np.vstack([X_tr, X_val]), np.concatenate([y_tr, y_val]))
    te_score = model.predict_proba(X_te)[:, 1]
    rep = metrics.classification_report_at(y_te, te_score, thr, COST_FN, COST_FP)
    rep["model"] = name
    rep["recall_at_1pct_fpr"] = metrics.recall_at_fpr(y_te, te_score, FIXED_FPR)
    rep["capture_at_20pct"] = metrics.decile_capture(y_te, te_score, 0.2)
    rep["_test_scores"] = te_score
    return rep


def trivial_policies(y_te: np.ndarray) -> list[dict]:
    """Cost floor/ceiling every model must be judged against:
    'pass all' = do nothing; 'inspect all' = re-inspect every wafer.
    With FN:FP = 100:1 and ~6% fails, inspect-all is the rational floor —
    which is exactly why the real constraint is inspection *capacity*,
    reported as capture_at_20pct."""
    p = y_te.mean()
    return [
        {"model": "Policy: pass all (no inspection)",
         "recall": 0.0, "fpr": 0.0, "expected_cost": p * COST_FN,
         "capture_at_20pct": 0.0},
        {"model": "Policy: inspect every wafer",
         "recall": 1.0, "fpr": 1.0, "expected_cost": (1 - p) * COST_FP,
         "capture_at_20pct": 0.2},  # random 20% sample captures ~20%
    ]


def cost_curve_figure(y_te, model_scores: dict[str, np.ndarray],
                      chosen: dict[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, s), color in zip(model_scores.items(), ["steelblue", "darkorange"]):
        curve = metrics.cost_curve(y_te, s, COST_FN, COST_FP)
        ax.plot(curve["threshold"], curve["cost"], label=name, color=color)
        ax.axvline(chosen[name], color=color, ls="--", alpha=0.6)
    # naive 0.5 reference: what "default settings" would cost
    ax.axvline(0.5, color="gray", ls=":", label="naive 0.5 threshold")
    ax.set(xlabel="decision threshold", ylabel="expected cost per wafer",
           title=f"Threshold vs expected cost (FN:FP = {COST_FN:.0f}:{COST_FP:.0f})\n"
                 "dashed = threshold chosen on validation, evaluated here on test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "cost_vs_threshold.png", dpi=150)
    plt.close(fig)


def drift_analysis(train: pd.DataFrame, test: pd.DataFrame,
                   cols: list[str], n_segments: int = 3) -> pd.DataFrame:
    """PSI of each test segment vs train — the production monitoring story."""
    seg_size = len(test) // n_segments
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(n_segments):
        seg = test.iloc[i * seg_size:(i + 1) * seg_size if i < n_segments - 1 else len(test)]
        rep = drift.psi_report(train[cols], seg[cols])
        trig = drift.drift_trigger(rep)
        label = f"seg{i + 1}"
        rows.append({"segment": label,
                     "start": seg["timestamp"].min(), "end": seg["timestamp"].max(),
                     "median_psi": rep["psi"].median(),
                     "frac_action": trig["frac_action"],
                     "retrain_trigger": trig["retrain"],
                     "top_drifted": ", ".join(rep.head(3)["feature"])})
        ax.hist(rep["psi"].clip(upper=1.0), bins=40, alpha=0.5, label=label)
    ax.axvline(drift.PSI_WARN, color="orange", ls="--", label="PSI 0.10 (warn)")
    ax.axvline(drift.PSI_ACT, color="crimson", ls="--", label="PSI 0.25 (action)")
    ax.set(xlabel="PSI vs training window (clipped at 1.0 — the rightmost bar is "
                  "'far beyond any action threshold')", ylabel="# sensors",
           title="Feature drift by test segment (PSI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "drift_psi_segments.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    FIGS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    df = load()
    sensor_cols = [c for c in df.columns if c.startswith("s")]
    print(f"loaded {df.shape[0]} wafers x {len(sensor_cols)} sensors, "
          f"fail rate {df['y'].mean():.3%}, "
          f"span {df['timestamp'].min():%Y-%m-%d} -> {df['timestamp'].max():%Y-%m-%d}")

    eda(df, sensor_cols)

    # temporal split 70/30 (df already time-sorted)
    tr_idx, te_idx = splits.temporal_split(df, "timestamp", train_frac=0.7)
    train, test = df.loc[tr_idx], df.loc[te_idx]
    # last 30% of TRAIN reserved as validation for threshold selection
    v_idx, _ = splits.temporal_split(train, "timestamp", train_frac=0.7)
    fit, val = train.loc[v_idx], train.drop(v_idx)
    print(f"split: fit {len(fit)} / val {len(val)} / test {len(test)} "
          f"(fail rates {fit['y'].mean():.2%} / {val['y'].mean():.2%} / {test['y'].mean():.2%})")

    prep = preprocess_fit(fit, sensor_cols)
    print(f"preprocessing kept {len(prep['cols'])} of {len(sensor_cols)} sensors")
    X_fit, X_val, X_te = (preprocess_apply(d, prep) for d in (fit, val, test))
    y_fit, y_val, y_te = fit["y"].to_numpy(), val["y"].to_numpy(), test["y"].to_numpy()

    results = trivial_policies(y_te)
    results.append(spc_baseline(X_fit, y_fit, X_te, y_te))

    spw = (y_fit == 0).sum() / max(1, (y_fit == 1).sum())
    models = {
        "Logistic L1 (class_weight=balanced)": LogisticRegression(
            penalty="l1", solver="liblinear", C=0.05,
            class_weight="balanced", max_iter=2000),
        "XGBoost (scale_pos_weight)": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.5,
            scale_pos_weight=spw, eval_metric="aucpr",
            reg_lambda=2.0, random_state=42),
    }
    scores, chosen = {}, {}
    for name, mdl in models.items():
        rep = evaluate_model(name, mdl, X_fit, y_fit, X_val, y_val, X_te, y_te)
        scores[name] = rep.pop("_test_scores")
        chosen[name] = rep["threshold"]
        results.append(rep)

    cost_curve_figure(y_te, scores, chosen)

    table = pd.DataFrame(results).set_index("model")
    front = ["pr_auc", "recall", "fpr", "expected_cost", "capture_at_20pct",
             "f2", "mcc", "recall_at_1pct_fpr", "threshold",
             "tp", "fp", "fn", "tn"]
    table = table[[c for c in front if c in table.columns]]
    table.to_csv(OUT / "model_comparison.csv")
    print("\n=== SPC vs ML on test period ===")
    print(table.round(4).to_string())

    drift_table = drift_analysis(train, test, prep["cols"])
    drift_table.to_csv(OUT / "drift_segments.csv", index=False)
    print("\n=== drift monitoring (test segments vs train) ===")
    print(drift_table.to_string(index=False))


if __name__ == "__main__":
    main()
