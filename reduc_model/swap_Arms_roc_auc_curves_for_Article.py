"""
Arm-swap Monte Carlo with cross-validation summaries and shaded ROC curves.

What this script does (all outputs go into a NEW timestamped folder under ./outputs_cv_bundle/):
  1) Load four CSV files:
       - arm_A_0d_60d.csv, arm_A_5d_60d.csv, arm_B_0d_60d.csv, arm_B_5d_60d.csv
     Outcome is taken from the LAST column of the 5d files unless OUTCOME_COL is set.
     The first 4 columns (age, gender, karn, corm) are keys/covariates.

  2) Compute aligned 0->5 day change-rates per biomarker.

  3) Train shrinkage-LDA with 5-fold stratified CV on each arm's Day-5 features.
     - Save per-fold metrics and OOF plots (ROC/PR/Calibration/Decision curves).
     - Compute and save per-fold metrics AND aggregated mean ± SD across folds.
     - Plot ROC curves with shaded mean ± SD bands for both:
         * Uncalibrated predictions
         * Isotonic-calibrated predictions (nested 5-fold on training fold)

  4) Arm-swap Monte Carlo (scenario analysis) with four variance models (R=300 draws),
     scored with the donor arm's UNCALIBRATED LDA (as per earlier design).
     - Also run swap summaries across CV-trained donor models and save mean±SD class-1 counts.
     - Plot bar charts with error bars (mean ± SD) for class-1 counts at fixed threshold 0.50.

  5) All outputs are written under OUT_DIR, a NEW timestamped folder.

Notes
-----
- Swapped-arm predictions are predictive scenario analyses, NOT causal effects.
- For shaded ROC, we interpolate fold ROC TPRs onto a common FPR grid and plot mean ± SD.
- If you need to change CV folds, R for Monte Carlo, or the threshold, edit the CONFIG section.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing import Dict, List, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_curve, precision_recall_curve, auc, average_precision_score,
    confusion_matrix, f1_score, roc_auc_score, brier_score_loss,
    precision_score, recall_score, accuracy_score
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.covariance import LedoitWolf

# ---------------------------- CONFIG ----------------------------
DATA_DIR = Path(".")  # where the arm_*.csv files live

# NEW: write everything into a fresh timestamped folder
RUN_STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path("./outputs_cv_bundle") / RUN_STAMP
OUT_DIR.mkdir(exist_ok=True, parents=True)

FILES = {
    "A0": DATA_DIR / "arm_A_0d_60d.csv",
    "A5": DATA_DIR / "arm_A_5d_60d.csv",
    "B0": DATA_DIR / "arm_B_0d_60d.csv",
    "B5": DATA_DIR / "arm_B_5d_60d.csv",
}

# Set the explicit outcome column name in the 5d files if known; else last column is used
OUTCOME_COL: str | None = None  # e.g., "Y_60"

KEY_COLS = ["age", "gender", "karn", "corm"]
BIOMARKERS = [
    "con2Abs","IFNg","IL10","IL2","IL6","TNFa",
    "CD3","CD4","CD56","CD8",
    "CPK","CRP","DD","Ferrit","LDH","WBC"
]

# Monte-Carlo & CV settings
MC_DRAWS = 300
N_SPLITS = 5
RANDOM_STATE = 42

# Fixed threshold for all swap summaries
FIXED_THRESHOLD = 0.50

# Threshold grid (for scans in plots/tables; swap summaries ignore these except for FIXED_THRESHOLD row)
THR_GRID = np.linspace(0.0, 1.0, 1001)

# Matplotlib hi-res defaults for publication-friendly outputs
plt.rcParams.update({
    "figure.dpi": 180,
    "savefig.dpi": 300,
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none"
})

# ------------------------- IO & OUTCOME -------------------------
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def map_outcome_to_binary(df5: pd.DataFrame, outcome_col: str | None = None) -> pd.Series:
    if outcome_col is None:
        outcome_col = df5.columns[-1]
    s = pd.to_numeric(df5[outcome_col], errors="coerce").fillna(0).astype(int)
    return (s != 0).astype(int)

# ----------------------- RATES: ALIGNMENT -----------------------
def add_within_key_index(df: pd.DataFrame, key_cols=KEY_COLS, name="row_in_group") -> pd.DataFrame:
    out = df.copy()
    out[name] = df.groupby(key_cols, sort=False).cumcount()
    return out

def prep_aligned_rates(df0: pd.DataFrame, df5: pd.DataFrame,
                       key_cols=KEY_COLS, biomarkers=BIOMARKERS) -> pd.DataFrame:
    assert list(df0.columns[:4]) == list(df5.columns[:4]), \
        "First four columns must match across 0d and 5d files."
    df0_i = add_within_key_index(df0, key_cols)
    df5_i = add_within_key_index(df5, key_cols)
    base0 = df0_i[key_cols + ["row_in_group"] + biomarkers].copy()
    base5 = df5_i[key_cols + ["row_in_group"] + biomarkers].copy()
    merged = base0.merge(base5, on=key_cols + ["row_in_group"], suffixes=("_0d","_5d"))
    out = merged[key_cols + ["row_in_group"]].copy()
    for c in biomarkers:
        v0 = pd.to_numeric(merged[f"{c}_0d"], errors="coerce").astype(float)
        v5 = pd.to_numeric(merged[f"{c}_5d"], errors="coerce").astype(float)
        delta = v5 - v0
        out[f"{c}__0d"] = v0
        out[f"{c}__5d"] = v5
        out[f"{c}__delta_5d"] = delta
        out[f"{c}__rate_per_day"] = delta / 5.0
        with np.errstate(divide="ignore", invalid="ignore"):
            pct5 = delta / v0.replace(0, np.nan)
        out[f"{c}__pct_change_5d"] = pct5
        out[f"{c}__pct_per_day"] = pct5 / 5.0
    return out

# ----------------------- LDA & PREPROCESS -----------------------
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num_pipe, num_cols),
                             ("cat", cat_pipe, cat_cols)],
                            sparse_threshold=0)
    return pre

def fit_lda_pipeline(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    pre = build_preprocessor(X)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    pipe = Pipeline([("pre", pre), ("clf", lda)])
    pipe.fit(X, y)
    return pipe

# ----------------------- CV EVALUATION --------------------------
def _fold_metrics(y_true, y_prob):
    """Compute standard metrics from probabilities."""
    tn, fp, fn, tp = confusion_matrix(y_true, (y_prob >= 0.5).astype(int), labels=[0,1]).ravel()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    return {
        "roc_auc": auc(fpr, tpr),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec,
    }

def _interpolate_curves(fprs: List[np.ndarray], tprs: List[np.ndarray], grid: np.ndarray):
    """Interpolate each fold's TPR at standardized FPR grid."""
    interped = []
    for fpr, tpr in zip(fprs, tprs):
        # ensure fpr starts at 0
        fpr = np.concatenate([[0.0], fpr, [1.0]])
        tpr = np.concatenate([[0.0], tpr, [1.0]])
        interped.append(np.interp(grid, fpr, tpr))
    A = np.vstack(interped)  # (n_folds, len(grid))
    return A.mean(axis=0), A.std(axis=0), A

def evaluate_cv_with_shaded_roc(X: pd.DataFrame, y: pd.Series,
                                arm_name: str,
                                out_dir: Path,
                                calibrate_isotonic: bool = True,
                                n_splits: int = N_SPLITS,
                                seed: int = RANDOM_STATE):
    """Train 5-fold CV, compute per-fold metrics, OOF predictions, and shaded ROC plots."""
    out_dir.mkdir(exist_ok=True, parents=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    pre = build_preprocessor(X)
    base_clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    pipe = Pipeline([("pre", pre), ("clf", base_clf)])

    # Storage
    oof_probs_uncal = np.zeros(len(y))
    oof_probs_cal = np.zeros(len(y)) if calibrate_isotonic else None
    oof_labels = np.zeros(len(y), dtype=int)

    fold_rows_uncal, fold_rows_cal = [], []
    fold_fprs_uncal, fold_tprs_uncal = [], []
    fold_fprs_cal, fold_tprs_cal = [], []

    for k, (tr, va) in enumerate(skf.split(X, y), start=1):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]

        # Uncalibrated
        pipe.fit(X_tr, y_tr)
        p_va = pipe.predict_proba(X_va)[:, 1]
        oof_probs_uncal[va] = p_va
        oof_labels[va] = y_va
        m_uncal = _fold_metrics(y_va, p_va)
        fold_rows_uncal.append({"fold": k, **{k2:v for k2,v in m_uncal.items() if k2 in ("roc_auc","pr_auc","brier")}})
        fold_fprs_uncal.append(m_uncal["fpr"]); fold_tprs_uncal.append(m_uncal["tpr"])

        # Isotonic-calibrated (nested CV inside the training fold)
        if calibrate_isotonic:
            calib = CalibratedClassifierCV(pipe, method="isotonic", cv=5)
            calib.fit(X_tr, y_tr)
            p_va_cal = calib.predict_proba(X_va)[:, 1]
            oof_probs_cal[va] = p_va_cal
            m_cal = _fold_metrics(y_va, p_va_cal)
            fold_rows_cal.append({"fold": k, **{k2:v for k2,v in m_cal.items() if k2 in ("roc_auc","pr_auc","brier")}})
            fold_fprs_cal.append(m_cal["fpr"]); fold_tprs_cal.append(m_cal["tpr"])

    # Save per-fold metrics
    df_uncal = pd.DataFrame(fold_rows_uncal)
    df_uncal.to_csv(out_dir / f"{arm_name}__CV_per_fold_metrics__uncalibrated.csv", index=False)
    if calibrate_isotonic:
        df_cal = pd.DataFrame(fold_rows_cal)
        df_cal.to_csv(out_dir / f"{arm_name}__CV_per_fold_metrics__isotonic.csv", index=False)

    # Aggregate mean±SD across folds
    def agg_mean_sd(df: pd.DataFrame, label: str):
        if df.empty: 
            return
        row = {
            "metric": ["roc_auc","pr_auc","brier"],
            "mean": [df["roc_auc"].mean(), df["pr_auc"].mean(), df["brier"].mean()],
            "sd":   [df["roc_auc"].std(ddof=1), df["pr_auc"].std(ddof=1), df["brier"].std(ddof=1)],
        }
        pd.DataFrame(row).to_csv(out_dir / f"{arm_name}__CV_metrics_mean_sd__{label}.csv", index=False)

    agg_mean_sd(df_uncal, "uncalibrated")
    if calibrate_isotonic:
        agg_mean_sd(df_cal, "isotonic")

    # Shaded ROC plots using a common FPR grid
    fpr_grid = np.linspace(0, 1, 201)

    mean_tpr_uncal, sd_tpr_uncal, _ = _interpolate_curves(fold_fprs_uncal, fold_tprs_uncal, fpr_grid)
    plt.figure()
    plt.plot(fpr_grid, mean_tpr_uncal, label=f"Mean ROC (AUC={df_uncal['roc_auc'].mean():.3f}±{df_uncal['roc_auc'].std(ddof=1):.3f})")
    plt.fill_between(fpr_grid,
                     np.maximum(0, mean_tpr_uncal - sd_tpr_uncal),
                     np.minimum(1, mean_tpr_uncal + sd_tpr_uncal),
                     alpha=0.2, label="±1 SD")
    plt.plot([0,1],[0,1], "--", lw=1)
    plt.title(f"{arm_name} — CV ROC (Uncalibrated)")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__ROC_CV_shaded__uncalibrated.png"); plt.close()

    if calibrate_isotonic and len(fold_fprs_cal) == N_SPLITS:
        mean_tpr_cal, sd_tpr_cal, _ = _interpolate_curves(fold_fprs_cal, fold_tprs_cal, fpr_grid)
        plt.figure()
        plt.plot(fpr_grid, mean_tpr_cal, label=f"Mean ROC (AUC={df_cal['roc_auc'].mean():.3f}±{df_cal['roc_auc'].std(ddof=1):.3f})")
        plt.fill_between(fpr_grid,
                         np.maximum(0, mean_tpr_cal - sd_tpr_cal),
                         np.minimum(1, mean_tpr_cal + sd_tpr_cal),
                         alpha=0.2, label="±1 SD")
        plt.plot([0,1],[0,1], "--", lw=1)
        plt.title(f"{arm_name} — CV ROC (Isotonic-calibrated)")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.legend(); plt.tight_layout()
        plt.savefig(out_dir / f"{arm_name}__ROC_CV_shaded__isotonic.png"); plt.close()

    # OOF plots (uncalibrated v calibrated) built from OOF predictions
    def metrics_from_probs(y_true, p):
        fpr, tpr, _ = roc_curve(y_true, p)
        prec, rec, _ = precision_recall_curve(y_true, p)
        return {
            "roc_auc": auc(fpr, tpr),
            "pr_auc": average_precision_score(y_true, p),
            "brier": brier_score_loss(y_true, p),
            "fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec
        }

    m_uncal = metrics_from_probs(oof_labels, oof_probs_uncal)
    m_cal = metrics_from_probs(oof_labels, oof_probs_cal) if calibrate_isotonic else None

    # ROC (OOF)
    plt.figure()
    plt.plot(m_uncal["fpr"], m_uncal["tpr"], label=f"Uncal (AUC={m_uncal['roc_auc']:.3f})")
    if m_cal is not None: plt.plot(m_cal["fpr"], m_cal["tpr"], label=f"Isotonic (AUC={m_cal['roc_auc']:.3f})")
    plt.plot([0,1],[0,1], "--", lw=1)
    plt.title(f"{arm_name} — ROC (OOF)"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__ROC_OOF.png"); plt.close()

    # PR (OOF)
    plt.figure()
    plt.plot(m_uncal["rec"], m_uncal["prec"], label=f"Uncal (AUPRC={m_uncal['pr_auc']:.3f})")
    if m_cal is not None: plt.plot(m_cal["rec"], m_cal["prec"], label=f"Isotonic (AUPRC={m_cal['pr_auc']:.3f})")
    plt.title(f"{arm_name} — Precision-Recall (OOF)"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__PR_OOF.png"); plt.close()

    # Calibration (OOF)
    plt.figure()
    frac_pos, mean_pred = calibration_curve(oof_labels, oof_probs_uncal, n_bins=4, strategy="quantile")
    plt.plot(mean_pred, frac_pos, "o-", label="Uncalibrated")
    if m_cal is not None:
        frac_pos_c, mean_pred_c = calibration_curve(oof_labels, oof_probs_cal, n_bins=4, strategy="quantile")
        plt.plot(mean_pred_c, frac_pos_c, "o-", label="Isotonic-calibrated")
    plt.plot([0,1],[0,1], "--", lw=1)
    plt.title(f"{arm_name} — Calibration (OOF)"); plt.xlabel("Mean predicted p"); plt.ylabel("Fraction positive")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__Calibration_OOF.png"); plt.close()

    # Decision curve (OOF, uncalibrated)
    def decision_curve(y_true, p, thresholds=np.linspace(0.01, 0.99, 99)):
        N = len(y_true)
        nb = []
        for pt in thresholds:
            y_pred = (p >= pt).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
            w = pt/(1-pt)
            nb.append((tp/N) - (fp/N)*w)
        prev = np.mean(y_true)
        nb_all = [(prev - (1-prev)*(pt/(1-pt))) for pt in thresholds]
        nb_none = [0.0]*len(thresholds)
        return thresholds, np.array(nb), np.array(nb_all), np.array(nb_none)

    thr_grid_dc, nb_uncal, nb_all, nb_none = decision_curve(oof_labels, oof_probs_uncal)
    plt.figure()
    plt.plot(thr_grid_dc, nb_uncal, label="Model (uncalibrated)")
    plt.plot(thr_grid_dc, nb_all, label="Treat-all")
    plt.plot(thr_grid_dc, nb_none, label="Treat-none")
    # after plt.plot(...) lines
    plt.ylim(0, 1)           # Y axis from 0 to 1
    plt.yticks(np.linspace(0, 1, 6))  # optional: tidy ticks at 0,0.2,...,1

    plt.title(f"{arm_name} — Decision Curve (OOF)")
    plt.xlabel("Probability threshold"); plt.ylabel("Net benefit")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__DecisionCurve_OOF.png"); plt.close()

    return {
        "oof_probs_uncal": oof_probs_uncal,
        "oof_probs_cal": oof_probs_cal,
        "oof_labels": oof_labels,
    }

# ----------------------- MONTE CARLO SWAP -----------------------
def donor_stats(rate_df: pd.DataFrame, biomarker_suffix="__rate_per_day", biomarkers=BIOMARKERS):
    cols = [f"{c}{biomarker_suffix}" for c in biomarkers if f"{c}{biomarker_suffix}" in rate_df.columns]
    M = rate_df[cols].astype(float).values
    mu = np.nanmean(M, axis=0); sig = np.nanstd(M, axis=0, ddof=1)
    M_filled = np.where(np.isnan(M), np.tile(mu, (M.shape[0],1)), M)
    try:
        cov = LedoitWolf().fit(M_filled).covariance_
    except Exception:
        cov = np.diag(np.maximum(sig, 1e-6)**2)
    return {"cols": cols, "mu": mu, "sig": sig, "matrix": M_filled, "cov": cov}

def mc_apply_rates(baseline_df0: pd.DataFrame, donor_rate_df: pd.DataFrame,
                   model="add_iid_boot", R=MC_DRAWS, rng=None,
                   biomarkers=BIOMARKERS):
    rng = np.random.default_rng(RANDOM_STATE) if rng is None else rng
    base = baseline_df0[KEY_COLS + biomarkers].copy()
    N = base.shape[0]
    add = donor_stats(donor_rate_df, "__rate_per_day", biomarkers)
    pct = donor_stats(donor_rate_df, "__pct_per_day", biomarkers)

    cols = biomarkers
    all_samples = np.zeros((R, N, len(cols)))

    for r in range(R):
        if model == "add_iid_boot":
            idx = rng.integers(0, add["matrix"].shape[0], size=(N, len(cols)))
            sampled_rates = add["matrix"][idx, np.arange(len(cols))]
            sim = base[cols].values + 5.0 * sampled_rates
        elif model == "add_iid_norm":
            mu, sig = add["mu"], add["sig"]
            q1 = np.nanpercentile(add["matrix"], 1, axis=0)
            q99 = np.nanpercentile(add["matrix"], 99, axis=0)
            sampled_rates = rng.normal(mu, sig, size=(N, len(cols)))
            sampled_rates = np.clip(sampled_rates, q1, q99)
            sim = base[cols].values + 5.0 * sampled_rates
        elif model == "add_mvn":
            mu, cov = add["mu"], add["cov"]
            sampled_rates = rng.multivariate_normal(mu, cov, size=N)
            sim = base[cols].values + 5.0 * sampled_rates
        elif model == "mult_iid_boot":
            idx = rng.integers(0, pct["matrix"].shape[0], size=(N, len(cols)))
            pct_day = pct["matrix"][idx, np.arange(len(cols))]
            sim = base[cols].values * (1.0 + 5.0 * pct_day)
        else:
            raise ValueError("Unknown model")

        sim = np.clip(sim, a_min=0, a_max=None)
        all_samples[r, :, :] = sim

    mean = all_samples.mean(axis=0)
    std = all_samples.std(axis=0, ddof=1)
    q025 = np.quantile(all_samples, 0.025, axis=0)
    q975 = np.quantile(all_samples, 0.975, axis=0)
    return base[KEY_COLS].reset_index(drop=True), {
        "mean": pd.DataFrame(mean, columns=cols),
        "std": pd.DataFrame(std, columns=cols),
        "q025": pd.DataFrame(q025, columns=cols),
        "q975": pd.DataFrame(q975, columns=cols),
        "all": all_samples
    }

def score_simulated(lda_pipe: Pipeline, keys_df: pd.DataFrame, sim_summary: dict,
                    biomarkers=BIOMARKERS):
    all_samples = sim_summary["all"]  # R x N x B
    R, N, B = all_samples.shape
    probs = np.zeros((R, N))
    for r in range(R):
        df_r = pd.concat([keys_df.reset_index(drop=True),
                          pd.DataFrame(all_samples[r], columns=biomarkers)], axis=1)
        p = lda_pipe.predict_proba(df_r)[:, 1]
        probs[r, :] = p
    p_mean = probs.mean(axis=0)
    p_q025 = np.quantile(probs, 0.025, axis=0)
    p_q975 = np.quantile(probs, 0.975, axis=0)
    return probs, p_mean, p_q025, p_q975

def run_swap(baseline_df0, donor_rates_df, lda_pipe, label_prefix: str,
             out_dir: Path, biomarkers=BIOMARKERS,
             R=MC_DRAWS, rng_seed=RANDOM_STATE):
    out_dir.mkdir(exist_ok=True, parents=True)
    models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]
    rows = []
    thr_fixed = float(FIXED_THRESHOLD)
    rng = np.random.default_rng(rng_seed)

    for m in models:
        keys_df, sim = mc_apply_rates(baseline_df0, donor_rates_df, model=m, R=R,
                                      rng=rng, biomarkers=biomarkers)
        probs, p_mean, p_q025, p_q975 = score_simulated(lda_pipe, keys_df, sim, biomarkers)
        df_summary = pd.concat([keys_df, pd.DataFrame({"p_mean": p_mean, "p_q025": p_q025, "p_q975": p_q975})], axis=1)
        df_summary.to_csv(out_dir / f"{label_prefix}__{m}__patient_probs.csv", index=False)
        np.save(out_dir / f"{label_prefix}__{m}__probs.npy", probs)

        # Counts at fixed 0.5 from mean-of-draws AND expected across draws
        calls_pmean = (p_mean >= thr_fixed).astype(int)
        counts_draws = (probs >= thr_fixed).sum(axis=1)  # per-draw positives

        rows.append({
            "swap": label_prefix, "model": m, "threshold": "Fixed0.5",
            "thr_value": thr_fixed, "N": len(calls_pmean),
            "n_pred_pos_from_pmean": int(calls_pmean.sum()),
            "pred_pos_rate_from_pmean": float(calls_pmean.mean()),
            "expected_pos": float(np.mean(counts_draws)),
            "expected_pos_rate": float(np.mean(counts_draws) / len(calls_pmean)),
            "pos_median": float(np.median(counts_draws)),
            "pos_low95": float(np.quantile(counts_draws, 0.025)),
            "pos_high95": float(np.quantile(counts_draws, 0.975))
        })

        # Optional histogram
        plt.figure()
        plt.hist(p_mean, bins=20)
        plt.title(f"{label_prefix} — {m} — mean predicted probabilities")
        plt.xlabel("Mean predicted probability"); plt.ylabel("Patient count")
        plt.tight_layout()
        plt.savefig(out_dir / f"{label_prefix}__{m}__pmean_hist.png"); plt.close()

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"{label_prefix}__summary_counts.csv", index=False)
    return out

# --------- CV donor models for swap summaries (mean±SD & error bars) ----------
def fit_kfold_models(X: pd.DataFrame, y: pd.Series, n_splits: int = N_SPLITS, seed: int = RANDOM_STATE):
    """Return a list of shrinkage-LDA pipelines fitted on each CV training split."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = []
    for tr, _ in skf.split(X, y):
        mdl = fit_lda_pipeline(X.iloc[tr], y.iloc[tr])
        models.append(mdl)
    return models

def run_swap_cv(baseline_df0: pd.DataFrame,
                donor_rate_df: pd.DataFrame,
                cv_models: list,                         # list of fitted pipelines
                label_prefix: str,
                out_dir: Path,
                biomarkers: list = BIOMARKERS,
                R: int = MC_DRAWS,
                rng_seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    For each variance model, score the same swap with each CV-trained donor model.
    Aggregate counts across CV models -> mean & SD (for error bars in plots).
    """
    out_dir.mkdir(exist_ok=True, parents=True)
    var_models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]
    rows = []
    thr_fixed = float(FIXED_THRESHOLD)
    rng = np.random.default_rng(rng_seed)

    # Precompute simulated biomarker draws once per variance model (same for all CV models)
    precomputed = {}
    for m in var_models:
        keys_df, sim_summary = mc_apply_rates(baseline_df0, donor_rate_df,
                                              model=m, R=R, rng=rng,
                                              biomarkers=biomarkers)
        precomputed[m] = (keys_df, sim_summary)

    for m in var_models:
        keys_df, sim_summary = precomputed[m]
        N = keys_df.shape[0]

        pos_from_pmean_list = []
        expected_pos_list = []

        for est in cv_models:
            probs, p_mean, _, _ = score_simulated(est, keys_df, sim_summary, biomarkers)
            # from mean-of-draws probabilities
            pos_from_pmean_list.append(int((p_mean >= thr_fixed).sum()))
            # expected positives across draws (per-draw counts averaged)
            expected_pos_list.append(float(np.mean((probs >= thr_fixed).sum(axis=1))))

        arr_pmean = np.array(pos_from_pmean_list, dtype=float)
        arr_exp   = np.array(expected_pos_list, dtype=float)

        rows.append({
            "swap": label_prefix, "model": m, "threshold": "Fixed0.5",
            "thr_value": thr_fixed, "N": int(N),
            "cv_mean_pos_from_pmean": float(arr_pmean.mean()),
            "cv_sd_pos_from_pmean": float(arr_pmean.std(ddof=1)) if arr_pmean.size > 1 else 0.0,
            "cv_mean_expected_pos": float(arr_exp.mean()),
            "cv_sd_expected_pos": float(arr_exp.std(ddof=1)) if arr_exp.size > 1 else 0.0
        })

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"{label_prefix}__summary_counts_cv.csv", index=False)
    return out

def _safe_filename(s: str) -> str:
    invalid = '<>:"/\\|?*'
    s = s.replace("<-", " to ")
    s = "".join("_" if ch in invalid or ord(ch) < 32 else ch for ch in s)
    return s.strip().replace(" ", "_")

def plot_counts_bar_cv(csv_path: Path, title_prefix: str, out_dir: Path):
    """Bar chart with ±SD error bars from *_summary_counts_cv.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    models = ["add_iid_boot","add_iid_norm","add_mvn","mult_iid_boot"]
    sub = df.set_index("model").reindex(models)

    # Prefer mean of pos_from_pmean with SD (closest to a point estimate); show error bars
    y = sub["cv_mean_pos_from_pmean"].astype(float).values
    yerr = sub["cv_sd_pos_from_pmean"].astype(float).values
    x = np.arange(len(models))

    plt.figure()
    plt.bar(x, y, yerr=yerr, capsize=5)
    plt.xticks(x, models, rotation=20, ha="right")
    plt.title(f"{title_prefix} — Fixed 0.50: mean class-1 (±SD across CV models)")
    plt.xlabel("Variance model"); plt.ylabel("Count")
    plt.tight_layout()
    fname = f"{_safe_filename(title_prefix)}__Fixed0.5__bar_cv.png"
    plt.savefig(out_dir / fname); plt.close()

# ------------------------------- MAIN -------------------------------
def main():
    print(f"Writing outputs to: {OUT_DIR.resolve()}")

    # Load data
    A0 = load_csv(FILES["A0"]); A5 = load_csv(FILES["A5"])
    B0 = load_csv(FILES["B0"]); B5 = load_csv(FILES["B5"])

    # Outcomes (5d files)
    ya = map_outcome_to_binary(A5, outcome_col=OUTCOME_COL)
    yb = map_outcome_to_binary(B5, outcome_col=OUTCOME_COL)

    # Training frames (keys + biomarkers only)
    # (If some biomarkers are missing, select the ones that exist.)
    def present(df): return [c for c in BIOMARKERS if c in df.columns]
    bioA = present(A5); bioB = present(B5)
    XA5 = A5[KEY_COLS + bioA].copy()
    XB5 = B5[KEY_COLS + bioB].copy()

    # Aligned rates (0d->5d) on full biomarker sets available per arm
    rates_A = prep_aligned_rates(A0, A5, KEY_COLS, bioA)
    rates_B = prep_aligned_rates(B0, B5, KEY_COLS, bioB)
    rates_dir = OUT_DIR / "rates"
    rates_dir.mkdir(exist_ok=True, parents=True)
    rates_A.to_csv(rates_dir / "arm_A_aligned_rates.csv", index=False)
    rates_B.to_csv(rates_dir / "arm_B_aligned_rates.csv", index=False)

    # === CV evaluation with shaded ROC ===
    cv_dir = OUT_DIR / "cv_eval"
    cv_dir.mkdir(exist_ok=True, parents=True)

    eval_A = evaluate_cv_with_shaded_roc(XA5, ya, arm_name="ArmA", out_dir=cv_dir, calibrate_isotonic=True)
    eval_B = evaluate_cv_with_shaded_roc(XB5, yb, arm_name="ArmB", out_dir=cv_dir, calibrate_isotonic=True)

    # === Fit final (uncalibrated) LDA pipelines for swap scoring ===
    lda_A = fit_lda_pipeline(XA5, ya)
    lda_B = fit_lda_pipeline(XB5, yb)

    # === Monte Carlo swap (donor yardstick) using full models ===
    swap_dir = OUT_DIR / "swaps_full_models"
    swap_dir.mkdir(exist_ok=True, parents=True)

    # Feature intersections for swap directions:
    # A ← B uses features present in A0 & B0 & B5 (scored by LDA_B)
    # B ← A uses features present in B0 & A0 & A5 (scored by LDA_A)
    bio_for_A_from_B = sorted(list(set(present(A0)) & set(present(B0)) & set(present(B5))))
    bio_for_B_from_A = sorted(list(set(present(B0)) & set(present(A0)) & set(present(A5))))

    if not bio_for_A_from_B or not bio_for_B_from_A:
        raise RuntimeError("No overlapping biomarkers for one or both swap directions.")

    # Restrict baseline and rate tables to matching features
    rates_B_for_A = prep_aligned_rates(B0, B5, KEY_COLS, bio_for_A_from_B)
    rates_A_for_B = prep_aligned_rates(A0, A5, KEY_COLS, bio_for_B_from_A)

    # Refit donor models on the exact feature sets they'll score (for consistency)
    lda_B_swap = fit_lda_pipeline(B5[KEY_COLS + bio_for_A_from_B], yb)
    lda_A_swap = fit_lda_pipeline(A5[KEY_COLS + bio_for_B_from_A], ya)

    swap_A_from_B = run_swap(
        baseline_df0=A0[KEY_COLS + bio_for_A_from_B],
        donor_rates_df=rates_B_for_A,
        lda_pipe=lda_B_swap,
        label_prefix="swap_A_from_B",
        out_dir=swap_dir / "A_from_B",
        biomarkers=bio_for_A_from_B,
        R=MC_DRAWS,
        rng_seed=RANDOM_STATE
    )

    swap_B_from_A = run_swap(
        baseline_df0=B0[KEY_COLS + bio_for_B_from_A],
        donor_rates_df=rates_A_for_B,
        lda_pipe=lda_A_swap,
        label_prefix="swap_B_from_A",
        out_dir=swap_dir / "B_from_A",
        biomarkers=bio_for_B_from_A,
        R=MC_DRAWS,
        rng_seed=RANDOM_STATE
    )

    # === CV donor-model means ± SD for swap summaries + error-bar plot ===
    swap_cv_dir = OUT_DIR / "swaps_cv"
    swap_cv_dir.mkdir(exist_ok=True, parents=True)

    # CV donor models trained on EXACT feature sets used in swaps
    cv_models_B = fit_kfold_models(B5[KEY_COLS + bio_for_A_from_B], yb, n_splits=N_SPLITS, seed=RANDOM_STATE)
    cv_models_A = fit_kfold_models(A5[KEY_COLS + bio_for_B_from_A], ya, n_splits=N_SPLITS, seed=RANDOM_STATE)

    # Run CV swap summaries (mean±SD across CV donor estimators)
    out_cv_A_from_B = run_swap_cv(
        baseline_df0=A0[KEY_COLS + bio_for_A_from_B],
        donor_rate_df=rates_B_for_A,
        cv_models=cv_models_B,
        label_prefix="swap_A_from_B",
        out_dir=swap_cv_dir / "A_from_B",
        biomarkers=bio_for_A_from_B,
        R=MC_DRAWS,
        rng_seed=RANDOM_STATE
    )

    out_cv_B_from_A = run_swap_cv(
        baseline_df0=B0[KEY_COLS + bio_for_B_from_A],
        donor_rate_df=rates_A_for_B,
        cv_models=cv_models_A,
        label_prefix="swap_B_from_A",
        out_dir=swap_cv_dir / "B_from_A",
        biomarkers=bio_for_B_from_A,
        R=MC_DRAWS,
        rng_seed=RANDOM_STATE
    )

    # Error-bar bar plots
    plot_counts_bar_cv(swap_cv_dir / "A_from_B" / "swap_A_from_B__summary_counts_cv.csv", "A ← B", swap_cv_dir / "A_from_B")
    plot_counts_bar_cv(swap_cv_dir / "B_from_A" / "swap_B_from_A__summary_counts_cv.csv", "B ← A", swap_cv_dir / "B_from_A")

    # Quick console summaries
    print("\n== CV metrics (means ± SD) saved in:", (cv_dir).resolve())
    print(" - ArmA__CV_metrics_mean_sd__uncalibrated.csv")
    print(" - ArmA__CV_metrics_mean_sd__isotonic.csv")
    print(" - ArmB__CV_metrics_mean_sd__uncalibrated.csv")
    print(" - ArmB__CV_metrics_mean_sd__isotonic.csv")

    print("\n== Swap summaries saved in:", (swap_dir).resolve())
    print(" - swap_A_from_B__summary_counts.csv (plus per-model files)")
    print(" - swap_B_from_A__summary_counts.csv (plus per-model files)")

    print("\n== CV swap summaries saved in:", (swap_cv_dir).resolve())
    print(" - swap_A_from_B__summary_counts_cv.csv (+ error-bar PNG)")
    print(" - swap_B_from_A__summary_counts_cv.csv (+ error-bar PNG)")

    print(f"\nAll outputs are under: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()

# Arm-swap Monte Carlo with cross-validation summaries and shaded ROC curves.
# All outputs will be written to a NEW timestamped folder under /mnt/data/outputs_cv_bundle/.

from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")

from pathlib import Path
import time, numpy as np, pandas as pd, matplotlib.pyplot as plt
from typing import List
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_curve, precision_recall_curve, auc, average_precision_score,
    confusion_matrix, brier_score_loss)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.covariance import LedoitWolf
import shutil

# ---------------------------- CONFIG ----------------------------
DATA_DIR = Path("D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/reduc_model")        # location of arm_*.csv files
RUN_STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path("D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/reduc_model/outputs_cv_bundle") / RUN_STAMP
OUT_DIR.mkdir(exist_ok=True, parents=True)

FILES = {
    "A0": DATA_DIR / "arm_A_0d_60d.csv",
    "A5": DATA_DIR / "arm_A_5d_60d.csv",
    "B0": DATA_DIR / "arm_B_0d_60d.csv",
    "B5": DATA_DIR / "arm_B_5d_60d.csv",
}

OUTCOME_COL: str | None = None  # default: last col of 5d files

KEY_COLS = ["age", "gender", "karn", "corm"]
BIOMARKERS = ["con2Abs","IFNg","IL10","IL2","IL6","TNFa","CD3","CD4","CD56","CD8","CPK","CRP","DD","Ferrit","LDH","WBC"]

MC_DRAWS = 300
N_SPLITS = 5
RANDOM_STATE = 42
FIXED_THRESHOLD = 0.50

plt.rcParams.update({
    "figure.dpi": 180, "savefig.dpi": 300, "font.size": 13,
    "axes.labelsize": 14, "axes.titlesize": 14,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"
})

# ------------------------- IO & OUTCOME -------------------------
def load_csv(path: Path) -> pd.DataFrame: return pd.read_csv(path)

def map_outcome_to_binary(df5: pd.DataFrame, outcome_col: str | None = None) -> pd.Series:
    if outcome_col is None: outcome_col = df5.columns[-1]
    s = pd.to_numeric(df5[outcome_col], errors="coerce").fillna(0).astype(int)
    return (s != 0).astype(int)

# ----------------------- RATES: ALIGNMENT -----------------------
def add_within_key_index(df: pd.DataFrame, key_cols=KEY_COLS, name="row_in_group") -> pd.DataFrame:
    out = df.copy(); out[name] = df.groupby(key_cols, sort=False).cumcount(); return out

def prep_aligned_rates(df0: pd.DataFrame, df5: pd.DataFrame, key_cols=KEY_COLS, biomarkers=BIOMARKERS) -> pd.DataFrame:
    assert list(df0.columns[:4]) == list(df5.columns[:4]), "First four columns must match across 0d and 5d files."
    df0_i = add_within_key_index(df0, key_cols); df5_i = add_within_key_index(df5, key_cols)
    base0 = df0_i[key_cols + ["row_in_group"] + biomarkers].copy()
    base5 = df5_i[key_cols + ["row_in_group"] + biomarkers].copy()
    merged = base0.merge(base5, on=key_cols + ["row_in_group"], suffixes=("_0d","_5d"))
    out = merged[key_cols + ["row_in_group"]].copy()
    for c in biomarkers:
        v0 = pd.to_numeric(merged[f"{c}_0d"], errors="coerce").astype(float)
        v5 = pd.to_numeric(merged[f"{c}_5d"], errors="coerce").astype(float)
        delta = v5 - v0
        out[f"{c}__0d"] = v0; out[f"{c}__5d"] = v5; out[f"{c}__delta_5d"] = delta
        out[f"{c}__rate_per_day"] = delta / 5.0
        with np.errstate(divide="ignore", invalid="ignore"):
            pct5 = delta / v0.replace(0, np.nan)
        out[f"{c}__pct_change_5d"] = pct5; out[f"{c}__pct_per_day"] = pct5 / 5.0
    return out

# ----------------------- LDA & PREPROCESS -----------------------
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)], sparse_threshold=0)

def fit_lda_pipeline(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    pipe = Pipeline([("pre", build_preprocessor(X)), ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])
    pipe.fit(X, y); return pipe

# ----------------------- CV EVALUATION --------------------------
def _fold_metrics(y_true, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, (y_prob >= 0.5).astype(int), labels=[0,1]).ravel()
    fpr, tpr, _ = roc_curve(y_true, y_prob); prec, rec, _ = precision_recall_curve(y_true, y_prob)
    return {"roc_auc": auc(fpr, tpr), "pr_auc": average_precision_score(y_true, y_prob),
            "brier": brier_score_loss(y_true, y_prob), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec}

def _interpolate_curves(fprs: List[np.ndarray], tprs: List[np.ndarray], grid: np.ndarray):
    interped = []
    for fpr, tpr in zip(fprs, tprs):
        fpr = np.concatenate([[0.0], fpr, [1.0]]); tpr = np.concatenate([[0.0], tpr, [1.0]])
        interped.append(np.interp(grid, fpr, tpr))
    A = np.vstack(interped); return A.mean(axis=0), A.std(axis=0), A

def evaluate_cv_with_shaded_roc(X, y, arm_name, out_dir, calibrate_isotonic=True, n_splits=N_SPLITS, seed=RANDOM_STATE):
    out_dir.mkdir(exist_ok=True, parents=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pipe = Pipeline([("pre", build_preprocessor(X)), ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])

    oof_probs_uncal = np.zeros(len(y)); oof_probs_cal = np.zeros(len(y)) if calibrate_isotonic else None
    oof_labels = np.zeros(len(y), dtype=int)

    fold_rows_uncal, fold_rows_cal = [], []
    fold_fprs_uncal, fold_tprs_uncal, fold_fprs_cal, fold_tprs_cal = [], [], [], []

    for k, (tr, va) in enumerate(skf.split(X, y), start=1):
        X_tr, X_va, y_tr, y_va = X.iloc[tr], X.iloc[va], y.iloc[tr], y.iloc[va]
        pipe.fit(X_tr, y_tr); p_va = pipe.predict_proba(X_va)[:, 1]
        oof_probs_uncal[va] = p_va; oof_labels[va] = y_va
        m_uncal = _fold_metrics(y_va, p_va)
        fold_rows_uncal.append({"fold": k, **{k2:v for k2,v in m_uncal.items() if k2 in ("roc_auc","pr_auc","brier")}})
        fold_fprs_uncal.append(m_uncal["fpr"]); fold_tprs_uncal.append(m_uncal["tpr"])

        if calibrate_isotonic:
            calib = CalibratedClassifierCV(pipe, method="isotonic", cv=5); calib.fit(X_tr, y_tr)
            p_va_cal = calib.predict_proba(X_va)[:, 1]; oof_probs_cal[va] = p_va_cal
            m_cal = _fold_metrics(y_va, p_va_cal)
            fold_rows_cal.append({"fold": k, **{k2:v for k2,v in m_cal.items() if k2 in ("roc_auc","pr_auc","brier")}})
            fold_fprs_cal.append(m_cal["fpr"]); fold_tprs_cal.append(m_cal["tpr"])

    df_uncal = pd.DataFrame(fold_rows_uncal); df_uncal.to_csv(out_dir / f"{arm_name}__CV_per_fold_metrics__uncalibrated.csv", index=False)
    if calibrate_isotonic:
        df_cal = pd.DataFrame(fold_rows_cal); df_cal.to_csv(out_dir / f"{arm_name}__CV_per_fold_metrics__isotonic.csv", index=False)

    def agg_mean_sd(df, label):
        if df.empty: return
        pd.DataFrame({"metric": ["roc_auc","pr_auc","brier"],
                      "mean": [df["roc_auc"].mean(), df["pr_auc"].mean(), df["brier"].mean()],
                      "sd":   [df["roc_auc"].std(ddof=1), df["pr_auc"].std(ddof=1), df["brier"].std(ddof=1)],
        }).to_csv(out_dir / f"{arm_name}__CV_metrics_mean_sd__{label}.csv", index=False)
    agg_mean_sd(df_uncal, "uncalibrated"); 
    if calibrate_isotonic: agg_mean_sd(df_cal, "isotonic")

    fpr_grid = np.linspace(0, 1, 201)
    mean_tpr_uncal, sd_tpr_uncal, _ = _interpolate_curves(fold_fprs_uncal, fold_tprs_uncal, fpr_grid)
    plt.figure(); plt.plot(fpr_grid, mean_tpr_uncal, label=f"Mean ROC (AUC={df_uncal['roc_auc'].mean():.3f}±{df_uncal['roc_auc'].std(ddof=1):.3f})")
    plt.fill_between(fpr_grid, np.maximum(0, mean_tpr_uncal - sd_tpr_uncal), np.minimum(1, mean_tpr_uncal + sd_tpr_uncal), alpha=0.2, label="±1 SD")
    plt.plot([0,1],[0,1], "--", lw=1); plt.title(f"{arm_name} — CV ROC (Uncalibrated)")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__ROC_CV_shaded__uncalibrated.png"); plt.close()

    if calibrate_isotonic and len(fold_fprs_cal) == N_SPLITS:
        mean_tpr_cal, sd_tpr_cal, _ = _interpolate_curves(fold_fprs_cal, fold_tprs_cal, fpr_grid)
        plt.figure(); plt.plot(fpr_grid, mean_tpr_cal, label=f"Mean ROC (AUC={df_cal['roc_auc'].mean():.3f}±{df_cal['roc_auc'].std(ddof=1):.3f})")
        plt.fill_between(fpr_grid, np.maximum(0, mean_tpr_cal - sd_tpr_cal), np.minimum(1, mean_tpr_cal + sd_tpr_cal), alpha=0.2, label="±1 SD")
        plt.plot([0,1],[0,1], "--", lw=1); plt.title(f"{arm_name} — CV ROC (Isotonic-calibrated)")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.legend(); plt.tight_layout()
        plt.savefig(out_dir / f"{arm_name}__ROC_CV_shaded__isotonic.png"); plt.close()

    def metrics_from_probs(y_true, p):
        fpr, tpr, _ = roc_curve(y_true, p); prec, rec, _ = precision_recall_curve(y_true, p)
        return {"roc_auc": auc(fpr, tpr), "pr_auc": average_precision_score(y_true, p),
                "brier": brier_score_loss(y_true, p), "fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec}
    m_uncal = metrics_from_probs(y, oof_probs_uncal)
    m_cal = metrics_from_probs(y, oof_probs_cal) if calibrate_isotonic else None

    plt.figure(); plt.plot(m_uncal["fpr"], m_uncal["tpr"], label=f"Uncal (AUC={m_uncal['roc_auc']:.3f})")
    if m_cal is not None: plt.plot(m_cal["fpr"], m_cal["tpr"], label=f"Isotonic (AUC={m_cal['roc_auc']:.3f})")
    plt.plot([0,1],[0,1], "--", lw=1); plt.title(f"{arm_name} — ROC (OOF)")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__ROC_OOF.png"); plt.close()

    plt.figure(); plt.plot(m_uncal["rec"], m_uncal["prec"], label=f"Uncal (AUPRC={m_uncal['pr_auc']:.3f})")
    if m_cal is not None: plt.plot(m_cal["rec"], m_cal["prec"], label=f"Isotonic (AUPRC={m_cal['pr_auc']:.3f})")
    plt.title(f"{arm_name} — Precision-Recall (OOF)"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend(); plt.tight_layout(); plt.savefig(out_dir / f"{arm_name}__PR_OOF.png"); plt.close()

    plt.figure(); frac_pos, mean_pred = calibration_curve(y, oof_probs_uncal, n_bins=4, strategy="quantile")
    plt.plot(mean_pred, frac_pos, "o-", label="Uncalibrated")
    if m_cal is not None:
        frac_pos_c, mean_pred_c = calibration_curve(y, oof_probs_cal, n_bins=4, strategy="quantile")
        plt.plot(mean_pred_c, frac_pos_c, "o-", label="Isotonic-calibrated")
    plt.plot([0,1],[0,1], "--", lw=1); plt.title(f"{arm_name} — Calibration (OOF)")
    plt.xlabel("Mean predicted p"); plt.ylabel("Fraction positive"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"{arm_name}__Calibration_OOF.png"); plt.close()

    def decision_curve(y_true, p, thresholds=np.linspace(0.01, 0.99, 99)):
        N = len(y_true); nb = []
        for pt in thresholds:
            y_pred = (p >= pt).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
            w = pt/(1-pt); nb.append((tp/N) - (fp/N)*w)
        prev = np.mean(y_true)
        nb_all = [(prev - (1-prev)*(pt/(1-pt))) for pt in thresholds]; nb_none = [0.0]*len(thresholds)
        return thresholds, np.array(nb), np.array(nb_all), np.array(nb_none)
    thr_grid_dc, nb_uncal, nb_all, nb_none = decision_curve(y, oof_probs_uncal)
    plt.figure(); plt.plot(thr_grid_dc, nb_uncal, label="Model (uncalibrated)")
    plt.plot(thr_grid_dc, nb_all, label="Treat-all"); plt.plot(thr_grid_dc, nb_none, label="Treat-none")
    plt.ylim(0, 1); plt.yticks(np.linspace(0, 1, 6))
    plt.title(f"{arm_name} — Decision Curve (OOF)"); plt.xlabel("Probability threshold"); plt.ylabel("Net benefit")
    plt.legend(); plt.tight_layout(); plt.savefig(out_dir / f"{arm_name}__DecisionCurve_OOF.png"); plt.close()

    return {"oof_probs_uncal": oof_probs_uncal, "oof_probs_cal": oof_probs_cal, "oof_labels": y}

# ----------------------- MONTE CARLO SWAP -----------------------
def donor_stats(rate_df: pd.DataFrame, biomarker_suffix="__rate_per_day", biomarkers=BIOMARKERS):
    cols = [f"{c}{biomarker_suffix}" for c in biomarkers if f"{c}{biomarker_suffix}" in rate_df.columns]
    M = rate_df[cols].astype(float).values
    mu = np.nanmean(M, axis=0); sig = np.nanstd(M, axis=0, ddof=1)
    M_filled = np.where(np.isnan(M), np.tile(mu, (M.shape[0],1)), M)
    try: cov = LedoitWolf().fit(M_filled).covariance_
    except Exception: cov = np.diag(np.maximum(sig, 1e-6)**2)
    return {"cols": cols, "mu": mu, "sig": sig, "matrix": M_filled, "cov": cov}

def mc_apply_rates(baseline_df0, donor_rate_df, model="add_iid_boot", R=MC_DRAWS, rng=None, biomarkers=BIOMARKERS):
    rng = np.random.default_rng(RANDOM_STATE) if rng is None else rng
    base = baseline_df0[KEY_COLS + biomarkers].copy(); N = base.shape[0]
    add = donor_stats(donor_rate_df, "__rate_per_day", biomarkers)
    pct = donor_stats(donor_rate_df, "__pct_per_day", biomarkers)
    cols = biomarkers; all_samples = np.zeros((R, N, len(cols)))
    for r in range(R):
        if model == "add_iid_boot":
            idx = rng.integers(0, add["matrix"].shape[0], size=(N, len(cols)))
            sampled_rates = add["matrix"][idx, np.arange(len(cols))]
            sim = base[cols].values + 5.0 * sampled_rates
        elif model == "add_iid_norm":
            mu, sig = add["mu"], add["sig"]; q1 = np.nanpercentile(add["matrix"], 1, axis=0); q99 = np.nanpercentile(add["matrix"], 99, axis=0)
            sampled_rates = rng.normal(mu, sig, size=(N, len(cols))); sampled_rates = np.clip(sampled_rates, q1, q99)
            sim = base[cols].values + 5.0 * sampled_rates
        elif model == "add_mvn":
            mu, cov = add["mu"], add["cov"]; sampled_rates = rng.multivariate_normal(mu, cov, size=N)
            sim = base[cols].values + 5.0 * sampled_rates
        elif model == "mult_iid_boot":
            idx = rng.integers(0, pct["matrix"].shape[0], size=(N, len(cols))); pct_day = pct["matrix"][idx, np.arange(len(cols))]
            sim = base[cols].values * (1.0 + 5.0 * pct_day)
        else: raise ValueError("Unknown model")
        sim = np.clip(sim, a_min=0, a_max=None); all_samples[r, :, :] = sim
    mean = all_samples.mean(axis=0); std = all_samples.std(axis=0, ddof=1)
    q025 = np.quantile(all_samples, 0.025, axis=0); q975 = np.quantile(all_samples, 0.975, axis=0)
    return base[KEY_COLS].reset_index(drop=True), {"mean": pd.DataFrame(mean, columns=cols),
            "std": pd.DataFrame(std, columns=cols), "q025": pd.DataFrame(q025, columns=cols),
            "q975": pd.DataFrame(q975, columns=cols), "all": all_samples}

def score_simulated(lda_pipe: Pipeline, keys_df: pd.DataFrame, sim_summary: dict, biomarkers=BIOMARKERS):
    all_samples = sim_summary["all"]; R, N, B = all_samples.shape; probs = np.zeros((R, N))
    for r in range(R):
        df_r = pd.concat([keys_df.reset_index(drop=True), pd.DataFrame(all_samples[r], columns=biomarkers)], axis=1)
        probs[r, :] = lda_pipe.predict_proba(df_r)[:, 1]
    p_mean = probs.mean(axis=0); p_q025 = np.quantile(probs, 0.025, axis=0); p_q975 = np.quantile(probs, 0.975, axis=0)
    return probs, p_mean, p_q025, p_q975

def run_swap(baseline_df0, donor_rates_df, lda_pipe, label_prefix: str, out_dir: Path, biomarkers=BIOMARKERS, R=MC_DRAWS, rng_seed=RANDOM_STATE):
    out_dir.mkdir(exist_ok=True, parents=True); models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]; rows = []
    thr_fixed = float(FIXED_THRESHOLD); rng = np.random.default_rng(rng_seed)
    for m in models:
        keys_df, sim = mc_apply_rates(baseline_df0, donor_rates_df, model=m, R=R, rng=rng, biomarkers=biomarkers)
        probs, p_mean, p_q025, p_q975 = score_simulated(lda_pipe, keys_df, sim, biomarkers)
        pd.concat([keys_df, pd.DataFrame({"p_mean": p_mean, "p_q025": p_q025, "p_q975": p_q975})], axis=1)\
            .to_csv(out_dir / f"{label_prefix}__{m}__patient_probs.csv", index=False)
        np.save(out_dir / f"{label_prefix}__{m}__probs.npy", probs)
        calls_pmean = (p_mean >= thr_fixed).astype(int); counts_draws = (probs >= thr_fixed).sum(axis=1)
        rows.append({"swap": label_prefix, "model": m, "threshold": "Fixed0.5", "thr_value": thr_fixed, "N": len(calls_pmean),
                     "n_pred_pos_from_pmean": int(calls_pmean.sum()), "pred_pos_rate_from_pmean": float(calls_pmean.mean()),
                     "expected_pos": float(np.mean(counts_draws)), "expected_pos_rate": float(np.mean(counts_draws) / len(calls_pmean)),
                     "pos_median": float(np.median(counts_draws)), "pos_low95": float(np.quantile(counts_draws, 0.025)),
                     "pos_high95": float(np.quantile(counts_draws, 0.975))})
        plt.figure(); plt.hist(p_mean, bins=20); plt.title(f"{label_prefix} — {m} — mean predicted probabilities")
        plt.xlabel("Mean predicted probability"); plt.ylabel("Patient count"); plt.tight_layout()
        plt.savefig(out_dir / f"{label_prefix}__{m}__pmean_hist.png"); plt.close()
    pd.DataFrame(rows).to_csv(out_dir / f"{label_prefix}__summary_counts.csv", index=False)

def fit_kfold_models(X, y, n_splits=N_SPLITS, seed=RANDOM_STATE):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed); models = []
    for tr, _ in skf.split(X, y): models.append(fit_lda_pipeline(X.iloc[tr], y.iloc[tr]))
    return models

def run_swap_cv(baseline_df0, donor_rate_df, cv_models, label_prefix, out_dir, biomarkers=BIOMARKERS, R=MC_DRAWS, rng_seed=RANDOM_STATE):
    out_dir.mkdir(exist_ok=True, parents=True); var_models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]; rows = []
    thr_fixed = float(FIXED_THRESHOLD); rng = np.random.default_rng(rng_seed)
    precomputed = {}
    for m in var_models:
        keys_df, sim_summary = mc_apply_rates(baseline_df0, donor_rate_df, model=m, R=R, rng=rng, biomarkers=biomarkers)
        precomputed[m] = (keys_df, sim_summary)
    for m in var_models:
        keys_df, sim_summary = precomputed[m]; N = keys_df.shape[0]
        pos_from_pmean_list, expected_pos_list = [], []
        for est in cv_models:
            probs, p_mean, _, _ = score_simulated(est, keys_df, sim_summary, biomarkers)
            pos_from_pmean_list.append(int((p_mean >= thr_fixed).sum()))
            expected_pos_list.append(float(np.mean((probs >= thr_fixed).sum(axis=1))))
        arr_pmean, arr_exp = np.array(pos_from_pmean_list, dtype=float), np.array(expected_pos_list, dtype=float)
        rows.append({"swap": label_prefix, "model": m, "threshold": "Fixed0.5", "thr_value": thr_fixed, "N": int(N),
                     "cv_mean_pos_from_pmean": float(arr_pmean.mean()), "cv_sd_pos_from_pmean": float(arr_pmean.std(ddof=1)) if arr_pmean.size > 1 else 0.0,
                     "cv_mean_expected_pos": float(arr_exp.mean()), "cv_sd_expected_pos": float(arr_exp.std(ddof=1)) if arr_exp.size > 1 else 0.0})
    pd.DataFrame(rows).to_csv(out_dir / f"{label_prefix}__summary_counts_cv.csv", index=False)

def _safe_filename(s: str) -> str:
    invalid = '<>:"/\\|?*'; s = s.replace("<-", " to ")
    s = "".join("_" if ch in invalid or ord(ch) < 32 else ch for ch in s); return s.strip().replace(" ", "_")

def plot_counts_bar_cv(csv_path: Path, title_prefix: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True); df = pd.read_csv(csv_path)
    models = ["add_iid_boot","add_iid_norm","add_mvn","mult_iid_boot"]; sub = df.set_index("model").reindex(models)
    y = sub["cv_mean_pos_from_pmean"].astype(float).values; yerr = sub["cv_sd_pos_from_pmean"].astype(float).values; x = np.arange(len(models))
    plt.figure(); plt.bar(x, y, yerr=yerr, capsize=5); plt.xticks(x, models, rotation=20, ha="right")
    plt.title(f"{title_prefix} — Fixed 0.50: mean class-1 (±SD across CV models)"); plt.xlabel("Variance model"); plt.ylabel("Count")
    plt.tight_layout(); fname = f"{_safe_filename(title_prefix)}__Fixed0.5__bar_cv.png"; plt.savefig(out_dir / fname); plt.close()

def main():
    print(f"Writing outputs to: {OUT_DIR.resolve()}")
    A0, A5, B0, B5 = load_csv(FILES["A0"]), load_csv(FILES["A5"]), load_csv(FILES["B0"]), load_csv(FILES["B5"])
    ya, yb = map_outcome_to_binary(A5, OUTCOME_COL), map_outcome_to_binary(B5, OUTCOME_COL)

    present = lambda df: [c for c in BIOMARKERS if c in df.columns]
    bioA, bioB = present(A5), present(B5)
    XA5, XB5 = A5[KEY_COLS + bioA].copy(), B5[KEY_COLS + bioB].copy()

    rates_A, rates_B = prep_aligned_rates(A0, A5, KEY_COLS, bioA), prep_aligned_rates(B0, B5, KEY_COLS, bioB)
    rates_dir = OUT_DIR / "rates"; rates_dir.mkdir(exist_ok=True, parents=True)
    rates_A.to_csv(rates_dir / "arm_A_aligned_rates.csv", index=False); rates_B.to_csv(rates_dir / "arm_B_aligned_rates.csv", index=False)

    cv_dir = OUT_DIR / "cv_eval"; cv_dir.mkdir(exist_ok=True, parents=True)
    evaluate_cv_with_shaded_roc(XA5, ya, "ArmA", cv_dir, calibrate_isotonic=True)
    evaluate_cv_with_shaded_roc(XB5, yb, "ArmB", cv_dir, calibrate_isotonic=True)

    lda_A, lda_B = fit_lda_pipeline(XA5, ya), fit_lda_pipeline(XB5, yb)

    swap_dir = OUT_DIR / "swaps_full_models"; swap_dir.mkdir(exist_ok=True, parents=True)
    present0 = lambda df: [c for c in BIOMARKERS if c in df.columns]
    bio_for_A_from_B = sorted(list(set(present0(A0)) & set(present0(B0)) & set(present0(B5))))
    bio_for_B_from_A = sorted(list(set(present0(B0)) & set(present0(A0)) & set(present0(A5))))
    if not bio_for_A_from_B or not bio_for_B_from_A: raise RuntimeError("No overlapping biomarkers for one or both swap directions.")

    rates_B_for_A = prep_aligned_rates(B0, B5, KEY_COLS, bio_for_A_from_B)
    rates_A_for_B = prep_aligned_rates(A0, A5, KEY_COLS, bio_for_B_from_A)

    lda_B_swap = fit_lda_pipeline(B5[KEY_COLS + bio_for_A_from_B], yb)
    lda_A_swap = fit_lda_pipeline(A5[KEY_COLS + bio_for_B_from_A], ya)

    run_swap(A0[KEY_COLS + bio_for_A_from_B], rates_B_for_A, lda_B_swap, "swap_A_from_B", swap_dir / "A_from_B", bio_for_A_from_B, MC_DRAWS, RANDOM_STATE)
    run_swap(B0[KEY_COLS + bio_for_B_from_A], rates_A_for_B, lda_A_swap, "swap_B_from_A", swap_dir / "B_from_A", bio_for_B_from_A, MC_DRAWS, RANDOM_STATE)

    swap_cv_dir = OUT_DIR / "swaps_cv"; swap_cv_dir.mkdir(exist_ok=True, parents=True)
    cv_models_B = fit_kfold_models(B5[KEY_COLS + bio_for_A_from_B], yb, N_SPLITS, RANDOM_STATE)
    cv_models_A = fit_kfold_models(A5[KEY_COLS + bio_for_B_from_A], ya, N_SPLITS, RANDOM_STATE)

    run_swap_cv(A0[KEY_COLS + bio_for_A_from_B], rates_B_for_A, cv_models_B, "swap_A_from_B", swap_cv_dir / "A_from_B", bio_for_A_from_B, MC_DRAWS, RANDOM_STATE)
    run_swap_cv(B0[KEY_COLS + bio_for_B_from_A], rates_A_for_B, cv_models_A, "swap_B_from_A", swap_cv_dir / "B_from_A", bio_for_B_from_A, MC_DRAWS, RANDOM_STATE)

    plot_counts_bar_cv(swap_cv_dir / "A_from_B" / "swap_A_from_B__summary_counts_cv.csv", "A ← B", swap_cv_dir / "A_from_B")
    plot_counts_bar_cv(swap_cv_dir / "B_from_A" / "swap_B_from_A__summary_counts_cv.csv", "B ← A", swap_cv_dir / "B_from_A")

    print("\n== CV metrics (means ± SD) saved in:", (cv_dir).resolve())
    print(" - ArmA__CV_metrics_mean_sd__uncalibrated.csv")
    print(" - ArmA__CV_metrics_mean_sd__isotonic.csv")
    print(" - ArmB__CV_metrics_mean_sd__uncalibrated.csv")
    print(" - ArmB__CV_metrics_mean_sd__isotonic.csv")
    print("\n== Swap summaries saved in:", (swap_dir).resolve())
    print(" - swap_A_from_B__summary_counts.csv (plus per-model files)")
    print(" - swap_B_from_A__summary_counts.csv (plus per-model files)")
    print("\n== CV swap summaries saved in:", (swap_cv_dir).resolve())
    print(" - swap_A_from_B__summary_counts_cv.csv (+ error-bar PNG)")
    print(" - swap_B_from_A__summary_counts_cv.csv (+ error-bar PNG)")
    print(f"\nAll outputs are under: {OUT_DIR.resolve()}")

    zip_path = OUT_DIR.with_suffix(".zip")
    if zip_path.exists(): zip_path.unlink()
    shutil.make_archive(str(OUT_DIR), "zip", root_dir=str(OUT_DIR))
    print(f"Zipped outputs: {zip_path}")

if __name__ == "__main__":
    main()

