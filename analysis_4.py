"""
Arm-swap Monte Carlo analysis (shrinkage LDA, 0d->5d change-rates, calibration, decision curves)
FIXED THRESHOLD VERSION: all swap summaries use a constant threshold = 0.50.

What this script does
---------------------
1) Load four CSVs (must exist in the working directory):
     - arm_A_0d_60d.csv, arm_A_5d_60d.csv, arm_B_0d_60d.csv, arm_B_5d_60d.csv
   Outcome is in the 5d files; map {1,2}->1; 0->0.
   The first 4 columns (age, gender, karn, corm) are treated as keys/covariates.

2) Compute aligned 0->5 day change-rates (delta/day and percent/day) per biomarker.

3) Train shrinkage-LDA on each arm's 5d features and evaluate with 5-fold OOF (with isotonic calibration).
   Save ROC, PR, calibration (pre/post), decision-curve (net benefit) plots + tables.
   Threshold tables also include a fixed cut-point row: t_fixed_0_5 = 0.50.

4) Monte Carlo "arm swap":
   - Apply Arm B rate distributions to Arm A baseline -> **A←B**, score with LDA_B (donor yardstick, as in your code).
   - Apply Arm A rate distributions to Arm B baseline -> **B←A**, score with LDA_A.
   Four variance models for change-rates (R=300 draws):
     a) add_iid_boot  : additive iid bootstrap on per-day rates
     b) add_iid_norm  : additive iid normal, clipped to donor 1-99% range
     c) add_mvn       : additive correlated MVN via Ledoit–Wolf shrinkage covariance
     d) mult_iid_boot : multiplicative iid bootstrap on percent-per-day

   **Swap summaries are evaluated at a single fixed threshold = 0.50** and now include:
   - expected_pos (mean class-1 count across draws), expected_pos_rate
   - pos_median, pos_low95, pos_high95
   - pos_from_pmean (kept for reference), pred_pos_rate (from p_mean)

5) Save everything to ./outputs/.

IMPORTANT
---------
- Swapped-arm predictions are predictive, not causal. Scenario analysis only.
- If your outcome column has a known name (e.g., "Y_60"), set OUTCOME_COL below.

Run
---
    python arm_swap_monte_carlo_FIXED_0p5.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
DATA_DIR = Path(".")
OUT_DIR = Path("./outputs")
OUT_DIR.mkdir(exist_ok=True, parents=True)

FILES = {
    "A0": DATA_DIR / "arm_A_0d_60d.csv",
    "A5": DATA_DIR / "arm_A_5d_60d.csv",
    "B0": DATA_DIR / "arm_B_0d_60d.csv",
    "B5": DATA_DIR / "arm_B_5d_60d.csv",
}

# If you know the explicit outcome column name in the 5d files, set it here (else: last column is used)
OUTCOME_COL = None  # e.g., "Y_60"

KEY_COLS = ["age", "gender", "karn", "corm"]
BIOMARKERS = [
    "con2Abs","IFNg","IL10","IL2","IL6","TNFa",
    "CD3","CD4","CD56","CD8",
    "CoV_2_STs","CPK","CRP","DD","Ferrit","LDH","WBC"
]

MC_DRAWS = 300
RANDOM_STATE = 42

# Fixed threshold for all swap summaries
FIXED_THRESHOLD = 0.50

# Threshold grid (for scans in plots/tables; swap summaries ignore these)
THR_GRID = np.linspace(0.0, 1.0, 1001)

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

# ----------------------- LDA & EVALUATION -----------------------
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

def per_fold_metrics(y_true, y_prob, fold_id, thr_grid=THR_GRID):
    f1s = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thr_grid]
    t_star = float(thr_grid[int(np.argmax(f1s))])
    y_pred = (y_prob >= t_star).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {
        "fold": fold_id, "threshold_F1opt": t_star,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "sens": recall_score(y_true, y_pred, zero_division=0),
        "spec": tn / (tn + fp) if (tn + fp)>0 else np.nan,
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "f1_pos": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_neg": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "acc": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true))==2 else np.nan,
        "pr_auc": average_precision_score(y_true, y_prob) if len(np.unique(y_true))==2 else np.nan,
        "brier": brier_score_loss(y_true, y_prob)
    }

def thresholds_by_criteria(y_true, p, thr_grid=THR_GRID):
    f1s = np.array([f1_score(y_true, (p >= t).astype(int), zero_division=0) for t in thr_grid])
    t_f1 = float(thr_grid[int(np.argmax(f1s))])
    sens = np.array([recall_score(y_true, (p >= t).astype(int), zero_division=0) for t in thr_grid])
    t_sens90 = float(thr_grid[int(np.argmin(np.abs(sens - 0.90)))])
    specs = []
    for t in thr_grid:
        y_pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        specs.append(spec)
    J = sens + np.array(specs) - 1.0
    t_youden = float(thr_grid[int(np.argmax(J))])
    return {"t_f1": t_f1, "t_sens90": t_sens90, "t_youden": t_youden}

def conf_and_scores(y_true, p, thr):
    y_pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "sens": recall_score(y_true, y_pred, zero_division=0),
        "spec": tn / (tn + fp) if (tn + fp)>0 else np.nan,
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "acc": accuracy_score(y_true, y_pred)
    }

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

def evaluate_oof_LDA(X, y, arm_name, calibrate_isotonic=True, n_splits=5, seed=RANDOM_STATE):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pre = build_preprocessor(X)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    oof_probs = np.zeros(len(y))
    oof_labels = np.zeros(len(y), dtype=int)
    per_fold = []
    oof_probs_cal = np.zeros(len(y))

    for k, (tr, va) in enumerate(skf.split(X, y), start=1):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]

        pipe.fit(X_tr, y_tr)
        p_va = pipe.predict_proba(X_va)[:, 1]
        oof_probs[va] = p_va
        oof_labels[va] = y_va

        per_fold.append(per_fold_metrics(y_va, p_va, fold_id=k))

        if calibrate_isotonic:
            calib = CalibratedClassifierCV(pipe, method="isotonic", cv=5)
            calib.fit(X_tr, y_tr)
            p_va_cal = calib.predict_proba(X_va)[:, 1]
            oof_probs_cal[va] = p_va_cal

    def metrics_from_probs(y_true, p):
        fpr, tpr, _ = roc_curve(y_true, p)
        prec, rec, _ = precision_recall_curve(y_true, p)
        return {
            "roc_auc": auc(fpr, tpr),
            "pr_auc": average_precision_score(y_true, p),
            "brier": brier_score_loss(y_true, p),
            "fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec
        }

    m_uncal = metrics_from_probs(oof_labels, oof_probs)
    m_cal = metrics_from_probs(oof_labels, oof_probs_cal) if calibrate_isotonic else None

    thr_uncal = thresholds_by_criteria(oof_labels, oof_probs)
    thr_cal = thresholds_by_criteria(oof_labels, oof_probs_cal) if calibrate_isotonic else None

    conf_uncal = {k: conf_and_scores(oof_labels, oof_probs, v) for k, v in thr_uncal.items()}
    conf_cal = {k: conf_and_scores(oof_labels, oof_probs_cal, v) for k, v in thr_cal.items()} if calibrate_isotonic else None

    thr_grid, nb_uncal, nb_all, nb_none = decision_curve(oof_labels, oof_probs)

    # Save per-fold metrics
    per_fold_df = pd.DataFrame(per_fold)
    per_fold_df.to_csv(OUT_DIR / f"{arm_name}__per_fold_metrics.csv", index=False)

    # Plots
    plt.figure()
    plt.plot(m_uncal["fpr"], m_uncal["tpr"], label="Uncalibrated")
    if m_cal is not None: plt.plot(m_cal["fpr"], m_cal["tpr"], label="Isotonic-calibrated")
    plt.plot([0,1],[0,1], "--")
    plt.title(f"{arm_name} — ROC"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / f"{arm_name}__ROC.png", dpi=160); plt.close()

    plt.figure()
    plt.plot(m_uncal["rec"], m_uncal["prec"], label="Uncalibrated")
    if m_cal is not None: plt.plot(m_cal["rec"], m_cal["prec"], label="Isotonic-calibrated")
    plt.title(f"{arm_name} — Precision-Recall"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / f"{arm_name}__PR.png", dpi=160); plt.close()

    plt.figure()
    frac_pos, mean_pred = calibration_curve(oof_labels, oof_probs, n_bins=10, strategy="quantile")
    plt.plot(mean_pred, frac_pos, "o-", label="Uncalibrated")
    if m_cal is not None:
        frac_pos_c, mean_pred_c = calibration_curve(oof_labels, oof_probs_cal, n_bins=10, strategy="quantile")
        plt.plot(mean_pred_c, frac_pos_c, "o-", label="Isotonic-calibrated")
    plt.plot([0,1],[0,1], "--")
    plt.title(f"{arm_name} — Calibration"); plt.xlabel("Mean predicted probability"); plt.ylabel("Fraction positive")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / f"{arm_name}__Calibration.png", dpi=160); plt.close()

    plt.figure()
    plt.plot(thr_grid, nb_uncal, label="Model (uncalibrated)")
    plt.plot(thr_grid, nb_all, label="Treat-all")
    plt.plot(thr_grid, nb_none, label="Treat-none")
    plt.title(f"{arm_name} — Decision Curve (Net Benefit)")
    plt.xlabel("Probability threshold"); plt.ylabel("Net benefit")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / f"{arm_name}__DecisionCurve.png", dpi=160); plt.close()

    # Threshold/confusion tables (uncal & isotonic) + add fixed 0.5 rows
    def save_threshold_table(ev_thr, ev_conf, calibrated_label):
        rows = []
        for lab, thr in ev_thr.items():
            r = ev_conf[lab]
            rows.append({
                "arm": arm_name, "calibration": calibrated_label, "criterion": lab, "threshold": thr,
                "sens": r["sens"], "spec": r["spec"], "prec": r["prec"], "f1": r["f1"], "acc": r["acc"],
                "tn": r["tn"], "fp": r["fp"], "fn": r["fn"], "tp": r["tp"]
            })
        return pd.DataFrame(rows)

    tab_uncal = save_threshold_table(thr_uncal, conf_uncal, "uncalibrated")
    # add fixed 0.5 for uncalibrated
    r_fixed = conf_and_scores(oof_labels, oof_probs, 0.50)
    tab_uncal = pd.concat([tab_uncal, pd.DataFrame([{
        "arm": arm_name, "calibration": "uncalibrated", "criterion": "t_fixed_0_5", "threshold": 0.50,
        "sens": r_fixed["sens"], "spec": r_fixed["spec"], "prec": r_fixed["prec"],
        "f1": r_fixed["f1"], "acc": r_fixed["acc"], "tn": r_fixed["tn"], "fp": r_fixed["fp"],
        "fn": r_fixed["fn"], "tp": r_fixed["tp"]
    }])], axis=0)

    if m_cal is not None:
        tab_cal = save_threshold_table(thr_cal, conf_cal, "isotonic")
        r_fixed_c = conf_and_scores(oof_labels, oof_probs_cal, 0.50)
        tab_cal = pd.concat([tab_cal, pd.DataFrame([{
            "arm": arm_name, "calibration": "isotonic", "criterion": "t_fixed_0_5", "threshold": 0.50,
            "sens": r_fixed_c["sens"], "spec": r_fixed_c["spec"], "prec": r_fixed_c["prec"],
            "f1": r_fixed_c["f1"], "acc": r_fixed_c["acc"], "tn": r_fixed_c["tn"], "fp": r_fixed_c["fp"],
            "fn": r_fixed_c["fn"], "tp": r_fixed_c["tp"]
        }])], axis=0)
        thrtab = pd.concat([tab_uncal, tab_cal], axis=0)
    else:
        thrtab = tab_uncal

    thrtab.to_csv(OUT_DIR / f"{arm_name}__thresholds_confusions.csv", index=False)

    # Per-class metrics table (unchanged thresholds; not essential for 0.5)
    return {
        "oof_probs": oof_probs, "oof_labels": oof_labels, "oof_probs_cal": oof_probs_cal,
        "metrics_uncal": m_uncal, "metrics_cal": m_cal,
        "thresholds_uncal": {**thr_uncal, "t_fixed_0_5": 0.50},
        "thresholds_cal": ({**thr_cal, "t_fixed_0_5": 0.50} if m_cal is not None else None)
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
                   model="add_iid_boot", R=MC_DRAWS, random_state=RANDOM_STATE,
                   biomarkers=BIOMARKERS):
    rng = np.random.default_rng(random_state)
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

def run_swap(baseline_df0, donor_rates_df, lda_pipe, donor_eval_obj,
             label_prefix: str, out_dir=OUT_DIR, biomarkers=BIOMARKERS,
             R=MC_DRAWS, rng_seed=RANDOM_STATE):
    models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]
    rows = []
    thr_fixed = float(FIXED_THRESHOLD)

    for m in models:
        keys_df, sim = mc_apply_rates(baseline_df0, donor_rates_df, model=m, R=R,
                                      random_state=rng_seed, biomarkers=biomarkers)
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
            "n_pred_pos": int(calls_pmean.sum()),
            "pred_pos_rate": float(calls_pmean.mean()),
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
        plt.xlabel("Mean predicted probability"); plt.ylabel("Count of patients")
        plt.tight_layout()
        plt.savefig(out_dir / f"{label_prefix}__{m}__pmean_hist.png", dpi=160)
        plt.close()

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"{label_prefix}__summary_counts.csv", index=False)
    return out

# ------------------------------- MAIN -------------------------------
def main():
    # Load data
    A0 = load_csv(FILES["A0"]); A5 = load_csv(FILES["A5"])
    B0 = load_csv(FILES["B0"]); B5 = load_csv(FILES["B5"])

    # Outcomes (5d files)
    ya = map_outcome_to_binary(A5, outcome_col=OUTCOME_COL)
    yb = map_outcome_to_binary(B5, outcome_col=OUTCOME_COL)

    # Training frames (keys + biomarkers only)
    Xa5 = A5[KEY_COLS + BIOMARKERS].copy()
    Xb5 = B5[KEY_COLS + BIOMARKERS].copy()

    # Aligned rates (0d->5d)
    rates_A = prep_aligned_rates(A0, A5, KEY_COLS, BIOMARKERS)
    rates_B = prep_aligned_rates(B0, B5, KEY_COLS, BIOMARKERS)
    rates_A.to_csv(OUT_DIR / "arm_A_aligned_rates.csv", index=False)
    rates_B.to_csv(OUT_DIR / "arm_B_aligned_rates.csv", index=False)

    # OOF evaluation + plots + per-fold metrics (+ fixed-0.5 in threshold table)
    eval_A = evaluate_oof_LDA(Xa5, ya, arm_name="ArmA", calibrate_isotonic=True, n_splits=5, seed=RANDOM_STATE)
    eval_B = evaluate_oof_LDA(Xb5, yb, arm_name="ArmB", calibrate_isotonic=True, n_splits=5, seed=RANDOM_STATE)

    # Fit final LDA pipelines
    lda_A = fit_lda_pipeline(Xa5, ya)
    lda_B = fit_lda_pipeline(Xb5, yb)

    # Monte Carlo swap (donor yardstick as in your original code)
    swap_A_from_B = run_swap(A0[KEY_COLS + BIOMARKERS], rates_B, lda_B, eval_B, "swap_A_from_B", OUT_DIR, BIOMARKERS, MC_DRAWS, RANDOM_STATE)
    swap_B_from_A = run_swap(B0[KEY_COLS + BIOMARKERS], rates_A, lda_A, eval_A, "swap_B_from_A", OUT_DIR, BIOMARKERS, MC_DRAWS, RANDOM_STATE)

    # Print quick summaries
    print("== Arm A OOF ==")
    print(f"AUC={eval_A['metrics_uncal']['roc_auc']:.3f}  AUPRC={eval_A['metrics_uncal']['pr_auc']:.3f}  Brier={eval_A['metrics_uncal']['brier']:.3f}")
    print("== Arm B OOF ==")
    print(f"AUC={eval_B['metrics_uncal']['roc_auc']:.3f}  AUPRC={eval_B['metrics_uncal']['pr_auc']:.3f}  Brier={eval_B['metrics_uncal']['brier']:.3f}")

    print("\nSwap A from B (fixed 0.5):")
    print(pd.read_csv(OUT_DIR / "swap_A_from_B__summary_counts.csv").to_string(index=False))
    print("\nSwap B from A (fixed 0.5):")
    print(pd.read_csv(OUT_DIR / "swap_B_from_A__summary_counts.csv").to_string(index=False))

    print(f"\nAll outputs saved under: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()


"""
Swapped-therapy class counts (0/1) with uncertainty — FIXED THRESHOLD 0.50

Changes vs original:
- Force both arms' thresholds to a single fixed cut-point = 0.50.
- Add expected_pos (mean class-1 count across draws) alongside median & 95% CI.
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.covariance import LedoitWolf

# ----------------------- Config -----------------------
DATA = Path(".")
R = 300
RNG = np.random.default_rng(123)
KEY_COLS = ["age","gender","karn","corm"]
BIOMARKERS = ["con2Abs","IFNg","IL10","IL2","IL6","TNFa","CD3","CD4","CD56","CD8",
              "CoV_2_STs","CPK","CRP","DD","Ferrit","LDH","WBC"]

FIXED_THRESHOLD = 0.50

# ------------------ Data & outcome -------------------
def load_csv(name): return pd.read_csv(DATA / name)
def map_y_lastcol_to_bin(df):
    y = pd.to_numeric(df.iloc[:,-1], errors="coerce").fillna(0).astype(int)
    return (y != 0).astype(int)

A0, A5 = load_csv("arm_A_0d_60d.csv"), load_csv("arm_A_5d_60d.csv")
B0, B5 = load_csv("arm_B_0d_60d.csv"), load_csv("arm_B_5d_60d.csv")

ya, yb = map_y_lastcol_to_bin(A5), map_y_lastcol_to_bin(B5)
Xa5, Xb5 = A5[KEY_COLS + BIOMARKERS].copy(), B5[KEY_COLS + BIOMARKERS].copy()

# ------------------ LDA ------------------
def preprocessor(X):
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat)
    ], sparse_threshold=0)

def fit_lda(X,y):
    pipe = Pipeline([("pre", preprocessor(X)),
                     ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])
    pipe.fit(X,y)
    return pipe

lda_A, lda_B = fit_lda(Xa5, ya), fit_lda(Xb5, yb)

# ------------------ Aligned 0->5 rates ----------------
def add_within_key_index(df):
    out = df.copy()
    out["row_in_group"] = df.groupby(KEY_COLS, sort=False).cumcount()
    return out

def aligned_rates(df0, df5):
    assert list(df0.columns[:4]) == list(df5.columns[:4])
    d0, d5 = add_within_key_index(df0), add_within_key_index(df5)
    base0 = d0[KEY_COLS + ["row_in_group"] + BIOMARKERS].copy()
    base5 = d5[KEY_COLS + ["row_in_group"] + BIOMARKERS].copy()
    m = base0.merge(base5, on=KEY_COLS+["row_in_group"], suffixes=("_0d","_5d"))
    out = m[KEY_COLS + ["row_in_group"]].copy()
    for c in BIOMARKERS:
        v0 = pd.to_numeric(m[f"{c}_0d"], errors="coerce").astype(float)
        v5 = pd.to_numeric(m[f"{c}_5d"], errors="coerce").astype(float)
        delta = v5 - v0
        out[f"{c}__rate_per_day"] = delta/5.0
        with np.errstate(divide='ignore', invalid='ignore'):
            out[f"{c}__pct_per_day"] = (delta / v0.replace(0,np.nan))/5.0
    return out

rates_A, rates_B = aligned_rates(A0, A5), aligned_rates(B0, B5)

# ------------------ Monte Carlo swap ------------------
def donor_stats(rate_df, suffix="__rate_per_day"):
    cols = [f"{c}{suffix}" for c in BIOMARKERS if f"{c}{suffix}" in rate_df.columns]
    M = rate_df[cols].astype(float).values
    mu = np.nanmean(M, axis=0)
    M_filled = np.where(np.isnan(M), np.tile(mu, (M.shape[0],1)), M)
    try:
        cov = LedoitWolf().fit(M_filled).covariance_
    except Exception:
        sig = np.nanstd(M_filled, axis=0, ddof=1)
        cov = np.diag(np.maximum(sig,1e-6)**2)
    return {"matrix": M_filled, "mu": mu, "cov": cov}

def mc_apply_rates(baseline_df0, donor_rate_df, model="add_iid_boot", R=R):
    base = baseline_df0[KEY_COLS + BIOMARKERS].copy()
    add = donor_stats(donor_rate_df, "__rate_per_day")
    pct = donor_stats(donor_rate_df, "__pct_per_day")
    all_samples = np.zeros((R, base.shape[0], len(BIOMARKERS)))
    for r in range(R):
        if model == "add_iid_boot":
            idx = RNG.integers(0, add["matrix"].shape[0], size=(base.shape[0], len(BIOMARKERS)))
            sampled = add["matrix"][idx, np.arange(len(BIOMARKERS))]
            sim = base[BIOMARKERS].values + 5.0*sampled
        elif model == "add_iid_norm":
            mu = add["matrix"].mean(axis=0); sig = add["matrix"].std(axis=0, ddof=1)
            q1 = np.nanpercentile(add["matrix"],1,axis=0); q99 = np.nanpercentile(add["matrix"],99,axis=0)
            sampled = RNG.normal(mu, sig, size=(base.shape[0], len(BIOMARKERS)))
            sampled = np.clip(sampled, q1, q99)
            sim = base[BIOMARKERS].values + 5.0*sampled
        elif model == "add_mvn":
            mu = add["matrix"].mean(axis=0); cov = add["cov"]
            sampled = RNG.multivariate_normal(mu, cov, size=base.shape[0])
            sim = base[BIOMARKERS].values + 5.0*sampled
        elif model == "mult_iid_boot":
            idx = RNG.integers(0, pct["matrix"].shape[0], size=(base.shape[0], len(BIOMARKERS)))
            pct_day = pct["matrix"][idx, np.arange(len(BIOMARKERS))]
            sim = base[BIOMARKERS].values * (1.0 + 5.0*pct_day)
        else:
            raise ValueError("Unknown model")
        sim = np.clip(sim, a_min=0, a_max=None)
        all_samples[r,:,:] = sim
    return base[KEY_COLS].reset_index(drop=True), all_samples

def score_simulated(lda_pipe, keys_df, samples):
    R, N, B = samples.shape
    probs = np.zeros((R,N))
    for r in range(R):
        df = pd.concat([keys_df, pd.DataFrame(samples[r], columns=BIOMARKERS)], axis=1)
        probs[r,:] = lda_pipe.predict_proba(df)[:,1]
    return probs

def summarize_counts(probs, thr):
    counts = (probs >= thr).sum(axis=1)  # per-draw positives
    N = probs.shape[1]
    out = {
        "N": int(N),
        "expected_pos": float(np.mean(counts)),
        "pos_median": float(np.median(counts)),
        "pos_low95": float(np.quantile(counts, 0.025)),
        "pos_high95": float(np.quantile(counts, 0.975)),
        "expected_neg": float(N - np.mean(counts))
    }
    p_mean = probs.mean(axis=0)
    out["pos_from_pmean"] = int((p_mean >= thr).sum())
    out["neg_from_pmean"] = int(N - out["pos_from_pmean"])
    return out

# Run both swaps and save (fixed threshold only)
results = []
for label_prefix, base0, donor_rates, lda_pipe in [
    ("swap_A_from_B", A0, rates_B, lda_B),
    ("swap_B_from_A", B0, rates_A, lda_A),
]:
    for model in ["add_iid_boot","add_iid_norm","add_mvn","mult_iid_boot"]:
        keys, samples = mc_apply_rates(base0, donor_rates, model=model, R=R)
        probs = score_simulated(lda_pipe, keys, samples)
        summ = summarize_counts(probs, FIXED_THRESHOLD)
        summ.update({"swap": label_prefix, "model": model, "criterion": "Fixed0.5", "thr_value": FIXED_THRESHOLD})
        results.append(summ)

out = pd.DataFrame(results)
out[out["swap"]=="swap_A_from_B"].to_csv("swap_A_from_B__class_count_summary.csv", index=False)
out[out["swap"]=="swap_B_from_A"].to_csv("swap_B_from_A__class_count_summary.csv", index=False)

print("Saved:")
print(" - swap_A_from_B__class_count_summary.csv")
print(" - swap_B_from_A__class_count_summary.csv")

"""
Swapped-therapy class counts (0/1) with uncertainty and baseline-risk subgrouping — FIXED THRESHOLD 0.50

Changes vs original:
- Force a single fixed cut-point = 0.50 (no donor OOF thresholds).
- Report expected_pos (mean across draws) + median & 95% CI.
- Quartile subgroup counts still computed from p_mean at 0.50.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.covariance import LedoitWolf

# --------------------------- CONFIG ---------------------------
DATA_DIR = Path(".")
R = 300
RNG = np.random.default_rng(123)
FIXED_THRESHOLD = 0.50

BIOMARKERS_CANON = [
    "con2Abs","IFNg","IL10","IL2","IL6","TNFa",
    "CD3","CD4","CD56","CD8",
    "CoV_2_STs","CPK","CRP","DD","Ferrit","LDH","WBC"
]

# ------------------------ I/O & OUTCOME -----------------------
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)

def outcome_lastcol_to_binary(df5: pd.DataFrame) -> pd.Series:
    y_raw = pd.to_numeric(df5.iloc[:, -1], errors="coerce").fillna(0).astype(int)
    return (y_raw != 0).astype(int)

# ---------------------- PREPROCESS & LDA ----------------------
def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat)
    ], sparse_threshold=0)

def fit_lda(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    pipe = Pipeline([
        ("pre", preprocessor(X)),
        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    ])
    pipe.fit(X, y)
    return pipe

# --------------------- ALIGNED RATE MODELS --------------------
def add_within_key_index(df: pd.DataFrame, key_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    out["row_in_group"] = df.groupby(key_cols, sort=False).cumcount()
    return out

def aligned_rates(df0: pd.DataFrame, df5: pd.DataFrame,
                  key_cols: List[str], biomarker_list: List[str]) -> pd.DataFrame:
    assert list(df0.columns[:4]) == list(df5.columns[:4]), "First four columns differ."
    d0 = add_within_key_index(df0, key_cols)
    d5 = add_within_key_index(df5, key_cols)
    base0 = d0[key_cols + ["row_in_group"] + biomarker_list].copy()
    base5 = d5[key_cols + ["row_in_group"] + biomarker_list].copy()
    m = base0.merge(base5, on=key_cols + ["row_in_group"], suffixes=("_0d", "_5d"))
    out = m[key_cols + ["row_in_group"]].copy()
    for c in biomarker_list:
        v0 = pd.to_numeric(m[f"{c}_0d"], errors="coerce").astype(float)
        v5 = pd.to_numeric(m[f"{c}_5d"], errors="coerce").astype(float)
        delta = v5 - v0
        out[f"{c}__rate_per_day"] = delta / 5.0
        with np.errstate(divide='ignore', invalid='ignore'):
            out[f"{c}__pct_per_day"] = (delta / v0.replace(0, np.nan)) / 5.0
    return out

def donor_stats(rate_df: pd.DataFrame, biomarker_list: List[str], suffix: str) -> Dict[str, np.ndarray]:
    cols = [f"{c}{suffix}" for c in biomarker_list if f"{c}{suffix}" in rate_df.columns]
    M = rate_df[cols].astype(float).values
    mu = np.nanmean(M, axis=0)
    M_filled = np.where(np.isnan(M), np.tile(mu, (M.shape[0], 1)), M)
    try:
        cov = LedoitWolf().fit(M_filled).covariance_
    except Exception:
        sig = np.nanstd(M_filled, axis=0, ddof=1)
        cov = np.diag(np.maximum(sig, 1e-6) ** 2)
    return {"matrix": M_filled, "mu": mu, "cov": cov}

# ----------------------- MONTE CARLO SWAP ----------------------
def mc_apply_rates(baseline_df0: pd.DataFrame,
                   donor_rate_df: pd.DataFrame,
                   model: str,
                   key_cols: List[str],
                   biomarker_list: List[str],
                   R: int = R,
                   rng = RNG):
    base = baseline_df0[key_cols + biomarker_list].copy()
    N, Bn = base.shape[0], len(biomarker_list)

    add = donor_stats(donor_rate_df, biomarker_list, suffix="__rate_per_day")
    pct = donor_stats(donor_rate_df, biomarker_list, suffix="__pct_per_day")

    all_samples = np.zeros((R, N, Bn))
    for r in range(R):
        if model == "add_iid_boot":
            idx = rng.integers(0, add["matrix"].shape[0], size=(N, Bn))
            sampled = add["matrix"][idx, np.arange(Bn)]
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "add_iid_norm":
            mu = add["matrix"].mean(axis=0); sig = add["matrix"].std(axis=0, ddof=1)
            q1 = np.nanpercentile(add["matrix"], 1, axis=0)
            q99 = np.nanpercentile(add["matrix"], 99, axis=0)
            sampled = rng.normal(mu, sig, size=(N, Bn))
            sampled = np.clip(sampled, q1, q99)
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "add_mvn":
            mu = add["matrix"].mean(axis=0); cov = add["cov"]
            sampled = rng.multivariate_normal(mu, cov, size=N)
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "mult_iid_boot":
            idx = rng.integers(0, pct["matrix"].shape[0], size=(N, Bn))
            pct_day = pct["matrix"][idx, np.arange(Bn)]
            sim = base[biomarker_list].values * (1.0 + 5.0 * pct_day)
        else:
            raise ValueError(f"Unknown model: {model}")
        sim = np.clip(sim, a_min=0, a_max=None)
        all_samples[r, :, :] = sim

    return base[key_cols].reset_index(drop=True), all_samples

def score_simulated(lda_pipe: Pipeline,
                    keys_df: pd.DataFrame,
                    samples: np.ndarray,
                    key_cols: List[str],
                    biomarker_list: List[str]) -> np.ndarray:
    Rloc, N, Bn = samples.shape
    probs = np.zeros((Rloc, N))
    for r in range(Rloc):
        df_r = pd.concat([keys_df.reset_index(drop=True),
                          pd.DataFrame(samples[r], columns=biomarker_list)], axis=1)
        probs[r, :] = lda_pipe.predict_proba(df_r[key_cols + biomarker_list])[:, 1]
    return probs

def summarize_counts(probs: np.ndarray, thr: float):
    counts = (probs >= thr).sum(axis=1)
    N = probs.shape[1]
    out = {
        "N": int(N),
        "expected_pos": float(np.mean(counts)),
        "pos_median": float(np.median(counts)),
        "pos_low95": float(np.quantile(counts, 0.025)),
        "pos_high95": float(np.quantile(counts, 0.975)),
        "expected_neg": float(N - np.mean(counts)),
    }
    p_mean = probs.mean(axis=0)
    out["pos_from_pmean"] = int((p_mean >= thr).sum())
    out["neg_from_pmean"] = int(N - out["pos_from_pmean"])
    return out, p_mean

def baseline_risk_quartiles(lda_pipe: Pipeline,
                            df0: pd.DataFrame,
                            key_cols: List[str],
                            biomarker_list: List[str]):
    X0 = df0[key_cols + biomarker_list].copy()
    p0 = lda_pipe.predict_proba(X0)[:, 1]
    q = np.quantile(p0, [0.25, 0.5, 0.75])
    bins = [-np.inf, q[0], q[1], q[2], np.inf]
    labels = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
    strata = pd.cut(p0, bins=bins, labels=labels, include_lowest=True)
    return p0, pd.Series(strata, name="baseline_risk_quartile")

def run_swap(label_prefix: str,
             baseline_df0: pd.DataFrame,
             donor_rate_df: pd.DataFrame,
             lda_pipe: Pipeline,
             key_cols: List[str],
             biomarker_list: List[str]):
    results = []
    subgroup_rows = []

    _, strata = baseline_risk_quartiles(lda_pipe, baseline_df0, key_cols, biomarker_list)
    MODELS = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]

    for model in MODELS:
        keys_df, samples = mc_apply_rates(baseline_df0, donor_rate_df, model,
                                          key_cols, biomarker_list, R=R, rng=RNG)
        probs = score_simulated(lda_pipe, keys_df, samples, key_cols, biomarker_list)

        summ, p_mean = summarize_counts(probs, FIXED_THRESHOLD)
        summ.update({"swap": label_prefix, "model": model, "criterion": "Fixed0.5", "thr_value": FIXED_THRESHOLD})
        results.append(summ)

        # per-quartile counts from p_mean at fixed 0.5
        calls = (p_mean >= FIXED_THRESHOLD).astype(int)
        df_tmp = pd.DataFrame({"quartile": strata.astype(str).values, "call": calls})
        sub = df_tmp.groupby("quartile")["call"].agg(["sum","count"]).reset_index()
        sub["swap"] = label_prefix; sub["model"] = model
        sub["criterion"] = "Fixed0.5"; sub["thr_value"] = FIXED_THRESHOLD
        sub.rename(columns={"sum":"n_class1", "count":"N"}, inplace=True)
        sub["n_class0"] = sub["N"] - sub["n_class1"]
        subgroup_rows.extend(sub.to_dict("records"))

    return pd.DataFrame(results), pd.DataFrame(subgroup_rows)

# ------------------------------- MAIN -------------------------------
def main():
    # Load data
    A0 = load_csv("arm_A_0d_60d.csv"); A5 = load_csv("arm_A_5d_60d.csv")
    B0 = load_csv("arm_B_0d_60d.csv"); B5 = load_csv("arm_B_5d_60d.csv")

    KEY_COLS = A0.columns[:4].tolist()
    assert KEY_COLS == A5.columns[:4].tolist() == B0.columns[:4].tolist() == B5.columns[:4].tolist(), \
        "First four columns must match across all files."

    ya = outcome_lastcol_to_binary(A5); yb = outcome_lastcol_to_binary(B5)

    def present(df: pd.DataFrame) -> List[str]:
        return [c for c in BIOMARKERS_CANON if c in df.columns]
    bio_A0, bio_A5 = present(A0), present(A5)
    bio_B0, bio_B5 = present(B0), present(B5)

    bio_for_A_from_B = sorted(list(set(bio_A0) & set(bio_B0) & set(bio_B5)))
    bio_for_B_from_A = sorted(list(set(bio_B0) & set(bio_A0) & set(bio_A5)))
    if len(bio_for_A_from_B) == 0 or len(bio_for_B_from_A) == 0:
        raise RuntimeError("No overlapping biomarkers for swap.")

    XA5_swap = A5[KEY_COLS + bio_for_B_from_A].copy()
    XB5_swap = B5[KEY_COLS + bio_for_A_from_B].copy()

    lda_A = fit_lda(XA5_swap, ya)
    lda_B = fit_lda(XB5_swap, yb)

    rates_A = aligned_rates(A0, A5, KEY_COLS, bio_for_B_from_A)  # used when B <- A
    rates_B = aligned_rates(B0, B5, KEY_COLS, bio_for_A_from_B)  # used when A <- B

    out_A_overall, out_A_quart = run_swap(
        label_prefix="swap_A_from_B",
        baseline_df0=A0, donor_rate_df=rates_B, lda_pipe=lda_B,
        key_cols=KEY_COLS, biomarker_list=bio_for_A_from_B
    )
    out_A_overall.to_csv("swap_A_from_B__class_count_summary.csv", index=False)
    out_A_quart.to_csv("swap_A_from_B__baseline_quartile_counts.csv", index=False)

    out_B_overall, out_B_quart = run_swap(
        label_prefix="swap_B_from_A",
        baseline_df0=B0, donor_rate_df=rates_A, lda_pipe=lda_A,
        key_cols=KEY_COLS, biomarker_list=bio_for_B_from_A
    )
    out_B_overall.to_csv("swap_B_from_A__class_count_summary.csv", index=False)
    out_B_quart.to_csv("swap_B_from_A__baseline_quartile_counts.csv", index=False)

    print("\nSaved:")
    print("  - swap_A_from_B__class_count_summary.csv")
    print("  - swap_B_from_A__class_count_summary.csv")
    print("  - swap_A_from_B__baseline_quartile_counts.csv")
    print("  - swap_B_from_A__baseline_quartile_counts.csv")

if __name__ == "__main__":
    main()



from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Characters not allowed by Windows file system
INVALID = '<>:"/\\|?*'

def safe_filename(s: str) -> str:
    s = s.replace("<-", " to ")
    s = "".join("_" if ch in INVALID or ord(ch) < 32 else ch for ch in s)
    return s.strip().replace(" ", "_")

def plot_counts_bar(csv_path: str, title_prefix: str, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    # Auto-detect models and criteria
    models = ["add_iid_boot","add_iid_norm","add_mvn","mult_iid_boot"]
    if "model" in df.columns:
        models = [m for m in models if m in df["model"].unique().tolist()] or df["model"].unique().tolist()

    criteria = ["Fixed0.5"]
    if "criterion" in df.columns:
        criteria = sorted(df["criterion"].unique().tolist())

    for crit in criteria:
        sub = df[df["criterion"] == crit]
        if sub.empty:
            print(f"[skip] No rows for criterion '{crit}' in {csv_path}")
            continue

        sub = sub.set_index("model").reindex(models)
        # Prefer expected_pos if present, else fall back to pos_from_pmean
        y_series = sub["expected_pos"] if "expected_pos" in sub.columns else sub["pos_from_pmean"]
        y = y_series.fillna(0).astype(float).values
        x = np.arange(len(models))

        fig = plt.figure()
        plt.bar(x, y)
        plt.xticks(x, models, rotation=20, ha="right")
        unit = "expected class-1 count" if "expected_pos" in sub.columns else "class-1 count (from p_mean)"
        plt.title(f"{title_prefix} — {crit}: {unit}")
        plt.xlabel("Variance model")
        plt.ylabel("Count")
        plt.tight_layout()

        fname = f"{safe_filename(title_prefix)}__{crit}__bar.png"
        fig.savefig(out_dir / fname, dpi=160)
        plt.close(fig)
        print(f"[saved] {(out_dir / fname)}")

# Example usage:
# ===================== Article-quality export (append to end) =====================
from pathlib import Path
import matplotlib as mpl

# High-quality defaults (vector-friendly fonts; 600 dpi PNG export)
mpl.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 600,
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "pdf.fonttype": 42,   # TrueType fonts in PDF
    "ps.fonttype": 42,
    "svg.fonttype": "none"
})

# 1) Make the charts
base = "./outputs"
plot_counts_bar(f"./swap_A_from_B__class_count_summary.csv", "A ← B", out_dir=base)
plot_counts_bar(f"./swap_B_from_A__class_count_summary.csv", "B ← A", out_dir=base)

# 2) Rename files to remove underscores and look nicer for an article
def to_article_name(title_prefix: str, crit: str) -> str:
    # Example: "A ← B — Fixed0.5 — bar"
    return f"{title_prefix} — {crit} — bar"

def rename_outputs_for_article(title_prefix: str, out_dir: str):
    out_dir = Path(out_dir)
    # Files created by plot_counts_bar look like: safe_filename(title) + "__" + crit + "__bar.png"
    # We’ll glob by the sanitized title to find them and rename.
    s_title = safe_filename(title_prefix)  # existing naming used by the plot function
    for p in out_dir.glob(f"{s_title}__*__bar.png"):
        # Extract criterion between the double-underscores
        parts = p.stem.split("__")
        crit = parts[1] if len(parts) >= 3 else "Figure"
        new_png = out_dir / f"{to_article_name(title_prefix, crit)}.png"
        p.replace(new_png)  # rename -> no underscores, spaces kept

        # Optional: also save a PDF copy (raster-in-PDF at 600 dpi)
        try:
            from PIL import Image
            img = Image.open(new_png)
            img.save(out_dir / f"{to_article_name(title_prefix, crit)}.pdf")
        except Exception:
            # Pillow not installed or another issue; skip PDF silently
            pass

# Apply renaming to both figures
rename_outputs_for_article("A ← B", base)
rename_outputs_for_article("B ← A", base)
# ================================================================================

    
#base = "./outputs"
plot_counts_bar(f"./swap_A_from_B__class_count_summary.csv", "A ← B", out_dir=base)
plot_counts_bar(f"./swap_B_from_A__class_count_summary.csv", "B ← A", out_dir=base)


# ========= NEW: CV models + swap summaries with cross-validation error bars =========
from sklearn.model_selection import StratifiedKFold

def fit_kfold_models(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, seed: int = RANDOM_STATE):
    """Return a list of shrinkage-LDA pipelines fitted on each CV training split."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = []
    for tr, va in skf.split(X, y):
        mdl = fit_lda_pipeline(X.iloc[tr], y.iloc[tr])
        models.append(mdl)
    return models

def run_swap_cv(baseline_df0: pd.DataFrame,
                donor_rate_df: pd.DataFrame,
                cv_models: list,                         # list of fitted pipelines
                label_prefix: str,
                out_dir: Path = OUT_DIR,
                biomarkers: list = BIOMARKERS,
                R: int = MC_DRAWS,
                rng_seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    For each variance model, score the same swap with each CV-trained donor model.
    Aggregate counts across CV models -> mean & SD (for error bars in plots).
    """
    var_models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]
    rows = []
    thr_fixed = float(FIXED_THRESHOLD)

    # Precompute simulated biomarker draws once per variance model (same for all CV models)
    precomputed = {}
    for m in var_models:
        keys_df, sim_summary = mc_apply_rates(baseline_df0, donor_rate_df,
                                              model=m, R=R, random_state=rng_seed,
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

# ========= END NEW =========================================================================

# ===================== CV swap with proper RNG + error bars (drop-in) =====================

from sklearn.model_selection import StratifiedKFold

def mc_apply_rates_cv(baseline_df0, donor_rate_df, model, key_cols, biomarker_list, R, rng):
    """Simulate R draws of 5-day biomarkers under donor change-rates (uses rng, no random_state kw)."""
    base = baseline_df0[key_cols + biomarker_list].copy()

    def _donor_stats(rate_df, suffix):
        cols = [f"{c}{suffix}" for c in biomarker_list if f"{c}{suffix}" in rate_df.columns]
        M = rate_df[cols].astype(float).values
        mu = np.nanmean(M, axis=0)
        M = np.where(np.isnan(M), np.tile(mu, (M.shape[0], 1)), M)
        try:
            cov = LedoitWolf().fit(M).covariance_
        except Exception:
            sig = np.nanstd(M, axis=0, ddof=1)
            cov = np.diag(np.maximum(sig, 1e-6)**2)
        return {"matrix": M, "mu": mu, "cov": cov}

    add = _donor_stats(donor_rate_df, "__rate_per_day")
    pct = _donor_stats(donor_rate_df, "__pct_per_day")

    N, Bn = base.shape[0], len(biomarker_list)
    all_samples = np.zeros((R, N, Bn))

    for r in range(R):
        if model == "add_iid_boot":
            idx = rng.integers(0, add["matrix"].shape[0], size=(N, Bn))
            sampled = add["matrix"][idx, np.arange(Bn)]
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "add_iid_norm":
            mu = add["matrix"].mean(axis=0); sig = add["matrix"].std(axis=0, ddof=1)
            q1 = np.nanpercentile(add["matrix"], 1, axis=0)
            q99 = np.nanpercentile(add["matrix"], 99, axis=0)
            sampled = rng.normal(mu, sig, size=(N, Bn))
            sampled = np.clip(sampled, q1, q99)
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "add_mvn":
            mu = add["matrix"].mean(axis=0); cov = add["cov"]
            sampled = rng.multivariate_normal(mu, cov, size=N)
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "mult_iid_boot":
            idx = rng.integers(0, pct["matrix"].shape[0], size=(N, Bn))
            pct_day = pct["matrix"][idx, np.arange(Bn)]
            sim = base[biomarker_list].values * (1.0 + 5.0 * pct_day)
        else:
            raise ValueError(f"Unknown model: {model}")
        sim = np.clip(sim, a_min=0, a_max=None)
        all_samples[r, :, :] = sim

    return base[key_cols].reset_index(drop=True), all_samples

def score_simulated_cv(lda_pipe, keys_df, samples, key_cols, biomarker_list):
    """Score R×N samples; return probs (R×N) and per-patient mean probability."""
    Rloc, N, _ = samples.shape
    probs = np.zeros((Rloc, N))
    for r in range(Rloc):
        df_r = pd.concat([keys_df.reset_index(drop=True),
                          pd.DataFrame(samples[r], columns=biomarker_list)], axis=1)
        probs[r, :] = lda_pipe.predict_proba(df_r[key_cols + biomarker_list])[:, 1]
    p_mean = probs.mean(axis=0)
    return probs, p_mean

def fit_kfold_models(X, y, n_splits=5, seed=RANDOM_STATE):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = []
    for tr, _ in skf.split(X, y):
        models.append(fit_lda_pipeline(X.iloc[tr], y.iloc[tr]))
    return models

def run_swap_cv(baseline_df0, donor_rate_df, cv_models, label_prefix,
                out_dir=OUT_DIR, biomarkers=None, R=MC_DRAWS, rng_seed=RANDOM_STATE):
    """Aggregate class-1 counts at FIXED_THRESHOLD across CV donor models; write *_cv.csv."""
    var_models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]
    thr_fixed = float(FIXED_THRESHOLD)
    rows = []
    rng = np.random.default_rng(rng_seed)

    # Pre-simulate once per variance model (same draws for all CV models)
    pre = {}
    for m in var_models:
        keys_df, samples = mc_apply_rates_cv(baseline_df0, donor_rate_df, m, KEY_COLS, biomarkers, R, rng)
        pre[m] = (keys_df, samples)

    for m in var_models:
        keys_df, samples = pre[m]
        N = keys_df.shape[0]
        pos_pmean, pos_exp = [], []

        for est in cv_models:
            probs, p_mean = score_simulated_cv(est, keys_df, samples, KEY_COLS, biomarkers)
            pos_pmean.append(int((p_mean >= thr_fixed).sum()))
            pos_exp.append(float(np.mean((probs >= thr_fixed).sum(axis=1))))

        arr_pmean = np.array(pos_pmean, float)
        arr_exp = np.array(pos_exp, float)

        rows.append({
            "swap": label_prefix, "model": m, "threshold": "Fixed0.5",
            "thr_value": thr_fixed, "N": int(N),
            "cv_mean_pos_from_pmean": float(arr_pmean.mean()),
            "cv_sd_pos_from_pmean": float(arr_pmean.std(ddof=1)) if arr_pmean.size > 1 else 0.0,
            "cv_mean_expected_pos": float(arr_exp.mean()),
            "cv_sd_expected_pos": float(arr_exp.std(ddof=1)) if arr_exp.size > 1 else 0.0
        })

    out = pd.DataFrame(rows)
    out.to_csv(Path(out_dir) / f"{label_prefix}__summary_counts_cv.csv", index=False)
    return out

def plot_counts_bar_cv(csv_path, title_prefix, out_dir):
    """Bar chart with ±SD error bars from *_summary_counts_cv.csv."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    models = ["add_iid_boot","add_iid_norm","add_mvn","mult_iid_boot"]
    sub = df.set_index("model").reindex(models)

    y = sub["cv_mean_pos_from_pmean"].astype(float).values
    yerr = sub["cv_sd_pos_from_pmean"].astype(float).values
    x = np.arange(len(models))

    fig = plt.figure()
    plt.bar(x, y, yerr=yerr, capsize=5)
    plt.xticks(x, models, rotation=20, ha="right")
    plt.title(f"{title_prefix} — Fixed0.5: mean class-1 (±SD across CV models)")
    plt.xlabel("Variance model"); plt.ylabel("Count")
    plt.tight_layout()
    fname = f"{safe_filename(title_prefix)}__Fixed0.5__bar_cv.png"
    fig.savefig(Path(out_dir) / fname, dpi=600)
    plt.close(fig)

def run_cv_and_plots():
    """Compute swap-CV summaries on the correct feature sets and plot with error bars."""
    A0 = pd.read_csv(FILES["A0"]); A5 = pd.read_csv(FILES["A5"])
    B0 = pd.read_csv(FILES["B0"]); B5 = pd.read_csv(FILES["B5"])
    ya = map_outcome_to_binary(A5, outcome_col=OUTCOME_COL)
    yb = map_outcome_to_binary(B5, outcome_col=OUTCOME_COL)

    def present(df): return [c for c in BIOMARKERS if c in df.columns]
    # Swap-specific intersections
    bio_for_A_from_B = sorted(list(set(present(A0)) & set(present(B0)) & set(present(B5))))
    bio_for_B_from_A = sorted(list(set(present(B0)) & set(present(A0)) & set(present(A5))))
    if not bio_for_A_from_B or not bio_for_B_from_A:
        raise RuntimeError("No overlapping biomarkers for one or both swap directions.")

    # CV donor models trained on the exact feature sets they will score
    XB5_swap = B5[KEY_COLS + bio_for_A_from_B].copy()  # donor B (scores A ← B)
    XA5_swap = A5[KEY_COLS + bio_for_B_from_A].copy()  # donor A (scores B ← A)
    cv_models_B = fit_kfold_models(XB5_swap, yb, n_splits=5, seed=RANDOM_STATE)
    cv_models_A = fit_kfold_models(XA5_swap, ya, n_splits=5, seed=RANDOM_STATE)

    # Donor rate distributions restricted to those features
    rates_B = prep_aligned_rates(B0, B5, KEY_COLS, bio_for_A_from_B)  # used when A ← B
    rates_A = prep_aligned_rates(A0, A5, KEY_COLS, bio_for_B_from_A)  # used when B ← A

    # Run CV swaps
    run_swap_cv(A0[KEY_COLS + bio_for_A_from_B], rates_B, cv_models=cv_models_B,
                label_prefix="swap_A_from_B", out_dir=OUT_DIR,
                biomarkers=bio_for_A_from_B, R=MC_DRAWS, rng_seed=RANDOM_STATE)

    run_swap_cv(B0[KEY_COLS + bio_for_B_from_A], rates_A, cv_models=cv_models_A,
                label_prefix="swap_B_from_A", out_dir=OUT_DIR,
                biomarkers=bio_for_B_from_A, R=MC_DRAWS, rng_seed=RANDOM_STATE)

    # Error-bar plots
    base = str(OUT_DIR)
    plot_counts_bar_cv(f"{base}/swap_A_from_B__summary_counts_cv.csv", "A ← B", out_dir=base)
    plot_counts_bar_cv(f"{base}/swap_B_from_A__summary_counts_cv.csv", "B ← A", out_dir=base)

# Call if you want this to run automatically after main():
run_cv_and_plots()
# ==========================================================================================



# ========= CV donor models + swap summaries with mean±SD error bars (Fixed0.5) =========
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.covariance import LedoitWolf

# Define a default seed if it's not already set earlier in the notebook/script
try:
    RANDOM_STATE
except NameError:
    RANDOM_STATE = 42


# --- Train K CV donor models (fold models are later used as "yardsticks") ---
def fit_kfold_models(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, seed: int = RANDOM_STATE):
    """
    Returns a list of shrinkage-LDA pipelines fitted on CV training splits.
    Uses the same preprocessing and LDA config as fit_lda_pipeline().
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = []
    for tr, _ in skf.split(X, y):
        mdl = fit_lda_pipeline(X.iloc[tr], y.iloc[tr])
        models.append(mdl)
    return models

# --- Donor stats helper (rate & percent per day) ---
def _donor_stats(rate_df: pd.DataFrame, biomarker_list, suffix: str):
    cols = [f"{c}{suffix}" for c in biomarker_list if f"{c}{suffix}" in rate_df.columns]
    M = rate_df[cols].astype(float).values
    mu = np.nanmean(M, axis=0)
    M = np.where(np.isnan(M), np.tile(mu, (M.shape[0], 1)), M)
    try:
        cov = LedoitWolf().fit(M).covariance_
    except Exception:
        sig = np.nanstd(M, axis=0, ddof=1)
        cov = np.diag(np.maximum(sig, 1e-6)**2)
    return {"matrix": M, "mu": mu, "cov": cov}

# --- Pre-simulate R trajectories for one variance model (same draws for all CV models) ---
def mc_apply_rates_once(baseline_df0: pd.DataFrame,
                        donor_rate_df: pd.DataFrame,
                        model: str,
                        key_cols,
                        biomarker_list,
                        R: int,
                        rng: np.random.Generator):
    base = baseline_df0[key_cols + biomarker_list].copy()
    add = _donor_stats(donor_rate_df, biomarker_list, "__rate_per_day")
    pct = _donor_stats(donor_rate_df, biomarker_list, "__pct_per_day")

    N, Bn = base.shape[0], len(biomarker_list)
    all_samples = np.zeros((R, N, Bn))

    for r in range(R):
        if model == "add_iid_boot":
            idx = rng.integers(0, add["matrix"].shape[0], size=(N, Bn))
            sampled = add["matrix"][idx, np.arange(Bn)]
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "add_iid_norm":
            mu = add["matrix"].mean(axis=0)
            sig = add["matrix"].std(axis=0, ddof=1)
            q1  = np.nanpercentile(add["matrix"], 1, axis=0)
            q99 = np.nanpercentile(add["matrix"], 99, axis=0)
            sampled = rng.normal(mu, sig, size=(N, Bn))
            sampled = np.clip(sampled, q1, q99)
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "add_mvn":
            mu = add["matrix"].mean(axis=0)
            cov = add["cov"]
            sampled = rng.multivariate_normal(mu, cov, size=N)
            sim = base[biomarker_list].values + 5.0 * sampled
        elif model == "mult_iid_boot":
            idx = rng.integers(0, pct["matrix"].shape[0], size=(N, Bn))
            pct_day = pct["matrix"][idx, np.arange(Bn)]
            sim = base[biomarker_list].values * (1.0 + 5.0 * pct_day)
        else:
            raise ValueError(f"Unknown model: {model}")

        sim = np.clip(sim, a_min=0, a_max=None)
        all_samples[r, :, :] = sim

    return base[key_cols].reset_index(drop=True), all_samples  # (R × N × B)

# --- Score an R×N×B cube with a fitted donor model; return probs (R×N) and p_mean (N,) ---
def score_simulated_cube(lda_pipe, keys_df, samples, key_cols, biomarker_list):
    Rloc, N, _ = samples.shape
    probs = np.zeros((Rloc, N))
    for r in range(Rloc):
        df_r = pd.concat([keys_df.reset_index(drop=True),
                          pd.DataFrame(samples[r], columns=biomarker_list)], axis=1)
        probs[r, :] = lda_pipe.predict_proba(df_r[key_cols + biomarker_list])[:, 1]
    return probs, probs.mean(axis=0)

# --- Aggregate across CV donor models to mean±SD (Fixed0.5) and write CSV ---
def run_swap_cv(baseline_df0: pd.DataFrame,
                donor_rate_df: pd.DataFrame,
                cv_models: list,                # list of fitted donor pipelines
                label_prefix: str,
                out_dir: Path = OUT_DIR,
                key_cols = KEY_COLS,
                biomarkers: list = BIOMARKERS,
                R: int = MC_DRAWS,
                rng_seed: int = RANDOM_STATE) -> pd.DataFrame:

    var_models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]
    thr_fixed = float(FIXED_THRESHOLD)
    rng = np.random.default_rng(rng_seed)

    # Pre-simulate once per variance model (same Monte Carlo for every CV model)
    pre = {}
    for m in var_models:
        keys_df, samples = mc_apply_rates_once(baseline_df0, donor_rate_df, m, key_cols, biomarkers, R, rng)
        pre[m] = (keys_df, samples)

    rows = []
    for m in var_models:
        keys_df, samples = pre[m]
        N = keys_df.shape[0]
        pos_from_pmean, expected_pos = [], []

        for est in cv_models:
            probs, p_mean = score_simulated_cube(est, keys_df, samples, key_cols, biomarkers)
            pos_from_pmean.append(int((p_mean >= thr_fixed).sum()))
            expected_pos.append(float(np.mean((probs >= thr_fixed).sum(axis=1))))

        arr_pmean = np.asarray(pos_from_pmean, dtype=float)
        arr_exp   = np.asarray(expected_pos, dtype=float)

        rows.append({
            "swap": label_prefix,
            "model": m,
            "threshold": "Fixed0.5",
            "thr_value": thr_fixed,
            "N": int(N),
            "cv_mean_pos_from_pmean": float(arr_pmean.mean()),
            "cv_sd_pos_from_pmean":   float(arr_pmean.std(ddof=1)) if arr_pmean.size > 1 else 0.0,
            "cv_mean_expected_pos":   float(arr_exp.mean()),
            "cv_sd_expected_pos":     float(arr_exp.std(ddof=1)) if arr_exp.size > 1 else 0.0
        })

    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"{label_prefix}__summary_counts_cv.csv", index=False)
    return out

# --- Pretty, article-friendly bar chart: “A ← B — Fixed0.5 — bar” with error bars ---
def plot_counts_bar_cv(csv_path: str, title_prefix: str, out_dir: str | Path):
    """
    Reads *_summary_counts_cv.csv and plots mean class-1 counts ± SD (across CV donor models)
    for each variance model at Fixed0.5 threshold. Saves exactly:
      {title_prefix} — Fixed0.5 — bar.png
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    models = ["add_iid_boot", "add_iid_norm", "add_mvn", "mult_iid_boot"]
    sub = df.set_index("model").reindex(models)

    y    = sub["cv_mean_pos_from_pmean"].astype(float).values
    yerr = sub["cv_sd_pos_from_pmean"].astype(float).values
    x    = np.arange(len(models))

    fig = plt.figure()
    plt.bar(x, y, yerr=yerr, capsize=5)
    plt.xticks(x, models, rotation=20, ha="right")
    plt.title(f"{title_prefix} — Fixed0.5: mean class-1 (±SD across CV models)")
    plt.xlabel("Variance model"); plt.ylabel("Count")
    plt.tight_layout()

    # Save with the exact name you requested (no underscores)
    pretty_name = f"{title_prefix} — Fixed0.5 — bar.png"
    fig.savefig(out_dir / pretty_name, dpi=600)
    plt.close(fig)
    print(f"[saved] {out_dir / pretty_name}")

# --- Orchestrator: builds the correct donor feature sets, fits CV models, runs swaps, plots ---
def run_cv_and_plots():
    A0 = pd.read_csv(FILES["A0"]); A5 = pd.read_csv(FILES["A5"])
    B0 = pd.read_csv(FILES["B0"]); B5 = pd.read_csv(FILES["B5"])
    ya = map_outcome_to_binary(A5, outcome_col=OUTCOME_COL)
    yb = map_outcome_to_binary(B5, outcome_col=OUTCOME_COL)

    def present(df): return [c for c in BIOMARKERS if c in df.columns]

    # Swap-specific intersections (ensure models & donor rates use the same columns)
    bio_for_A_from_B = sorted(list(set(present(A0)) & set(present(B0)) & set(present(B5))))
    bio_for_B_from_A = sorted(list(set(present(B0)) & set(present(A0)) & set(present(A5))))
    if not bio_for_A_from_B or not bio_for_B_from_A:
        raise RuntimeError("No overlapping biomarkers for one or both swap directions.")

    # Donor feature matrices for CV training
    XB5_swap = B5[KEY_COLS + bio_for_A_from_B].copy()  # donor B (scores A ← B)
    XA5_swap = A5[KEY_COLS + bio_for_B_from_A].copy()  # donor A (scores B ← A)

    # Fit 5 CV donor models (shrinkage-LDA) on the exact columns used for each swap
    cv_models_B = fit_kfold_models(XB5_swap, yb, n_splits=5, seed=RANDOM_STATE)
    cv_models_A = fit_kfold_models(XA5_swap, ya, n_splits=5, seed=RANDOM_STATE)

    # Donor rate distributions restricted to the same column sets
    rates_B = prep_aligned_rates(B0, B5, KEY_COLS, bio_for_A_from_B)  # used when A ← B
    rates_A = prep_aligned_rates(A0, A5, KEY_COLS, bio_for_B_from_A)  # used when B ← A

    # Run CV swaps (Fixed0.5) and write *_summary_counts_cv.csv
    out_A = run_swap_cv(
        baseline_df0=A0[KEY_COLS + bio_for_A_from_B],
        donor_rate_df=rates_B,
        cv_models=cv_models_B,
        label_prefix="swap_A_from_B",
        out_dir=OUT_DIR,
        key_cols=KEY_COLS,
        biomarkers=bio_for_A_from_B,
        R=MC_DRAWS,
        rng_seed=RANDOM_STATE
    )
    out_B = run_swap_cv(
        baseline_df0=B0[KEY_COLS + bio_for_B_from_A],
        donor_rate_df=rates_A,
        cv_models=cv_models_A,
        label_prefix="swap_B_from_A",
        out_dir=OUT_DIR,
        key_cols=KEY_COLS,
        biomarkers=bio_for_B_from_A,
        R=MC_DRAWS,
        rng_seed=RANDOM_STATE
    )

    # Plots with error bars; filenames are exactly: “A ← B — Fixed0.5 — bar.png”, etc.
    plot_counts_bar_cv(OUT_DIR / "swap_A_from_B__summary_counts_cv.csv", "A ← B", out_dir=OUT_DIR)
    plot_counts_bar_cv(OUT_DIR / "swap_B_from_A__summary_counts_cv.csv", "B ← A", out_dir=OUT_DIR)

    # Optional: print quick table to console
    print("\n== CV swap summaries (mean ± SD across folds) ==")
    print(out_A.to_string(index=False))
    print(out_B.to_string(index=False))

# Call from your main() or at the end of your script once data is loaded
# run_cv_and_plots()
# =========================================================================================
