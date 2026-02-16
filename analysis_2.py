"""
LDA (shrinkage) on arm_A_5d_60d and arm_B_5d_60d with class-imbalance sensitivity
- Outcome: last column {1,2}->1; 0->0
- RepeatedStratifiedKFold (default: 10 repeats x 5 folds)
- Alternative imbalance strategies without downsampling:
    1) Empirical priors (no resampling)
    2) Balanced priors (priors=[0.5, 0.5])  ~ "class weighting" for LDA
    3) SMOTE after one-hot (simple)
    4) SMOTENC (categorical-aware synthetic oversampling)  ← preferred
- Per-fold confusion matrices for train/validation (threshold chosen on validation fold)
- OOF aggregation across repeats; bootstrap 95% CIs for metrics
- Saves CSVs and prints summaries

Run:
    python run_lda_shrinkage_sensitivity.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scipy import stats
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, f1_score,
    confusion_matrix, precision_score, recall_score, accuracy_score
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder

# imbalanced-learn
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# ----------------------------- Config -----------------------------

N_SPLITS = 5
N_REPEATS = 10
RANDOM_STATE = 42

N_BOOT = 2000             # bootstrap reps for CIs
BOOT_SEED = 123

# replace with your paths if needed
DATASETS = {
    "arm_A_5d_60d": "arm_A_5d_60d.csv",
    "arm_B_5d_60d": "arm_B_5d_60d.csv",
}


# ----------------------------- Utilities -----------------------------

def load_dataset(path: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load CSV, last col is outcome; map {1,2}->1, 0->0."""
    df = pd.read_csv(path)
    y_raw = pd.to_numeric(df.iloc[:, -1], errors="coerce")
    y = (y_raw.fillna(0).astype(int) != 0).astype(int)
    X = df.iloc[:, :-1].copy()
    return X, y, df


def get_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols


def safe_auc(y_true, y_prob):
    try:
        if len(np.unique(y_true)) < 2:  # degenerate
            return np.nan
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan


def safe_auprc(y_true, y_prob):
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return average_precision_score(y_true, y_prob)
    except Exception:
        return np.nan


def optimal_threshold_for_f1(y_true, y_prob):
    """Pick threshold in [unique probs] (or 201-grid) maximizing F1."""
    u = np.unique(y_prob)
    thresholds = u if u.size <= 200 else np.linspace(0, 1, 201)
    best_thr, best_f1, best_cm = 0.5, -1.0, None
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1, best_cm = thr, f1, confusion_matrix(y_true, y_pred, labels=[0, 1])
    if best_cm is None:
        return best_thr, 0.0, 0.0, 0.0
    tn, fp, fn, tp = best_cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return best_thr, best_f1, sens, spec


def compute_metrics_from_preds(y_true, y_prob, threshold):
    """Return a dict of metrics at a fixed threshold (plus threshold-free)."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = recall_score(y_true, y_pred, zero_division=0)                     # sensitivity/recall
    spec = tn / (tn + fp) if (tn + fp) else np.nan                           # specificity
    prec = precision_score(y_true, y_pred, zero_division=0)                  # precision (PPV)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    return {
        "ROC_AUC": safe_auc(y_true, y_prob),
        "PR_AUC": safe_auprc(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob),
        "Accuracy": acc,
        "Precision": prec,
        "Sensitivity": sens,
        "Specificity": spec,
        "F1": f1,
        "threshold": threshold,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }


def bootstrap_ci_oof(y_true, y_prob, n_boot=2000, seed=123,
                     choose_threshold="fit_on_boot"):
    """
    Bootstrap 95% CIs using OOF pairs (y_true, y_prob).
    choose_threshold:
        - "fit_on_boot": pick F1-optimal threshold within each bootstrap sample (more honest)
        - "fixed": pick single global F1-optimal threshold on full OOF, then apply within each replicate
    Returns: (ci_df, point_metrics)
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    # Global fixed threshold (if needed)
    if choose_threshold == "fixed":
        thr_fixed, _, _, _ = optimal_threshold_for_f1(y_true, y_prob)

    # containers
    boot_metrics = {
        "ROC_AUC": [], "PR_AUC": [], "Brier": [], "Accuracy": [],
        "Precision": [], "Sensitivity": [], "Specificity": [], "F1": []
    }
    valid = 0
    i = 0
    while valid < n_boot and i < n_boot * 5:
        i += 1
        idx = rng.integers(0, n, size=n)
        yb, pb = y_true[idx], y_prob[idx]
        # need both classes present for many metrics
        if len(np.unique(yb)) < 2:
            continue
        if choose_threshold == "fit_on_boot":
            thr, _, _, _ = optimal_threshold_for_f1(yb, pb)
        else:
            thr = thr_fixed

        m = compute_metrics_from_preds(yb, pb, thr)
        for k in boot_metrics:
            boot_metrics[k].append(m[k])
        valid += 1

    # point estimates on full OOF with "fixed global F1-optimal threshold"
    thr_point, _, _, _ = optimal_threshold_for_f1(y_true, y_prob)
    point = compute_metrics_from_preds(y_true, y_prob, thr_point)

    def pct_ci(v):
        a = np.asarray(v)
        return float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))

    ci = {k: pct_ci(v) for k, v in boot_metrics.items()}
    ci_df = pd.DataFrame({
        "metric": list(ci.keys()),
        "low_95": [ci[k][0] for k in ci],
        "high_95": [ci[k][1] for k in ci]
    })
    point_df = pd.DataFrame([point])
    return ci_df, point_df


# ----------------------------- Pipelines (Strategies) -----------------------------

@dataclass
class StrategySpec:
    name: str
    pipeline_builder: callable
    notes: str


def pipeline_empirical_priors(X):
    """No resampling; empirical class priors (default)."""
    num_cols, cat_cols = get_feature_types(X)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
    ], sparse_threshold=0)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")  # priors=None (empirical)
    return Pipeline([("pre", pre), ("clf", clf)])


def pipeline_balanced_priors(X):
    """No resampling; balanced class priors (≈ class weighting for LDA)."""
    num_cols, cat_cols = get_feature_types(X)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
    ], sparse_threshold=0)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5])
    return Pipeline([("pre", pre), ("clf", clf)])


def pipeline_smote_ohe(X):
    """
    Simple SMOTE after one-hot encoding.
    NOTE: SMOTE on one-hot can create fractional columns on categorical dummies.
    This is a pragmatic baseline; for mixed data prefer SMOTENC (below).
    """
    num_cols, cat_cols = get_feature_types(X)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
    ], sparse_threshold=0)

    # Determine k_neighbors carefully for small minority sizes at fold level
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)

    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return ImbPipeline([("pre", pre), ("smote", smote), ("clf", clf)])


# def pipeline_smotenc(X):
#     """
#     SMOTENC with categorical-aware synthesis:
#       - Before SMOTE: impute; scale numeric; ordinal-encode categoricals as integers
#       - SMOTENC on mixed numeric + integer-coded categorical (categorical indices passed)
#       - After SMOTE: one-hot the categorical integers for the classifier
#     """
#     num_cols, cat_cols = get_feature_types(X)
#     n_num, n_cat = len(num_cols), len(cat_cols)
#     categorical_indices = list(range(n_num, n_num + n_cat))

#     pre_before = ColumnTransformer([
#         ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
#                           ("sc", StandardScaler())]), num_cols),
#         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
#                           ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_cols),
#     ], sparse_threshold=0)

#     smote_nc = SMOTENC(categorical_features=categorical_indices,
#                        random_state=RANDOM_STATE, k_neighbors=3)

#     # After SMOTE: one-hot the last n_cat integer-coded categorical columns
#     post_after = ColumnTransformer([
#         ("num_pass", "passthrough", list(range(0, n_num))),
#         ("cat_ohe", OneHotEncoder(handle_unknown="ignore"),
#          list(range(n_num, n_num + n_cat)))
#     ], sparse_threshold=0)

#     clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
#     return ImbPipeline([("pre_before", pre_before),
#                         ("smotenc", smote_nc),
#                         ("post_after", post_after),
#                         ("clf", clf)])


STRATEGIES: List[StrategySpec] = [
    StrategySpec("empirical_priors", pipeline_empirical_priors,
                 "No resampling; LDA shrinkage with empirical class priors."),
    StrategySpec("balanced_priors", pipeline_balanced_priors,
                 "No resampling; LDA shrinkage with priors=[0.5,0.5] (≈ class weighting)."),
    StrategySpec("smote_ohe", pipeline_smote_ohe,
                 "SMOTE after one-hot (simple baseline; can create fractional dummies)."),
    #StrategySpec("smotenc", pipeline_smotenc,
     #            "SMOTENC (categorical-aware) with ordinal-coded categoricals pre-SMOTE and OHE post-SMOTE."),
]


# ----------------------------- CV Runner -----------------------------

def run_repeated_cv_LDA_strategies(X: pd.DataFrame, y: pd.Series, ds_name: str,
                                   strategies: List[StrategySpec],
                                   n_splits: int = 5, n_repeats: int = 10,
                                   random_state: int = 42):
    """
    For each strategy:
      - RepeatedStratifiedKFold
      - Per-fold: fit -> proba on train/val; pick threshold on val (F1-optimal)
                 -> record confusion matrices for train (using val thr) and val
      - Aggregate OOF probabilities across repeats by averaging per sample
      - Bootstrap CIs from OOF pairs
    Saves: per-fold confusion matrices, OOF summary with CIs, per-fold metrics
    """
    results_summary = []
    all_confmats = []     # per strategy, repeat, fold, split(train/val)
    all_fold_metrics = [] # raw fold metrics for auditing

    # exact counts
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    print(f"[{ds_name}] class counts → 0: {n0}, 1: {n1} (pos rate={n1/(n0+n1):.3f})")

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=random_state)

    for spec in strategies:
        print(f"\n→ Strategy: {spec.name} — {spec.notes}")
        # Prepare containers to aggregate OOF predictions across repeats
        oof_probs = {idx: [] for idx in y.index}
        oof_true  = {idx: int(y.loc[idx]) for idx in y.index}

        for rep_fold_idx, (tr_idx, va_idx) in enumerate(rskf.split(X, y), start=1):
            # build pipeline (data-dependent)
            model = spec.pipeline_builder(X)

            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            # fit and predict
            model.fit(X_tr, y_tr)

            # probabilities
            prob_va = model.predict_proba(X_va)[:, 1]
            prob_tr = model.predict_proba(X_tr)[:, 1]

            # choose threshold on VALIDATION (no leakage)
            thr, f1_val, sens_val, spec_val = optimal_threshold_for_f1(y_va.values, prob_va)

            # record validation confusion
            y_pred_va = (prob_va >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_va, y_pred_va, labels=[0, 1]).ravel()
            all_confmats.append({
                "dataset": ds_name, "strategy": spec.name, "repeat_fold": rep_fold_idx,
                "split": "validation", "threshold": thr, "tn": tn, "fp": fp, "fn": fn, "tp": tp
            })

            # record training confusion using SAME threshold (to compare fairly)
            y_pred_tr = (prob_tr >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_tr, y_pred_tr, labels=[0, 1]).ravel()
            all_confmats.append({
                "dataset": ds_name, "strategy": spec.name, "repeat_fold": rep_fold_idx,
                "split": "training", "threshold": thr, "tn": tn, "fp": fp, "fn": fn, "tp": tp
            })

            # fold metrics (validation)
            fold_metrics = compute_metrics_from_preds(y_va.values, prob_va, thr)
            fold_metrics.update({
                "dataset": ds_name, "strategy": spec.name, "repeat_fold": rep_fold_idx, "split": "validation"
            })
            all_fold_metrics.append(fold_metrics)

            # collect OOF
            for idx, p in zip(y.iloc[va_idx].index, prob_va):
                oof_probs[idx].append(float(p))

        # aggregate OOF: mean probability per sample across repeats
        idxs = np.array(sorted(oof_probs.keys()))
        y_true_oof = np.array([oof_true[i] for i in idxs])
        y_prob_oof = np.array([np.mean(oof_probs[i]) if len(oof_probs[i])>0 else np.nan for i in idxs])

        # drop any NaNs (shouldn't occur)
        mask = ~np.isnan(y_prob_oof)
        y_true_oof = y_true_oof[mask]
        y_prob_oof = y_prob_oof[mask]

        # Bootstrap CIs (threshold picked-on-bootstrap by default)
        ci_df, point_df = bootstrap_ci_oof(y_true_oof, y_prob_oof,
                                           n_boot=N_BOOT, seed=BOOT_SEED,
                                           choose_threshold="fit_on_boot")
        point = point_df.iloc[0].to_dict()
        point["dataset"] = ds_name
        point["strategy"] = spec.name

        # collect summary
        results_summary.append(point)

        # Save per-strategy OOF predictions for transparency
        oof_df = pd.DataFrame({"index": idxs[mask], "y_true": y_true_oof, "y_prob": y_prob_oof})
        oof_df.to_csv(f"{ds_name}__{spec.name}__oof_predictions.csv", index=False)
        ci_df.to_csv(f"{ds_name}__{spec.name}__metrics_bootstrap_CI.csv", index=False)
        print(f"Saved OOF and CI for {spec.name}.")

    # write per-fold confusion matrices and per-fold metrics
    conf_df = pd.DataFrame(all_confmats)
    conf_df.to_csv(f"{ds_name}__confusion_matrices_train_val.csv", index=False)
    fold_df = pd.DataFrame(all_fold_metrics)
    fold_df.to_csv(f"{ds_name}__per_fold_validation_metrics.csv", index=False)

    # strategy summary (point estimates on OOF)
    summary_df = pd.DataFrame(results_summary)[
        ["dataset","strategy","ROC_AUC","PR_AUC","Brier","Accuracy","Precision","Sensitivity","Specificity","F1","threshold","tn","fp","fn","tp"]
    ].sort_values(["dataset","F1"], ascending=[True, False])
    summary_df.to_csv(f"{ds_name}__strategy_oof_point_estimates.csv", index=False)
    print(f"\n[{ds_name}] saved:")
    print(f"  - {ds_name}__confusion_matrices_train_val.csv")
    print(f"  - {ds_name}__per_fold_validation_metrics.csv")
    print(f"  - {ds_name}__strategy_oof_point_estimates.csv")
    print(f"  - {ds_name}__<strategy>__oof_predictions.csv")
    print(f"  - {ds_name}__<strategy>__metrics_bootstrap_CI.csv")


# ----------------------------- LDA assumption diagnostics (optional) -----------------------------

def lda_assumption_checks(X: pd.DataFrame, y: pd.Series, min_n_normaltest: int = 20):
    """As in previous runs: normality (D’Agostino), Box’s M, pooled cov condition number."""
    cont_cols = []
    for c in X.select_dtypes(include=[np.number]).columns:
        if pd.Series(X[c]).nunique(dropna=True) >= 10:
            cont_cols.append(c)
    if not cont_cols:
        return {"n_cont_features": 0, "normality_pass_rate": np.nan,
                "box_m_stat": np.nan, "box_m_df": np.nan, "box_m_p": np.nan,
                "pooled_cov_condition_no": np.nan}

    Xc = X[cont_cols].copy()
    for c in cont_cols:
        Xc[c] = Xc[c].fillna(Xc[c].median())

    # Normality
    pvals = []
    for c in cont_cols:
        for cls in [0, 1]:
            subset = Xc.loc[y == cls, c].dropna().values
            if subset.size >= min_n_normaltest:
                try:
                    _, p = stats.normaltest(subset)
                    pvals.append(p)
                except Exception:
                    pass
    normality_pass_rate = float(np.mean(np.array(pvals) > 0.05)) if pvals else np.nan

    # Box's M
    def safe_cov(a):
        s = np.cov(a, rowvar=False, bias=False)
        s = np.atleast_2d(s)
        s += 1e-6 * np.eye(s.shape[0])
        return s

    X0 = Xc.loc[y == 0].values
    X1 = Xc.loc[y == 1].values
    n0, n1 = X0.shape[0], X1.shape[0]
    N = n0 + n1
    p = Xc.shape[1]
    if n0 <= 1 or n1 <= 1 or p == 0:
        return {"n_cont_features": int(len(cont_cols)), "normality_pass_rate": normality_pass_rate,
                "box_m_stat": np.nan, "box_m_df": np.nan, "box_m_p": np.nan, "pooled_cov_condition_no": np.nan}

    S0 = safe_cov(X0); S1 = safe_cov(X1)
    Sp = ((n0 - 1) * S0 + (n1 - 1) * S1) / (N - 2)
    try:
        cond_no = np.linalg.cond(Sp)
    except Exception:
        cond_no = np.inf

    sign_p, logdet_p = np.linalg.slogdet(Sp)
    sign_0, logdet_0 = np.linalg.slogdet(S0)
    sign_1, logdet_1 = np.linalg.slogdet(S1)
    if not (sign_p > 0 and sign_0 > 0 and sign_1 > 0):
        eps = 1e-4
        S0 = S0 + eps * np.eye(p)
        S1 = S1 + eps * np.eye(p)
        Sp = ((n0 - 1) * S0 + (n1 - 1) * S1) / (N - 2)
        sign_p, logdet_p = np.linalg.slogdet(Sp)
        sign_0, logdet_0 = np.linalg.slogdet(S0)
        sign_1, logdet_1 = np.linalg.slogdet(S1)

    M = (N - 2) * logdet_p - ((n0 - 1) * logdet_0 + (n1 - 1) * logdet_1)
    g = 2
    df_box = int(p * (p + 1) * (g - 1) / 2)
    c = 1 - ((2 * p * p + 3 * p - 1) / (6 * (p + 1) * (g - 1))) * (
         (1 / (n0 - 1) + 1 / (n1 - 1)) - 1 / (N - g))
    M_corr = M * c
    try:
        p_value = 1 - stats.chi2.cdf(M_corr, df_box)
    except Exception:
        p_value = np.nan

    return {"n_cont_features": int(len(cont_cols)),
            "normality_pass_rate": normality_pass_rate,
            "box_m_stat": float(M_corr),
            "box_m_df": df_box,
            "box_m_p": float(p_value),
            "pooled_cov_condition_no": float(cond_no)}


# ----------------------------- Main -----------------------------

if __name__ == "__main__":
    # Process each dataset
    diag_rows = []
    for ds_name, path in DATASETS.items():
        print("\n" + "="*90)
        print(f"DATASET: {ds_name}  ({path})")
        X, y, _ = load_dataset(path)

        # Exact counts (0 vs 1)
        n0, n1 = int((y==0).sum()), int((y==1).sum())
        print(f"Class counts → 0: {n0}, 1: {n1}  | total N={len(y)}")

        # LDA assumption checks (inform choice of shrinkage LDA)
        diag = lda_assumption_checks(X, y)
        diag["dataset"] = ds_name
        diag_rows.append(diag)
        print("LDA diagnostics:", {k: diag[k] for k in ["n_cont_features","normality_pass_rate","box_m_p","pooled_cov_condition_no"]})

        # Run repeated CV for all strategies (no downsampling used anywhere)
        run_repeated_cv_LDA_strategies(
            X, y, ds_name, STRATEGIES,
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
        )

    # Save LDA diagnostics
    diag_df = pd.DataFrame(diag_rows)[["dataset","n_cont_features","normality_pass_rate","box_m_stat","box_m_df","box_m_p","pooled_cov_condition_no"]]
    diag_df.to_csv("lda_assumption_diagnostics.csv", index=False)
    print("\nSaved: lda_assumption_diagnostics.csv")
