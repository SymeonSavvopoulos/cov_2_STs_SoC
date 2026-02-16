"""
Model comparison on arm_A_5d_60d and arm_B_5d_60d
- Outcome: last column, mapped as {1,2} -> 1 and 0 -> 0
- Same 5-fold Stratified CV folds reused across models per dataset
- Models: L2-regularized Logistic Regression, LDA (svd), LDA (shrinkage), Random Forest, Gradient Boosting
- Metrics: ROC AUC, PR AUC, Sensitivity, Specificity, F1, Brier score
- LDA diagnostics: D’Agostino K^2 (normality), Box’s M (equal covariance), pooled covariance condition number
- Outputs: per-model summary (means ± SD), per-fold metrics, and optional bar plots

Run:
    python model_compare.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scipy import stats

from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, f1_score, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold  # or RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import matplotlib.pyplot as plt


# ----------------------------- Data utils -----------------------------

def load_dataset(path: str):
    """Load CSV, split X / y (last column), map {1,2}→1 and 0→0."""
    df = pd.read_csv(path)
    y_raw = pd.to_numeric(df.iloc[:, -1], errors="coerce")
    y = (y_raw.fillna(0).astype(int) != 0).astype(int)
    X = df.iloc[:, :-1].copy()
    return X, y, df


def infer_feature_types(X: pd.DataFrame):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols


def make_preprocessor(X: pd.DataFrame):
    """Median-impute + scale numeric; mode-impute + one-hot categorical."""
    num_cols, cat_cols = infer_feature_types(X)
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])
    return pre


# ----------------------------- LDA diagnostics -----------------------------

def lda_assumption_checks(X: pd.DataFrame, y: pd.Series, min_n_normaltest: int = 20):
    """
    Diagnostics on continuous (>=10 unique values) numeric features:
      - D'Agostino K^2 normality (per class)
      - Box's M test for equality of covariance matrices (with tiny ridge)
      - Condition number of pooled covariance
    Returns a dict of summary statistics.
    """
    cont_cols = []
    for c in X.select_dtypes(include=[np.number]).columns:
        if pd.Series(X[c]).nunique(dropna=True) >= 10:
            cont_cols.append(c)

    if not cont_cols:
        return {
            "n_cont_features": 0,
            "normality_pass_rate": np.nan,
            "box_m_stat": np.nan,
            "box_m_df": np.nan,
            "box_m_p": np.nan,
            "pooled_cov_condition_no": np.nan
        }

    Xc = X[cont_cols].copy()
    for c in cont_cols:
        Xc[c] = Xc[c].fillna(Xc[c].median())

    # Normality by class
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

    # Box's M (two classes)
    def safe_cov(a):
        s = np.cov(a, rowvar=False, bias=False)
        s = np.atleast_2d(s)
        s = s + 1e-6 * np.eye(s.shape[0])
        return s

    X0 = Xc.loc[y == 0].values
    X1 = Xc.loc[y == 1].values
    n0, n1 = X0.shape[0], X1.shape[0]
    N = n0 + n1
    p = Xc.shape[1]
    if n0 <= 1 or n1 <= 1 or p == 0:
        box_m_stat = np.nan
        box_m_df = np.nan
        box_m_p = np.nan
        cond_no = np.nan
    else:
        S0 = safe_cov(X0)
        S1 = safe_cov(X1)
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
        g = 2  # #classes
        df_box = int(p * (p + 1) * (g - 1) / 2)
        c = 1 - ((2 * p * p + 3 * p - 1) / (6 * (p + 1) * (g - 1))) * (
             (1 / (n0 - 1) + 1 / (n1 - 1)) - 1 / (N - g)
        )
        M_corr = M * c
        try:
            p_value = 1 - stats.chi2.cdf(M_corr, df_box)
        except Exception:
            p_value = np.nan
        box_m_stat, box_m_df, box_m_p = float(M_corr), df_box, float(p_value)

    return {
        "n_cont_features": int(len(cont_cols)),
        "normality_pass_rate": normality_pass_rate,
        "box_m_stat": box_m_stat,
        "box_m_df": box_m_df,
        "box_m_p": box_m_p,
        "pooled_cov_condition_no": cond_no
    }


# ----------------------------- Modeling -----------------------------

def build_models(X: pd.DataFrame):
    """Create a dict of model pipelines (all share the same preprocessor)."""
    pre = make_preprocessor(X)
    models = {
        "LogReg (L2)": Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=2000, solver="lbfgs"))
        ]),
        "LDA (svd)": Pipeline([
            ("pre", pre),
            ("clf", LinearDiscriminantAnalysis(solver="svd"))
        ]),
        "LDA (shrinkage)": Pipeline([
            ("pre", pre),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        ]),
        "Random Forest": Pipeline([
            ("pre", pre),
            ("clf", RandomForestClassifier(n_estimators=500, random_state=42))
        ]),
        "Gradient Boosting": Pipeline([
            ("pre", pre),
            ("clf", GradientBoostingClassifier(random_state=42))
        ]),
    }
    return models


def optimal_threshold_for_f1(y_true: np.ndarray, y_prob: np.ndarray):
    """
    Select probability threshold that maximizes F1 on the validation fold.
    Returns (threshold, best_f1, sensitivity, specificity).
    """
    unique_scores = np.unique(y_prob)
    thresholds = unique_scores if unique_scores.size <= 200 else np.linspace(0.0, 1.0, 201)
    best_thr, best_f1, best_cm = 0.5, -1.0, None
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
            best_cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if best_cm is None:
        return best_thr, 0.0, 0.0, 0.0
    tn, fp, fn, tp = best_cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return best_thr, best_f1, sens, spec


def evaluate_models(X: pd.DataFrame, y: pd.Series, models: dict,
                    n_splits: int = 5, random_state: int = 42):
    """
    Evaluate each model on the same StratifiedKFold splits.
    Returns:
      - per_model_df: summary metrics (means ± stds)
      - per_fold_df:  per-fold records (metrics and chosen threshold)
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(X, y))  # fixed folds reused across models

    per_model_results, per_fold_records = {}, []

    for model_name, model in models.items():
        aucs, auprcs, f1s, sens, specs, briers = [], [], [], [], [], []
        for fold_idx, (tr, va) in enumerate(splits, start=1):
            X_tr, X_va = X.iloc[tr], X.iloc[va]
            y_tr, y_va = y.iloc[tr], y.iloc[va]

            model.fit(X_tr, y_tr)
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_va)[:, 1]
            else:
                scores = model.decision_function(X_va)
                # min–max to [0,1] if no predict_proba
                y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)

            thr, f1, recall, specificity = optimal_threshold_for_f1(y_va, y_prob)

            aucs.append(roc_auc_score(y_va, y_prob))
            auprcs.append(average_precision_score(y_va, y_prob))
            briers.append(brier_score_loss(y_va, y_prob))
            f1s.append(f1)
            sens.append(recall)
            specs.append(specificity)

            per_fold_records.append({
                "model": model_name,
                "fold": fold_idx,
                "threshold_F1_opt": thr,
                "ROC_AUC": aucs[-1],
                "PR_AUC": auprcs[-1],
                "F1": f1,
                "Sensitivity": recall,
                "Specificity": specificity,
                "Brier": briers[-1]
            })

        per_model_results[model_name] = {
            "ROC_AUC_mean": np.mean(aucs), "ROC_AUC_std": np.std(aucs, ddof=1) if len(aucs) > 1 else 0.0,
            "PR_AUC_mean": np.mean(auprcs), "PR_AUC_std": np.std(auprcs, ddof=1) if len(auprcs) > 1 else 0.0,
            "F1_mean": np.mean(f1s), "F1_std": np.std(f1s, ddof=1) if len(f1s) > 1 else 0.0,
            "Sensitivity_mean": np.mean(sens), "Sensitivity_std": np.std(sens, ddof=1) if len(sens) > 1 else 0.0,
            "Specificity_mean": np.mean(specs), "Specificity_std": np.std(specs, ddof=1) if len(specs) > 1 else 0.0,
            "Brier_mean": np.mean(briers), "Brier_std": np.std(briers, ddof=1) if len(briers) > 1 else 0.0,
        }

    per_model_df = pd.DataFrame(per_model_results).T[
        ["ROC_AUC_mean", "ROC_AUC_std", "PR_AUC_mean", "PR_AUC_std",
         "Sensitivity_mean", "Sensitivity_std", "Specificity_mean", "Specificity_std",
         "F1_mean", "F1_std", "Brier_mean", "Brier_std"]
    ].sort_values("ROC_AUC_mean", ascending=False)

    per_fold_df = pd.DataFrame(per_fold_records)
    return per_model_df, per_fold_df


def pretty_format_means_sds(df: pd.DataFrame):
    """Return a copy with 'mean ± sd' strings for each metric."""
    df_fmt = df.copy()
    for metric in ["ROC_AUC", "PR_AUC", "Sensitivity", "Specificity", "F1", "Brier"]:
        m, s = f"{metric}_mean", f"{metric}_std"
        if m in df_fmt.columns and s in df_fmt.columns:
            df_fmt[metric] = df_fmt.apply(lambda r: f"{r[m]:.3f} ± {r[s]:.3f}", axis=1)
    return df_fmt[["ROC_AUC", "PR_AUC", "Sensitivity", "Specificity", "F1", "Brier"]]


# ----------------------------- Driver -----------------------------

def run_for_dataset(name: str, path: str, n_splits: int = 5, random_state: int = 42,
                    make_plots: bool = True, save_prefix: str = None):
    X, y, df_raw = load_dataset(path)
    prevalence = float(y.mean())
    print(f"[{name}] rows={len(y)}, features={X.shape[1]}, positive rate={prevalence:.3f}")

    lda_diag = lda_assumption_checks(X, y)
    lda_diag_df = pd.DataFrame([lda_diag], index=[name])

    models = build_models(X)
    per_model_df, per_fold_df = evaluate_models(X, y, models, n_splits=n_splits, random_state=random_state)
    pretty = pretty_format_means_sds(per_model_df)

    # Print summaries
    print("\nModel comparison (means ± SD across folds):")
    print(pretty.to_string())
    print("\nPer-fold metrics (head):")
    print(per_fold_df.head(10).to_string(index=False))
    print("\nLDA assumption diagnostics:")
    print(lda_diag_df.to_string())

    # Save CSVs
    if save_prefix is None:
        save_prefix = name
    out1 = f"{save_prefix}_model_comparison.csv"
    out2 = f"{save_prefix}_per_fold_metrics.csv"
    out3 = f"{save_prefix}_lda_diagnostics.csv"
    pretty.to_csv(out1, index=True)
    per_fold_df.to_csv(out2, index=False)
    lda_diag_df.to_csv(out3, index=True)
    print(f"\nSaved: {out1}\nSaved: {out2}\nSaved: {out3}")

    # Optional simple bar plots for ROC AUC and PR AUC
    if make_plots:
        # Extract numeric means for plotting
        plot_df = pretty.copy()
        for col in ["ROC_AUC", "PR_AUC"]:
            plot_df[col] = plot_df[col].str.split("±").str[0].astype(float)
        plt.figure()
        plot_df["ROC_AUC"].plot(kind="bar", title=f"{name} — ROC AUC by model")
        plt.ylabel("ROC AUC")
        plt.tight_layout()
        plt.show()

        plt.figure()
        plot_df["PR_AUC"].plot(kind="bar", title=f"{name} — PR AUC by model")
        plt.ylabel("PR AUC")
        plt.tight_layout()
        plt.show()

    return pretty, per_fold_df, lda_diag_df


if __name__ == "__main__":
    # --- Replace these with your actual paths ---
    DATASETS = {
        "arm_A_5d_60d": "arm_A_5d_60d.csv",
        "arm_B_5d_60d": "arm_B_5d_60d.csv",
    }
    # -------------------------------------------

    for ds_name, ds_path in DATASETS.items():
        print("\n" + "="*80)
        run_for_dataset(ds_name, ds_path, n_splits=5, random_state=42,
                        make_plots=True, save_prefix=ds_name)


# Create bar plots (mean ± SD) for each metric
# Matplotlib only, one chart per figure, no explicit colors or styles.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
#import caas_jupyter_tools

# Data from the user's table
data = {
    "Model": [
        "Random Forest",
        "LDA (shrinkage)",
        "Gradient Boosting",
        "LogReg (L2)",
        "LDA (svd)",
    ],
    "ROC_AUC_mean": [0.881, 0.874, 0.835, 0.755, 0.737],
    "ROC_AUC_sd":   [0.079, 0.052, 0.162, 0.045, 0.040],
    "PR_AUC_mean":  [0.858, 0.832, 0.753, 0.696, 0.676],
    "PR_AUC_sd":    [0.116, 0.119, 0.234, 0.111, 0.101],
    "Sensitivity_mean": [0.850, 0.800, 0.850, 0.850, 0.850],
    "Sensitivity_sd":   [0.137, 0.112, 0.224, 0.137, 0.137],
    "Specificity_mean": [0.975, 0.946, 0.893, 0.754, 0.757],
    "Specificity_sd":   [0.056, 0.074, 0.147, 0.175, 0.146],
    "F1_mean": [0.892, 0.842, 0.827, 0.746, 0.741],
    "F1_sd":   [0.062, 0.053, 0.167, 0.070, 0.012],
    "Brier_mean": [0.126, 0.137, 0.135, 0.193, 0.213],
    "Brier_sd":   [0.029, 0.054, 0.127, 0.060, 0.036],
}
df = pd.DataFrame(data)

# Display table again for convenience
#caas_jupyter_tools.display_dataframe_to_user("Model comparison (means ± SD) — source for bar plots", df.copy())

def bar_with_error(df, metric_prefix, lower_is_better=False, fname_prefix="model_bar"):
    mean_col = f"{metric_prefix}_mean"
    sd_col   = f"{metric_prefix}_sd"
    models   = df["Model"].values
    means    = df[mean_col].values
    sds      = df[sd_col].values
    
    # Create single-plot figure
    fig = plt.figure(figsize=(7.5, 5))
    x = np.arange(len(models))
    plt.bar(x, means, yerr=sds, capsize=4)
    
    # Labels and title
    plt.xticks(x, models, rotation=20, ha='right')
    ylabel = f"{metric_prefix.replace('_',' ')} (mean ± SD)"
    if lower_is_better:
        ylabel += " — lower is better"
    plt.ylabel(ylabel)
    plt.ylim(0.0, 1.0)  # keeps a common scale for interpretability (Brier still fits well here)
    plt.title(f"Model comparison: {metric_prefix.replace('_',' ')}")
    plt.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.6)
    
    # Annotate bars with mean±SD values
    for i, (m, s) in enumerate(zip(means, sds)):
        plt.text(i, m + s + 0.02, f"{m:.3f}±{s:.3f}", ha='center', va='bottom', fontsize=9, rotation=0)
    
    plt.tight_layout()
    png_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{fname_prefix}_{metric_prefix}.png"
    pdf_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{fname_prefix}_{metric_prefix}.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path

# Generate bar plots for each metric
outputs = []
metrics = [
    ("ROC_AUC", False),
    ("PR_AUC", False),
    ("Sensitivity", False),
    ("Specificity", False),
    ("F1", False),
    ("Brier", True),  # lower is better
]

for metric, low_better in metrics:
    outputs.append(bar_with_error(df, metric, lower_is_better=low_better, fname_prefix="model_bar"))

# Also compile into a single multi-page PDF (each metric on its own page; still one chart per page)
multi_pdf_path = "D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/model_barplots_all_metrics.pdf"
with PdfPages(multi_pdf_path) as pdf:
    for metric, low_better in metrics:
        mean_col = f"{metric}_mean"
        sd_col   = f"{metric}_sd"
        models   = df["Model"].values
        means    = df[mean_col].values
        sds      = df[sd_col].values

        fig = plt.figure(figsize=(7.5, 5))
        x = np.arange(len(models))
        plt.bar(x, means, yerr=sds, capsize=4)
        plt.xticks(x, models, rotation=20, ha='right')
        ylabel = f"{metric.replace('_',' ')} (mean ± SD)"
        if low_better:
            ylabel += " — lower is better"
        plt.ylabel(ylabel)
        plt.ylim(0.0, 1.0)
        plt.title(f"Model comparison: {metric.replace('_',' ')}")
        plt.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.6)
        for i, (m, s) in enumerate(zip(means, sds)):
            plt.text(i, m + s + 0.02, f"{m:.3f}±{s:.3f}", ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight", dpi=300)
        plt.close(fig)

# Return the paths
multi_pdf_path, [p for p, _ in outputs], [q for _, q in outputs]




# Adds LD2 (second discriminant) support by computing shrinkage LDA axes via the
# generalized eigenproblem (S_B v = λ S_W v). Produces signed, standardized 
# loadings for LD1 and LD2 (if available) across CV folds for both Arm A and Arm B.
#
# Outcome handling:
# - y_multi: original last-column labels as integers (e.g., {0,1,2}) without collapsing
# - y_bin  : collapsed mapping {1,2}->1 and 0->0
#
# We report LD1/LD2 only for the *multi-class* setting (y_multi). If a dataset has
# only two classes present in all folds, LD2 is not defined (rank(S_B)=1).
#
# Outputs:
# - CSVs with LD1/LD2 loadings (mean ± SD across folds), sorted by |coef_mean|
# - CSV with eigenvalue summaries (mean ± SD of λ and proportion explained) for LD1/LD2
# - The previous Kruskal–Wallis and Chi-square outputs are also generated
#
# This code does not specify matplotlib styles/colors and does not use the internet.

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.covariance import LedoitWolf
from scipy import linalg as la
from scipy import stats

def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def split_X_y(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    y_multi = pd.to_numeric(df.iloc[:, -1], errors="coerce").fillna(0).astype(int)
    y_bin = (y_multi != 0).astype(int)  # {1,2}->1; 0->0
    X = df.iloc[:, :-1].copy()
    return X, y_multi, y_bin

def infer_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols

def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols, cat_cols = infer_feature_types(X)
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    # one-hot; keep dense matrix for downstream algebra
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("onehot", ohe)])
    if len(cat_cols) == 0:
        pre = ColumnTransformer([("num", num_pipe, num_cols)], remainder="drop")
    else:
        pre = ColumnTransformer([("num", num_pipe, num_cols),
                                 ("cat", cat_pipe, cat_cols)], remainder="drop")
    return pre

def get_feature_names(pre: ColumnTransformer, X: pd.DataFrame) -> List[str]:
    names = pre.get_feature_names_out().tolist()
    names = [n.replace("num__", "").replace("cat__", "") for n in names]
    return names

def pooled_within_cov_shrinkage(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Ledoit–Wolf shrinkage estimate of pooled within-class covariance."""
    classes = np.unique(y)
    # Center by class means
    residuals = []
    for c in classes:
        Zc = Z[y == c]
        if Zc.shape[0] <= 1:
            continue
        mu_c = Zc.mean(axis=0, keepdims=True)
        residuals.append(Zc - mu_c)
    if len(residuals) == 0:
        # fallback: global LedoitWolf
        lw = LedoitWolf().fit(Z)
        return lw.covariance_
    R = np.vstack(residuals)
    lw = LedoitWolf().fit(R)
    return lw.covariance_

def between_class_scatter(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    classes = np.unique(y)
    mu = Z.mean(axis=0, keepdims=True)
    S_B = np.zeros((Z.shape[1], Z.shape[1]), dtype=float)
    for c in classes:
        Zc = Z[y == c]
        n_c = Zc.shape[0]
        if n_c == 0:
            continue
        mu_c = Zc.mean(axis=0, keepdims=True)
        diff = (mu_c - mu)
        S_B += n_c * (diff.T @ diff)
    return S_B

def lda_axes_eigendecomp(Z: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Solve S_B v = λ S_W v. Return (eigenvalues desc, eigenvectors columns)."""
    S_W = pooled_within_cov_shrinkage(Z, y)
    S_B = between_class_scatter(Z, y)
    # generalized symmetric eigenproblem
    vals, vecs = la.eigh(S_B, S_W, check_finite=False)
    # sort descending
    idx = np.argsort(vals)[::-1]
    vals = np.real(vals[idx])
    vecs = np.real(vecs[:, idx])
    return vals, vecs

def orient_axis(vec: np.ndarray, Z: np.ndarray, y: np.ndarray, pos_mask: np.ndarray) -> np.ndarray:
    """Orient axis so that mean projection for 'positive' group is larger."""
    proj = Z @ vec
    sign = np.sign(proj[pos_mask].mean() - proj[~pos_mask].mean())
    if sign == 0:
        return vec
    return sign * vec

def shrinkage_lda_loadings_cv_multiclass(X: pd.DataFrame, y_multi: pd.Series,
                                         n_splits: int = 5, random_state: int = 42,
                                         max_components: int = 2) -> Dict[str, pd.DataFrame]:
    """Return dict with LD1 and LD2 loadings (mean ± SD across folds) for multi-class LDA."""
    pre = make_preprocessor(X)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    coef_collect = {k: [] for k in range(max_components)}  # list of coef vectors per comp
    feature_names = None
    eigenvalues = []  # store per-fold eigenvalues

    for fold_idx, (tr, va) in enumerate(skf.split(X, y_multi), start=1):
        # ensure at least 2 classes in the training fold
        y_tr = y_multi.iloc[tr]
        if np.unique(y_tr).size < 2:
            # skip (unlikely with stratified CV)
            continue
        # transform with fold-fitted preprocessor
        Z_tr = pre.fit_transform(X.iloc[tr])
        names = get_feature_names(pre, X)
        if feature_names is None:
            feature_names = names
        # eigen decomposition
        vals, vecs = lda_axes_eigendecomp(Z_tr, y_tr.values)
        eigenvalues.append(vals.copy())
        # number of components definable
        n_comp = min(max_components, np.unique(y_tr).size - 1, vecs.shape[1])
        # Orientation: use binary indicator "positive = (y != 0)" as clinical positive
        pos_mask = (y_tr.values != 0)
        for k in range(n_comp):
            vec_k = vecs[:, k]
            vec_k = orient_axis(vec_k, Z_tr, y_tr.values, pos_mask)
            coef_collect[k].append(vec_k)
        # For missing higher components in low-class folds, append NaNs to keep shapes
        for k in range(n_comp, max_components):
            coef_collect[k].append(np.full(Z_tr.shape[1], np.nan))

    outputs = {}
    # Build per-component loading tables
    for k in range(max_components):
        if len(coef_collect[k]) == 0:
            continue
        C = np.vstack(coef_collect[k])  # folds x features
        mean = np.nanmean(C, axis=0)
        sd   = np.nanstd(C, axis=0, ddof=1)
        df = pd.DataFrame({
            "feature": feature_names,
            f"LD{k+1}_coef_mean": mean,
            f"LD{k+1}_coef_sd": sd,
            f"LD{k+1}_abs_coef_mean": np.abs(mean)
        }).sort_values(f"LD{k+1}_abs_coef_mean", ascending=False).reset_index(drop=True)
        outputs[f"LD{k+1}"] = df

    # Eigenvalue summary (LD1/LD2 means ± SD and explained proportions)
    if len(eigenvalues) > 0:
        # pad eigenvalues arrays to length max_components with NaNs
        max_len = max(len(v) for v in eigenvalues)
        EV = np.full((len(eigenvalues), max_components), np.nan)
        for i, v in enumerate(eigenvalues):
            s = min(len(v), max_components)
            EV[i, :s] = v[:s]
        ev_mean = np.nanmean(EV, axis=0)
        ev_sd   = np.nanstd(EV, axis=0, ddof=1)
        # explained proportions per fold then averaged
        prop_rows = []
        for v in eigenvalues:
            total = np.nansum(v)
            if total <= 0:
                prop_rows.append([np.nan]*max_components)
            else:
                pr = np.full(max_components, np.nan)
                s = min(len(v), max_components)
                pr[:s] = v[:s] / total
                prop_rows.append(pr.tolist())
        PROP = np.array(prop_rows)
        prop_mean = np.nanmean(PROP, axis=0)
        prop_sd   = np.nanstd(PROP, axis=0, ddof=1)
        ev_df = pd.DataFrame({
            "component": [f"LD{i+1}" for i in range(max_components)],
            "eigenvalue_mean": ev_mean,
            "eigenvalue_sd": ev_sd,
            "prop_explained_mean": prop_mean,
            "prop_explained_sd": prop_sd
        })
    else:
        ev_df = pd.DataFrame(columns=["component","eigenvalue_mean","eigenvalue_sd","prop_explained_mean","prop_explained_sd"])

    return outputs, ev_df

def kruskal_by_class(X: pd.DataFrame, y_bin: pd.Series) -> pd.DataFrame:
    # continuous: numeric with >= 10 unique values
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cont_cols = [c for c in num_cols if pd.Series(X[c]).nunique(dropna=True) >= 10]
    rows = []
    for c in cont_cols:
        g0 = X.loc[y_bin==0, c].dropna().values
        g1 = X.loc[y_bin==1, c].dropna().values
        if len(g0)>=3 and len(g1)>=3:
            H, p = stats.kruskal(g0, g1)
            rows.append({"variable": c,
                         "n0": len(g0), "n1": len(g1),
                         "median0": float(np.median(g0)), "median1": float(np.median(g1)),
                         "H": H, "p_value": p})
    out = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    if not out.empty:
        m = len(out)
        ranks = np.arange(1, m+1)
        out["q_value_BH"] = (out["p_value"] * m / ranks).clip(upper=1.0)
        out["q_value_BH"] = out["q_value_BH"].cummin()
    return out

def chisq_selected(df_raw: pd.DataFrame, y_bin: pd.Series, names: List[str]) -> pd.DataFrame:
    cols_lower = {c.lower(): c for c in df_raw.columns}
    chosen = []
    for nm in names:
        if nm.lower() in cols_lower:
            chosen.append(cols_lower[nm.lower()])
        else:
            # partial match
            matches = [c for c in df_raw.columns if nm.lower() in c.lower()]
            if matches:
                chosen.append(matches[0])
    rows = []
    for c in chosen:
        s = df_raw[c]
        as_cat = (s.dtype == "object") or (str(s.dtype).startswith("category")) or (s.nunique(dropna=True) <= 6)
        if as_cat:
            tab = pd.crosstab(s.fillna("NA"), y_bin)
            if tab.shape[1] == 2 and tab.shape[0] >= 2:
                chi2, p, dof, _ = stats.chi2_contingency(tab.values)
                rows.append({"variable": c, "levels": int(tab.shape[0]), "chi2": chi2, "dof": dof, "p_value": p})
        else:
            # treat as continuous -> Kruskal
            g0 = s[y_bin==0].dropna().values; g1 = s[y_bin==1].dropna().values
            if len(g0)>=3 and len(g1)>=3:
                H, p = stats.kruskal(g0, g1)
                rows.append({"variable": c, "levels": np.nan, "chi2": np.nan, "dof": np.nan, "p_value": p, "note": "treated as continuous; Kruskal–Wallis"})
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)

# ---------------- Run for both arms ----------------

paths = {
    "Arm_A_5d_60d": "D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_A_5d_60d.csv",
    "Arm_B_5d_60d": "D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_B_5d_60d.csv",
}

results_index = {}

for label, path in paths.items():
    df = load_raw(path)
    X, y_multi, y_bin = split_X_y(df)

    # Multi-class shrinkage LDA axes (LD1 & LD2) across CV
    load_dict, ev_df = shrinkage_lda_loadings_cv_multiclass(X, y_multi, n_splits=5, random_state=42, max_components=2)

    # Save loadings
    for comp, comp_df in load_dict.items():
        out_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{label}_{comp}_loadings_shrinkageLDA.csv"
        comp_df.to_csv(out_path, index=False)
        results_index[f"{label}_{comp}_loadings"] = out_path

    # Save eigenvalue summary
    ev_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{label}_eigenvalues_shrinkageLDA.csv"
    ev_df.to_csv(ev_path, index=False)
    results_index[f"{label}_eigenvalues"] = ev_path

    # Univariate tests on binary outcome
    kw = kruskal_by_class(X, y_bin)
    kw_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{label}_kruskal_continuous.csv"
    kw.to_csv(kw_path, index=False)
    results_index[f"{label}_kruskal"] = kw_path

    chi = chisq_selected(df.iloc[:, :-1], y_bin, ["age","gender","karn","corm"])
    chi_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{label}_chisq_selected.csv"
    chi.to_csv(chi_path, index=False)
    results_index[f"{label}_chisq"] = chi_path

results_index


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

# ----- helpers -----
def p_to_stars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "ns"

def add_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5)
    ax.text((x1 + x2) / 2.0, y + h, text, ha='center', va='bottom')

def load_Xy(path):
    df = pd.read_csv(path)
    y_raw = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int)
    y = (y_raw != 0).astype(int)  # collapse {1,2}→1; keep 0 as 0
    X = df.iloc[:, :-1].copy()
    return X, y

def split_feature_types(X):
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    # numeric with few levels -> categorical
    cat_candidates = [c for c in num if X[c].nunique(dropna=True) <= 6]
    obj = [c for c in X.columns if c not in num]
    categorical = sorted(set(obj + cat_candidates))
    numeric = [c for c in num if c not in categorical]
    return numeric, categorical

def fdr_bh(pvals):
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranks = np.arange(1, n+1)
    q = np.empty_like(p, dtype=float)
    q[order] = (p[order] * n / ranks)
    q[order] = np.minimum.accumulate(q[order][::-1])[::-1]
    return np.clip(q, 0, 1)

# ----- tests -----
def test_continuous(X, y):
    numeric, _ = split_feature_types(X)
    cont = [c for c in numeric if X[c].nunique(dropna=True) >= 10]
    rows = []
    for feat in cont:
        g0 = X.loc[y==0, feat].dropna().values
        g1 = X.loc[y==1, feat].dropna().values
        if len(g0) >= 3 and len(g1) >= 3:
            H, p = stats.kruskal(g0, g1)
            rows.append({"feature": feat, "type": "continuous",
                         "test": "Kruskal-Wallis", "stat": H, "p_value": p,
                         "median_class0": float(np.median(g0)),
                         "median_class1": float(np.median(g1))})
    out = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    if not out.empty:
        out["q_value"] = fdr_bh(out["p_value"].values)
    return out

def test_categorical(X, y):
    _, categorical = split_feature_types(X)
    rows = []
    for feat in categorical:
        tab = pd.crosstab(X[feat].astype(str).fillna("NA"), y)
        if tab.shape[0] >= 2 and tab.shape[1] == 2:
            chi2, p, dof, _ = stats.chi2_contingency(tab.values)
            rows.append({"feature": feat, "type": "categorical",
                         "test": "Chi-square", "stat": chi2, "dof": dof,
                         "n_levels": tab.shape[0], "p_value": p})
    out = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    if not out.empty:
        out["q_value"] = fdr_bh(out["p_value"].values)
    return out

# ----- plotting -----
def plot_continuous_feature(ax, X, y, feat, p, title_prefix=""):
    data = [X.loc[y==0, feat].dropna().values, X.loc[y==1, feat].dropna().values]
    ax.boxplot(data, widths=0.6)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Alive and well", "Critical"])
    ax.set_ylabel(feat)
    ax.set_title(f"{title_prefix}{feat}")
    ymax = max([np.max(d) if len(d) else 0 for d in data]) if data else 1.0
    ymin = min([np.min(d) if len(d) else 0 for d in data]) if data else 0.0
    h = (ymax - ymin) * 0.1 if ymax > ymin else 1.0
    add_sig_bracket(ax, 1, 2, ymax + h*0.1, h, p_to_stars(p))

def plot_categorical_feature(ax, X, y, feat, p, title_prefix=""):
    tab = pd.crosstab(X[feat].astype(str).fillna("NA"), y)
    lv = tab.index.tolist()
    x = np.arange(len(lv)); width = 0.35
    counts0 = tab[0].values if 0 in tab.columns else np.zeros(len(lv))
    counts1 = tab[1].values if 1 in tab.columns else np.zeros(len(lv))
    ax.bar(x - width/2, counts0, width, label="Alive and well")
    ax.bar(x + width/2, counts1, width, label="Critical")
    ax.set_xticks(x); ax.set_xticklabels(lv, rotation=20, ha='right')
    ax.set_ylabel("Count")
    ax.set_title(f"{title_prefix}{feat}")
    ax.legend()
    ymax = max((counts0 + counts1).max(), 1)
    h = ymax * 0.1
    add_sig_bracket(ax, x[0]-width, x[-1]+width, ymax + h*0.1, h, p_to_stars(p))

def make_plots_for_arm(csv_path, arm_label, alpha=0.05, max_levels_for_plot=12):
    X, y = load_Xy(csv_path)
    cont = test_continuous(X, y)
    cat  = test_categorical(X, y)

    tests = pd.concat([cont, cat], ignore_index=True)
    # keep significant by FDR if available, else raw p
    if "q_value" in tests.columns and tests["q_value"].notna().any():
        sig = tests[tests["q_value"] <= alpha].copy()
    else:
        sig = tests[tests["p_value"] <= alpha].copy()

    # drop categorical features with too many levels (hard to read)
    if not sig.empty and "n_levels" in sig.columns:
        sig = sig[(sig["type"]=="continuous") | (sig["n_levels"]<=max_levels_for_plot)]

    sig.to_csv(f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{arm_label}_significant_features.csv", index=False)

    pdf_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{arm_label}_sig_features.pdf"
    with PdfPages(pdf_path) as pdf:
        for _, row in sig.iterrows():
            fig = plt.figure(figsize=(7.5, 5))
            ax = plt.gca()
            if row["type"] == "continuous":
                plot_continuous_feature(ax, X, y, row["feature"], row["p_value"], title_prefix=f"{arm_label} — ")
            else:
                plot_categorical_feature(ax, X, y, row["feature"], row["p_value"], title_prefix=f"{arm_label} — ")
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches="tight", dpi=300)
            plt.close(fig)
    return pdf_path

# ----- run for both arms -----
armA_pdf = make_plots_for_arm("D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_A_5d_60d.csv", "Arm_A_5d_60d")
armB_pdf = make_plots_for_arm("D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_B_5d_60d.csv", "Arm_B_5d_60d")

print(armA_pdf, armB_pdf)


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

def p_to_stars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "ns"

def add_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5)
    ax.text((x1+x2)/2.0, y+h, text, ha="center", va="bottom")

def load_Xy(path):
    df = pd.read_csv(path)
    y_raw = pd.to_numeric(df.iloc[:, -1], errors="coerce").fillna(0).astype(int)
    y = (y_raw != 0).astype(int)  # collapse {1,2}→1
    X = df.iloc[:, :-1].copy()
    return X, y

def split_feature_types(X):
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    # numeric with few levels -> categorical
    cat_num = [c for c in num if X[c].nunique(dropna=True) <= 6]
    obj = [c for c in X.columns if c not in num]
    categorical = sorted(set(obj + cat_num))
    numeric = [c for c in num if c not in categorical]
    return numeric, categorical

def test_continuous_rawp(X, y):
    numeric, _ = split_feature_types(X)
    cont = [c for c in numeric if X[c].nunique(dropna=True) >= 10]
    rows = []
    for feat in cont:
        g0 = X.loc[y==0, feat].dropna().values
        g1 = X.loc[y==1, feat].dropna().values
        if len(g0) >= 3 and len(g1) >= 3:
            H, p = stats.kruskal(g0, g1)
            rows.append({"feature": feat, "type": "continuous", "p_value": p})
    return pd.DataFrame(rows)

def test_categorical_rawp(X, y):
    _, categorical = split_feature_types(X)
    rows = []
    for feat in categorical:
        tab = pd.crosstab(X[feat].astype(str).fillna("NA"), y)
        if tab.shape[0] >= 2 and tab.shape[1] == 2:
            chi2, p, dof, _ = stats.chi2_contingency(tab.values)
            rows.append({"feature": feat, "type": "categorical",
                         "p_value": p, "n_levels": tab.shape[0]})
    return pd.DataFrame(rows)

def plot_continuous_feature(ax, X, y, feat, p, title_prefix=""):
    data = [X.loc[y==0, feat].dropna().values, X.loc[y==1, feat].dropna().values]
    ax.boxplot(data, widths=0.6)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Alive and well", "Critical"], rotation=0)  # labels
    ax.set_xlabel("Outcome", fontsize=16)
    ax.set_ylabel(feat, fontsize=16)
    ax.set_title(f"{title_prefix}{feat}", fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=13)  # <- tick font sizes

    ymax = max([np.max(d) if len(d) else 0 for d in data]) if data else 1.0
    ymin = min([np.min(d) if len(d) else 0 for d in data]) if data else 0.0
    h = (ymax - ymin) * 0.1 if ymax > ymin else 1.0
    add_sig_bracket(ax, 1, 2, ymax + h*0.1, h, p_to_stars(p))

def plot_categorical_feature(ax, X, y, feat, p, title_prefix=""):
    tab = pd.crosstab(X[feat].astype(str).fillna("NA"), y)
    levels = tab.index.tolist()
    x = np.arange(len(levels)); width = 0.35
    counts0 = tab[0].values if 0 in tab.columns else np.zeros(len(levels))
    counts1 = tab[1].values if 1 in tab.columns else np.zeros(len(levels))
    ax.bar(x - width/2, counts0, width, label="Alive and well")
    ax.bar(x + width/2, counts1, width, label="Critical")
    ax.set_xticks(x)
    ax.set_xticklabels(levels, rotation=20, ha="right")
    ax.set_xlabel("Level", fontsize=16)
    ax.set_ylabel("Count", fontsize=16)
    ax.set_title(f"{title_prefix}{feat}", fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=13)
    ax.legend()

    ymax = max((counts0 + counts1).max(), 1)
    h = ymax * 0.1
    add_sig_bracket(ax, x[0]-width, x[-1]+width, ymax + h*0.1, h, p_to_stars(p))

def make_rawp_plots(csv_path, arm_label, alpha=0.05, max_levels_for_plot=12):
    X, y = load_Xy(csv_path)
    cont = test_continuous_rawp(X, y)
    cat  = test_categorical_rawp(X, y)
    tests = pd.concat([cont, cat], ignore_index=True)
    sig = tests[tests["p_value"] <= alpha].copy()
    if "n_levels" in sig.columns:
        sig = sig[(sig["type"]=="continuous") | (sig["n_levels"]<=max_levels_for_plot)]
    sig.to_csv(f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{arm_label}_significant_features_rawP.csv", index=False)

    pdf_path = f"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/{arm_label}_sig_features_rawP.pdf"
    with PdfPages(pdf_path) as pdf:
        for _, row in sig.iterrows():
            fig = plt.figure(figsize=(7.5, 5)); ax = plt.gca()
            if row["type"] == "continuous":
                plot_continuous_feature(ax, X, y, row["feature"], row["p_value"], title_prefix=f"{arm_label} — ")
            else:
                plot_categorical_feature(ax, X, y, row["feature"], row["p_value"], title_prefix=f"{arm_label} — ")
            plt.tight_layout(); pdf.savefig(fig, bbox_inches="tight", dpi=300); plt.close(fig)
    return pdf_path

# Run
armA_pdf = make_rawp_plots("D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_A_5d_60d.csv", "Arm_A_5d_60d")
armB_pdf = make_rawp_plots("D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_B_5d_60d.csv", "Arm_B_5d_60d")
print(armA_pdf, armB_pdf)


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

# ---------- Global font sizing ----------
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12
})

# ---------- Paths ----------
DATA_A = r"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_A_5d_60d.csv"
DATA_B = r"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR/arm_B_5d_60d.csv"
OUT_DIR = r"D:/Dropbox/COVID_MAY_2024/Re_ Article in CoV-2-STs ML/GITHUB_DATA_less_comments_JMIR"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Units dictionary (case-insensitive; includes common synonyms) ----------
UNITS = {
    "age": "0: <50 y, 1: ≥50 y",
    "gender": "1: female, 2: male",
    "karn": "1: 100–90; 2: 80–70; 3: 60–50",
    "karnofsky score": "1: 100–90; 2: 80–70; 3: 60–50",
    "corm": "0: none; 1: ≥1",
    "cov-2-nabs": "µg/mL", "cov_2_nabs": "µg/mL", "con2abs": "µg/mL",
    "ifn-γ": "pg/mL", "ifng": "pg/mL",
    "tnf-α": "pg/mL", "tnfa": "pg/mL",
    "il-10": "pg/mL", "il10": "pg/mL",
    "il-2": "pg/mL",  "il2":  "pg/mL",
    "il-6": "pg/mL",  "il6":  "pg/mL",
    "cd3": "cells/µL", "cd4": "cells/µL", "cd56": "cells/µL", "cd8": "cells/µL",
    "cov-2-sts": "SFC / 5×10⁵ PBMCs", "cov_2_sts": "SFC / 5×10⁵ PBMCs", "cov_2_sts.": "SFC / 5×10⁵ PBMCs",
    "cpk": "units/L", "crp": "g/dL", "dd": "µg/L", "ferrit": "ng/mL", "ldh": "units/L", "wbc": "×10³ cells/µL"
}

def unit_for_feature(name: str) -> str:
    if name is None: 
        return ""
    key = name.lower().strip()
    return UNITS.get(key, "")

# ---------- Helpers ----------
def p_to_stars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "ns"

def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=16):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5)
    ax.text((x1+x2)/2.0, y+h, text, ha="center", va="bottom", fontsize=fontsize)

def load_Xy(path):
    df = pd.read_csv(path)
    y_raw = pd.to_numeric(df.iloc[:, -1], errors="coerce").fillna(0).astype(int)
    y = (y_raw != 0).astype(int)  # collapse {1,2}→1
    X = df.iloc[:, :-1].copy()
    return X, y

def split_feature_types(X: pd.DataFrame):
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_num = [c for c in num if X[c].nunique(dropna=True) <= 6]
    obj = [c for c in X.columns if c not in num]
    categorical = sorted(set(obj + cat_num))
    numeric = [c for c in num if c not in categorical]
    return numeric, categorical

# ---------- Testing (raw p) ----------
def test_continuous_rawp(X, y, only_positive=False, allow_zero=True):
    """
    only_positive=True -> keep only features whose values are all >= 0 (or > 0 if allow_zero=False)
    """
    numeric, _ = split_feature_types(X)
    cont = [c for c in numeric if X[c].nunique(dropna=True) >= 10]

    if only_positive:
        if allow_zero:
            cont = [c for c in cont if (X[c].dropna() >= 0).all()]
        else:
            cont = [c for c in cont if (X[c].dropna() > 0).all()]

    rows = []
    for feat in cont:
        g0 = X.loc[y==0, feat].dropna().values
        g1 = X.loc[y==1, feat].dropna().values
        if len(g0) >= 3 and len(g1) >= 3:
            H, p = stats.kruskal(g0, g1)
            rows.append({"feature": feat, "type": "continuous", "stat": H, "p_value": p})
    return pd.DataFrame(rows)

def test_categorical_rawp(X, y):
    _, categorical = split_feature_types(X)
    rows = []
    for feat in categorical:
        tab = pd.crosstab(X[feat].astype(str).fillna("NA"), y)
        if tab.shape[0] >= 2 and tab.shape[1] == 2:
            chi2, p, dof, _ = stats.chi2_contingency(tab.values)
            rows.append({"feature": feat, "type": "categorical", "stat": chi2, "dof": dof,
                         "n_levels": tab.shape[0], "p_value": p})
    return pd.DataFrame(rows)

# ---------- Plotters (no x-axis label; p-value at top) ----------
def plot_continuous_feature(ax, X, y, feat, stat, p):
    data = [X.loc[y==0, feat].dropna().values, X.loc[y==1, feat].dropna().values]
    ax.boxplot(data, widths=0.6)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Alive and well", "Critical"])

    # y‑axis label with units
    unit = unit_for_feature(feat)
    ylab = f"{feat}" + (f" ({unit})" if unit else "")
    ax.set_ylabel(ylab)

    # p‑value at top
    ax.text(0.5, 1.03, f"Kruskal–Wallis: H={stat:.2f}, p={p:.2g}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=14)

    # --- Force positive y‑axis ---
    # maximum of the data across both classes
    ymax = max((np.max(d) if len(d) else 0) for d in data)
    # ensure some span even if ymax is small
    span = max(ymax, 1.0)
    headroom = 0.25 * span  # space above the tallest box for bracket/stars
    ax.set_ylim(0.0, ymax + headroom)

    # significance bracket
    h = 0.12 * (ax.get_ylim()[1] - 0.0)
    add_sig_bracket(ax, 1, 2, ymax + 0.05 * (ax.get_ylim()[1] - 0.0), h, p_to_stars(p), fontsize=16)


def plot_categorical_feature(ax, X, y, feat, stat, p):
    tab = pd.crosstab(X[feat].astype(str).fillna("NA"), y)
    levels = tab.index.tolist()
    x = np.arange(len(levels)); width = 0.35

    counts0 = tab[0].values if 0 in tab.columns else np.zeros(len(levels))
    counts1 = tab[1].values if 1 in tab.columns else np.zeros(len(levels))

    ax.bar(x - width/2, counts0, width, label="Alive and well")
    ax.bar(x + width/2, counts1, width, label="Critical")
    ax.set_xticks(x); ax.set_xticklabels(levels, rotation=20, ha="right")
    ax.set_ylabel("Count")
    ax.text(0.5, 1.03, f"Chi-square: χ²={stat:.2f}, p={p:.2g}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=14)
    ax.legend()

    # --- Force positive y‑axis ---
    ymax = max((counts0 + counts1).max(), 1.0)
    headroom = 0.25 * ymax
    ax.set_ylim(0.0, ymax + headroom)

    # significance bracket
    h = 0.12 * (ax.get_ylim()[1] - 0.0)
    add_sig_bracket(ax, x[0]-width, x[-1]+width, ymax + 0.05 * (ax.get_ylim()[1] - 0.0),
                    h, p_to_stars(p), fontsize=16)


# ---------- Driver ----------
def make_rawp_plots(csv_path, arm_label, alpha=0.05, max_levels_for_plot=12,
                    only_positive=False, allow_zero=True):
    X, y = load_Xy(csv_path)
    cont = test_continuous_rawp(X, y, only_positive=only_positive, allow_zero=allow_zero)
    cat  = test_categorical_rawp(X, y)

    tests = pd.concat([cont, cat], ignore_index=True)
    sig = tests[tests["p_value"] <= alpha].copy()
    if "n_levels" in sig.columns:
        sig = sig[(sig["type"]=="continuous") | (sig["n_levels"] <= max_levels_for_plot)]

    out_csv = os.path.join(OUT_DIR, f"{arm_label}_significant_features_rawP.csv")
    sig.to_csv(out_csv, index=False)

    out_pdf = os.path.join(OUT_DIR, f"{arm_label}_sig_features_rawP_units.pdf")
    with PdfPages(out_pdf) as pdf:
        for _, row in sig.iterrows():
            fig = plt.figure(figsize=(7.5, 5)); ax = plt.gca()
            if row["type"] == "continuous":
                plot_continuous_feature(ax, X, y, row["feature"], row["stat"], row["p_value"])
            else:
                plot_categorical_feature(ax, X, y, row["feature"], row["stat"], row["p_value"])
            plt.tight_layout(); pdf.savefig(fig, bbox_inches="tight", dpi=300); plt.close(fig)

    print(f"Saved: {out_pdf}\nSaved: {out_csv}")
    return out_pdf, out_csv

# ---- Run (only positive-valued continuous features) ----
make_rawp_plots(DATA_A, "Arm_A_5d_60d", only_positive=True, allow_zero=True)
make_rawp_plots(DATA_B, "Arm_B_5d_60d", only_positive=True, allow_zero=True)
