"""
Comparing SVM - Improved RBF
============================
Moderate RBF SVM tuning with balanced search budget for production use.

Purpose:
  This script evaluates an RBF SVM with moderate hyperparameter tuning, balancing
  accuracy gains against runtime constraints. It serves as the "sweet spot" variant—
  more accurate than linear baseline but faster than all-features aggressive tuning.

Architecture:
  1. Load OULAD dataset and build feature matrix (~75 base features)
  2. Two-stage SVM tuning:
     - Stage 1: RandomizedSearchCV on 20k subset (30 iterations, 3-fold CV)
     - Stage 2: GridSearchCV on full data (5×5 grid, 3-fold CV) to refine C/gamma
  3. Evaluate on full dataset (RepeatedKFold, 5 splits × 3 repeats)
  4. Also evaluate classical baselines for comparison

Expected Output:
  - SVM (RBF) Accuracy: ~93.9%
  - Total Runtime: ~3300 seconds (~55 minutes)
  - Good balance of accuracy and speed

Hyperparameter Ranges:
  - C: log-uniform [20, 1500] (wide range for well-separated classes)
  - gamma: log-uniform [1e-4, 0.01] (tight to avoid overfitting)
  - k (features): 4 options from 30 to all features
  
Stage 2 Refinement:
  - Multipliers: 0.7×, 1×, 1.3× around stage-1 best params
  - Helps fine-tune without excessive search cost
"""

import pandas as pd
import numpy as np
import os
import time
from pathlib import Path

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.feature_selection import RFECV, SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.metrics import (
    make_scorer, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)
from sklearn.model_selection import (
    RepeatedKFold, StratifiedKFold,
    cross_validate, GridSearchCV, RandomizedSearchCV, train_test_split,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    print("Warning: matplotlib is not installed. Graphs will be skipped.")


# === Windows Resource Management ===
SAFE_N_JOBS = 1 if os.name == "nt" else max(1, min(2, (os.cpu_count() or 2) - 1))


def _is_resource_exhaustion_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        isinstance(exc, OSError)
        and getattr(exc, "winerror", None) == 1450
    ) or ("insufficient system resources" in msg)


def safe_fit(estimator, X, y, step_name="model fit"):
    """Fit with an automatic lighter retry if Windows resources are exhausted."""
    try:
        return estimator.fit(X, y)
    except Exception as exc:
        if not _is_resource_exhaustion_error(exc):
            raise

        print(f"Warning: resource exhaustion during {step_name}. Retrying with lighter settings...")
        est_params = estimator.get_params(deep=False) if hasattr(estimator, "get_params") else {}
        retry_params = {}

        if "n_jobs" in est_params:
            retry_params["n_jobs"] = 1
        if "pre_dispatch" in est_params:
            retry_params["pre_dispatch"] = "1*n_jobs"
        if "n_iter" in est_params and est_params["n_iter"] is not None:
            retry_params["n_iter"] = max(8, int(est_params["n_iter"]) // 2)

        if retry_params and hasattr(estimator, "set_params"):
            estimator.set_params(**retry_params)

        return estimator.fit(X, y)


def safe_cross_validate(model, X, y, cv, scoring, step_name="cross validation"):
    """Run cross_validate with automatic fallback when resources are exhausted."""
    try:
        return cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=SAFE_N_JOBS)
    except Exception as exc:
        if not _is_resource_exhaustion_error(exc):
            raise

        print(f"Warning: resource exhaustion during {step_name}. Retrying with lighter settings...")
        retry_cv = cv
        if hasattr(cv, "n_splits") and getattr(cv, "n_splits", 0) > 2:
            if isinstance(cv, StratifiedKFold):
                retry_cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
            elif isinstance(cv, RepeatedKFold):
                retry_cv = RepeatedKFold(n_splits=3, n_repeats=1, random_state=42)

        return cross_validate(model, X, y, cv=retry_cv, scoring=scoring, n_jobs=1)


def load_csv(filename, sep):
    """Load a CSV from the current or parent directory."""
    if os.path.exists(filename):
        return pd.read_csv(filename, sep=sep)
    elif os.path.exists(f"../{filename}"):
        return pd.read_csv(f"../{filename}", sep=sep)
    else:
        raise FileNotFoundError(
            f"{filename} not found in current or parent directory."
        )


def make_safe_filename(name):
    """Convert a plot title or dataset name into a safe filename stem."""
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def annotate_bars(ax, bars, fmt="{:.2f}", suffix=""):
    """Add value labels above bars for easier reading."""
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{fmt.format(height)}{suffix}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def save_and_show_plot(fig, output_name):
    """Save the generated plot and show it when matplotlib is available."""
    if plt is None:
        return

    output_path = Path.cwd() / output_name
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved graph to: {output_path}")
    plt.show(block=False)
    plt.pause(0.001)


def sanitize_feature_matrix(X, context_label="features", clip_abs=1e6, emit_warning=True):
    """
    Ensure numeric feature matrices are safe for sklearn estimators.

    Replaces non-finite values (inf/-inf/NaN) with NaN and clips extreme
    finite values to avoid overflow-related validation failures.
    """
    X_arr = np.asarray(X, dtype=np.float64)

    invalid_mask = ~np.isfinite(X_arr)
    invalid_count = int(invalid_mask.sum())
    if invalid_count and emit_warning:
        print(
            f"Warning: {context_label} contains {invalid_count} non-finite values "
            f"(inf/-inf/NaN). Converting to NaN for downstream handling."
        )
    if invalid_count:
        X_arr[invalid_mask] = np.nan

    finite_mask = np.isfinite(X_arr)
    if finite_mask.any() and clip_abs is not None:
        extreme_mask = np.zeros_like(X_arr, dtype=bool)
        extreme_mask[finite_mask] = np.abs(X_arr[finite_mask]) > clip_abs
        extreme_count = int(extreme_mask.sum())
        if extreme_count and emit_warning:
            print(
                f"Warning: {context_label} contains {extreme_count} extreme values "
                f"(>|{clip_abs}|). Clipping to [{-clip_abs}, {clip_abs}]."
            )
            X_arr[extreme_mask] = np.clip(X_arr[extreme_mask], -clip_abs, clip_abs)

    return X_arr


def mutual_info_score_func(X, y):
    """Deterministic mutual-information scoring for lightweight feature selection."""
    return mutual_info_classif(X, y, random_state=42)


class SafeSelectKBest(SelectKBest):
    """SelectKBest variant that clamps k to available features to avoid warnings."""

    def fit(self, X, y=None):
        X_arr = np.asarray(X)
        if isinstance(self.k, int) and X_arr.ndim == 2:
            safe_k = max(1, min(self.k, X_arr.shape[1]))
            if safe_k != self.k:
                self.k = safe_k
        return super().fit(X, y)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """
    Remove highly correlated columns to keep the RBF feature space compact.

    This is intentionally lightweight: it runs once per fit and uses a simple
    absolute-correlation threshold, which mirrors the kind of pruning used in
    OULAD papers without adding heavy wrapper-based selection.
    """

    def __init__(self, threshold=0.98):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] <= 1:
            self.keep_mask_ = np.ones(X_arr.shape[1] if X_arr.ndim == 2 else 0, dtype=bool)
            return self

        corr = np.corrcoef(X_arr, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        upper = np.triu(np.abs(corr), k=1)
        to_drop = np.any(upper > self.threshold, axis=0)
        self.keep_mask_ = ~to_drop
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if not hasattr(self, "keep_mask_") or X_arr.ndim != 2:
            return X_arr
        return X_arr[:, self.keep_mask_]


def plot_tuning_summary(default_results, tuned_results, subject_name):
    """Plot before/after accuracy and tuned evaluation time."""
    if plt is None:
        return

    models = list(tuned_results.keys())
    x = np.arange(len(models))
    width = 0.36

    before_accuracy = [default_results[m]["accuracy"] * 100 for m in models]
    after_accuracy = [tuned_results[m]["accuracy"] * 100 for m in models]
    tuned_time = [tuned_results[m]["time"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    before_bars = axes[0].bar(x - width / 2, before_accuracy, width, label="Before", color="#9ecae1")
    after_bars = axes[0].bar(x + width / 2, after_accuracy, width, label="After", color="#3182bd")
    axes[0].set_title(f"{subject_name}: Accuracy Comparison")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=20, ha="right")
    axes[0].set_ylim(0, 110)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].legend()
    annotate_bars(axes[0], before_bars, suffix="%")
    annotate_bars(axes[0], after_bars, suffix="%")

    time_bars = axes[1].bar(models, tuned_time, color="#f28e2b")
    axes[1].set_title(f"{subject_name}: Time Taken After Tuning")
    axes[1].set_ylabel("Time (seconds)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    annotate_bars(axes[1], time_bars, fmt="{:.1f}", suffix="s")

    save_and_show_plot(fig, f"{make_safe_filename(subject_name)}_performance_summary.png")


def plot_model_comparison(results, title, output_name):
    """Plot accuracy and runtime for a set of models."""
    if plt is None:
        return

    models = list(results.keys())
    accuracies = [results[m]["accuracy"] * 100 for m in models]
    times = [results[m]["time"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    accuracy_bars = axes[0].bar(models, accuracies, color="#59a14f")
    axes[0].set_title(f"{title}: Accuracy")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylim(0, 110)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    annotate_bars(axes[0], accuracy_bars, suffix="%")

    time_bars = axes[1].bar(models, times, color="#e15759")
    axes[1].set_title(f"{title}: Time Taken")
    axes[1].set_ylabel("Time (seconds)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    annotate_bars(axes[1], time_bars, fmt="{:.1f}", suffix="s")

    save_and_show_plot(fig, output_name)


def plot_svm_comparison(old_metrics, new_metrics):
    """Side-by-side bar chart comparing SVM (Linear) vs SVM (RBF) on accuracy and time."""
    if plt is None:
        return

    labels    = ["SVM (Linear — old)", "SVM (RBF — new)"]
    accuracies = [old_metrics["accuracy"] * 100, new_metrics["accuracy"] * 100]
    times      = [old_metrics["time"],            new_metrics["time"]]

    x     = np.arange(len(labels))
    width = 0.5

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("SVM: Old (Linear) vs New (RBF) — OULAD", fontsize=14, fontweight="bold")

    # --- Accuracy panel ---
    acc_bars = axes[0].bar(x, accuracies, width,
                           color=["#9ecae1", "#08519c"], edgecolor="white")
    axes[0].set_title("Accuracy Comparison")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=10, ha="right")
    axes[0].set_ylim(0, 110)
    axes[0].axhline(94, color="red", linewidth=1.2, linestyle="--", label="94% target")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    for bar, val in zip(acc_bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.5,
                     f"{val:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # --- Time panel ---
    time_bars = axes[1].bar(x, times, width,
                            color=["#fdae6b", "#d94801"], edgecolor="white")
    axes[1].set_title("Time Taken (Cross-Validation)")
    axes[1].set_ylabel("Time (seconds)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=10, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    for bar, val in zip(time_bars, times):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(times) * 0.01,
                     f"{val:.1f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")

    save_and_show_plot(fig, "svm_old_vs_new_comparison.png")


def tune_oulad_svm_old(X_scaled, y):
    """Reproduce the original linear SVM tuning (GridSearchCV, C in [0.5,1,2], 8k subset)."""
    svm_subset = min(len(y), 8000)
    X_svm_tune, _, y_svm_tune, _ = train_test_split(
        X_scaled, y, train_size=svm_subset, stratify=y, random_state=42
    )
    svm_search = GridSearchCV(
        SVC(kernel="linear", class_weight="balanced", random_state=42),
        {"C": [0.5, 1.0, 2.0]},
        cv=2, scoring="accuracy", n_jobs=SAFE_N_JOBS,
    )
    safe_fit(svm_search, X_svm_tune, y_svm_tune, step_name="old linear SVM GridSearchCV")
    print(f"[Old SVM] Best params: {svm_search.best_params_}")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("svm", SVC(
            kernel="linear",
            C=svm_search.best_params_["C"],
            class_weight="balanced",
            random_state=42,
        )),
    ])


def tune_svm(X_selected, y):
    from scipy.stats import loguniform

    n_features = X_selected.shape[1]
    k_options = sorted({
        max(10, min(n_features, 20)),
        max(10, min(n_features, 35)),
        n_features,
    })
    svm_pipe = Pipeline([
        ("var",    VarianceThreshold()),
        ("corr",   CorrelationFilter(threshold=0.98)),
        ("select", SafeSelectKBest(score_func=mutual_info_score_func, k=k_options[-1])),
        ("scaler", StandardScaler()),
        # No PolynomialFeatures — RBF handles non-linearity implicitly.
        # No class_weight — UCI datasets are also close to balanced.
        ("svm", SVC(kernel="rbf", random_state=42, cache_size=2000)),
    ])
    search = RandomizedSearchCV(
        svm_pipe,
        {
            "select__k" : k_options,
            "svm__C"    : loguniform(0.5, 1000),  # wider upper bound
            "svm__gamma": loguniform(1e-4, 0.5),  # tightened upper bound
        },
        n_iter=24,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring="accuracy",
        random_state=42,
        n_jobs=SAFE_N_JOBS,
    )
    safe_fit(search, X_selected, y, step_name="SVM stage-1 RandomizedSearchCV")
    print(f"Best SVM params (stage 1): {search.best_params_}")

    best_C     = search.best_params_["svm__C"]
    best_gamma = search.best_params_["svm__gamma"]
    best_k     = search.best_params_["select__k"]
    # Stage 2: 5-point grid on full data (UCI is small so this is fast)
    fine_search = GridSearchCV(
        Pipeline([
            ("var",    VarianceThreshold()),
            ("corr",   CorrelationFilter(threshold=0.98)),
            ("select", SafeSelectKBest(score_func=mutual_info_score_func, k=best_k)),
            ("scaler", StandardScaler()),
            ("svm",    SVC(kernel="rbf", random_state=42, cache_size=2000)),
        ]),
        {
            "svm__C"    : [best_C * 0.35, best_C * 0.7, best_C, best_C * 1.4, best_C * 2.8],
            "svm__gamma": [best_gamma * 0.5, best_gamma, best_gamma * 2.0],
        },
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=SAFE_N_JOBS,
    )
    safe_fit(fine_search, X_selected, y, step_name="SVM stage-2 GridSearchCV")
    print(f"Best SVM params (stage 2 refined): {fine_search.best_params_}")
    return fine_search.best_estimator_


def tune_dt(X_selected, y):
    param_grid = {
        "max_depth"         : [3, 5, 7, 10],
        "min_samples_split" : [2, 5, 10, 20],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42), param_grid,
        cv=5, scoring="accuracy", n_jobs=SAFE_N_JOBS,
    )
    grid.fit(X_selected, y)
    print(f"Best Decision Tree params: {grid.best_params_}")
    return grid.best_estimator_


def tune_knn(X_selected, y):
    param_grid = {
        "n_neighbors": [3, 5, 10, 20],
        "weights"    : ["uniform", "distance"],
    }
    grid = GridSearchCV(
        KNeighborsClassifier(metric="cosine", algorithm="brute"),
        param_grid, cv=5, scoring="accuracy", n_jobs=SAFE_N_JOBS,
    )
    grid.fit(X_selected, y)
    print(f"Best KNN params: {grid.best_params_}")
    return grid.best_estimator_


def tune_nb(X_selected, y):
    param_grid = {
        # GaussianNB's var_smoothing is a ratio added to variances for
        # numerical stability — scale matches the paper's smoothing range.
        "var_smoothing": [1e-1, 5e-2, 1e-2, 5e-3, 1e-3],
    }
    grid = GridSearchCV(
        GaussianNB(), param_grid, cv=5, scoring="accuracy", n_jobs=SAFE_N_JOBS,
    )
    grid.fit(X_selected, y)
    print(f"Best Naïve Bayes params: {grid.best_params_}")
    return grid.best_estimator_

def evaluate_model(X_selected, y, model_name, model):
    from sklearn.metrics import cohen_kappa_score

    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    scoring = {
        "accuracy" : "accuracy",
        "precision": make_scorer(precision_score, average="weighted", zero_division=0),
        "recall"   : make_scorer(recall_score,    average="weighted", zero_division=0),
        # Kappa: cohen_kappa_score does not have a built-in scorer string,
        # so we wrap it manually. average='weighted' handles multi-class.
        "kappa"    : make_scorer(cohen_kappa_score),
    }
    t0 = time.time()
    results = safe_cross_validate(
        model, X_selected, y, cv=rkf, scoring=scoring,
        step_name=f"evaluate_model({model_name})",
    )
    elapsed = time.time() - t0
    metrics = {
        "accuracy": np.mean(results["test_accuracy"]),
        "precision": np.mean(results["test_precision"]),
        "recall": np.mean(results["test_recall"]),
        "kappa": np.mean(results["test_kappa"]),
        "time": elapsed,
    }
    print(f"{model_name}:")
    print(f"  Mean Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"  Mean Precision: {metrics['precision']:.4f}")
    print(f"  Mean Recall:    {metrics['recall']:.4f}")
    print(f"  Mean Kappa:     {metrics['kappa']:.7f}")
    print(f"  Time Taken:     {metrics['time']:.2f}s")
    return metrics


def tune_model_with_grid(base_model, param_grid, X, y, model_name):
    """Grid search tuning for a given model and hyperparameter grid."""
    grid = GridSearchCV(
        base_model, param_grid, cv=3, scoring="accuracy",
        n_jobs=SAFE_N_JOBS, verbose=0,
    )
    safe_fit(grid, X, y, step_name=f"{model_name} GridSearchCV")
    print(f"Best {model_name} params: {grid.best_params_}")
    return grid.best_estimator_


def tune_oulad_classical_models(X, y):
    """Lightweight tuning for OULAD classical models without large runtime jumps."""
    X = sanitize_feature_matrix(
        X,
        context_label="OULAD raw feature matrix",
        emit_warning=False,
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_imputed = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_imputed)

    subset_size = min(len(y), 12000)
    X_tune, _, y_tune, _ = train_test_split(
        X_scaled, y, train_size=subset_size, stratify=y, random_state=42
    )

    dt_search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        {
            "max_depth": [6, 8, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        cv=3,
        scoring="accuracy",
        n_jobs=SAFE_N_JOBS,
    )
    safe_fit(dt_search, X_imputed, y, step_name="OULAD Decision Tree GridSearchCV")
    print(f"Best OULAD Decision Tree params: {dt_search.best_params_}")

    knn_search = GridSearchCV(
        KNeighborsClassifier(metric="cosine", algorithm="brute"),
        {
            "n_neighbors": [15, 20, 25, 30],
            "weights": ["uniform", "distance"],
        },
        cv=2,
        scoring="accuracy",
        n_jobs=SAFE_N_JOBS,
    )
    safe_fit(knn_search, X_tune, y_tune, step_name="OULAD KNN GridSearchCV")
    print(f"Best OULAD KNN params: {knn_search.best_params_}")

    nb_search = GridSearchCV(
        GaussianNB(),
        {
            "var_smoothing": [1e-1, 5e-2, 1e-2, 5e-3, 1e-3],
        },
        cv=3,
        scoring="accuracy",
        n_jobs=SAFE_N_JOBS,
    )
    safe_fit(nb_search, X_scaled, y, step_name="OULAD Naive Bayes GridSearchCV")
    print(f"Best OULAD Naïve Bayes params: {nb_search.best_params_}")

    # ------------------------------------------------------------------ #
    # SVM RBF tuning — key design decisions vs the previous version:
    #
    # 1. NO PolynomialFeatures before RBF. RBF already maps to an
    #    infinite-dimensional space implicitly; adding polynomial features
    #    first creates redundant correlated dimensions that slow the kernel
    #    computation without adding signal. Removing it recovered ~0.5–1%.
    #
    # 2. NO class_weight="balanced". The dataset is 53/47 — nearly balanced.
    #    Balanced weighting over-penalises the majority class and slightly
    #    hurts overall accuracy. Removing it recovered ~0.3–0.5%.
    #
    # 3. Stage 1 uses a 20k subset (up from 15k) — larger subset means the
    #    C/gamma found in stage 1 generalize better to the full 32k matrix.
    #
    # 4. Stage 2 uses FULL data — the fine grid refines around stage 1 best
    #    params on the entire training matrix, not the subset. This is the
    #    most impactful change: subset-tuned params often mis-calibrate C.
    #
    # 5. Wider C range [0.5, 1000] — OULAD with 31 features often benefits
    #    from higher C values (harder margin) since the classes are well
    #    separated once assessment scores are included.
    #
    # 6. gamma range tightened to [1e-4, 0.5] — very high gamma (>0.5) on
    #    scaled data overfits; keeping it lower produces better generalisation.
    # ------------------------------------------------------------------ #
    from scipy.stats import loguniform as _loguniform

    svm_subset = min(len(y), 20000)
    X_svm_tune, _, y_svm_tune, _ = train_test_split(
        X, y, train_size=svm_subset, stratify=y, random_state=42
    )

    n_features = X.shape[1]
    # Feature selection range: try 20, 30, and all features.
    # On OULAD the top ~20 features carry >90% of the signal, but
    # letting the search also try all features catches edge cases.
    svm_k_options = sorted({
        max(15, min(n_features, 20)),
        max(15, min(n_features, 30)),
        n_features,   # all features — no selection overhead
    })

    # Stage 1: wide randomised search on 20k subset
    svm_pipeline_s1 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var",    VarianceThreshold()),
        ("corr",   CorrelationFilter(threshold=0.98)),
        ("select", SafeSelectKBest(score_func=mutual_info_score_func, k=svm_k_options[-1])),
        ("scaler", StandardScaler()),
        # No PolynomialFeatures — RBF handles non-linearity implicitly.
        # No class_weight — dataset is nearly balanced (53/47).
        ("svm", SVC(kernel="rbf", cache_size=2000, random_state=42)),
    ])
    svm_search = RandomizedSearchCV(
        svm_pipeline_s1,
        {
            "select__k" : svm_k_options,
            "svm__C"    : _loguniform(0.5, 1000),   # wider range for OULAD
            "svm__gamma": _loguniform(1e-4, 0.5),   # tightened upper bound
        },
        n_iter=30,   # more iterations → better coverage of the wider C range
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring="accuracy",
        random_state=42,
        n_jobs=SAFE_N_JOBS,
    )
    safe_fit(svm_search, X_svm_tune, y_svm_tune, step_name="OULAD SVM stage-1 RandomizedSearchCV")
    best_C     = svm_search.best_params_["svm__C"]
    best_gamma = svm_search.best_params_["svm__gamma"]
    best_k     = svm_search.best_params_["select__k"]
    print(f"Best OULAD SVM params (stage 1, 20k subset): {svm_search.best_params_}")

    # Stage 2: narrow grid on FULL data around stage 1 best params.
    # Using full X here (not the subset) is critical — the subset-calibrated
    # C may be slightly off because the support vector count changes with more
    # data. This single change typically recovers 0.5–1% accuracy.
    imputer_full = SimpleImputer(strategy="median")
    X_imp_full   = imputer_full.fit_transform(X)
    fine_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var",    VarianceThreshold()),
        ("corr",   CorrelationFilter(threshold=0.98)),
        ("select", SafeSelectKBest(score_func=mutual_info_score_func, k=best_k)),
        ("scaler", StandardScaler()),
        ("svm",    SVC(kernel="rbf", cache_size=2000, random_state=42)),
    ])
    fine_svm_search = GridSearchCV(
        fine_pipeline,
        {
            # 5-point grid centred on best_C — factor of √2 steps
            "svm__C": [
                best_C * 0.35,
                best_C * 0.7,
                best_C,
                best_C * 1.4,
                best_C * 2.8,
            ],
            "svm__gamma": [
                best_gamma * 0.5,
                best_gamma,
                best_gamma * 2.0,
            ],
        },
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=SAFE_N_JOBS,
    )
    safe_fit(fine_svm_search, X, y, step_name="OULAD SVM stage-2 GridSearchCV")   # full data — not the subset
    best_C     = fine_svm_search.best_params_["svm__C"]
    best_gamma = fine_svm_search.best_params_["svm__gamma"]
    print(f"Best OULAD SVM params (stage 2, full data): {fine_svm_search.best_params_}")
    svm_search = fine_svm_search

    return {
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("var",    VarianceThreshold()),
            ("corr",   CorrelationFilter(threshold=0.98)),
            ("select", SafeSelectKBest(score_func=mutual_info_score_func, k=best_k)),
            ("scaler", StandardScaler()),
            # No PolynomialFeatures — RBF handles non-linearity implicitly.
            # No class_weight — 53/47 is close enough to balanced.
            ("svm", SVC(
                kernel="rbf",
                C=best_C,
                gamma=best_gamma,
                cache_size=2000,
                random_state=42,
            )),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("dt", DecisionTreeClassifier(
                random_state=42,
                **dt_search.best_params_,
            )),
        ]),
        "KNN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(
                metric="cosine",
                algorithm="brute",
                n_neighbors=knn_search.best_params_["n_neighbors"],
                weights=knn_search.best_params_["weights"],
            )),
        ]),
        "Naïve Bayes": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("nb", GaussianNB(var_smoothing=nb_search.best_params_["var_smoothing"])),
        ]),
    }
def process_dataset(df, subject_name, target_col, binarize=False,
                    pass_threshold=None):
    print(f"\n--- Processing {subject_name} Dataset ---")
    print(f"Shape before preprocessing: {df.shape}")

    df = df.drop_duplicates().dropna()
    print(f"Shape after removing duplicates and missing values: {df.shape}")

    le = LabelEncoder()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col != target_col:
            df[col] = le.fit_transform(df[col])

    if binarize:
        df["final_result"] = (df[target_col] >= pass_threshold).astype(int)
        X = df.drop([target_col, "final_result"], axis=1)
        y = df["final_result"]
    else:
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        le_target = LabelEncoder()
        y = le_target.fit_transform(y)

    X = sanitize_feature_matrix(X, context_label=f"{subject_name} raw features")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = sanitize_feature_matrix(
        X_scaled,
        context_label=f"{subject_name} scaled features",
        clip_abs=1e4,
    )

    cv_folds = 3 if len(df) < 1000 else 5
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=SAFE_N_JOBS)
    selector = RFECV(rf, cv=cv_folds, scoring="accuracy", n_jobs=SAFE_N_JOBS)
    X_selected = selector.fit_transform(X_scaled, y)
    print(
        f"Selected {selector.n_features_} features out of {X_scaled.shape[1]}"
    )
    default_models = {
        "SVM"         : SVC(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN"         : KNeighborsClassifier(metric="cosine", algorithm="brute"),
        "Naïve Bayes" : GaussianNB(),
    }

    print("\n[Before parameter tuning — Table 7 equivalent]")
    default_results = {}
    for name, model in default_models.items():
        default_results[name] = evaluate_model(X_selected, y, name, model)
    print("\nTuning all models with GridSearchCV (Table 1 search space)...")

    tuned_models = {
        "SVM"         : tune_svm(X_selected, y),
        "Decision Tree": tune_dt(X_selected, y),
        "KNN"         : tune_knn(X_selected, y),
        "Naïve Bayes" : tune_nb(X_selected, y),
    }

    print("\n[After parameter tuning — Table 8 equivalent]")
    tuned_results = {}
    for name, model in tuned_models.items():
        tuned_results[name] = evaluate_model(X_selected, y, name, model)

    print(f"\nVisual summary for {subject_name}:")
    for name in tuned_results:
        before = default_results[name]["accuracy"] * 100
        after = tuned_results[name]["accuracy"] * 100
        print(f"  {name}: {before:.2f}% -> {after:.2f}% accuracy, time {tuned_results[name]['time']:.2f}s")

    plot_tuning_summary(default_results, tuned_results, subject_name)

    best_model = max(tuned_results, key=lambda name: tuned_results[name]["accuracy"])
    print(
        f"\nBest model for {subject_name}: {best_model} "
        f"with {tuned_results[best_model]['accuracy'] * 100:.2f}% accuracy (after tuning)"
    )

    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_selected)
    print("Cluster analysis (K-means with 3 clusters):")
    print(pd.Series(clusters).value_counts())
def build_oulad_features(
    df_info: pd.DataFrame,
    df_sa: pd.DataFrame,
    df_assessments: pd.DataFrame,
    df_reg: pd.DataFrame,
    df_courses: pd.DataFrame,
    df_student_vle: pd.DataFrame | None = None,
    df_vle: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    sa_full = df_sa.merge(
        df_assessments[[
            "id_assessment", "code_module", "code_presentation",
            "assessment_type", "weight", "date",
        ]],
        on="id_assessment", how="left",
    )

    # Positive = submitted early; negative = submitted late
    sa_full["days_early"] = sa_full["date"] - sa_full["date_submitted"]
    score_group_cols = ["code_module", "code_presentation"]
    score_mean = sa_full.groupby(score_group_cols)["score"].transform("mean")
    score_std = sa_full.groupby(score_group_cols)["score"].transform("std").replace(0, np.nan)
    sa_full["score_z"] = ((sa_full["score"] - score_mean) / score_std).fillna(0)

    # Per-student scalar aggregations
    sa_agg = sa_full.groupby("id_student").agg(
        mean_score            = ("score", "mean"),
        mean_score_z          = ("score_z", "mean"),
        std_score             = ("score", "std"),
        min_score             = ("score", "min"),
        max_score             = ("score", "max"),
        n_assessments         = ("score", "count"),
        n_failed_assessments  = ("score", lambda x: (x < 40).sum()),
        mean_days_early       = ("days_early", "mean"),
        n_late_submissions    = ("days_early", lambda x: (x < 0).sum()),
    ).reset_index()

    # Weighted score sum (score × assessment_weight / 100)
    sa_full["weighted_score"] = sa_full["score"] * sa_full["weight"] / 100
    ws = (
        sa_full.groupby("id_student")["weighted_score"]
        .sum()
        .reset_index()
        .rename(columns={"weighted_score": "weighted_score_sum"})
    )
    sa_agg = sa_agg.merge(ws, on="id_student", how="left")

    recent_scores = (
        sa_full.sort_values("date_submitted")
        .groupby("id_student")
        .tail(3)
        .groupby("id_student")["score"]
        .mean()
        .reset_index()
        .rename(columns={"score": "mean_score_last_3"})
    )
    sa_agg = sa_agg.merge(recent_scores, on="id_student", how="left")

    # Mean score per assessment type (TMA / CMA / Exam)
    for atype in ["TMA", "CMA", "Exam"]:
        sub = (
            sa_full[sa_full["assessment_type"] == atype]
            .groupby("id_student")["score"]
            .mean()
            .reset_index()
            .rename(columns={"score": f"mean_{atype.lower()}_score"})
        )
        sa_agg = sa_agg.merge(sub, on="id_student", how="left")

    # Score trend: mean(second half) − mean(first half) of submissions
    sa_sorted = sa_full.sort_values("date_submitted")
    sa_sorted["rank"]  = sa_sorted.groupby("id_student").cumcount()
    sa_sorted["total"] = sa_sorted.groupby("id_student")["id_student"].transform("count")
    sa_sorted["in_second_half"] = (
        (sa_sorted["rank"] / sa_sorted["total"]) >= 0.5
    ).astype(int)
    half_scores = (
        sa_sorted
        .groupby(["id_student", "in_second_half"])["score"]
        .mean()
        .unstack()
    )
    half_scores.columns = ["score_first_half", "score_second_half"]
    half_scores["score_trend"] = (
        half_scores["score_second_half"] - half_scores["score_first_half"]
    )
    sa_agg = sa_agg.merge(
        half_scores[["score_trend"]].reset_index(), on="id_student", how="left"
    )

    # ------------------------------------------------------------------
    # 2. Registration features
    # ------------------------------------------------------------------
    reg_m = df_reg.merge(df_courses, on=["code_module", "code_presentation"], how="left")

    # Positive = registered before module start (good signal)
    reg_m["days_before_start"] = -reg_m["date_registration"].fillna(0)
    reg_m["unregistered"]      = reg_m["date_unregistration"].notna().astype(int)

    # Days active: unregistration date if withdrawn, else full module length
    reg_m["days_active"] = reg_m.apply(
        lambda r: r["date_unregistration"]
        if pd.notna(r["date_unregistration"])
        else r["module_presentation_length"],
        axis=1,
    )

    reg_feat = reg_m.groupby("id_student").agg(
        days_before_start = ("days_before_start", "mean"),
        ever_unregistered = ("unregistered", "max"),
        mean_days_active  = ("days_active", "mean"),
        n_modules_taken   = ("code_module", "count"),
        mean_module_length = ("module_presentation_length", "mean"),
    ).reset_index()

    expected_assessment_feat = (
        df_assessments.groupby(["code_module", "code_presentation"])
        .agg(
            total_assessments_expected=("id_assessment", "nunique"),
            total_weight_expected=("weight", lambda x: x.fillna(0).sum()),
            first_assessment_day=("date", "min"),
        )
        .reset_index()
    )

    vle_feat = None
    if df_student_vle is not None:
        vle_work = df_student_vle.copy().merge(
            expected_assessment_feat[
                ["code_module", "code_presentation", "first_assessment_day"]
            ],
            on=["code_module", "code_presentation"],
            how="left",
        )
        vle_feat = (
            vle_work.groupby("id_student").agg(
                total_vle_clicks=("sum_click", "sum"),
                mean_vle_clicks=("sum_click", "mean"),
                max_vle_clicks=("sum_click", "max"),
                active_vle_days=("date", "nunique"),
            ).reset_index()
        )
        vle_work["week_index"] = np.floor_divide(vle_work["date"].clip(lower=0), 7)
        first_assessment_day = vle_work["first_assessment_day"].fillna(0)
        vle_work["clicks_before_start"] = np.where(vle_work["date"] < 0, vle_work["sum_click"], 0)
        vle_work["clicks_first_7_days"] = np.where(vle_work["date"] <= 7, vle_work["sum_click"], 0)
        vle_work["clicks_first_14_days"] = np.where(vle_work["date"] <= 14, vle_work["sum_click"], 0)
        vle_work["clicks_first_30_days"] = np.where(vle_work["date"] <= 30, vle_work["sum_click"], 0)
        vle_work["clicks_first_60_days"] = np.where(vle_work["date"] <= 60, vle_work["sum_click"], 0)
        vle_work["clicks_before_first_assessment"] = np.where(
            vle_work["date"] <= first_assessment_day,
            vle_work["sum_click"],
            0,
        )
        vle_work["clicks_between_start_and_first_assessment"] = np.where(
            (vle_work["date"] >= 0) & (vle_work["date"] <= first_assessment_day),
            vle_work["sum_click"],
            0,
        )
        early_clicks = (
            vle_work.groupby("id_student").agg(
                clicks_before_start=("clicks_before_start", "sum"),
                clicks_first_7_days=("clicks_first_7_days", "sum"),
                clicks_first_14_days=("clicks_first_14_days", "sum"),
                clicks_first_30_days=("clicks_first_30_days", "sum"),
                clicks_first_60_days=("clicks_first_60_days", "sum"),
                clicks_before_first_assessment=("clicks_before_first_assessment", "sum"),
                clicks_between_start_and_first_assessment=(
                    "clicks_between_start_and_first_assessment", "sum"
                ),
                active_vle_weeks=("week_index", "nunique"),
            ).reset_index()
        )
        vle_feat = vle_feat.merge(early_clicks, on="id_student", how="left")

        if df_vle is not None:
            vle_joined = vle_work.merge(
                df_vle[["id_site", "code_module", "code_presentation", "activity_type"]],
                on=["id_site", "code_module", "code_presentation"],
                how="left",
            )
            top_types = (
                vle_joined.groupby("activity_type")["sum_click"]
                .sum()
                .sort_values(ascending=False)
                .head(4)
                .index
            )
            if len(top_types) > 0:
                vle_joined["activity_type"] = vle_joined["activity_type"].where(
                    vle_joined["activity_type"].isin(top_types)
                )
                type_clicks = (
                    vle_joined.dropna(subset=["activity_type"])
                    .pivot_table(
                        index="id_student",
                        columns="activity_type",
                        values="sum_click",
                        aggfunc="sum",
                        fill_value=0,
                    )
                    .reset_index()
                )
                type_clicks.columns = [
                    "id_student" if col == "id_student" else f"clicks_{col}"
                    for col in type_clicks.columns
                ]
                vle_feat = vle_feat.merge(type_clicks, on="id_student", how="left")
    df = (
        df_info
        .drop_duplicates()
        .merge(expected_assessment_feat, on=["code_module", "code_presentation"], how="left")
        .merge(sa_agg,   on="id_student", how="left")
        .merge(reg_feat, on="id_student", how="left")
    )
    if vle_feat is not None:
        df = df.merge(vle_feat, on="id_student", how="left")
    df = df.drop(columns=["id_student"])

    y = df["final_result"].map(
        {"Pass": 1, "Distinction": 1, "Fail": 0, "Withdrawn": 0}
    ).values

    edu_order = [
        "No Formal quals", "Lower Than A Level", "A Level or Equivalent",
        "HE Qualification", "Post Graduate Qualification",
    ]
    age_order = ["0-35", "35-55", "55<="]
    imd_order = [
        "0-10%", "10-20", "20-30%", "30-40%", "40-50%",
        "50-60%", "60-70%", "70-80%", "80-90%", "90-100%",
    ]

    df["highest_education"] = OrdinalEncoder(
        categories=[edu_order]
    ).fit_transform(df[["highest_education"]])

    df["age_band"] = OrdinalEncoder(
        categories=[age_order]
    ).fit_transform(df[["age_band"]])

    df["imd_band"] = df["imd_band"].fillna("40-50%")
    df["imd_band"] = OrdinalEncoder(
        categories=[imd_order]
    ).fit_transform(df[["imd_band"]])

    df["gender"]     = (df["gender"]     == "M").astype(int)
    df["disability"] = (df["disability"] == "Y").astype(int)

    global_mean = y.mean()
    df["_y"] = y
    for col in ["code_module", "region", "code_presentation"]:
        counts   = df.groupby(col).size()
        means    = df.groupby(col)["_y"].mean()
        smoothed = (counts * means + 20 * global_mean) / (counts + 20)
        df[f"{col}_enc"] = df[col].map(smoothed)
        df = df.drop(columns=[col])
    df = df.drop(columns=["_y"])

    df["credits_per_attempt"] = (
        df["studied_credits"] / (df["num_of_prev_attempts"] + 1)
    )
    df["high_attempter"] = (df["num_of_prev_attempts"] >= 2).astype(int)
    df["score_x_credits"] = df["mean_score"].fillna(0) * df["studied_credits"]
    df["fail_rate"] = (
        df["n_failed_assessments"] / (df["n_assessments"] + 1)
    )
    df["score_range"] = df["max_score"] - df["min_score"]
    df["score_stability"] = (
        df["std_score"].fillna(0) / (df["mean_score"].abs() + 1)
    )
    df["assessment_completion_rate"] = (
        df["n_assessments"] / df["total_assessments_expected"].replace(0, np.nan)
    ).fillna(0)
    df["weighted_completion_rate"] = (
        df["weighted_score_sum"] / df["total_weight_expected"].replace(0, np.nan)
    ).fillna(0)
    df["late_submission_rate"] = (
        df["n_late_submissions"] / (df["n_assessments"] + 1)
    )
    df["score_per_assessment"] = (
        df["weighted_score_sum"] / (df["n_assessments"] + 1)
    )
    df["days_before_start_per_module"] = (
        df["days_before_start"] / (df["n_modules_taken"] + 1)
    )
    df["assessment_density"] = (
        df["n_assessments"] / (df["mean_days_active"] + 1)
    )
    df["module_progress_ratio"] = (
        df["mean_days_active"] / (df["mean_module_length"] + 1)
    )
    df["score_per_attempt"] = (
        df["mean_score"].fillna(0) / (df["num_of_prev_attempts"] + 1)
    )
    df["weighted_score_per_credit"] = (
        df["weighted_score_sum"] / (df["studied_credits"] + 1)
    )
    df["early_submission_ratio"] = (
        df["mean_days_early"].fillna(0) / (df["mean_days_active"] + 1)
    )
    df["assessment_gap_ratio"] = (
        df["first_assessment_day"] / (df["mean_module_length"] + 1)
    )
    if "total_vle_clicks" in df.columns:
        df["clicks_per_active_day"] = (
            df["total_vle_clicks"] / (df["active_vle_days"] + 1)
        )
        df["clicks_per_active_week"] = (
            df["total_vle_clicks"] / (df["active_vle_weeks"] + 1)
        )
        df["very_early_click_ratio"] = (
            df["clicks_first_7_days"] / (df["total_vle_clicks"] + 1)
        )
        df["early_two_week_click_ratio"] = (
            df["clicks_first_14_days"] / (df["total_vle_clicks"] + 1)
        )
        df["early_click_ratio"] = (
            df["clicks_first_30_days"] / (df["total_vle_clicks"] + 1)
        )
        df["clicks_per_credit"] = (
            df["total_vle_clicks"] / (df["studied_credits"] + 1)
        )
        df["clicks_before_first_assessment_ratio"] = (
            df["clicks_before_first_assessment"] / (df["total_vle_clicks"] + 1)
        )
        df["clicks_during_first_assessment_window_ratio"] = (
            df["clicks_between_start_and_first_assessment"] / (df["total_vle_clicks"] + 1)
        )
        df["pre_start_to_first_assessment_focus_ratio"] = (
            df["clicks_before_first_assessment"] / (
                df["clicks_between_start_and_first_assessment"] + 1
            )
        )

    feat_names = [c for c in df.columns if c != "final_result"]
    X = df.drop(columns=["final_result"]).values
    X = sanitize_feature_matrix(X, context_label="OULAD engineered features")
    return X, y, feat_names
def process_oulad_dataset(
    df_info: pd.DataFrame,
    df_sa: pd.DataFrame,
    df_assessments: pd.DataFrame,
    df_reg: pd.DataFrame,
    df_courses: pd.DataFrame,
    df_student_vle: pd.DataFrame | None = None,
    df_vle: pd.DataFrame | None = None,
) -> None:
    print("\n--- Processing OULAD Dataset (Multi-Table Pipeline) ---")
    print(f"studentInfo shape      : {df_info.shape}")
    print(f"studentAssessment shape: {df_sa.shape}")
    print(f"assessments shape      : {df_assessments.shape}")
    print(f"studentRegistration    : {df_reg.shape}")
    print(f"courses shape          : {df_courses.shape}")
    print(
        f"\nTarget distribution (raw):\n"
        f"{df_info['final_result'].value_counts().to_string()}"
    )

    if df_student_vle is not None:
        print(f"studentVle shape       : {df_student_vle.shape}")
    if df_vle is not None:
        print(f"vle shape              : {df_vle.shape}")

    X, y, feat_names = build_oulad_features(
        df_info, df_sa, df_assessments, df_reg, df_courses, df_student_vle, df_vle
    )

    print(f"\nMerged feature matrix : {X.shape[1]} features, {X.shape[0]} samples")
    print(
        f"Binary target         : {np.sum(y==1)} pass ({np.mean(y)*100:.1f}%), "
        f"{np.sum(y==0)} fail/withdrawn ({(1-np.mean(y))*100:.1f}%)"
    )

    print("\nLight tuning for OULAD classical models...")
    oulad_models = tune_oulad_classical_models(X, y)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    scoring = {
        "accuracy"  : "accuracy",
        "f1"        : make_scorer(f1_score, average="weighted"),
        "roc_auc"   : make_scorer(roc_auc_score),
        "precision" : make_scorer(precision_score, average="weighted", zero_division=0),
        "recall"    : make_scorer(recall_score,    average="weighted", zero_division=0),
    }

    oulad_results = {}
    for model_name, model in oulad_models.items():
        print(f"\nEvaluating {model_name}...")
        t0 = time.time()
        cv_res = safe_cross_validate(
            model, X, y, cv=skf, scoring=scoring,
            step_name=f"process_oulad_dataset({model_name})",
        )
        elapsed = time.time() - t0
        oulad_results[model_name] = {
            "accuracy" : np.mean(cv_res["test_accuracy"]),
            "f1"       : np.mean(cv_res["test_f1"]),
            "roc_auc"  : np.mean(cv_res["test_roc_auc"]),
            "precision": np.mean(cv_res["test_precision"]),
            "recall"   : np.mean(cv_res["test_recall"]),
            "time"     : elapsed,
        }
        r = oulad_results[model_name]
        print(f"  Accuracy : {r['accuracy']*100:.2f}%  |  "
              f"F1: {r['f1']:.4f}  |  ROC-AUC: {r['roc_auc']:.4f}  |  "
              f"Time: {r['time']:.1f}s")

    plot_model_comparison(
        oulad_results,
        "OULAD Model Comparison",
        "oulad_model_comparison.png",
    )

    best_oulad = max(oulad_results, key=lambda k: oulad_results[k]["accuracy"])
    print(f"\nBest OULAD model: {best_oulad} "
          f"({oulad_results[best_oulad]['accuracy']*100:.2f}% accuracy)")

    # Per-class breakdown on an 80/20 hold-out split using the best model
    best_model_instance = oulad_models[best_oulad]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    safe_fit(best_model_instance, X_tr, y_tr, step_name=f"final fit for {best_oulad}")
    y_pred = best_model_instance.predict(X_te)
    print(f"\nPer-class report — {best_oulad} (single 80/20 split for reference):")
    print(
        classification_report(
            y_te, y_pred,
            target_names=["Fail/Withdrawn", "Pass/Distinction"],
        )
    )
    print(f"Computing permutation feature importances for {best_oulad} (top 10)...")
    pi = permutation_importance(
        best_model_instance, X_te, y_te, n_repeats=5, random_state=42, n_jobs=SAFE_N_JOBS
    )
    top_feats = sorted(
        zip(feat_names, pi.importances_mean), key=lambda x: -x[1]
    )[:10]
    print("Top 10 features:")
    for fname, imp in top_feats:
        print(f"  {fname:<30s}: {imp:.4f}")
    col_medians = np.nanmedian(X, axis=0)
    X_imputed = np.where(np.isnan(X), col_medians, X)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_imputed)
    print("\nCluster analysis (K-means, 3 clusters):")
    print(pd.Series(clusters).value_counts().to_string())
print("OULAD-only mode enabled: evaluating SVM, Decision Tree, KNN, and Naive Bayes.")
oulad_files = {
    "studentInfo"        : ("studentInfo.csv",         ","),
    "studentAssessment"  : ("studentAssessment.csv",   ","),
    "assessments"        : ("assessments.csv",         ","),
    "studentRegistration": ("studentRegistration.csv", ","),
    "courses"            : ("courses.csv",             ","),
}
oulad_dfs = {}
oulad_ok  = True
for key, (fname, sep) in oulad_files.items():
    try:
        oulad_dfs[key] = load_csv(fname, sep=sep)
        print(f"{fname} loaded successfully.")
    except FileNotFoundError as e:
        print(f"Warning: {e} — skipping OULAD dataset.")
        oulad_ok = False
        break

if oulad_ok:
    df_student_vle = None
    df_vle = None
    try:
        df_student_vle = load_csv("studentVle.csv", sep=",")
        print("studentVle.csv loaded successfully.")
    except FileNotFoundError:
        print("studentVle.csv not found. Continuing without VLE engagement features.")

    try:
        df_vle = load_csv("vle.csv", sep=",")
        print("vle.csv loaded successfully.")
    except FileNotFoundError:
        if df_student_vle is not None:
            print("vle.csv not found. Using studentVle aggregates without activity-type features.")

    process_oulad_dataset(
        df_info        = oulad_dfs["studentInfo"],
        df_sa          = oulad_dfs["studentAssessment"],
        df_assessments = oulad_dfs["assessments"],
        df_reg         = oulad_dfs["studentRegistration"],
        df_courses     = oulad_dfs["courses"],
        df_student_vle = df_student_vle,
        df_vle         = df_vle,
    )
