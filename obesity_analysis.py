"""Reusable analysis and model-evaluation workflow for the UCI obesity dataset."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import MonteCarloMethod, chi2_contingency, kruskal
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from ucimlrepo import fetch_ucirepo


DATASET_URL = (
    "https://archive.ics.uci.edu/dataset/544/"
    "estimation-of-obesity-levels-based-on-eating-habits-and-physical-condition"
)
TARGET = "NObeyesdad"
RANDOM_STATE = 42
EXPECTED_CLASSES = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
OBESITY_CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
MONTE_CARLO_RESAMPLES = 9999

FEATURE_DESCRIPTIONS = {
    "Gender": "Self-reported gender.",
    "Age": "Age in years.",
    "Height": "Height in metres.",
    "Weight": "Weight in kilograms.",
    "family_history_with_overweight": "Whether a family member has experienced overweight.",
    "FAVC": "Whether high-calorie food is consumed frequently.",
    "FCVC": "Frequency of vegetable consumption.",
    "NCP": "Number of main meals per day.",
    "CAEC": "Frequency of eating food between meals.",
    "SMOKE": "Whether the person smokes.",
    "CH2O": "Daily water-consumption category.",
    "SCC": "Whether daily calorie consumption is monitored.",
    "FAF": "Frequency of physical activity.",
    "TUE": "Time using technological devices.",
    "CALC": "Frequency of alcohol consumption.",
    "MTRANS": "Main mode of transportation.",
}

CATEGORICAL_VALUES = {
    "Gender": ["Female", "Male"],
    "family_history_with_overweight": ["no", "yes"],
    "FAVC": ["no", "yes"],
    "CAEC": ["no", "Sometimes", "Frequently", "Always"],
    "SMOKE": ["no", "yes"],
    "SCC": ["no", "yes"],
    "CALC": ["no", "Sometimes", "Frequently", "Always"],
    "MTRANS": ["Automobile", "Motorbike", "Bike", "Public_Transportation", "Walking"],
}


def create_output_directories(root: Path) -> dict[str, Path]:
    """Create and return the deliverable output directories."""
    paths = {
        "eda": root / "outputs" / "eda",
        "model_comparison": root / "outputs" / "model_comparison",
        "feature_importance": root / "outputs" / "feature_importance",
        "powerbi": root / "outputs" / "powerbi",
        "eda_figures": root / "figures" / "eda",
        "evaluation_figures": root / "figures" / "model_evaluation",
        "importance_figures": root / "figures" / "feature_importance",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def load_dataset(local_csv: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series, Any]:
    """Load UCI dataset 544, or an official downloaded CSV supplied by the user."""
    if local_csv:
        data = pd.read_csv(local_csv)
        if TARGET not in data.columns:
            raise ValueError(f"Local CSV must contain the target column {TARGET!r}.")
        y = data[TARGET].astype("string").rename(TARGET)
        X = data.drop(columns=[TARGET])
        return X, y, None

    repository = fetch_ucirepo(id=544)
    X = repository.data.features.copy()
    y_data = repository.data.targets
    if TARGET not in y_data.columns:
        raise ValueError(f"UCI dataset response does not contain {TARGET!r}.")
    y = y_data[TARGET].astype("string").rename(TARGET)
    return X, y, repository


def feature_dictionary(columns: list[str]) -> pd.DataFrame:
    """Build a concise feature dictionary, retaining unknown attributes explicitly."""
    return pd.DataFrame(
        {
            "feature": columns,
            "description": [
                FEATURE_DESCRIPTIONS.get(column, "Description not provided in local mapping.")
                for column in columns
            ],
            "expected_values": [
                ", ".join(map(str, CATEGORICAL_VALUES[column]))
                if column in CATEGORICAL_VALUES
                else "Numeric or questionnaire-scale value"
                for column in columns
            ],
        }
    )


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _variable_metadata(repository: Any) -> pd.DataFrame:
    if repository is None or not hasattr(repository, "variables"):
        return pd.DataFrame()
    variables = repository.variables
    if isinstance(variables, pd.DataFrame):
        return variables.copy()
    return pd.DataFrame(variables)


def inspect_data(
    X: pd.DataFrame, y: pd.Series, repository: Any, paths: dict[str, Path]
) -> dict[str, Any]:
    """Assess quality and save univariate and bivariate analysis outputs."""
    sns.set_theme(style="whitegrid", context="notebook")
    data = X.copy()
    data[TARGET] = y
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    classes = sorted(y.dropna().astype(str).unique().tolist())
    unexpected_targets = sorted(set(classes) - set(EXPECTED_CLASSES))
    duplicate_mask = data.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())

    missing = data.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = (missing["missing_count"] / len(data) * 100).round(3)
    missing.to_csv(paths["eda"] / "missing_values.csv")

    duplicate_examples = data.loc[duplicate_mask].head(20)
    duplicate_examples.to_csv(paths["eda"] / "duplicate_examples.csv", index=False)

    quality = {
        "records_raw": int(len(data)),
        "input_features": int(X.shape[1]),
        "target": TARGET,
        "classes": classes,
        "missing_cells": int(data.isna().sum().sum()),
        "duplicate_rows": duplicate_count,
        "duplicate_percent": round(duplicate_count / len(data) * 100, 3),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "unexpected_target_labels": unexpected_targets,
    }

    numeric_summary = X[numeric].describe().T
    numeric_summary["median"] = X[numeric].median()
    numeric_summary.to_csv(paths["eda"] / "numeric_descriptive_statistics.csv")
    data_dictionary = feature_dictionary(X.columns.tolist())
    data_dictionary.to_csv(paths["eda"] / "feature_dictionary.csv", index=False)

    variable_metadata = _variable_metadata(repository)
    if not variable_metadata.empty:
        variable_metadata.to_csv(paths["eda"] / "uci_variable_metadata.csv", index=False)

    iqr_rows = []
    for column in numeric:
        q1, q3 = X[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = (X[column] < lower) | (X[column] > upper)
        iqr_rows.append(
            {
                "feature": column,
                "lower_fence": lower,
                "upper_fence": upper,
                "outlier_count": int(outliers.sum()),
                "outlier_percent": round(float(outliers.mean() * 100), 3),
            }
        )
    iqr_report = pd.DataFrame(iqr_rows)
    iqr_report.to_csv(paths["eda"] / "iqr_outlier_summary.csv", index=False)

    expected_ranges = {
        "Age": (0, 120),
        "Height": (0.5, 2.5),
        "Weight": (20, 300),
        "FCVC": (1, 3),
        "NCP": (1, 5),
        "CH2O": (1, 3),
        "FAF": (0, 3),
        "TUE": (0, 2),
    }
    range_rows = []
    for column, (low, high) in expected_ranges.items():
        if column in X:
            invalid = (X[column] < low) | (X[column] > high)
            range_rows.append(
                {"feature": column, "expected_min": low, "expected_max": high,
                 "out_of_range_count": int(invalid.sum())}
            )
    pd.DataFrame(range_rows).to_csv(paths["eda"] / "range_checks.csv", index=False)

    # Univariate numeric distributions and box plots.
    if numeric:
        fig, axes = plt.subplots(len(numeric), 2, figsize=(12, 3.2 * len(numeric)))
        axes = np.atleast_2d(axes)
        for row, column in enumerate(numeric):
            sns.histplot(data=X, x=column, kde=True, ax=axes[row, 0], color="#2878B5")
            axes[row, 0].set(title=f"Distribution of {column}", xlabel=column, ylabel="Count")
            sns.boxplot(data=X, x=column, ax=axes[row, 1], color="#8FC1A9")
            axes[row, 1].set(title=f"IQR view of {column}", xlabel=column)
        _save_figure(fig, paths["eda_figures"] / "numeric_distributions_and_boxplots.png")

    # Category proportions and class distribution.
    category_rows = []
    for column in categorical:
        counts = X[column].value_counts(dropna=False)
        for value, count in counts.items():
            category_rows.append(
                {"feature": column, "category": str(value), "count": int(count),
                 "proportion": float(count / len(X))}
            )
    pd.DataFrame(category_rows).to_csv(paths["eda"] / "categorical_frequencies.csv", index=False)
    unexpected_values = []
    for column in categorical:
        if column in CATEGORICAL_VALUES:
            observed = set(X[column].dropna().astype(str).unique())
            unexpected_values.extend(
                {"feature": column, "unexpected_value": value}
                for value in sorted(observed - set(CATEGORICAL_VALUES[column]))
            )
    pd.DataFrame(unexpected_values, columns=["feature", "unexpected_value"]).to_csv(
        paths["eda"] / "unexpected_categorical_values.csv", index=False
    )

    class_counts = y.value_counts().reindex(classes, fill_value=0)
    class_distribution = class_counts.rename_axis(TARGET).reset_index(name="count")
    class_distribution["percent"] = class_distribution["count"] / len(y) * 100
    class_distribution.to_csv(paths["eda"] / "class_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=class_distribution, x=TARGET, y="count", hue=TARGET, legend=False, ax=ax,
                palette="viridis")
    ax.set(title="Distribution of obesity categories", xlabel="Obesity category", ylabel="Records")
    ax.tick_params(axis="x", rotation=35)
    _save_figure(fig, paths["eda_figures"] / "target_class_distribution.png")

    for column in categorical:
        table = X[column].value_counts(dropna=False).rename_axis(column).reset_index(name="count")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=table, x=column, y="count", hue=column, legend=False, ax=ax,
                    palette="crest")
        ax.set(title=f"Category counts: {column}", xlabel=column, ylabel="Count")
        ax.tick_params(axis="x", rotation=30)
        _save_figure(fig, paths["eda_figures"] / f"category_{column}.png")

    # Bivariate numeric correlations and selected scatter plots.
    if len(numeric) > 1:
        for method in ("pearson", "spearman"):
            correlation = X[numeric].corr(method=method)
            correlation.to_csv(
                paths["eda"] / f"{method}_correlation.csv", index_label="feature"
            )
            fig, ax = plt.subplots(figsize=(11, 8))
            sns.heatmap(correlation, cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
            ax.set_title(f"{method.title()} correlations between numeric features")
            _save_figure(fig, paths["eda_figures"] / f"{method}_correlation_heatmap.png")

    scatter_pairs = [("Age", "Weight"), ("Height", "Weight"), ("Age", "Height")]
    for x_col, y_col in scatter_pairs:
        if x_col in X and y_col in X:
            plot_data = X[[x_col, y_col]].copy()
            plot_data[TARGET] = y.astype(str).values
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.scatterplot(data=plot_data, x=x_col, y=y_col, hue=TARGET, alpha=0.7, ax=ax)
            ax.set_title(f"{y_col} versus {x_col} by obesity category")
            _save_figure(fig, paths["eda_figures"] / f"scatter_{x_col.lower()}_{y_col.lower()}.png")

    # Numerical features grouped by target.
    if numeric:
        fig, axes = plt.subplots(len(numeric), 1, figsize=(11, 3.5 * len(numeric)))
        axes = np.atleast_1d(axes)
        plot_data = X[numeric].copy()
        plot_data[TARGET] = y.astype(str).values
        for ax, column in zip(axes, numeric):
            sns.boxplot(data=plot_data, x=TARGET, y=column, hue=TARGET, legend=False, ax=ax)
            ax.set_title(f"{column} by obesity category")
            ax.tick_params(axis="x", rotation=35)
        _save_figure(fig, paths["eda_figures"] / "numeric_features_by_class.png")

    # Categorical cross-tabs and normalized heatmaps.
    crosstab_rows = []
    for column in categorical:
        counts = pd.crosstab(X[column].fillna("Missing"), y, dropna=False)
        normalized = pd.crosstab(
            X[column].fillna("Missing"), y, normalize="index", dropna=False
        )
        counts.to_csv(paths["eda"] / f"crosstab_{column}.csv")
        normalized.to_csv(paths["eda"] / f"crosstab_percent_{column}.csv")
        for category, row in normalized.iterrows():
            for obesity_class, percentage in row.items():
                crosstab_rows.append(
                    {"feature": column, "category": str(category),
                     "obesity_category": str(obesity_class), "row_proportion": float(percentage)}
                )
        fig, ax = plt.subplots(figsize=(10, max(3, 0.45 * len(normalized))))
        sns.heatmap(normalized, annot=True, fmt=".0%", cmap="YlGnBu", ax=ax)
        ax.set(title=f"Obesity category proportions by {column}", xlabel=TARGET, ylabel=column)
        _save_figure(fig, paths["eda_figures"] / f"target_by_{column}.png")
    pd.DataFrame(crosstab_rows).to_csv(paths["eda"] / "categorical_target_proportions.csv", index=False)

    quality["iqr_outlier_features"] = iqr_report.loc[
        iqr_report["outlier_count"] > 0, "feature"
    ].tolist()
    quality["range_violations"] = int(
        pd.DataFrame(range_rows)["out_of_range_count"].sum()
    ) if range_rows else 0
    (paths["eda"] / "data_quality_summary.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )
    return {
        "quality": quality,
        "numeric": numeric,
        "categorical": categorical,
        "classes": classes,
        "dictionary": data_dictionary,
        "metadata": variable_metadata,
        "iqr": iqr_report,
        "class_distribution": class_distribution,
        "numeric_summary": numeric_summary,
    }


def statistical_analysis(
    X: pd.DataFrame, y: pd.Series, results: dict[str, Any], paths: dict[str, Path]
) -> dict[str, pd.DataFrame]:
    """Run association tests and adjust their p-values across all tested features."""
    data = X.copy()
    data[TARGET] = y
    numeric = results["numeric"]
    categorical = results["categorical"]
    groups = data.groupby(TARGET, observed=False)

    grouped = groups[numeric].agg(["mean", "median", "std", "min", "max"])
    if numeric:
        grouped.to_csv(paths["eda"] / "numeric_statistics_by_class.csv")
        iqr = groups[numeric].quantile(0.75) - groups[numeric].quantile(0.25)
        iqr.to_csv(paths["eda"] / "numeric_iqr_by_class.csv")

    numeric_tests = []
    for column in numeric:
        samples = [group[column].dropna().to_numpy() for _, group in groups]
        samples = [sample for sample in samples if len(sample)]
        if len(samples) >= 2:
            statistic, p_value = kruskal(*samples)
            n = sum(map(len, samples))
            k = len(samples)
            epsilon_squared = max(0.0, (statistic - k + 1) / (n - k))
            numeric_tests.append(
                {
                    "feature": column,
                    "test": "Kruskal-Wallis",
                    "test_method": "Asymptotic",
                    "statistic": statistic,
                    "p_value_raw": float(p_value),
                    "p_value_underflow": bool(p_value == 0),
                    "effect_size_epsilon_squared": epsilon_squared,
                }
            )
    numeric_test_table = pd.DataFrame(numeric_tests)

    categorical_tests = []
    for index, column in enumerate(categorical):
        table = pd.crosstab(X[column].fillna("Missing"), y)
        _, asymptotic_p_value, _, expected = chi2_contingency(table, correction=False)
        small_expected_cells = int((expected < 5).sum())
        if small_expected_cells:
            test_method = f"Monte Carlo ({MONTE_CARLO_RESAMPLES} resamples)"
            result = chi2_contingency(
                table,
                correction=False,
                method=MonteCarloMethod(
                    n_resamples=MONTE_CARLO_RESAMPLES,
                    rng=np.random.default_rng(RANDOM_STATE + index),
                ),
            )
            statistic, p_value = result.statistic, result.pvalue
        else:
            test_method = "Pearson chi-square asymptotic"
            statistic, p_value = chi2_contingency(table, correction=False)[:2]
        n = table.to_numpy().sum()
        denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
        cramers_v = float(np.sqrt(statistic / denominator)) if denominator > 0 else np.nan
        categorical_tests.append(
            {
                "feature": column,
                "test": "Pearson chi-square",
                "test_method": test_method,
                "statistic": float(statistic),
                "p_value_raw": float(p_value),
                "asymptotic_p_value": float(asymptotic_p_value),
                "p_value_underflow": bool(p_value == 0),
                "effect_size_cramers_v": cramers_v,
                "minimum_expected_count": float(expected.min()),
                "expected_count_below_5_cells": small_expected_cells,
            }
        )

    all_tests = pd.concat(
        [numeric_test_table, pd.DataFrame(categorical_tests)],
        keys=["numeric", "categorical"],
        names=["feature_type", "row"],
    ).reset_index(level="feature_type")
    all_tests["p_value_adjusted"] = _benjamini_hochberg(
        all_tests["p_value_raw"].to_numpy(dtype=float)
    )
    all_tests["p_value"] = all_tests["p_value_raw"]
    all_tests["p_value_adjustment"] = "Benjamini-Hochberg across numeric and categorical tests"
    numeric_test_table = (
        all_tests.loc[all_tests["feature_type"] == "numeric"]
        .drop(columns="feature_type")
        .sort_values("p_value_adjusted")
        .reset_index(drop=True)
    )
    categorical_test_table = (
        all_tests.loc[all_tests["feature_type"] == "categorical"]
        .drop(columns="feature_type")
        .sort_values("p_value_adjusted")
        .reset_index(drop=True)
    )
    numeric_test_table.to_csv(paths["eda"] / "numeric_association_tests.csv", index=False)
    categorical_test_table.to_csv(
        paths["eda"] / "categorical_association_tests.csv", index=False
    )

    return {"grouped": grouped, "numeric_tests": numeric_test_table,
            "categorical_tests": categorical_test_table}


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values, preserving input order."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    valid_values = values[valid]
    if not valid_values.size:
        return adjusted
    order = np.argsort(valid_values)
    ranked = valid_values[order]
    ranks = np.arange(1, len(ranked) + 1, dtype=float)
    ranked_adjusted = np.minimum.accumulate(
        (ranked * len(ranked) / ranks)[::-1]
    )[::-1]
    restored = np.empty_like(ranked_adjusted)
    restored[order] = np.clip(ranked_adjusted, 0, 1)
    adjusted[valid] = restored
    return adjusted


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build train-fitted imputing, scaling, and encoding transformations."""
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric_pipeline, numeric), ("categorical", categorical_pipeline, categorical)],
        remainder="drop",
    )


def model_pipelines(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Return baseline and requested classifiers with identical preprocessing."""
    models = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, min_samples_leaf=2),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "MLP (128, 64)": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=RANDOM_STATE,
            early_stopping=True,
            validation_fraction=0.1,
        ),
    }
    return {
        name: Pipeline([("preprocess", build_preprocessor(X)), ("model", estimator)])
        for name, estimator in models.items()
    }


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _parameter_grids() -> dict[str, dict[str, list[Any]]]:
    return {
        "Logistic Regression": {"model__C": [0.1, 1.0, 10.0]},
        "Decision Tree": {
            "model__max_depth": [4, 8, None],
            "model__min_samples_leaf": [1, 3],
        },
        "Random Forest": {
            "model__n_estimators": [150, 250],
            "model__max_depth": [None, 12],
            "model__min_samples_leaf": [1, 2],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 150],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        },
        "MLP (128, 64)": {
            "model__alpha": [0.0001, 0.001],
            "model__hidden_layer_sizes": [(128, 64), (64, 32)],
        },
    }


def _aggregate_outer_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    metric_names = [
        "accuracy",
        "f1_macro",
        "f1_weighted",
        "balanced_accuracy",
    ]
    rows = []
    for model_name, group in fold_results.groupby("model", sort=False):
        row: dict[str, Any] = {
            "model": model_name,
            "tuned": bool(group["tuned"].iloc[0]),
            "outer_folds": int(len(group)),
            "cv_strategy": "Nested stratified 5-fold outer / 3-fold inner",
            "training_time_seconds": float(group["training_time_seconds"].mean()),
            "evaluation_time_seconds": float(group["evaluation_time_seconds"].mean()),
        }
        for metric in metric_names:
            row[f"cv_{metric}_mean"] = float(group[metric].mean())
            row[f"cv_{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Compare nested-CV models, select on outer folds, then evaluate the test set once."""
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    parameter_grids = _parameter_grids()
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_rows: list[dict[str, Any]] = []
    tuning_rows = []
    outer_models: list[dict[str, Pipeline]] = []
    outer_validation: list[tuple[pd.DataFrame, pd.Series]] = []

    for outer_fold, (train_indices, validation_indices) in enumerate(
        outer_cv.split(X_train, y_train), start=1
    ):
        X_outer_train = X_train.iloc[train_indices]
        y_outer_train = y_train.iloc[train_indices]
        X_outer_validation = X_train.iloc[validation_indices]
        y_outer_validation = y_train.iloc[validation_indices]
        pipelines = model_pipelines(X_outer_train)
        inner_cv = StratifiedKFold(
            n_splits=3, shuffle=True, random_state=RANDOM_STATE + outer_fold
        )
        inner_folds = list(inner_cv.split(X_outer_train, y_outer_train))
        fold_models: dict[str, Pipeline] = {}

        def record_validation(
            model_name: str,
            estimator: Pipeline,
            tuned: bool,
            training_seconds: float,
        ) -> None:
            evaluation_started = time.perf_counter()
            predictions = estimator.predict(X_outer_validation)
            metrics = _classification_metrics(y_outer_validation, predictions)
            evaluation_seconds = time.perf_counter() - evaluation_started
            fold_rows.append(
                {
                    "outer_fold": outer_fold,
                    "model": model_name,
                    "tuned": tuned,
                    **metrics,
                    "training_time_seconds": training_seconds,
                    "evaluation_time_seconds": evaluation_seconds,
                }
            )
            fold_models[model_name] = estimator

        for name, estimator in pipelines.items():
            fitted_model = clone(estimator)
            training_started = time.perf_counter()
            fitted_model.fit(X_outer_train, y_outer_train)
            training_seconds = time.perf_counter() - training_started
            record_validation(name, fitted_model, False, training_seconds)

        for name, parameter_grid in parameter_grids.items():
            search = GridSearchCV(
                clone(pipelines[name]),
                parameter_grid,
                scoring="f1_macro",
                cv=inner_folds,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            training_started = time.perf_counter()
            search.fit(X_outer_train, y_outer_train)
            training_seconds = time.perf_counter() - training_started
            tuned_name = f"{name} (tuned)"
            record_validation(tuned_name, search.best_estimator_, True, training_seconds)
            tuning_rows.append(
                {
                    "outer_fold": outer_fold,
                    "model": name,
                    "tuned_model": tuned_name,
                    "inner_cv_best_macro_f1": float(search.best_score_),
                    "best_parameters": json.dumps(search.best_params_, sort_keys=True),
                }
            )

        outer_models.append(fold_models)
        outer_validation.append((X_outer_validation, y_outer_validation))

    fold_results = pd.DataFrame(fold_rows)
    comparison = _aggregate_outer_results(fold_results).sort_values(
        "cv_f1_macro_mean", ascending=False
    ).reset_index(drop=True)
    comparison = comparison.rename(
        columns={
            "cv_f1_macro_mean": "cv_macro_f1_mean",
            "cv_f1_macro_std": "cv_macro_f1_std",
            "cv_f1_weighted_mean": "cv_weighted_f1_mean",
            "cv_f1_weighted_std": "cv_weighted_f1_std",
        }
    )
    comparison.to_csv(paths["model_comparison"] / "model_comparison.csv", index=False)
    fold_results.to_csv(paths["model_comparison"] / "outer_fold_results.csv", index=False)
    tuning_table = pd.DataFrame(tuning_rows)
    tuning_table.to_csv(paths["model_comparison"] / "tuning_results.csv", index=False)
    selected_name = str(comparison.iloc[0]["model"])

    final_pipelines = model_pipelines(X_train)
    final_fit_started = time.perf_counter()
    final_parameters: dict[str, Any] = {}
    final_inner_cv_best_macro_f1: float | None = None
    if selected_name.endswith(" (tuned)"):
        base_name = selected_name.rsplit(" (", 1)[0]
        final_inner_cv = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=RANDOM_STATE + 100
        )
        final_search = GridSearchCV(
            clone(final_pipelines[base_name]),
            parameter_grids[base_name],
            scoring="f1_macro",
            cv=list(final_inner_cv.split(X_train, y_train)),
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        final_search.fit(X_train, y_train)
        final_model = final_search.best_estimator_
        final_parameters = final_search.best_params_
        final_inner_cv_best_macro_f1 = float(final_search.best_score_)
    else:
        final_model = clone(final_pipelines[selected_name])
        final_model.fit(X_train, y_train)
    final_fit_time = time.perf_counter() - final_fit_started

    # The final test data is first used here, after CV selection and final fitting.
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    final_evaluation_started = time.perf_counter()
    y_pred = final_model.predict(X_test)
    final_metrics = _classification_metrics(y_test, y_pred)
    final_evaluation_time = time.perf_counter() - final_evaluation_started
    classes = sorted(y_train.astype(str).unique().tolist())
    final_metrics.update(
        {
            "model": selected_name,
            "final_fit_time_seconds": float(final_fit_time),
            "final_evaluation_time_seconds": float(final_evaluation_time),
            "final_inner_cv_best_macro_f1": final_inner_cv_best_macro_f1,
            "best_parameters": final_parameters,
        }
    )
    report = classification_report(
        y_test, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    class_metrics = pd.DataFrame(
        {name: values for name, values in report.items() if isinstance(values, dict)}
    ).T
    class_metrics.index.name="class"
    (paths["model_comparison"] / "final_test_metrics.json").write_text(
        json.dumps(final_metrics, indent=2), encoding="utf-8"
    )
    class_metrics.reset_index().to_csv(
        paths["model_comparison"] / "final_classification_report.csv", index=False
    )

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    confusion_data = pd.DataFrame(cm, index=classes, columns=classes)
    confusion_data.index.name = "actual_class"
    confusion_data = confusion_data.reset_index().melt(
        id_vars="actual_class", var_name="predicted_class", value_name="count"
    )
    confusion_data.to_csv(paths["powerbi"] / "confusion_matrix.csv", index=False)

    predictions = pd.DataFrame(
        {"actual_class": y_test.astype(str), "predicted_class": y_pred.astype(str)}
    )
    predictions["correct"] = predictions["actual_class"] == predictions["predicted_class"]
    predictions.to_csv(paths["powerbi"] / "test_predictions.csv", index=False)

    class_rows = class_metrics.loc[classes]
    class_rows[["precision", "recall", "f1-score", "support"]].rename(
        columns={"f1-score": "f1"}
    ).to_csv(paths["powerbi"] / "class_metrics.csv", index_label="obesity_category")

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax
    )
    ax.set(title=f"Confusion matrix: {selected_name}", xlabel="Predicted category", ylabel="Actual category")
    ax.tick_params(axis="x", rotation=35)
    _save_figure(fig, paths["evaluation_figures"] / "final_confusion_matrix.png")

    for metric, label in (
        ("cv_accuracy_mean", "Cross-validation accuracy"),
        ("cv_macro_f1_mean", "Cross-validation macro F1"),
        ("cv_weighted_f1_mean", "Cross-validation weighted F1"),
        ("cv_balanced_accuracy_mean", "Cross-validation balanced accuracy"),
        ("training_time_seconds", "Mean outer-fold training/search time (seconds)"),
        ("evaluation_time_seconds", "Mean outer-fold evaluation time (seconds)"),
    ):
        fig, ax = plt.subplots(figsize=(11, 5))
        ordered = comparison.sort_values(metric, ascending=(metric == "training_time_seconds"))
        sns.barplot(data=ordered, x="model", y=metric, hue="model", legend=False, ax=ax,
                    palette="mako")
        ax.set(title=label + " by model", xlabel="Model", ylabel=label)
        ax.tick_params(axis="x", rotation=35)
        _save_figure(fig, paths["evaluation_figures"] / f"{metric}.png")

    per_class = class_rows.loc[classes, ["precision", "recall", "f1-score"]]
    fig, ax = plt.subplots(figsize=(12, 5))
    per_class.plot(kind="bar", ax=ax)
    ax.set(title=f"Per-class performance: {selected_name}", xlabel="Actual category",
           ylabel="Score", ylim=(0, 1.05))
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Metric")
    _save_figure(fig, paths["evaluation_figures"] / "per_class_metrics.png")

    error_pairs = (
        predictions.loc[~predictions["correct"]]
        .groupby(["actual_class", "predicted_class"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values("count", ascending=False)
    )
    error_pairs.to_csv(paths["model_comparison"] / "misclassification_pairs.csv", index=False)
    return {
        "comparison": comparison,
        "fold_results": fold_results,
        "tuning": tuning_table,
        "selected_name": selected_name,
        "model": final_model,
        "metrics": final_metrics,
        "class_metrics": class_rows,
        "confusion_matrix": cm,
        "classes": classes,
        "y_test": y_test,
        "y_pred": y_pred,
        "predictions": predictions,
        "error_pairs": error_pairs,
        "report": class_metrics,
        "importance_evaluations": [
            (fold_models[selected_name], X_validation, y_validation)
            for fold_models, (X_validation, y_validation) in zip(
                outer_models, outer_validation
            )
        ],
    }


def explain_model(
    model_results: dict[str, Any],
    paths: dict[str, Path],
) -> pd.DataFrame:
    """Aggregate permutation importance over held-out outer training folds."""
    fold_importances = []
    for fold_index, (estimator, X_validation, y_validation) in enumerate(
        model_results["importance_evaluations"]
    ):
        importance = permutation_importance(
            estimator,
            X_validation,
            y_validation,
            scoring="f1_macro",
            n_repeats=10,
            random_state=RANDOM_STATE + fold_index,
            n_jobs=1,
        )
        fold_importances.append(importance.importances)
    all_importances = np.concatenate(fold_importances, axis=1)
    features = model_results["importance_evaluations"][0][1].columns
    table = pd.DataFrame(
        {
            "feature": features,
            "importance_mean": all_importances.mean(axis=1),
            "importance_std": all_importances.std(axis=1, ddof=1),
            "validation_folds": len(fold_importances),
            "permutations_per_fold": 10,
            "scoring": "f1_macro",
        }
    ).sort_values("importance_mean", ascending=False)
    table.to_csv(paths["feature_importance"] / "feature_importance.csv", index=False)
    table.to_csv(paths["powerbi"] / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    top = table.head(10).sort_values("importance_mean")
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2878B5")
    ax.set(
        title="Top 10 outer-fold permutation importances (macro F1)",
        xlabel="Decrease in macro F1",
        ylabel="Input feature",
    )
    _save_figure(fig, paths["importance_figures"] / "permutation_importance_top10.png")
    return table


def export_powerbi_data(
    X: pd.DataFrame,
    y: pd.Series,
    quality: dict[str, Any],
    model_results: dict[str, Any],
    paths: dict[str, Path],
) -> None:
    """Write source-record and overview tables for Power BI."""
    records = X.copy()
    records[TARGET] = y.astype(str).values
    records.to_csv(paths["powerbi"] / "obesity_records_clean.csv", index=False)
    model_results["comparison"].to_csv(paths["powerbi"] / "model_comparison.csv", index=False)
    overview = pd.DataFrame(
        [
            {"metric": "Total records", "value": quality["records_raw"]},
            {"metric": "Input features", "value": quality["input_features"]},
            {"metric": "Obesity categories", "value": len(quality["classes"])},
            {"metric": "Missing values", "value": quality["missing_cells"]},
            {"metric": "Exact duplicate records", "value": quality["duplicate_rows"]},
        ]
    )
    overview.to_csv(paths["powerbi"] / "overview_metrics.csv", index=False)


def generate_comparison_interpretation(comparison: pd.DataFrame) -> str:
    """Return an interpretation based only on nested-CV results."""
    best = comparison.iloc[0]
    baseline = comparison.loc[comparison["model"] == "Dummy"]
    baseline_score = float(baseline.iloc[0]["cv_macro_f1_mean"]) if not baseline.empty else 0.0
    delta = float(best["cv_macro_f1_mean"]) - baseline_score
    return (
        f"Highest mean outer-fold macro-F1: {best['model']} "
        f"({best['cv_macro_f1_mean']:.3f} +/- {best['cv_macro_f1_std']:.3f}). "
        f"This is {delta:.3f} above the Dummy baseline. "
        "Hyperparameters were selected within each outer training fold; the final test set "
        "was not used for selection or tuning."
    )


def generate_analytical_interpretation(
    X: pd.DataFrame,
    statistical_results: dict[str, pd.DataFrame],
    model_results: dict[str, Any],
    importance: pd.DataFrame,
) -> str:
    """Summarize correlations, corrected tests, errors, and importance from computed outputs."""
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    pearson = X[numeric].corr(method="pearson")
    spearman = X[numeric].corr(method="spearman")
    correlation_pairs = []
    for first_index, first in enumerate(numeric):
        for second in numeric[first_index + 1 :]:
            pearson_value = pearson.loc[first, second]
            if pd.notna(pearson_value):
                correlation_pairs.append(
                    (first, second, float(pearson_value), float(spearman.loc[first, second]))
                )
    correlation_pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    correlation_text = "; ".join(
        f"{first}-{second}: Pearson {pearson_value:.3f}, Spearman {spearman_value:.3f}"
        for first, second, pearson_value, spearman_value in correlation_pairs[:3]
    ) or "No numeric feature pairs were available."

    def significant_findings(
        table: pd.DataFrame, effect_column: str, effect_label: str
    ) -> str:
        significant = table.loc[table["p_value_adjusted"] < 0.05].head(3)
        if significant.empty:
            return "No features passed the 0.05 Benjamini-Hochberg adjusted threshold."
        findings = []
        for _, row in significant.iterrows():
            p_value = (
                "< floating-point resolution"
                if bool(row.get("p_value_underflow", False))
                else f"{row['p_value_adjusted']:.3g}"
            )
            findings.append(
                f"{row['feature']} (adjusted p {p_value}, "
                f"{effect_label}={row[effect_column]:.3f})"
            )
        return "; ".join(findings)

    numeric_findings = significant_findings(
        statistical_results["numeric_tests"],
        "effect_size_epsilon_squared",
        "epsilon-squared",
    )
    categorical_findings = significant_findings(
        statistical_results["categorical_tests"],
        "effect_size_cramers_v",
        "Cramer's V",
    )

    class_metrics = model_results["class_metrics"]
    class_lines = []
    for obesity_class in OBESITY_CLASS_ORDER:
        if obesity_class in class_metrics.index:
            row = class_metrics.loc[obesity_class]
            class_lines.append(
                f"{obesity_class}: P={row['precision']:.3f}, R={row['recall']:.3f}, "
                f"F1={row['f1-score']:.3f} (n={int(row['support'])})"
            )
    class_text = "; ".join(class_lines)

    errors = model_results["error_pairs"].head(5)
    if errors.empty:
        error_text = "No test-set errors were observed."
        adjacency_text = "There were no errors to assess for adjacency."
    else:
        error_text = "; ".join(
            f"{row['actual_class']} -> {row['predicted_class']}: {int(row['count'])}"
            for _, row in errors.iterrows()
        )
        class_positions = {label: index for index, label in enumerate(OBESITY_CLASS_ORDER)}
        total_errors = int(model_results["error_pairs"]["count"].sum())
        adjacent_errors = int(
            sum(
                int(row["count"])
                for _, row in model_results["error_pairs"].iterrows()
                if abs(
                    class_positions.get(row["actual_class"], -100)
                    - class_positions.get(row["predicted_class"], 100)
                )
                == 1
            )
        )
        adjacency_text = (
            f"{adjacent_errors} of {total_errors} errors were between adjacent ordered labels. "
            "This pattern is compatible with overlapping category boundaries, but does not "
            "establish why; any non-adjacent errors should also be inspected."
            if adjacent_errors
            else "No errors were between adjacent ordered labels; neighbouring-label overlap "
            "does not explain this holdout's observed errors."
        )

    top_features = importance.head(10)
    importance_text = "; ".join(
        f"{row['feature']} ({row['importance_mean']:.3f} +/- {row['importance_std']:.3f})"
        for _, row in top_features.iterrows()
    )
    return "\n".join(
        [
            "Numerical correlations (largest absolute Pearson pairs; Spearman shown alongside): "
            + correlation_text,
            "Numeric Kruskal-Wallis findings after Benjamini-Hochberg correction: "
            + numeric_findings,
            "Categorical association findings after correction: " + categorical_findings,
            "Class-wise held-out metrics: " + class_text,
            "Most frequent held-out error pairs: " + error_text,
            adjacency_text,
            "Training-only outer-fold permutation importance (macro-F1 decrease): "
            + importance_text,
            "Weight and Height importance describes prediction on this dataset, not causation or "
            "medical risk; their relationship to the obesity-label definition may make the task "
            "easier than lifestyle-only prediction.",
        ]
    )
