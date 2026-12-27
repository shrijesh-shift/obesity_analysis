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
from scipy.stats import chi2_contingency, kruskal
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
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
            correlation.to_csv(paths["eda"] / f"{method}_correlation.csv")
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
    """Run group summaries, Kruskal-Wallis and chi-square association tests."""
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
                {"feature": column, "test": "Kruskal-Wallis", "statistic": statistic,
                 "p_value": p_value, "effect_size_epsilon_squared": epsilon_squared}
            )
    numeric_test_table = pd.DataFrame(numeric_tests).sort_values("p_value")
    numeric_test_table.to_csv(paths["eda"] / "numeric_association_tests.csv", index=False)

    categorical_tests = []
    for column in categorical:
        table = pd.crosstab(X[column].fillna("Missing"), y)
        statistic, p_value, _, expected = chi2_contingency(table)
        n = table.to_numpy().sum()
        denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
        cramers_v = float(np.sqrt(statistic / denominator)) if denominator > 0 else np.nan
        categorical_tests.append(
            {"feature": column, "test": "Chi-square", "statistic": statistic,
             "p_value": p_value, "effect_size_cramers_v": cramers_v,
             "minimum_expected_count": float(expected.min()),
             "expected_count_below_5_cells": int((expected < 5).sum())}
        )
    categorical_test_table = pd.DataFrame(categorical_tests).sort_values("p_value")
    categorical_test_table.to_csv(paths["eda"] / "categorical_association_tests.csv", index=False)

    return {"grouped": grouped, "numeric_tests": numeric_test_table,
            "categorical_tests": categorical_test_table}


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


def _score_pipeline(
    estimator: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, folds: list[Any]
) -> dict[str, float]:
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "balanced_accuracy": "balanced_accuracy",
    }
    scores = cross_validate(
        estimator, X_train, y_train, cv=folds, scoring=scoring, n_jobs=1, error_score="raise"
    )
    return {
        "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
        "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
        "cv_macro_f1_mean": float(np.mean(scores["test_f1_macro"])),
        "cv_macro_f1_std": float(np.std(scores["test_f1_macro"])),
        "cv_weighted_f1_mean": float(np.mean(scores["test_f1_weighted"])),
        "cv_weighted_f1_std": float(np.std(scores["test_f1_weighted"])),
        "cv_balanced_accuracy_mean": float(np.mean(scores["test_balanced_accuracy"])),
        "cv_balanced_accuracy_std": float(np.std(scores["test_balanced_accuracy"])),
        "training_time_seconds": float(np.mean(scores["fit_time"])),
    }


def benchmark_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Cross-validate common models, modestly tune the two strongest, and test once."""
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X_train, y_train))
    pipelines = model_pipelines(X_train)
    rows = []
    fitted = {}
    for name, estimator in pipelines.items():
        scores = _score_pipeline(estimator, X_train, y_train, folds)
        rows.append({"model": name, **scores, "tuned": False})
        fitted[name] = estimator

    initial = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False)
    top_names = initial.head(2)["model"].tolist()
    parameter_grids = {
        "Dummy": {"model__strategy": ["most_frequent", "prior"]},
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
    tuned_estimators = {}
    tuning_rows = []
    for name in top_names:
        search = GridSearchCV(
            clone(pipelines[name]),
            parameter_grids[name],
            scoring="f1_macro",
            cv=folds,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        tuned_name = f"{name} (tuned)"
        tuned_pipeline = search.best_estimator_
        tuned_estimators[tuned_name] = tuned_pipeline
        scores = _score_pipeline(tuned_pipeline, X_train, y_train, folds)
        rows.append({"model": tuned_name, **scores, "tuned": True})
        tuning_rows.append(
            {
                "model": name,
                "tuned_model": tuned_name,
                "best_cv_macro_f1": float(search.best_score_),
                "best_parameters": json.dumps(search.best_params_, sort_keys=True),
            }
        )

    comparison = pd.DataFrame(rows).sort_values(
        "cv_macro_f1_mean", ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(paths["model_comparison"] / "model_comparison.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(paths["model_comparison"] / "tuning_results.csv", index=False)
    candidate_estimators = {**pipelines, **tuned_estimators}
    selected_name = str(comparison.iloc[0]["model"])
    final_model = clone(candidate_estimators[selected_name])
    final_model.fit(X_train, y_train)
    y_pred = final_model.predict(X_test)
    classes = sorted(y_train.astype(str).unique().tolist())

    final_metrics = {
        "model": selected_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
    }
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
        ("training_time_seconds", "Mean fold training time (seconds)"),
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
        "initial_comparison": initial,
        "tuning": pd.DataFrame(tuning_rows),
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
    }


def explain_model(
    model_results: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    paths: dict[str, Path],
) -> pd.DataFrame:
    """Compute model-agnostic permutation importance on untouched test rows."""
    importance = permutation_importance(
        model_results["model"],
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    table.to_csv(paths["feature_importance"] / "feature_importance.csv", index=False)
    table.to_csv(paths["powerbi"] / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    top = table.head(10).sort_values("importance_mean")
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2878B5")
    ax.set(title="Top 10 permutation importances (macro F1)", xlabel="Decrease in macro F1",
           ylabel="Input feature")
    _save_figure(fig, paths["importance_figures"] / "permutation_importance_top10.png")
    return table


def export_powerbi_data(
    X: pd.DataFrame,
    y: pd.Series,
    quality: dict[str, Any],
    model_results: dict[str, Any],
    paths: dict[str, Path],
) -> None:
    """Write clean record and overview tables for Power BI."""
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
    """Return a short interpretation based only on computed CV results."""
    best = comparison.iloc[0]
    baseline = comparison.loc[comparison["model"] == "Dummy"]
    baseline_score = float(baseline.iloc[0]["cv_macro_f1_mean"]) if not baseline.empty else 0.0
    delta = float(best["cv_macro_f1_mean"]) - baseline_score
    return (
        f"Highest mean CV macro-F1: {best['model']} "
        f"({best['cv_macro_f1_mean']:.3f} +/- {best['cv_macro_f1_std']:.3f}). "
        f"This is {delta:.3f} above the Dummy baseline. "
        "The final test set remains separate from cross-validation and tuning."
    )
