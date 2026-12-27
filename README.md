# Obesity Level Prediction

An academic data analytics and machine-learning project that explores the UCI obesity-level dataset and benchmarks multiclass classifiers. The advanced workflow builds on the original MLP notebook and adds data-quality checks, exploratory analysis, statistical association tests, leakage-safe preprocessing, cross-validation, model explainability, and Power BI-ready exports.

> **Important limitation:** This is not a medical diagnostic tool and is not medically validated. The dataset documentation reports that 77% of records were synthetically generated and 23% were collected directly from users. Results may not generalize to other populations. Statistical association and feature importance do not establish causation or medical risk.

## Problem statement and objectives

The project predicts one of seven obesity-level labels from demographic, eating-habit, and physical-condition features. Its objectives are to:

- Assess dataset quality and describe the input variables.
- Explore distributions and associations without making causal claims.
- Compare a simple baseline, linear/tree/ensemble models, and the original MLP.
- Select a model using stratified cross-validation and macro-F1.
- Evaluate once on a held-out test set and inspect class-level errors.
- Export transparent, reproducible tables for a three-page Power BI report.

## Dataset

- **Name:** Estimation of Obesity Levels Based on Eating Habits and Physical Condition.
- **Source:** [UCI Machine Learning Repository, dataset 544](https://archive.ics.uci.edu/dataset/544/estimation-of-obesity-levels-based-on-eating-habits-and-physical-condition)
- **Target:** `NObeyesdad`
- **Expected scope:** 2,111 records, 16 input features, seven target categories.
- **Categories:** Insufficient Weight, Normal Weight, Overweight Level I, Overweight Level II, Obesity Type I, Obesity Type II, and Obesity Type III (stored as underscore-delimited labels).
- UCI reports 77% synthetic and 23% directly collected records; see the dataset citation below.

The notebook retrieves dataset 544 using `ucimlrepo`. If network access is unavailable, download the official CSV from UCI and set `LOCAL_CSV` in the advanced notebook to its path. The CSV must include `NObeyesdad`.

## Project structure

```text
.
├── Obesity_data_mining_project.ipynb       # Preserved original notebook
├── Obesity_Level_Prediction_Advanced.ipynb # Executable analytics report
├── obesity_analysis.py                     # Reusable analysis and ML functions
├── README.md
├── POWER_BI_GUIDE.md
├── requirements.txt
├── outputs/
│   ├── eda/
│   ├── model_comparison/
│   ├── feature_importance/
│   └── powerbi/
└── figures/
    ├── eda/
    ├── model_evaluation/
    └── feature_importance/
```

Generated `outputs/` and `figures/` are created by running the notebook. The Power BI exports include the records, cross-validation comparison, class metrics, confusion matrix, test predictions, feature importance, and overview metrics.

## Workflow

### Data quality and EDA

The notebook reports dimensions, data types, descriptive statistics, UCI variable metadata, feature descriptions, missing values, exact duplicates, category-value checks, plausible-range checks, and IQR outlier flags. Outliers are reported, not automatically removed. Exact duplicates are retained for descriptive reporting but removed from model development before splitting, to reduce the risk of the same row appearing in both train and test.

EDA outputs include numerical distributions and box plots, category counts, target distribution, Pearson and Spearman correlation matrices, selected scatter plots, numeric features by target, and categorical target cross-tabs.

### Statistical analysis

Numeric attributes are compared across target groups using Kruskal-Wallis tests and epsilon-squared effect sizes. Categorical attributes use chi-square tests and Cramér's V; expected cell counts are exported for assumption review. These tests describe associations, not causes.

### Preprocessing and model comparison

The data is split 80/20 with stratification and random state 42. `ColumnTransformer` and `Pipeline` perform median imputation and standardization of numeric columns, plus most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`) of categorical columns. Each fold fits its own preprocessing transformations; the final test data is not involved in fitting, cross-validation, or hyperparameter selection.

The benchmark includes:

1. `DummyClassifier` baseline.
2. Logistic Regression.
3. Decision Tree.
4. Random Forest.
5. Gradient Boosting.
6. The original MLP: `(128, 64)` hidden layers, ReLU, Adam, 500 maximum iterations, early stopping, and random state 42.

All models use the same stratified five-fold training splits. Accuracy, macro-F1, weighted-F1, balanced accuracy, standard deviations, and average fold fit time are recorded. The top two initial candidates receive small grid searches, optimizing macro-F1 on training folds only. The selected candidate is determined by cross-validation macro-F1, not test accuracy.

### Final evaluation and explainability

The selected model is evaluated once against the untouched test set. The notebook reports accuracy, macro precision/recall/F1, weighted-F1, balanced accuracy, the classification report, confusion matrix, and common error pairs. Permutation importance uses macro-F1 and the test feature columns; it measures predictive contribution, not causation.

Height and weight may make the target relatively easy to infer because obesity categories relate to body measurements. Compare against an explicit BMI-rule baseline and feature-ablation experiments before interpreting results as lifestyle prediction.

## Results

The following values were produced by a successful fresh-kernel run of the advanced notebook. The model was selected by five-fold cross-validation on the training split; test metrics are from the separate held-out test split.

| Result | Value |
|---|---|
| Selected model (training CV macro-F1, mean +/- SD) | Gradient Boosting (tuned), 0.9546 +/- 0.0076 |
| Final test accuracy | 0.9856 |
| Final test macro-F1 | 0.9852 |
| Final test weighted-F1 | 0.9857 |
| Final test balanced accuracy | 0.9856 |

The source dataset contains 24 exact duplicate rows (1.14%); duplicates are kept in descriptive and Power BI exports but excluded before the modeling split. The notebook also produces class-level metrics, test confusion pairs, feature importances, and statistical test tables. Interpret scores in light of the partly synthetic data and the target's potential relationship with height and weight.

## Power BI dashboard

See [POWER_BI_GUIDE.md](./POWER_BI_GUIDE.md) for the three-page dashboard plan and import steps:

1. Obesity Data Overview.
2. Lifestyle and Data Analysis.
3. Machine Learning Performance.

The project exports CSV data for Power BI; it does not create or claim to create a `.pbix` file.

## Installation and execution

From the project directory, create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open `Obesity_Level_Prediction_Advanced.ipynb` in Jupyter or VS Code, select that environment as the kernel, and run all cells from top to bottom. The first run requires internet access to UCI unless a local official CSV is supplied. The workflow writes all reports and figures beneath the project directory.

## Dependencies

See [requirements.txt](./requirements.txt). SHAP is not required; it may be added as an optional extension.

## Limitations and future enhancements

- The UCI dataset is small and partly synthetic; a high random-split score is not evidence of external validity.
- Height and weight may closely encode the outcome definition. Add BMI-rule comparisons and feature-ablation evaluations.
- A single stratified split and five-fold CV do not replace validation on independent populations or a prospective study.
- Tune/calibrate probabilities only on training data; consider uncertainty-aware abstention before any user-facing application.
- Potential extensions include subgroup fairness analysis, data/model versioning, an inference API, drift monitoring, and a Power BI `.pbix` created in Power BI Desktop.

## Citation

Mendoza, F. and de la Hoz Manotas, A. (2019). *Estimation of Obesity Levels Based On Eating Habits and Physical Condition*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5H31Z](https://doi.org/10.24432/C5H31Z)
