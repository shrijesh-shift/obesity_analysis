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

## Technologies Used

- Python, pandas, and NumPy for data handling.
- SciPy for statistical tests and Monte Carlo chi-square p-values.
- scikit-learn for preprocessing pipelines, nested cross-validation, model selection, evaluation, and permutation importance.
- Matplotlib and seaborn for figures.
- Jupyter for the executable report.
- Power BI Desktop can consume the generated CSVs; the project does not include a `.pbix` report.

## Project structure

```text
.
├── Obesity_data_mining_project.ipynb       # Preserved original notebook
├── Obesity_Level_Prediction_Advanced.ipynb # Executable analytics report
├── obesity_analysis.py                     # Reusable analysis and ML functions
├── README.md
├── POWER_BI_GUIDE.md
├── requirements.txt
├── .gitignore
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

Numeric attributes are compared across target groups using Kruskal-Wallis tests and epsilon-squared effect sizes. Categorical attributes use Pearson chi-square statistics and Cramér's V. Where expected cell counts fall below five, p-values use seeded Monte Carlo resampling (9,999 resamples); the original response categories are retained rather than combined. Benjamini-Hochberg adjusted p-values are reported across all numeric and categorical tests alongside raw p-values and effect sizes. The categorical exports include test method and expected-count diagnostics. Kruskal-Wallis assumes independent samples; Monte Carlo p-values are approximate, and neither test establishes causation.

### Preprocessing and model comparison

The deduplicated records are split 80/20 with stratification and random state 42. `ColumnTransformer` and `Pipeline` perform median imputation and standardization of numeric columns, plus most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`) of categorical columns. Every fold fits its transformations only on that fold's training data.

The benchmark includes:

1. `DummyClassifier` baseline.
2. Logistic Regression.
3. Decision Tree.
4. Random Forest.
5. Gradient Boosting.
6. The original MLP: `(128, 64)` hidden layers, ReLU, Adam, 500 maximum iterations, early stopping, and random state 42.

The benchmark uses outer stratified five-fold CV for evaluation and inner stratified three-fold CV for tuning every non-Dummy model. Each tuned and untuned candidate is evaluated on the same outer folds. Macro-F1 is the selection metric; accuracy, weighted-F1, balanced accuracy, fold means/standard deviations, outer-fold training/search time, and outer-fold evaluation time are also recorded. The selected family is refit/tuned using only the full training split. The final test set is not used for preprocessing, tuning, model selection, or feature importance.

### Final evaluation and explainability

The selected model is evaluated once against the final holdout. The notebook reports accuracy, macro precision/recall/F1, weighted-F1, balanced accuracy, the classification report, confusion matrix, and common error pairs. Permutation importance is averaged across the outer validation folds within the training split, uses macro-F1 and the complete preprocessing/model pipeline, and does not touch the final test data. It measures predictive contribution, not causation.

The notebook also generates execution-backed interpretations of the strongest numeric correlations, adjusted statistical associations, class-wise test metrics, common error pairs, and top importance features. Adjacent labels may share overlapping body-measurement ranges; observed adjacent-class errors are consistent with ambiguous boundaries, but do not prove the mechanism.

Height and weight may make the target relatively easy to infer because obesity categories relate to body measurements. Compare against an explicit BMI-rule baseline and feature-ablation experiments before interpreting results as lifestyle prediction.

### Original notebook caveat

The preserved [original notebook](./Obesity_data_mining_project.ipynb) fits `StandardScaler` on the complete feature data before the train/test split. That allows holdout feature statistics to influence preprocessing and can make its historical evaluation optimistic. Treat its output as a legacy experiment, not as a leakage-safe benchmark; the advanced pipeline refits preprocessing inside each training fold.

## Results

Results below are populated from the latest successful notebook execution. The final model is selected by nested outer-fold macro-F1; final test metrics are from the separate holdout.

| Result | Value |
|---|---|
| Selected model (outer CV macro-F1, mean +/- SD) | Gradient Boosting (tuned), 0.9540 +/- 0.0081 |
| Final test accuracy | 0.9856 |
| Final test macro precision / recall | 0.9850 / 0.9856 |
| Final test macro-F1 | 0.9852 |
| Final test weighted-F1 | 0.9857 |
| Final test balanced accuracy | 0.9856 |
| Selected model outer-fold mean search/training time per fold | 100.423 s |
| Selected model outer-fold mean evaluation time per fold | 0.074 s |
| Final training/search fit time on full training split | 217.141 s |
| Final holdout evaluation time | 0.069 s |

### Nested-CV model comparison

Five outer folds estimate performance; each outer training fold tunes non-Dummy models with three inner folds. Entries show outer-fold means; macro-F1 includes the outer-fold standard deviation. Per-model search/training and evaluation time are in `outputs/model_comparison/model_comparison.csv`.

| Candidate | CV accuracy | CV macro-F1 +/- SD | CV weighted-F1 | CV balanced accuracy |
|---|---:|---:|---:|---:|
| Gradient Boosting (tuned) | 0.9557 | 0.9540 +/- 0.0081 | 0.9555 | 0.9542 |
| Gradient Boosting | 0.9527 | 0.9508 +/- 0.0147 | 0.9524 | 0.9510 |
| Random Forest | 0.9365 | 0.9346 +/- 0.0147 | 0.9370 | 0.9344 |
| Random Forest (tuned) | 0.9359 | 0.9339 +/- 0.0100 | 0.9364 | 0.9337 |
| Logistic Regression (tuned) | 0.9317 | 0.9286 +/- 0.0222 | 0.9313 | 0.9295 |
| Decision Tree | 0.9185 | 0.9160 +/- 0.0172 | 0.9180 | 0.9161 |
| Decision Tree (tuned) | 0.9143 | 0.9120 +/- 0.0183 | 0.9140 | 0.9120 |
| Logistic Regression | 0.8688 | 0.8630 +/- 0.0291 | 0.8670 | 0.8654 |
| MLP (128, 64) | 0.8682 | 0.8621 +/- 0.0573 | 0.8677 | 0.8629 |
| MLP (128, 64) (tuned) | 0.8634 | 0.8569 +/- 0.0650 | 0.8623 | 0.8580 |
| Dummy | 0.1684 | 0.0412 +/- 0.0003 | 0.0485 | 0.1429 |

The tuned Gradient Boosting candidate had the highest outer-CV macro-F1; tuning improved its mean over the untuned Gradient Boosting candidate by about 0.0031. Tuning did not improve every model family. The selected final parameters were learning rate 0.1, maximum depth 3, and 150 estimators. Outer-fold training/search and evaluation times are per-fold means; they vary by machine and run. The final fit includes the five-fold tuning search on the full training split. These nested-CV results support selection, while the separate test result below is the final holdout estimate.

### Statistical and EDA findings

- The largest absolute Pearson feature correlations were Height-Weight (0.463), Age-TUE (-0.297; Spearman -0.298), and Height-FAF (0.295); these are associations among inputs, not causal effects.
- After Benjamini-Hochberg correction across 16 numeric and categorical tests, all eight numeric Kruskal-Wallis tests and all eight categorical association tests had adjusted p-values below 0.05. Weight had the largest numeric epsilon-squared (0.863), followed by FCVC (0.306) and Age (0.255). Weight's reported p-value underflowed to zero in floating-point representation; it is not literally a zero probability.
- The strongest categorical effects by Cramer's V were Gender (0.558), family history of overweight (0.543), and CAEC (0.356). CALC and MTRANS used seeded Monte Carlo chi-square p-values because expected counts were sparse; their reported adjusted p-values are subject to the 9,999-resample resolution.
- Numeric and categorical effects describe associations with labels in this dataset only. Kruskal-Wallis assumes independent samples, and resampling does not address selection bias or population representativeness.

### Class-wise test performance and error analysis

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Insufficient_Weight | 1.000 | 1.000 | 1.000 | 53 |
| Normal_Weight | 0.965 | 0.965 | 0.965 | 57 |
| Overweight_Level_I | 0.946 | 0.964 | 0.955 | 55 |
| Overweight_Level_II | 1.000 | 1.000 | 1.000 | 58 |
| Obesity_Type_I | 1.000 | 0.986 | 0.993 | 70 |
| Obesity_Type_II | 0.984 | 1.000 | 0.992 | 60 |
| Obesity_Type_III | 1.000 | 0.985 | 0.992 | 65 |

There were 6 errors among 418 held-out records. The most frequent pairs were Normal_Weight → Overweight_Level_I (2 in each direction); the remaining errors were Obesity_Type_I → Overweight_Level_I (1) and Obesity_Type_III → Obesity_Type_II (1). Five of six errors were between adjacent ordered labels. Adjacent labels may have overlapping boundaries, but these errors do not establish why.

### Training-only feature importance

Permutation importance was calculated on the outer folds' held-out training records (five folds, ten repeats per fold, macro-F1), not on the final test set. Mean decrease in macro-F1 +/- standard deviation:

| Rank | Feature | Importance +/- SD |
|---:|---|---:|
| 1 | Weight | 0.729 +/- 0.024 |
| 2 | Height | 0.238 +/- 0.041 |
| 3 | Gender | 0.147 +/- 0.016 |
| 4 | FAVC | 0.017 +/- 0.007 |
| 5 | Age | 0.013 +/- 0.009 |
| 6 | CH2O | 0.012 +/- 0.006 |
| 7 | TUE | 0.004 +/- 0.007 |
| 8 | family_history_with_overweight | 0.003 +/- 0.004 |
| 9 | FAF | 0.003 +/- 0.004 |
| 10 | FCVC | 0.003 +/- 0.004 |

Weight and Height dominate predictive importance, which is expected to make label prediction easier because the labels relate to body measurements. This is predictive reliance, not evidence of causation or medical risk. Importance is model- and dataset-dependent; correlated features may share signal.

The source dataset contains 24 exact duplicate rows (1.14%); they are retained for descriptive reporting and Power BI but removed before the modeling split. Interpret all scores in light of the synthetic records and body-measurement relationship to the target.

## Power BI dashboard

See [POWER_BI_GUIDE.md](./POWER_BI_GUIDE.md) for the three-page dashboard plan and import steps:

1. Obesity Data Overview.
2. Lifestyle and Data Analysis.
3. Machine Learning Performance.

The project exports CSV data for Power BI; it does not create or claim to create a `.pbix` file.

## Installation and execution

Use a stable Python 3.11 installation. From the project directory, create and activate a virtual environment, install the pinned dependencies, and register a notebook kernel:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name obesity-project --display-name "Python (obesity-project)"
```

Open `Obesity_Level_Prediction_Advanced.ipynb` in Jupyter or VS Code, select `Python (obesity-project)`, and run all cells from top to bottom. The default data source is UCI dataset 544 and requires internet access. For offline execution, download the official UCI CSV and set `LOCAL_CSV` in the setup cell to its path; the file must contain `NObeyesdad`. Outputs are written under `outputs/` and `figures/`.

The exact dependency versions in `requirements.txt` match the existing project environment used for execution (Python reports `3.11.0rc2`). The notebook has been validated in that environment; a separate clean-environment install has not been performed. A stable Python 3.11 interpreter is recommended for a new setup.

## Dependencies

See [requirements.txt](./requirements.txt). SHAP is not required or claimed.

## Limitations and future enhancements

- The UCI dataset is small and partly synthetic; a high random-split score is not evidence of external validity.
- Height and weight may closely encode the outcome definition. Add BMI-rule comparisons and feature-ablation evaluations.
- Nested cross-validation and one held-out split do not replace validation on independent populations or a prospective study.
- Statistical findings are observational; p-values, even after multiple-testing correction, do not establish causal relationships.
- Tune/calibrate probabilities only on training data; consider uncertainty-aware abstention before any user-facing application.
- Potential extensions include subgroup fairness analysis, data/model versioning, an inference API, drift monitoring, and a Power BI `.pbix` created in Power BI Desktop.

## Citation

Mendoza, F. and de la Hoz Manotas, A. (2019). *Estimation of Obesity Levels Based On Eating Habits and Physical Condition*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5H31Z](https://doi.org/10.24432/C5H31Z)
