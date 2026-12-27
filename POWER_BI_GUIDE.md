# Power BI dashboard guide

The notebook generates the CSV source tables under `outputs/powerbi/`. Run the entire advanced notebook first so these files reflect actual data and evaluation results. The project prepares the data but does not create a `.pbix` file.

## Import the data

1. Open Power BI Desktop.
2. Select **Get data → Text/CSV** and import the files below from `outputs/powerbi/`.
3. Confirm numeric columns are typed as numbers and category columns as text.
4. Build visuals using the class/category columns as categorical axes; avoid averaging class labels.

| CSV | Purpose |
|---|---|
| `obesity_records_clean.csv` | Source records for EDA, slicers, and target distribution; exact duplicate rows are retained |
| `overview_metrics.csv` | Record/feature/class and data-quality KPI cards |
| `model_comparison.csv` | Nested outer-CV means/standard deviations, tuning status, outer-fold fit/search time, and evaluation time |
| `class_metrics.csv` | Per-class precision, recall, F1, and support |
| `confusion_matrix.csv` | Long-form actual/predicted/count matrix |
| `test_predictions.csv` | Actual class, predicted class, and correctness only |
| `feature_importance.csv` | Training-only outer-fold permutation importance mean and standard deviation (macro-F1, 10 repeats per fold) |

Association results are in `outputs/eda/numeric_association_tests.csv` and `outputs/eda/categorical_association_tests.csv`. These contain raw and Benjamini-Hochberg adjusted p-values, effect sizes, and test methods. Categorical tables with expected cells below five use seeded Monte Carlo p-values; consult `test_method` and `expected_count_below_5_cells` before interpretation.

## Suggested relationships

- Relate `class_metrics[obesity_category]` to `obesity_records_clean[NObeyesdad]` if you need class-level metrics alongside record visuals. Use a one-to-many relationship from class metrics to records.
- Use `confusion_matrix[actual_class]` and `confusion_matrix[predicted_class]` as two separate categorical axes; do not relate both columns to a single category field.
- The model comparison, importance, and test prediction tables do not require relationships to the raw record table.

## Page 1 — Obesity Data Overview

Suggested visuals:

- KPI cards: total records, number of input features, obesity categories, missing values, exact duplicates (from `overview_metrics.csv`).
- Bar chart: records by `NObeyesdad`.
- Donut or bar chart: `Gender` distribution.
- Histograms: `Age` and `Weight`.
- Slicers: `NObeyesdad`, `Gender`, and selected categorical lifestyle attributes.

Use counts and proportions, and label the dataset as a mixed real/synthetic research dataset.

## Page 2 — Lifestyle and Data Analysis

Suggested visuals:

- Box/column charts of `FAF` and `CH2O` by obesity category.
- 100% stacked bars of `FAVC` and `family_history_with_overweight` by category.
- Bar charts of `NCP`, `CAEC`, `CALC`, and `MTRANS` by category.
- Scatter plot of `Height` versus `Weight`, colored by obesity category.
- Slicers for gender, age bands, and category.
- A small table of selected p-values and effect sizes from the association-test CSVs.

State that these are observational patterns and do not establish causation.

## Page 3 — Machine Learning Performance

Suggested visuals:

- Clustered bar chart comparing nested outer-CV accuracy, macro-F1, weighted-F1, and balanced accuracy by model. Macro-F1 is the selection metric; tuning is conducted within inner folds.
- Card for the selected model and final test metrics, plus final fit/evaluation times. These can be read from `outputs/model_comparison/final_test_metrics.json` or shown in the notebook.
- Matrix visual with rows = actual class, columns = predicted class, values = sum of count from `confusion_matrix.csv`.
- Per-class precision/recall/F1 chart using `class_metrics.csv`.
- Top-10 horizontal bar chart using `feature_importance.csv`. Importance is aggregated from outer validation folds of the training split; the final test set is not used.
- Correct/incorrect counts from `test_predictions.csv`.

## Interpretation and caveats

- Do not choose the model based solely on test accuracy; the workflow selects using training-only cross-validation macro-F1.
- The test predictions contain no individual input features. They are for aggregate error analysis only. They are produced only after CV selection and final training.
- Permutation importance is predictive contribution, not causation.
- Height and weight could make target classes easy to infer by construction. Report this limitation alongside model results.
- Avoid describing the dashboard as medical screening or diagnosis.
