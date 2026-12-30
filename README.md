# Explainable AI for Credit Risk Prediction

An end-to-end machine learning project for predicting credit risk using the German Credit dataset. The project compares an interpretable Logistic Regression model with a Random Forest model, applies explainability techniques, evaluates fairness, and demonstrates a simple decision-support application.

> **Important:** This is an academic decision-support prototype, not a production credit-scoring system. Predictions must not be used as the sole basis for real lending decisions. The model is trained on a small, historical dataset and has important limitations.

## Project Overview

The target variable is `risk`:

- `0` — Good credit risk
- `1` — Bad credit risk

The dataset contains **1,000 records**, **20 input features**, and a binary target. The observed target distribution is 70% Good and 30% Bad. The notebook reports no missing values and no duplicate rows.

### Workflow

1. Data loading, cleaning, category decoding, and exploratory data analysis.
2. Stratified train/test split (80% development, 20% final test).
3. Preprocessing pipelines for numerical and categorical features.
4. Logistic Regression and Random Forest model pipelines.
5. Stratified 5-fold cross-validation and GridSearchCV.
6. Cost-sensitive threshold selection using training-set out-of-fold predictions.
7. Model selection and fairness mitigation.
8. Global explainability using Permutation Feature Importance, SHAP, and Partial Dependence Plots (PDP).
9. Final evaluation on the held-out test set.
10. Local explanations using LIME for four representative test cases.
11. Counterfactual experiments.
12. A basic Gradio application for interactive predictions.

## Models and Selection

Both models are evaluated with the same Stratified 5-Fold CV strategy and the same main scoring metrics: Precision, Recall, F1-score, Balanced Accuracy, and ROC-AUC.

### Cross-validation results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision (mean) | 0.5264 | 0.6200 |
| Recall (mean) | 0.7333 | 0.4583 |
| F1-score (mean) | 0.6108 | 0.5264 |
| Balanced Accuracy (mean) | 0.7238 | 0.6685 |
| ROC-AUC (mean) | 0.7935 | 0.7940 |
| ROC-AUC (standard deviation) | 0.0298 | 0.0278 |

The selected model is **Logistic Regression** because its ROC-AUC is practically equal to Random Forest's while it is simpler and easier to interpret. Random Forest is retained as a comparison model and is used for the SHAP analysis.

The best Random Forest parameters found by GridSearchCV were:

- `n_estimators = 200`
- `max_depth = 10`
- `min_samples_leaf = 1`

### Cost-sensitive threshold

The project assigns different costs to the two error types:

- False Negative (a bad-risk applicant predicted as good): cost = 5
- False Positive (a good-risk applicant predicted as bad): cost = 1

The threshold is selected using cross-validation predictions from the 80% development data. After fairness mitigation, the final Logistic Regression model uses a threshold of **0.33**.

## Fairness Mitigation

The notebook evaluates subgroup metrics and applies a feature-removal mitigation experiment. The final model excludes `age`, `personal_status_sex`, and `foreign_worker` from its model input pipeline.

On training-set out-of-fold predictions, the reported disparity measures changed as follows:

| Measure | Before mitigation | After mitigation |
|---|---:|---:|
| Age demographic parity difference | 0.194 | 0.133 |
| Age equal-opportunity difference (as implemented in notebook) | 0.213 | 0.138 |
| Sex demographic parity difference | 0.113 | 0.059 |
| Sex equal-opportunity difference (as implemented in notebook) | 0.116 | 0.040 |

The mitigation reduced the reported subgroup disparities, while ROC-AUC changed from 0.793 to 0.789 and the training out-of-fold cost increased from 398 to 417 at the pre-mitigation threshold. The final threshold was then reselected for the mitigated model.

**Fairness interpretation note:** The notebook's `equal opportunity difference` calculation is based on the difference in good-applicant approval rates (`1 - false positive rate`). This is the implementation used for the reported values; it should not be confused with every standard definition of equal opportunity. Also, `personal_status_sex` combines sex and marital-status information, so the derived subgroup analysis should be interpreted cautiously.

## Final Test Results

The held-out 20% test set contains 200 records. The final model and threshold were selected using the development data before this evaluation.

| Metric | Test result |
|---|---:|
| Accuracy | 0.605 |
| Precision | 0.425 |
| Recall | 0.900 |
| F1-score | 0.578 |
| Balanced Accuracy | 0.689 |
| ROC-AUC | 0.768 |

The high recall indicates that the model identifies a large proportion of the bad-risk cases. Precision is lower, meaning that some good-risk applicants are incorrectly flagged as bad risk. This trade-off is consistent with the project's higher cost assigned to false negatives. Accuracy should therefore not be interpreted on its own.

## Explainability

### Global explainability

- **Permutation Feature Importance:** used to assess the impact of each input feature on model performance.
- **SHAP:** summary plot generated for the Random Forest comparison model.
- **PDP:** used to inspect how selected features relate to the model's predicted bad-risk score.

The notebook identifies `checking_status`, `purpose`, `credit_history`, `duration`, and `savings` among the important features. These are model associations, not causal effects.

### Local explainability

LIME is applied to four held-out test examples:

- Correct low-risk prediction
- Correct high-risk prediction
- False positive
- False negative

The same four cases are explained for Logistic Regression and Random Forest, and the notebook reports local fidelity and stability checks.

### Counterfactual experiments

The notebook searches for small, feasible feature changes that flip the final model's prediction. It finds changes for the false-positive and false-negative examples. No feasible change was found for the correct low-risk and correct high-risk examples within the implemented search (up to three changed features). This is reported as a limitation rather than evidence that no possible counterfactual exists.

## Concept Drift Experiment

The notebook creates a simulated future dataset by increasing `duration` by 30% and `credit_amount` by 50%, then compares selected numerical feature distributions using the Kolmogorov–Smirnov (KS) test.

This is a **simple simulated distribution-shift experiment**. It is not a real future-data validation. The notebook's future recall and cost calculation reuses the original test labels, so those values should not be interpreted as genuine future performance. PSI and Jensen–Shannon divergence are not included in the current notebook.

## Interactive Application

The notebook contains a cell that writes `app.py` and launches a Gradio interface. The application:

- Collects applicant feature values (sensitive fields removed from the final model are filled internally with stored defaults).
- Displays a Good/Bad risk prediction and model score.
- Shows the strongest positive and negative feature contributions.
- Attempts to generate a counterfactual.
- Appends a basic prediction record to `audit_log.csv`.

The displayed score is a model score, **not a calibrated probability of default**. The app is a demonstration and should not be used with real personal or financial data.

## Repository Structure

A suggested GitHub repository layout:

```text
.
├── German_Credit_Risk_fixed.ipynb
├── README.md
├── German Credit Data.xlsx       # keep locally; do not commit unless permitted
├── credit_model.joblib           # generated by running the notebook
├── app.py                        # generated by the deployment cell
└── audit_log.csv                 # generated when the app is used
```

The notebook currently loads `German Credit Data.xlsx` from a Google Drive path. If running locally, update the `file_path` in the data-loading cell to the location of your local Excel file.

## Installation

Python 3.10+ is recommended. Install the main dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn scipy openpyxl shap lime gradio joblib jupyter
```

The notebook also uses standard Python libraries such as `operator` and `itertools`.

## Run the Notebook

1. Clone or download this repository.
2. Place `German Credit Data.xlsx` in the project directory (or update the notebook's `file_path`).
3. Open `German_Credit_Risk_fixed.ipynb` in Jupyter Notebook or Google Colab.
4. Run the notebook cells in order.
5. The final deployment section creates:
   - `credit_model.joblib`
   - `app.py`

The saved model bundle contains the fitted preprocessing/model pipeline, decision threshold, expected input columns, and feature metadata.

## Run the Gradio App

After running the notebook and generating `credit_model.joblib` and `app.py`, run:

```bash
python app.py
```

The notebook's current launch cell uses `share=True`, which may create a temporary public Gradio link. Do not enter real personal, confidential, or financial information into the demo.

## Limitations and Responsible Use

- The dataset contains only 1,000 historical records and may not represent current applicants or lending conditions.
- The model may learn historical and structural biases present in the dataset.
- Removing sensitive features does not guarantee fairness; other features may act as proxies.
- The cost matrix and decision threshold are project assumptions and may not reflect real institutional policy.
- The model score is not calibrated as an actual default probability.
- Counterfactual search is limited to selected features and candidate changes; failure to find a counterfactual does not prove that none exists.
- The drift experiment is simulated and does not establish real-world future performance.
- Human review and independent validation are required before any real-world use.

## Reproducibility

The notebook uses fixed random seeds for the train/test split and cross-validation. Exact results may still vary across library versions or execution environments.

## Academic Disclaimer

This repository documents an academic Explainable AI and Credit Risk project. It is intended for learning, experimentation, and demonstration only.
