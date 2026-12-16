# Credit Risk Modeling & Credit Score Prediction

An end-to-end machine learning portfolio project exploring loan default prediction, borrower risk ranking, and interactive credit risk assessment with Streamlit.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Status](https://img.shields.io/badge/Status-Educational%20prototype-blue)

## Overview

Credit risk assessment helps lenders understand which borrowers are more likely to default. This project explores how machine learning can support risk ranking while accounting for the trade-off between missed defaulters and incorrectly flagged non-defaulters.

The workflow integrates 50,000 records from three datasets, engineers financial risk indicators, compares classification models, evaluates their ranking performance, and exposes the selected model through a Streamlit interface.

> **Scope:** This is an educational prototype, not a validated lending system or an official credit bureau score. The model's probability outputs have not been calibrated for real-world lending decisions.

## Key results

The following figures are from the saved notebook evaluation, not an independently reproduced or externally validated benchmark.

| Metric | Selected Logistic Regression |
|---|---:|
| ROC-AUC | 98.30% |
| Decile-based KS statistic | 85.80% |
| Default-class recall | 94% |
| Default-class precision | 57% |
| Default-class F1-score | 71% |
| Overall accuracy | 93% |
| Gini coefficient (derived from AUC) | 96.59% |

The top 10% of test borrowers ranked by model output contained 918 of 1,108 actual defaulters (82.85%). The top 20% contained 1,088 (98.19%). These are retrospective results on this dataset, not guarantees of future performance.

## Dataset

The notebook joins three CSV files using `cust_id`:

| File | Contents |
|---|---|
| `customers.csv` | Customer demographics and profile information |
| `loans.csv` | Loan characteristics and default outcomes |
| `bureau_data.csv` | Credit history and bureau-related indicators |

The binary target is `default`: 0 = non-default, 1 = default. The notebook uses 37,500 training records and 12,500 test records (75:25 split). The test set contains 1,108 defaults and 11,392 non-defaults, approximately 8.86% default prevalence.

Data originated from the project-based learning exercise. Obtain the original files through the appropriate source and verify redistribution permissions before publishing them.

## Machine learning workflow

```mermaid
flowchart TD
    A[Customer, loan and bureau datasets] --> B[Merge and clean data]
    B --> C[Train/test split]
    C --> D[EDA and feature engineering]
    D --> E[Scaling, encoding and feature selection]
    E --> F[Training data resampling]
    F --> G[Logistic Regression and XGBoost]
    G --> H[Hyperparameter tuning]
    H --> I[Test evaluation and risk ranking]
    I --> J[Joblib model artifact]
    J --> K[Prediction helper]
    K --> L[Streamlit interface]
```

This diagram summarizes the project workflow, not a claim that every transformation is already encapsulated in a leakage-safe pipeline.

### 1. Data preparation and EDA

- Merge datasets and inspect missing values, duplicates and unusual values.
- Explore distributions and relationships with the default target using plots and correlation analysis.
- Investigate class imbalance and borrower behavior.

### 2. Feature engineering and selection

| Technique | Purpose |
|---|---|
| Loan-to-income ratio | Loan amount relative to income |
| Delinquency ratio | Relative frequency of delinquent months |
| Average days past due (DPD) | Average delinquency severity |
| VIF | Investigate multicollinearity among numerical features |
| Weight of Evidence (WOE) and Information Value (IV) | Explore predictive separation of categories and features |
| MinMaxScaler | Scale numerical inputs using fitted training parameters |
| Dummy encoding | Represent categorical inputs numerically |

### 3. Imbalanced classification

Random undersampling and SMOTE-Tomek were explored to improve minority-class detection. The selected Logistic Regression model was trained on SMOTE-Tomek-resampled training data.

### 4. Model development and optimization

Logistic Regression and XGBoost were compared using baseline training, RandomizedSearchCV and Optuna. The project investigates how tuning and resampling affect precision, recall and F1-score.

| Metric | Tuned Logistic Regression | Tuned XGBoost |
|---|---:|---:|
| Accuracy | 93% | 96% |
| Default precision | 57% | 74% |
| Default recall | 94% | 84% |
| Default F1-score | 71% | 79% |

These are the saved Optuna-tuned, SMOTE-Tomek experiment results. Logistic Regression was selected for its higher default recall in this comparison and coefficient-based interpretability. XGBoost offered better precision and F1-score. Other experiments in the notebook achieved different trade-offs; the selected model is not universally optimal.

### 5. Credit risk evaluation

- **ROC-AUC:** Measures the ability to rank defaults above non-defaults.
- **KS statistic:** Maximum separation between cumulative default and non-default rates at the evaluated decile boundaries.
- **Gini coefficient:** Derived as `2 × ROC-AUC − 1`.
- **Rank ordering:** Sort borrowers by predicted risk, divide them into deciles and examine how defaults concentrate in higher-risk groups.
- **Classification report:** Evaluate class-specific precision, recall and F1-score rather than accuracy alone.

## Streamlit application

The interface accepts applicant profile, loan details and credit history inputs, and returns a model default-risk output, custom score and rating.

Inputs include age, income, residence type, loan amount, tenure, purpose, loan type, average DPD, delinquency ratio, credit utilization and open loan accounts. The prediction helper calculates derived features, encodes categories, applies the saved scaler and orders the columns expected by the model.

### Custom credit scoring

The application maps the model's default-class output `p` to a custom score:

```
score = 300 + (1 - p) * 600
```

| Score | Rating |
|---|---|
| 300–499 | Poor |
| 500–649 | Average |
| 650–749 | Good |
| 750–900 | Excellent |

These thresholds and the linear score transformation are demonstration choices, not validated industry scoring standards.

## Technology stack

| Area | Tools |
|---|---|
| Language and analysis | Python, Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Statistical analysis | Statsmodels, SciPy |
| Machine learning | Scikit-learn, XGBoost |
| Imbalance handling | Imbalanced-learn |
| Optimization | Optuna, RandomizedSearchCV |
| Serialization | Joblib |
| Interface | Streamlit |
| Experimentation | Jupyter Notebook |

## Repository structure

```text
credit-risk-modeling/
├── artifacts/
│   └── model_data.joblib
├── datasets/                    # Required to retrain; subject to data permissions
│   ├── customers.csv
│   ├── loans.csv
│   └── bureau_data.csv
├── credit_risk_modeling.ipynb   # Analysis, experiments and training
├── main.py                     # Streamlit interface
├── prediction_helper.py        # Preprocessing and inference
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and usage

1. Clone your repository and open its root directory.
2. Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Place the trusted trained artifact at `artifacts/model_data.joblib`. If retraining, place the authorized datasets in `datasets/`, run the notebook in order and save the artifact. Create the artifacts directory first if necessary.

5. Check that the artifact's actual keys and feature names match `prediction_helper.py`. In particular, the uploaded notebook uses `scaled_columns`, while another helper version uses `cols_to_scale`. Inspect the saved artifact rather than assuming the key name. Use matching training and inference package versions. Never load untrusted Joblib files.

6. Start the application:

```bash
streamlit run main.py
```

7. Enter demonstration applicant values and submit the assessment.

## Deployment

The application is designed for Streamlit Community Cloud. Commit the application files, compatible dependency versions and the trusted artifact (if redistribution is permitted). Connect the repository in Streamlit Community Cloud, select `main.py` as the entry point, and test the deployed app with synthetic applicant inputs.

## Limitations and responsible use

- Resampling was performed before cross-validation in some experiments; move it inside training folds to avoid information leakage and re-evaluate.
- Fit preprocessing and feature selection within the cross-validation pipeline and retain a final untouched test set.
- Verify that DPD, delinquency and other credit history features were available at the intended prediction time.
- Resampled training data can distort probability estimates; calibrate using representative data and assess calibration quality.
- Confirm feature units, encoding, input ranges and artifact compatibility before deployment.
- Evaluate temporal generalization, fairness, privacy and business costs before considering any real lending application.
- No real applicant data should be entered into a public educational demo.

## Future roadmap

- [ ] Leakage-safe preprocessing and resampling pipelines
- [ ] Probability calibration and cost-sensitive threshold selection
- [ ] SHAP-based explainability and fairness evaluation
- [ ] FastAPI inference service and automated tests
- [ ] Docker containerization and MLflow experiment tracking
- [ ] CI/CD and reproducible cloud deployment
- [ ] Data drift, performance monitoring and retraining strategy

## Author

**Muhammad Basit** — Computer Science student exploring Machine Learning, Data Science, AI Engineering and MLOps.

## Acknowledgments

Thanks to Codebasics for the project-based machine learning learning resources that supported this work.

## License

No license is specified here until the author confirms the intended code license and third-party dataset and course-material permissions. Dataset and course-material rights may differ from rights to original project code.
