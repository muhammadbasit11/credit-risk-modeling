"""Prepare customer data and run the saved credit risk model."""
from pathlib import Path
import math
import joblib
import pandas as pd


# ---------------------------------------------------------------------------
# 1. LOAD THE SAVED FILES
# ---------------------------------------------------------------------------
# WHY Path(__file__)? The old "artifacts/model.joblib" only works if you start
# Streamlit from the exact right folder. This builds the path from the location
# of THIS file, so it works from anywhere.
model_path = Path(__file__).parent / "artifacts"

model_data = joblib.load(model_path/ "model_data.joblib")
model = model_data['model']
scaler = model_data['scaler']
features = list(model_data['features'])
cols_to_scale = model_data["scaled_columns"]

def prepare_input(age, income, loan_amount, loan_tenure_months,
                  avg_dpd_per_delinquency, delinquency_ratio,
                  credit_utilization_ratio, num_open_accounts,
                  residence_type, loan_purpose, loan_type):
    # Validate data even if this function is called outside Streamlit.
    values = [age, income, loan_amount, loan_tenure_months,
              avg_dpd_per_delinquency, delinquency_ratio,
              credit_utilization_ratio, num_open_accounts]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('All numeric inputs must be finite.')
    if not 18 <= age <= 100 or income <= 0 or loan_amount <= 0 or loan_tenure_months < 1:
        raise ValueError('Enter a valid age, positive income, loan amount and tenure.')
    if not 0 <= delinquency_ratio <= 100 or not 0 <= credit_utilization_ratio <= 100:
        raise ValueError('Ratios must be between 0 and 100 percent for this demo.')
    if avg_dpd_per_delinquency < 0 or not 1 <= num_open_accounts <= 4:
        raise ValueError('Enter valid credit history values (1–4 open accounts).')
    if delinquency_ratio == 0 and avg_dpd_per_delinquency != 0:
        raise ValueError('Average DPD must be zero when delinquency ratio is zero.')
    if residence_type not in ['Owned', 'Rented', 'Mortgage'] or loan_purpose not in ['Education', 'Home', 'Auto', 'Personal'] or loan_type not in ['Unsecured', 'Secured']:
        raise ValueError('Invalid categorical input.')

    # Use the same names, units and rounding as the training notebook.
    input_data = {
        'age': age,
        'loan_tenure_months': loan_tenure_months,
        'number_of_open_accounts': num_open_accounts,
        'credit_utilization_ratio': credit_utilization_ratio,
        'loan_income_ratio': round(loan_amount / income, 2),
        'delinquency_ratio': round(delinquency_ratio, 1),
        'avg_dpd_per_delinquency': round(avg_dpd_per_delinquency, 1),
        # Match the notebook's drop_first=True one-hot encoding.
        'residence_type_Owned': int(residence_type == 'Owned'),
        'residence_type_Rented': int(residence_type == 'Rented'),
        'loan_purpose_Education': int(loan_purpose == 'Education'),
        'loan_purpose_Home': int(loan_purpose == 'Home'),
        'loan_purpose_Personal': int(loan_purpose == 'Personal'),
        'loan_type_Unsecured': int(loan_type == 'Unsecured'),
    }
    # Never invent a value for a feature actually used by the model.
    missing = set(features) - set(input_data)
    if missing:
        raise ValueError(f'Missing model features: {sorted(missing)}')
    # The scaler was fitted before feature selection. MinMaxScaler scales
    # each column independently, so placeholders for discarded columns
    # do not affect the retained features. Use their training minima.
    for col, minimum in zip(cols_to_scale, scaler.data_min_):
        if col not in input_data:
            input_data[col] = minimum
    df = pd.DataFrame([input_data])
    # Transform using the fitted scaler; never fit on a new applicant.
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    return df[features]


def calculate_credit_score(input_df, base_score=300, scale_length=600):
    # Find the column for class 1 (default), rather than assuming its position.
    default_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(input_df)[0, default_index])
    # Custom educational score, not a validated bureau score.
    score = int(base_score + (1 - probability) * scale_length)
    if score < 500:
        rating = 'Poor'
    elif score < 650:
        rating = 'Average'
    elif score < 750:
        rating = 'Good'
    else:
        rating = 'Excellent'
    return probability, score, rating


def predict(age, income, loan_amount, loan_tenure_months,
            avg_dpd_per_delinquency, delinquency_ratio,
            credit_utilization_ratio, num_open_accounts,
            residence_type, loan_purpose, loan_type):
    # Keep the original public function signature and return format.
    input_df = prepare_input(age, income, loan_amount, loan_tenure_months,
                             avg_dpd_per_delinquency, delinquency_ratio,
                             credit_utilization_ratio, num_open_accounts,
                             residence_type, loan_purpose, loan_type)
    return calculate_credit_score(input_df)
