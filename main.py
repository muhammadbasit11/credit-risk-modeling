"""Streamlit dashboard for the credit risk model."""
import streamlit as st

# Page configuration must come before other Streamlit UI commands.
st.set_page_config(page_title='Credit Risk Analytics', page_icon='📊', layout='wide')

# Handle missing or incompatible artifacts without exposing a traceback.
try:
    from prediction_helper import predict
except Exception as exc:
    st.error('Unable to load the prediction model. Check artifacts/model_data.joblib and the installed package versions.')
    st.caption(f'Error type: {type(exc).__name__}')
    st.stop()

# Sidebar describes the model and its limitations.
with st.sidebar:
    st.header('Credit Risk Analytics')
    st.caption('Machine learning portfolio project')
    st.divider()
    st.markdown('**Model:** Logistic Regression')
    st.markdown('**Target:** Loan default (class 1)')
    st.markdown('**Score range:** 300–900')
    st.divider()
    st.markdown('**Score guide**')
    st.markdown('🟢 Excellent: 750–900  \n🔵 Good: 650–749  \n🟠 Average: 500–649  \n🔴 Poor: 300–499')
    st.info('Educational demonstration only. Scores and probabilities are not validated for real lending decisions.')

st.title('Credit Risk Assessment')
st.caption('Applicant profile • Loan details • Credit history')
st.markdown('Enter applicant information to estimate relative default risk and generate a custom credit score.')

# A form groups inputs and runs inference only when submitted.
with st.form('credit_assessment'):
    st.subheader('01 · Applicant profile')
    c1, c2, c3 = st.columns(3)
    age = c1.number_input('Age (years)', min_value=18, max_value=100, value=28, step=1)
    income = c2.number_input('Income', min_value=1, value=1200000, step=10000,
                             help='Use the same currency and income period as the training dataset.')
    residence_type = c3.selectbox('Residence type', ['Owned', 'Rented', 'Mortgage'])
    st.divider()
    st.subheader('02 · Loan details')
    c1, c2, c3, c4 = st.columns(4)
    loan_amount = c1.number_input('Loan amount', min_value=1, value=2560000, step=10000)
    loan_tenure_months = c2.number_input('Tenure (months)', min_value=1, value=36, step=1)
    loan_purpose = c3.selectbox('Loan purpose', ['Education', 'Home', 'Auto', 'Personal'])
    loan_type = c4.selectbox('Loan type', ['Unsecured', 'Secured'])
    st.divider()
    st.subheader('03 · Credit history')
    st.caption('Enter historical information available at the time of assessment.')
    c1, c2, c3, c4 = st.columns(4)
    delinquency_ratio = c1.number_input('Delinquency ratio (%)', min_value=0.0, max_value=100.0, value=30.0, step=0.1,
                                        help='Delinquent months ÷ total loan months × 100.')
    avg_dpd_per_delinquency = c2.number_input('Average DPD (days)', min_value=0.0, value=20.0, step=0.1,
                                              help='Total days past due ÷ delinquent months. Enter zero if there were none.')
    credit_utilization_ratio = c3.number_input('Credit utilization (%)', min_value=0.0, max_value=100.0, value=30.0, step=0.1)
    num_open_accounts = c4.number_input('Open loan accounts', min_value=1, max_value=4, value=2, step=1)
    submitted = st.form_submit_button('Calculate credit risk', type='primary', use_container_width=True)

# Results refer to the submitted profile (not unsaved changes in the form).
if submitted:
    st.session_state.pop('assessment', None)
    try:
        probability, score, rating = predict(
            age=age, income=income, loan_amount=loan_amount,
            loan_tenure_months=loan_tenure_months,
            avg_dpd_per_delinquency=avg_dpd_per_delinquency,
            delinquency_ratio=delinquency_ratio,
            credit_utilization_ratio=credit_utilization_ratio,
            num_open_accounts=num_open_accounts,
            residence_type=residence_type, loan_purpose=loan_purpose,
            loan_type=loan_type,
        )
        st.session_state['assessment'] = (probability, score, rating, round(loan_amount / income, 2))
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f'Prediction failed ({type(exc).__name__}). Check the saved model and feature configuration.')

if 'assessment' in st.session_state:
    probability, score, rating, ratio = st.session_state['assessment']
    st.divider()
    st.subheader('Assessment results')
    st.caption('Results for the most recently submitted applicant.')
    a, b, c, d = st.columns(4)
    a.metric('Model default output', f'{probability:.2%}')
    b.metric('Custom credit score', f'{score} / 900')
    c.metric('Risk rating', rating)
    d.metric('Loan-to-income ratio', f'{ratio:.2f}×')
    # Normalize 300–900 to the 0–1 interval required by st.progress.
    st.progress(max(0.0, min(1.0, (score - 300) / 600)))
    if rating == 'Excellent':
        st.success('Excellent · Lower relative model risk')
    elif rating == 'Good':
        st.info('Good · Relatively lower model risk')
    elif rating == 'Average':
        st.warning('Average · Elevated relative model risk')
    else:
        st.error('Poor · Higher relative model risk')
    st.caption('The model was trained on resampled data; its probability output is uncalibrated. The score and rating are illustrative, not a lending recommendation.')
else:
    st.info('Complete the applicant form and calculate credit risk to view the assessment.')

with st.expander('How does the model calculate the score?'):
    st.markdown('The saved model receives scaled numerical features and one-hot encoded categories. Logistic regression produces a default-class probability output.')
    st.latex(r'\text{Score} = 300 + 600(1 - p_{\mathrm{default}})')
    st.write('A larger model default output produces a lower custom score.')

st.divider()
st.caption('Credit Risk Analytics | Educational ML portfolio project | Muhammad Basit')
