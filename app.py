import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="NHS Hospital Readmission Risk Predictor",
    page_icon="🏥",
    layout="centered"
)

# Load the trained model pipeline
@st.cache_resource
def load_model():
    # Adjust path depending on where app.py is relative to models/
    model_path = 'models/xgb_readmission_model.pkl'
    if not os.path.exists(model_path):
        model_path = '../models/xgb_readmission_model.pkl'
    return joblib.load(model_path)

model = load_model()

# App Header
st.title("🏥 NHS 30-Day Emergency Readmissions Predictor")
st.markdown("""
This clinical decision-support tool utilizes Machine Learning (XGBoost) and Explainable AI (SHAP) 
to evaluate hospital readmission risk based on NHS Compendium operational and demographic datasets.
""")

st.divider()

# Sidebar / Input Form for Clinical/Operational Parameters
st.header("📋 Patient & Provider Parameters")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        year = st.selectbox("Reporting Year", [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026])
        age_breakdown = st.selectbox("Age Group", ["18 to 64", "65 and over", "All Ages", "75 and over"])
        sex_breakdown = st.selectbox("Sex Breakdown", ["Male", "Female"])
        
    with col2:
        denominator = st.number_input("Provider Cohort Denominator (Volume)", min_value=10, max_value=50000, value=1200, step=50)
        expected = st.number_input("Expected Readmissions", min_value=1.0, max_value=5000.0, value=150.0, step=10.0)
        high_volume_provider = st.selectbox("High Volume Provider Flag", options=[0, 1], format_func=lambda x: "Yes (> Median)" if x == 1 else "Standard Volume")

    submitted = st.form_submit_button("Compute Readmission Risk")

# Prediction Logic
if submitted:
    # Construct input dataframe matching the exact feature columns used during training
    input_data = pd.DataFrame({
        'Year': [year],
        'Age Breakdown': [age_breakdown],
        'Sex Breakdown': [sex_breakdown],
        'Denominator': [denominator],
        'Expected': [expected],
        'high_volume_provider': [high_volume_provider]
    })
    
    # Make prediction using the trained pipeline
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0][1]
    
    st.divider()
    st.subheader("🎯 Prediction Results")
    
    if prediction == 1:
        st.error(f"⚠️ **High Readmission Risk Detected** (Probability: {prediction_proba:.2%})")
        st.markdown("*Clinical Recommendation:* Consider routing this provider cohort profile for enhanced post-discharge case management and community care coordination.")
    else:
        st.success(f"✅ **Low Readmission Risk** (Probability: {prediction_proba:.2%})")
        st.markdown("*Clinical Recommendation:* Standard discharge pathway is appropriate.")
        
    # Show feature breakdown input for transparency
    with st.expander("🔍 View Model Input Features"):
        st.dataframe(input_data)