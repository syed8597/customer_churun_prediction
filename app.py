# app.py

import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np

# Load model and columns
model = joblib.load("model.pkl")
with open("columns.json", "r") as f:
    feature_columns = json.load(f)

# App Title
st.title("📊 Telco Customer Churn Prediction")
st.markdown("Predict whether a customer will **churn** or not using machine learning.")

# Sidebar inputs
st.sidebar.header("Customer Information")

# 🧠 Input Function (Fixed)
def user_input():
    input_data = {}

    input_data['SeniorCitizen'] = st.sidebar.selectbox("Senior Citizen", [0, 1])
    input_data['tenure'] = st.sidebar.slider("Tenure (in months)", 0, 72, 12)
    input_data['MonthlyCharges'] = st.sidebar.slider("Monthly Charges", 10, 150, 70)
    input_data['TotalCharges'] = st.sidebar.slider("Total Charges", 0, 9000, 1000)

    # Binary categorical features
    input_data['gender_Male'] = st.sidebar.selectbox("Gender", ['Female', 'Male']) == 'Male'
    input_data['Partner_Yes'] = st.sidebar.selectbox("Has Partner?", ['No', 'Yes']) == 'Yes'
    input_data['Dependents_Yes'] = st.sidebar.selectbox("Has Dependents?", ['No', 'Yes']) == 'Yes'
    input_data['PhoneService_Yes'] = st.sidebar.selectbox("Phone Service?", ['No', 'Yes']) == 'Yes'
    input_data['PaperlessBilling_Yes'] = st.sidebar.selectbox("Paperless Billing?", ['No', 'Yes']) == 'Yes'

    # Contract type (avoid duplicate widget issue)
    contract = st.sidebar.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
    input_data['Contract_One year'] = contract == 'One year'
    input_data['Contract_Two year'] = contract == 'Two year'

    # Internet service
    internet = st.sidebar.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
    input_data['InternetService_Fiber optic'] = internet == 'Fiber optic'
    input_data['InternetService_No'] = internet == 'No'

    return input_data

# Get input
user_data = user_input()

# Convert to DataFrame and match columns
input_df = pd.DataFrame([user_data])
for col in feature_columns:
    if col not in input_df.columns:
        input_df[col] = 0  # Default value for missing dummy variables

input_df = input_df[feature_columns]  # Reorder columns

# Predict button
if st.button("Predict Churn"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("🧠 Prediction Result")
    st.write("Churn Prediction:", "Yes 🔴" if prediction else "No 🟢")
    st.write("Probability of Churn: {:.2f}%".format(probability * 100))
