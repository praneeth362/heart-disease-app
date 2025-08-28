import streamlit as st
import pandas as pd
import joblib

# Load the trained pipeline
model = joblib.load("heart_disease_pipeline.pkl")

# Page title
st.set_page_config(page_title="❤️ Heart Disease Prediction", layout="wide")
st.title("❤️ Heart Disease Prediction App")
st.write("Enter your details below to predict the risk of heart disease.")

st.header("Patient Information")

# Group input fields in two columns
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 45)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox("Chest Pain Type", ["TA", "ATA", "NAP", "ASY"])
    resting_bp = st.number_input("Resting Blood Pressure", 50, 200, 120)
    cholesterol = st.number_input("Cholesterol", 50, 600, 200)

with col2:
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "LVH", "ST"])
    max_hr = st.number_input("Max Heart Rate", 50, 220, 150)
    exercise_angina = st.selectbox("Exercise Induced Angina", ["Y", "N"])
    oldpeak = st.number_input("Oldpeak (ST depression)", -2.0, 6.0, 1.5)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# Prepare input for prediction
input_dict = {
    "Age": [age],
    "Sex": [sex],
    "ChestPainType": [chest_pain],
    "RestingBP": [resting_bp],
    "Cholesterol": [cholesterol],
    "FastingBS": [fasting_bs],
    "RestingECG": [resting_ecg],
    "MaxHR": [max_hr],
    "ExerciseAngina": [exercise_angina],
    "Oldpeak": [oldpeak],
    "ST_Slope": [st_slope]
}

input_df = pd.DataFrame(input_dict)

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1] if hasattr(model, "predict_proba") else None
    
    if prediction == 1:
        st.error(f"⚠️ High chance of Heart Disease")
        if probability:
            st.info(f"Predicted probability: {probability:.2f}")
    else:
        st.success(f"✅ Low chance of Heart Disease")
        if probability:
            st.info(f"Predicted probability: {probability:.2f}")

