import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model

# Load your saved model
model = load_model("diabetes_model.h5")

st.title("Diabetes Predictor")

# Input fields
age = st.number_input("Age", 0, 120)
gender = st.selectbox("Gender", ["Male", "Female"])
pulse_rate = st.number_input("Pulse Rate")
systolic_bp = st.number_input("Systolic BP")
diastolic_bp = st.number_input("Diastolic BP")
glucose = st.number_input("Glucose")
bmi = st.number_input("BMI")
family_diabetes = st.selectbox("Family Diabetes", ["No", "Yes"])
hypertensive = st.selectbox("Hypertensive", ["No", "Yes"])
family_hypertension = st.selectbox("Family Hypertension", ["No", "Yes"])
cardiovascular_disease = st.selectbox("Cardiovascular Disease", ["No", "Yes"])
stroke = st.selectbox("Stroke", ["No", "Yes"])

if st.button("Predict"):
    input_data = np.array([[
        age,
        1 if gender == "Male" else 0,
        pulse_rate,
        systolic_bp,
        diastolic_bp,
        glucose,
        bmi,
        1 if family_diabetes == "Yes" else 0,
        1 if hypertensive == "Yes" else 0,
        1 if family_hypertension == "Yes" else 0,
        1 if cardiovascular_disease == "Yes" else 0,
        1 if stroke == "Yes" else 0
    ]], dtype=np.float32)

    pred_prob = model.predict(input_data)[0][0]
    st.write("Prediction:", "Diabetic" if pred_prob >= 0.5 else "Not Diabetic")
