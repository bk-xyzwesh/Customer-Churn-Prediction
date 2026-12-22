import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.joblib")

st.title("Prédiction du départ client")

tenure = st.slider("Ancienneté (mois)", 0, 72, 12)
monthly = st.number_input("Facture mensuelle", 0.0, 150.0, 70.0)
contract = st.selectbox("Contrat", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"])
support = st.selectbox("Support technique", ["Yes", "No", "No internet service"])
payment = st.selectbox("Paiement", ["Electronic check", "Mailed check",
                                    "Bank transfer (automatic)", "Credit card (automatic)"])

client = pd.DataFrame([{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": internet, "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": support, "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": "Yes",
    "PaymentMethod": payment, "MonthlyCharges": monthly,
    "TotalCharges": monthly * tenure
}])

if st.button("Prédire"):
    proba = model.predict_proba(client)[0][1]
    if proba > 0.5:
        st.error(f"Attention : ce client risque de partir ({proba:.0%})")
    else:
        st.success(f"Ce client va sûrement rester ({proba:.0%} de risque)")