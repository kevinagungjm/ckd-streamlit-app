import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load pipeline Random Forest ---
pipeline = joblib.load("ckd_rf_pipeline.pkl")

st.title("Prediksi CKD - Random Forest")

st.markdown("Masukkan nilai pasien:")

# --- Slider untuk numeric features (pastikan semua float) ---
sg = st.slider("Specific Gravity (sg)", 1.005, 1.030, 1.020, 0.001)
al = st.slider("Albumin (al)", 0.0, 5.0, 0.0, 1.0)
bgr = st.slider("Blood Glucose Random (bgr)", 70.0, 300.0, 100.0, 1.0)
hemo = st.slider("Hemoglobin (hemo)", 5.0, 20.0, 13.0, 0.1)

# --- Selectbox untuk categorical features ---
pc = st.selectbox("Packed Cell (pc)", ["normal", "abnormal"])
htn = st.selectbox("Hypertension (htn)", ["no", "yes"])
dm = st.selectbox("Diabetes Mellitus (dm)", ["no", "yes"])

# --- Buat DataFrame input untuk prediksi ---
input_df = pd.DataFrame({
    'sg':[sg],
    'al':[al],
    'bgr':[bgr],
    'hemo':[hemo],
    'pc':[pc],
    'htn':[htn],
    'dm':[dm]
})

# --- Tombol prediksi ---
if st.button("Prediksi CKD"):
    prob = pipeline.predict_proba(input_df)[0,1]
    pred_class = pipeline.predict(input_df)[0]
    st.write(f"Prediksi CKD: {'Positif' if pred_class==1 else 'Negatif'}")
    st.write(f"Probabilitas Positif CKD: {prob:.2f}")
