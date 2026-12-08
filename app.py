import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Crop Recommender", page_icon="🌾")

@st.cache_resource
def load():
    return (joblib.load("crop_model.pkl"),
            joblib.load("label_encoder.pkl"),
            joblib.load("features.pkl"))

model, le, features = load()

st.title("🌾 Crop Recommendation System")
st.write("Soil and weather details enter chey, ye crop best ani cheptha.")

c1, c2 = st.columns(2)
with c1:
    N = st.slider("Nitrogen (N)", 0, 140, 50)
    P = st.slider("Phosphorus (P)", 5, 145, 50)
    K = st.slider("Potassium (K)", 5, 205, 50)
    ph = st.slider("Soil pH", 3.5, 10.0, 6.5, 0.1)
with c2:
    temp = st.slider("Temperature (°C)", 8.0, 44.0, 25.0, 0.5)
    hum = st.slider("Humidity (%)", 14.0, 100.0, 70.0, 0.5)
    rain = st.slider("Rainfall (mm)", 20.0, 300.0, 100.0, 1.0)

if st.button("Recommend Crop 🌱"):
    sample = pd.DataFrame([[N, P, K, temp, hum, ph, rain]], columns=features)
    probs = model.predict_proba(sample)[0]
    top3 = np.argsort(probs)[::-1][:3]

    st.success(f"Best crop: **{le.classes_[top3[0]].title()}** ({probs[top3[0]]*100:.1f}%)")

    st.subheader("Top 3 recommendations")
    for i in top3:
        st.write(f"**{le.classes_[i].title()}**: {probs[i]*100:.1f}%")
        st.progress(float(probs[i]))
