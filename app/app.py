import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import matplotlib.pyplot as plt
import shap
import pickle
import numpy as np
import subprocess

# -------------------------
# AUTO TRAIN MODEL IF MISSING (FOR DEPLOY)
# -------------------------
if not os.path.exists("models/model.pkl"):
    st.warning("Training model... Please wait ⏳")
    subprocess.run([sys.executable, "src/train.py"])

# -------------------------
# LOAD MODEL + FEATURES
# -------------------------
model = pickle.load(open("models/model.pkl", "rb"))
features = pickle.load(open("models/features.pkl", "rb"))

explainer = shap.Explainer(model)

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="HouseAI", page_icon="🏠", layout="wide")

# -------------------------
# PREMIUM STYLE
# -------------------------
st.markdown("""
<style>
.main { background-color: #0f172a; }
h1, h2, h3 { color: #e2e8f0; }
.stButton>button {
    background-color: #6366f1;
    color: white;
    border-radius: 10px;
    height: 50px;
    font-size: 18px;
}
.stButton>button:hover {
    background-color: #4f46e5;
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# HEADER
# -------------------------
st.title("🏠 HouseAI")
st.markdown("### Smart House Price Predictor")

# -------------------------
# INPUTS
# -------------------------
col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input("Area (sq ft)", value=1000)
    bedrooms = st.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)

with col2:
    stories = st.slider("Stories", 1, 4, 2)
    parking = st.slider("Parking", 0, 3, 1)
    mainroad = st.selectbox("Main Road", ["yes", "no"])

with col3:
    basement = st.selectbox("Basement", ["yes", "no"])
    airconditioning = st.selectbox("AC", ["yes", "no"])
    furnishingstatus = st.selectbox(
        "Furnishing",
        ["furnished", "semi-furnished", "unfurnished"]
    )

# -------------------------
# INPUT DICT
# -------------------------
input_dict = {
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "parking": parking,
    "mainroad": mainroad,
    "basement": basement,
    "airconditioning": airconditioning,
    "furnishingstatus": furnishingstatus
}

# -------------------------
# PREPARE INPUT
# -------------------------
import pandas as pd

def prepare_input(data):
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)

    for col in features:
        if col not in df:
            df[col] = 0

    return df[features]

# -------------------------
# PREDICTION
# -------------------------
if st.button("🚀 Predict Price"):
    try:
        input_df = prepare_input(input_dict)
        pred = model.predict(input_df)[0]

        # RESULT CARD
        st.markdown(f"""
        <div style="background:#111827;padding:20px;border-radius:12px">
            <h3 style="color:#9ca3af">Estimated Price</h3>
            <h1 style="color:#22c55e">₹ {round(pred, 2)}</h1>
        </div>
        """, unsafe_allow_html=True)

        # SHAP
        st.subheader("🔍 Explanation")
        shap_values = explainer(input_df)

        fig, ax = plt.subplots()
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Error: {e}")

# -------------------------
# FEATURE IMPORTANCE
# -------------------------
st.subheader("📊 Feature Importance")
try:
    importances = model.feature_importances_
    idx = np.argsort(importances)[-10:]
    st.bar_chart({features[i]: importances[i] for i in idx})
except:
    st.write("Feature importance not available")

# -------------------------
# FOOTER
# -------------------------
st.markdown("---")
st.markdown("Built with ❤️ using ML + Streamlit")