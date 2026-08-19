import streamlit as st
import pandas as pd
import pickle
from predictions import predict

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# Title
# -----------------------------
st.title("📈 Retail Sales Forecasting Dashboard")
st.markdown("---")

# -----------------------------
# Load Metrics
# -----------------------------
try:
    metrics = pickle.load(open("metrics.pkl", "rb"))

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", f"{metrics['MAE']:.4f}")
    col2.metric("RMSE", f"{metrics['RMSE']:.4f}")
    col3.metric("RMSLE", f"{metrics['RMSLE']:.4f}")
    col4.metric("R² Score", f"{metrics['R2 Score']:.4f}")

except:
    st.warning("metrics.pkl not found.")

st.markdown("---")

# -----------------------------
# Upload CSV
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Test CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)
    

    st.subheader("Uploaded Data")
    st.dataframe(df.head())

    if st.button("Predict Sales"):

        with st.spinner("Predicting..."):

            pred = predict(df)

            df["Predicted Sales"] = pred

        st.success("Prediction Completed!")

        st.subheader("Predictions")

        st.dataframe(df.head())

        st.line_chart(df["Predicted Sales"])

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Predictions",
            csv,
            file_name="predictions.csv",
            mime="text/csv"
        )

st.markdown("---")

st.info("Developed using LightGBM + XGBoost Ensemble + Streamlit")