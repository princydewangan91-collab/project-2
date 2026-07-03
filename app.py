import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Page Config
# -----------------------------

st.set_page_config(
    page_title="Supply Chain Demand Forecasting",
    page_icon="📦",
    layout="wide"
)

st.title("📦 AI Supply Chain Demand Forecasting")

st.markdown("---")

# -----------------------------
# Load Model
# -----------------------------

try:
    model = joblib.load("demand_forecasting_model.pkl")
    st.success("✅ Model Loaded Successfully")
except:
    st.error("Model not found.")
    st.stop()

# -----------------------------
# Upload Dataset
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload sales_features.csv",
    type="csv"
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    FEATURES = [c for c in df.columns if c not in ["date", "sales"]]

    X = df[FEATURES]

    predictions = model.predict(X)

    df["Predicted Sales"] = predictions

    # -----------------------------
    # KPIs
    # -----------------------------

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Sales",
        f"{df['sales'].mean():.2f}"
    )

    c2.metric(
        "Average Prediction",
        f"{df['Predicted Sales'].mean():.2f}"
    )

    c3.metric(
        "Maximum Sales",
        int(df["sales"].max())
    )

    # -----------------------------
    # Actual vs Prediction
    # -----------------------------

    st.subheader("Actual vs Predicted Sales")

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        df["sales"],
        label="Actual"
    )

    ax.plot(
        df["Predicted Sales"],
        label="Predicted"
    )

    ax.legend()

    st.pyplot(fig)

    # -----------------------------
    # Future Forecast
    # -----------------------------

    st.subheader("30-Day Forecast")

    future = []

    last_prediction = predictions[-1]

    for i in range(30):

        future.append(last_prediction)

    forecast = pd.DataFrame({

        "Day": range(1,31),

        "Forecast Sales": future

    })

    st.dataframe(forecast)

    fig2, ax2 = plt.subplots(figsize=(12,4))

    ax2.plot(
        forecast["Day"],
        forecast["Forecast Sales"],
        linewidth=3
    )

    st.pyplot(fig2)

    # -----------------------------
    # Download
    # -----------------------------

    csv = forecast.to_csv(index=False)

    st.download_button(

        "Download Forecast",

        csv,

        "forecast.csv",

        "text/csv"

    )

    st.success("Forecast Completed Successfully!")