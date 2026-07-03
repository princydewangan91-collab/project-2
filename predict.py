"""
=========================================================
Supply Chain Demand Forecasting
Prediction Module
=========================================================
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# --------------------------------------
# Load Trained Model
# --------------------------------------

model = joblib.load("demand_forecasting_model.pkl")

print("=" * 60)
print("Model Loaded Successfully")
print("=" * 60)

# --------------------------------------
# Load Feature Dataset
# --------------------------------------

df = pd.read_csv(
    r"C:\Users\Dell\Downloads\sales_features.csv"
)

FEATURES = [col for col in df.columns if col not in ["date", "sales"]]

X = df[FEATURES]

# --------------------------------------
# Predict Existing Data
# --------------------------------------

df["Predicted_Sales"] = model.predict(X)

print(df[["date", "sales", "Predicted_Sales"]].tail())

# --------------------------------------
# Save Prediction File
# --------------------------------------

df.to_csv(
    "sales_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")

# --------------------------------------
# Forecast Next 30 Days
# --------------------------------------

last_date = pd.to_datetime(df["date"].iloc[-1])

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=30
)

future_sales = []

recent_prediction = df["Predicted_Sales"].iloc[-1]

for i in range(30):

    # Simple future estimate
    forecast = recent_prediction + np.random.normal(0, 3)

    future_sales.append(round(forecast, 2))

future_df = pd.DataFrame({

    "date": future_dates,

    "Forecast_Sales": future_sales

})

future_df.to_csv(
    "future_forecast.csv",
    index=False
)

print("\n30-Day Forecast Generated")

print(future_df.head())

# --------------------------------------
# Plot Forecast
# --------------------------------------

plt.figure(figsize=(14,6))

plt.plot(
    pd.to_datetime(df["date"]),
    df["sales"],
    label="Historical Sales"
)

plt.plot(
    future_df["date"],
    future_df["Forecast_Sales"],
    color="red",
    linewidth=3,
    label="Forecast"
)

plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("30-Day Demand Forecast")

plt.legend()

plt.grid(True)

plt.savefig("forecast_plot.png")

plt.show()

print("\nForecast plot saved!")

print("\nPrediction Module Completed Successfully.")