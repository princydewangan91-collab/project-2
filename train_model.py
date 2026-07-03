"""
=========================================================
Supply Chain Demand Forecasting
Model Training
=========================================================
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv(
    r"C:\Users\Dell\Downloads\sales_features.csv"
)

print("=" * 60)
print("Dataset Loaded Successfully")
print("=" * 60)

print(df.head())

# -----------------------------
# Train-Test Split
# -----------------------------

split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

FEATURES = [col for col in df.columns if col not in ["date", "sales"]]

X_train = train[FEATURES]
y_train = train["sales"]

X_test = test[FEATURES]
y_test = test["sales"]

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# -----------------------------
# Train Model
# -----------------------------

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------

predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

rmse = np.sqrt(mean_squared_error(y_test, predictions))
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"RMSE : {rmse:.2f}")
print(f"MAE  : {mae:.2f}")
print(f"R²   : {r2:.4f}")

# -----------------------------
# Save Model
# -----------------------------

joblib.dump(model, "demand_forecasting_model.pkl")

print("\nModel Saved Successfully!")

# -----------------------------
# Feature Importance
# -----------------------------

importance = pd.DataFrame({

    "Feature": FEATURES,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features")

print(importance.head(10))

importance.to_csv(
    "feature_importance.csv",
    index=False
)

# -----------------------------
# Plot Predictions
# -----------------------------

plt.figure(figsize=(12,6))

plt.plot(
    y_test.values,
    label="Actual"
)

plt.plot(
    predictions,
    label="Predicted"
)

plt.title("Actual vs Predicted Sales")

plt.xlabel("Days")

plt.ylabel("Sales")

plt.legend()

plt.grid(True)

plt.savefig("prediction_plot.png")

plt.show()

print("\nPrediction plot saved!")

print("\nTraining Completed Successfully.")