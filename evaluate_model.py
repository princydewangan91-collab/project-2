import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ----------------------------
# Load Data
# ----------------------------

df = pd.read_csv(r"C:\Users\Dell\Downloads\sales_features.csv")

FEATURES = [c for c in df.columns if c not in ["date", "sales"]]

X = df[FEATURES]
y = df["sales"]

# ----------------------------
# Load Model
# ----------------------------

model = joblib.load("demand_forecasting_model.pkl")

pred = model.predict(X)

# ----------------------------
# Metrics
# ----------------------------

mae = mean_absolute_error(y, pred)
rmse = np.sqrt(mean_squared_error(y, pred))
r2 = r2_score(y, pred)

mape = np.mean(np.abs((y - pred) / y)) * 100

print("=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"MAPE : {mape:.2f}%")
print(f"R²   : {r2:.4f}")

# ----------------------------
# Scatter Plot
# ----------------------------

plt.figure(figsize=(8,6))
plt.scatter(y, pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted")

plt.grid(True)

plt.savefig("actual_vs_predicted.png")

plt.show()

print("\nEvaluation Completed!")