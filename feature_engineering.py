"""
=========================================================
Supply Chain Demand Forecasting
Feature Engineering
=========================================================
"""

import pandas as pd
import numpy as np


class FeatureEngineer:

    def __init__(self, df):
        self.df = df.copy()

    def build(self):

        # --------------------------
        # Convert Date
        # --------------------------
        self.df["date"] = pd.to_datetime(self.df["date"])

        self.df = self.df.sort_values("date").reset_index(drop=True)

        # --------------------------
        # Calendar Features
        # --------------------------
        self.df["year"] = self.df["date"].dt.year
        self.df["month"] = self.df["date"].dt.month
        self.df["day"] = self.df["date"].dt.day
        self.df["week"] = self.df["date"].dt.isocalendar().week.astype(int)
        self.df["quarter"] = self.df["date"].dt.quarter
        self.df["day_of_week"] = self.df["date"].dt.dayofweek
        self.df["day_of_year"] = self.df["date"].dt.dayofyear
        self.df["is_weekend"] = (
            self.df["day_of_week"] >= 5
        ).astype(int)

        self.df["days_since_start"] = (
            self.df["date"] - self.df["date"].min()
        ).dt.days

        # --------------------------
        # Cyclic Features
        # --------------------------
        self.df["month_sin"] = np.sin(
            2 * np.pi * self.df["month"] / 12
        )

        self.df["month_cos"] = np.cos(
            2 * np.pi * self.df["month"] / 12
        )

        self.df["dow_sin"] = np.sin(
            2 * np.pi * self.df["day_of_week"] / 7
        )

        self.df["dow_cos"] = np.cos(
            2 * np.pi * self.df["day_of_week"] / 7
        )

        # --------------------------
        # Lag Features
        # --------------------------
        for lag in [1, 7, 14, 28]:

            self.df[f"lag_{lag}"] = self.df["sales"].shift(lag)

        # --------------------------
        # Rolling Features
        # --------------------------
        shifted = self.df["sales"].shift(1)

        for window in [7, 14, 30]:

            self.df[f"rolling_mean_{window}"] = shifted.rolling(window).mean()

            self.df[f"rolling_std_{window}"] = shifted.rolling(window).std()

            self.df[f"rolling_max_{window}"] = shifted.rolling(window).max()

            self.df[f"rolling_min_{window}"] = shifted.rolling(window).min()

        # --------------------------
        # Exponential Moving Average
        # --------------------------
        self.df["ema_7"] = shifted.ewm(span=7).mean()

        self.df["ema_30"] = shifted.ewm(span=30).mean()

        # Remove rows with missing lag/rolling values
        self.df = self.df.iloc[30:].reset_index(drop=True)

        return self.df


# ======================================================
# Main
# ======================================================

if __name__ == "__main__":

    # Read CSV
    df = pd.read_csv(
        r"C:\Users\Dell\Downloads\sales.csv",
        sep=None,
        engine="python"
    )

    # Clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace("\ufeff", "", regex=False)
    )

    print("Columns Found:")
    print(df.columns.tolist())

    # Verify required columns
    if "date" not in df.columns or "sales" not in df.columns:
        raise ValueError(
            "CSV must contain 'date' and 'sales' columns."
        )

    fe = FeatureEngineer(df)

    df_features = fe.build()

    print("\nFeature Engineering Successful")

    print(df_features.head())

    print("\nShape:", df_features.shape)

    df_features.to_csv(
        r"C:\Users\Dell\Downloads\sales_features.csv",
        index=False
    )

    print("\nSaved: sales_features.csv")