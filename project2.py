"""
=========================================================
Supply Chain Demand Forecasting
Preprocessing Module
=========================================================
Author : Princy Dewangan
=========================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


class DataPreprocessor:

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    # -------------------------------------------------
    # Dataset Information
    # -------------------------------------------------

    def dataset_info(self):

        print("=" * 60)
        print("DATASET INFORMATION")
        print("=" * 60)

        print(f"\nRows    : {self.df.shape[0]}")
        print(f"Columns : {self.df.shape[1]}")

        print("\nData Types")
        print(self.df.dtypes)

        print("\nMissing Values")
        print(self.df.isnull().sum())

        print("\nDuplicate Rows :", self.df.duplicated().sum())

    # -------------------------------------------------
    # Convert Date
    # -------------------------------------------------

    def convert_date(self, date_column):

        self.df[date_column] = pd.to_datetime(self.df[date_column])

        return self.df

    # -------------------------------------------------
    # Remove Duplicate Rows
    # -------------------------------------------------

    def remove_duplicates(self):

        before = len(self.df)

        self.df = self.df.drop_duplicates()

        after = len(self.df)

        print(f"\nRemoved {before-after} duplicate rows.")

        return self.df

    # -------------------------------------------------
    # Missing Value Handling
    # -------------------------------------------------

    def fill_missing(self):

        numeric_columns = self.df.select_dtypes(
            include=np.number
        ).columns

        categorical_columns = self.df.select_dtypes(
            include="object"
        ).columns

        for col in numeric_columns:

            self.df[col].fillna(
                self.df[col].median(),
                inplace=True
            )

        for col in categorical_columns:

            self.df[col].fillna(
                self.df[col].mode()[0],
                inplace=True
            )

        return self.df

    # -------------------------------------------------
    # Label Encoding
    # -------------------------------------------------

    def encode_categories(self):

        encoder = LabelEncoder()

        categorical_columns = self.df.select_dtypes(
            include="object"
        ).columns

        for col in categorical_columns:

            self.df[col] = encoder.fit_transform(
                self.df[col]
            )

        return self.df

    # -------------------------------------------------
    # Remove Outliers
    # -------------------------------------------------

    def remove_outliers(self, columns):

        for col in columns:

            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            self.df = self.df[
                (self.df[col] >= lower) &
                (self.df[col] <= upper)
            ]

        self.df.reset_index(drop=True, inplace=True)

        return self.df

    # -------------------------------------------------
    # Summary Statistics
    # -------------------------------------------------

    def summary(self):

        print("\nSummary Statistics")

        print(self.df.describe())

    # -------------------------------------------------
    # Save Dataset
    # -------------------------------------------------

    def save(self, filename):

        self.df.to_csv(filename, index=False)

        print(f"\nSaved cleaned dataset -> {filename}")

        return self.df


# =====================================================
# Example
# =====================================================

if __name__ == "__main__":

    print("=" * 60)
    print("PREPROCESSING MODULE")
    print("=" * 60)

    # Replace with your own dataset
    df = pd.read_csv(r"C:\Users\Dell\Downloads\sales.csv")
    processor = DataPreprocessor(df)

    processor.dataset_info()

    processor.convert_date("date")

    processor.remove_duplicates()

    processor.fill_missing()

    processor.summary()

    processor.save("clean_sales.csv")

    print("\nPreprocessing Completed Successfully.")