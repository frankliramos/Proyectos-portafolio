import pandas as pd
import numpy as np
from src.config import RAW_DATA_PATH


def load_raw_data():
    """Read the churn workbook and convert total charges to numbers."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"File not found: {RAW_DATA_PATH}")

    df = pd.read_excel(RAW_DATA_PATH)
    df.columns = [col.strip() for col in df.columns]

    if "Total Charges" in df.columns:
        df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
        df["Total Charges"] = df["Total Charges"].fillna(0)

    return df


def get_data_summary(df):
    print("Data loaded.")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"Churn rate: {(df['Churn Value'].mean() * 100):.2f}%")
    return df.info()


if __name__ == "__main__":
    data = load_raw_data()
    get_data_summary(data)
