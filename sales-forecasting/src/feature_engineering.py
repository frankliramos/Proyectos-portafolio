import pandas as pd
import numpy as np
from pathlib import Path


def clean_oil_data(oil_df):
    """Fill gaps in the daily oil price series."""
    oil_df["date"] = pd.to_datetime(oil_df["date"])
    all_days = pd.date_range(
        start=oil_df["date"].min(), end=oil_df["date"].max(), freq="D"
    )
    oil_df = oil_df.set_index("date").reindex(all_days)
    oil_df["dcoilwtico"] = oil_df["dcoilwtico"].ffill().bfill()
    oil_df.index.name = "date"
    return oil_df.reset_index()


def create_date_features(df):
    """Extract calendar fields from each date."""
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["year"] = df["date"].dt.year
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def create_holiday_features(holidays_df):
    """Flag dates with a non-transferred holiday, excluding bridges and work days."""
    holidays_df = holidays_df.copy()
    holidays_df["date"] = pd.to_datetime(holidays_df["date"])

    mask = (holidays_df["transferred"] == False) & (
        ~holidays_df["type"].isin(["Work Day", "Bridge"])
    )
    holidays_df = holidays_df[mask]

    holidays_daily = holidays_df.groupby("date", as_index=False).agg(
        is_holiday=("type", lambda x: 1)
    )

    return holidays_daily


def create_transaction_features(transactions_df):
    """Summarize past transactions by store."""
    transactions_df = transactions_df.copy()
    transactions_df["date"] = pd.to_datetime(transactions_df["date"])
    transactions_df = transactions_df.sort_values(["store_nbr", "date"])

    # Use a 16-day minimum lag for the 15-day horizon.
    for lag in [16, 21]:
        transactions_df[f"trans_lag_{lag}"] = transactions_df.groupby("store_nbr")[
            "transactions"
        ].shift(lag)

    for window in [7, 14, 28]:
        transactions_df[f"trans_roll_mean_{window}"] = transactions_df.groupby(
            "store_nbr"
        )["transactions"].transform(lambda x: x.shift(16).rolling(window=window).mean())

    trans_features = transactions_df[
        [
            "date",
            "store_nbr",
            "trans_lag_16",
            "trans_lag_21",
            "trans_roll_mean_7",
            "trans_roll_mean_14",
            "trans_roll_mean_28",
        ]
    ]

    return trans_features


def generate_features():
    base_path = Path(__file__).parent.parent
    raw_path = base_path / "data" / "raw"
    processed_path = base_path / "data" / "processed"
    processed_path.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    train = pd.read_csv(raw_path / "train.csv", parse_dates=["date"])
    oil = pd.read_csv(raw_path / "oil.csv")
    stores = pd.read_csv(raw_path / "stores.csv")
    holidays = pd.read_csv(raw_path / "holidays_events.csv")
    transactions = pd.read_csv(raw_path / "transactions.csv", parse_dates=["date"])

    print("Processing oil data...")
    oil = clean_oil_data(oil)

    print("Processing holiday data...")
    holidays_daily = create_holiday_features(holidays)

    print("Processing transaction data...")
    trans_features = create_transaction_features(transactions)

    print("Merging datasets...")
    df = train.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil, on="date", how="left")
    df = df.merge(holidays_daily, on="date", how="left")
    df = df.merge(trans_features, on=["date", "store_nbr"], how="left")

    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)

    df = create_date_features(df)

    print("Creating sales lag and rolling mean features...")
    df = df.sort_values(["store_nbr", "family", "date"])

    for lag in [16, 21, 30]:
        df[f"sales_lag_{lag}"] = df.groupby(["store_nbr", "family"])["sales"].shift(lag)

    for window in [7, 14, 30]:
        df[f"sales_roll_mean_{window}"] = df.groupby(["store_nbr", "family"])[
            "sales"
        ].transform(lambda x: x.shift(16).rolling(window=window).mean())

    print("Imputing missing transaction values...")
    for col in [
        "trans_lag_16",
        "trans_lag_21",
        "trans_roll_mean_7",
        "trans_roll_mean_14",
        "trans_roll_mean_28",
    ]:
        df[col] = df.groupby("store_nbr")[col].transform(lambda x: x.fillna(x.mean()))

    print(f"Saving processed data to {processed_path}...")
    df.dropna(subset=["sales_lag_30"], inplace=True)
    df.to_parquet(processed_path / "train_features.parquet", index=False)
    print("Process completed successfully!")
    print(f"Final dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")


if __name__ == "__main__":
    generate_features()
