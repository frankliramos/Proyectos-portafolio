from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.config import LEAKAGE_COLS, RANDOM_STATE, TARGET, TEST_SIZE, VALIDATION_SHARE


def preprocess_data(df, *, encode=True):
    """Drop leakage and ID columns, with optional legacy ordinal encoding."""
    cols_to_drop = [
        "CustomerID",
        "Count",
        "Country",
        "State",
        "City",
        "Zip Code",
        "Lat Long",
        "Latitude",
        "Longitude",
    ]
    df_ml = df.drop(columns=cols_to_drop + LEAKAGE_COLS)

    if encode:
        X_train, _, _, _ = get_train_test_splits(df_ml)
        for col in X_train.select_dtypes(include=["object", "string", "category"]):
            categories = pd.Index(sorted(X_train[col].astype(str).unique()))
            df_ml[col] = categories.get_indexer(df_ml[col].astype(str))

    return df_ml


def get_train_test_splits(
    df_ml, target=TARGET, test_size=TEST_SIZE, random_state=RANDOM_STATE
):
    """Keep the churn rate similar across splits."""
    X = df_ml.drop(columns=[target])
    y = df_ml[target]

    leaked = [c for c in LEAKAGE_COLS if c in X.columns]
    if leaked:
        raise ValueError(f"Data leakage: columns still in features: {leaked}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def split_train_validation(X, y):
    return train_test_split(
        X, y, test_size=VALIDATION_SHARE, random_state=RANDOM_STATE, stratify=y
    )


def fit_feature_encoder(X_train):
    categorical = X_train.select_dtypes(include=["object", "string", "category"]).columns
    encoder = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return encoder.fit(X_train)


def save_preprocessor(encoder, model_path):
    """Save the fitted encoder next to its versioned model."""
    joblib.dump(encoder, Path(model_path).with_suffix(".preprocessor.joblib"))


def load_preprocessor(model_path):
    """Load the fitted encoder paired with a trusted model artifact."""
    return joblib.load(Path(model_path).with_suffix(".preprocessor.joblib"))
