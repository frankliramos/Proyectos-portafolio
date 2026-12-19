from src.config import LEAKAGE_COLS
from src.data_loader import load_raw_data
from src.preprocessing import get_train_test_splits, preprocess_data


def test_leakage_columns_are_excluded_from_features():
    raw_data = load_raw_data()
    assert set(LEAKAGE_COLS).issubset(raw_data.columns)

    processed_data = preprocess_data(raw_data, encode=False)
    X_train, X_test, _, _ = get_train_test_splits(processed_data)

    leaked_columns = set(LEAKAGE_COLS).intersection(X_train.columns.union(X_test.columns))
    assert not leaked_columns, f"Leakage columns in features: {sorted(leaked_columns)}"
