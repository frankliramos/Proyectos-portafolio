from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco_customer_churn.xlsx"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

TARGET = "Churn Value"
RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SHARE = 0.25  # Share of the data left after reserving the test set.
EARLY_STOPPING_ROUNDS = 30
DECISION_THRESHOLD = 0.5
TOP_CUSTOMER_SHARE = 0.10
CV_SPLITS = 5
CV_REPEATS = 2
BOOTSTRAP_SAMPLES = 1000

# Exclude columns that can leak churn information.
LEAKAGE_COLS = [
    "Churn Label",
    "Churn Reason",  # Recorded after churn
    "Churn Score",  # Existing churn score
    "CLTV",  # Possible leakage from a derived metric
]
