from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
RAW_DATA_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

PREDICTIONS_DIR = BASE_DIR / "data" / "predictions"

# Model directory
MODEL_DIR = BASE_DIR / "models"

# Reports directory
REPORT_DIR = BASE_DIR / "reports"

# Machine Learning settings
RANDOM_STATE = 42

TEST_SIZE = 0.20

# First prediction model
TARGET_COLUMN = "AdoptedMobileBanking90Days"

PREDICTION_HORIZON_DAYS = 90

# Supported banking products
BANKING_PRODUCTS = [
    "Mobile Banking",
    "Debit Card",
    "Credit Card",
    "Fixed Deposit",
    "Savings Products",
    "Remittance Services"
]