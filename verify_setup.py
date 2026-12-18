import pandas as pd
import numpy as np
import sklearn

from config.config import (
    BASE_DIR,
    RAW_DATA_DIR,
    MODEL_DIR,
    TARGET_COLUMN,
    BANKING_PRODUCTS
)

print("=" * 50)
print("BANKING PRODUCT RECOMMENDATION ENGINE")
print("=" * 50)

print("\nProject Directory:")
print(BASE_DIR)

print("\nPython Libraries:")
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)

print("\nPrediction Target:")
print(TARGET_COLUMN)

print("\nSupported Banking Products:")

for product in BANKING_PRODUCTS:
    print("-", product)

print("\nRaw Data Directory:")
print(RAW_DATA_DIR)

print("\nModel Directory:")
print(MODEL_DIR)

print("\nDay 1 Setup Verification Complete!")