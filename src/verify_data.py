import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

files = [
    "customers.csv",
    "accounts.csv",
    "transactions.csv",
    "customer_products.csv",
    "product_adoption_history.csv"
]

for filename in files:

    df = pd.read_csv(
        DATA_DIR / filename
    )

    print("\n" + "=" * 50)

    print("FILE:", filename)

    print("ROWS:", len(df))

    print("COLUMNS:", list(df.columns))

    print("\nFIRST FIVE ROWS:")

    print(df.head())

    print("\nMISSING VALUES:")

    print(df.isnull().sum())