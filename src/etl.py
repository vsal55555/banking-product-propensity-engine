import pandas as pd

from pathlib import Path

from sqlalchemy import text

from db_connection import get_engine


# ----------------------------------
# CONFIGURATION
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"


TABLE_CONFIG = {
    "customers.csv": {
        "table": "Customers",
        "primary_key": ["CustomerID"]
    },

    "accounts.csv": {
        "table": "Accounts",
        "primary_key": ["AccountID"]
    },

    "transactions.csv": {
        "table": "Transactions",
        "primary_key": ["TransactionID"]
    },

    "customer_products.csv": {
        "table": "CustomerProducts",
        "primary_key": [
            "CustomerID",
            "ProductName"
        ]
    },

    "product_adoption_history.csv": {
        "table": "ProductAdoptionHistory",
        "primary_key": ["AdoptionID"]
    }
}


# ----------------------------------
# EXTRACT
# ----------------------------------

def extract_data():

    print("\n[EXTRACT] Reading CSV files...")

    datasets = {}

    for filename in TABLE_CONFIG:

        file_path = DATA_DIR / filename

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing file: {file_path}"
            )

        df = pd.read_csv(file_path)

        datasets[filename] = df

        print(
            f"{filename}: {len(df):,} rows"
        )

    return datasets


# ----------------------------------
# TRANSFORM
# ----------------------------------

def transform_data(datasets):

    print("\n[TRANSFORM] Validating datasets...")

    cleaned = {}

    date_columns = {
        "customers.csv": [
            "AccountOpenDate"
        ],

        "accounts.csv": [],

        "transactions.csv": [
            "TransactionDate"
        ],

        "customer_products.csv": [
            "ActivationDate"
        ],

        "product_adoption_history.csv": [
            "AdoptionDate"
        ]
    }

    for filename, df in datasets.items():

        df = df.copy()

        keys = TABLE_CONFIG[filename]["primary_key"]

        # Check required columns
        missing_columns = [
            column
            for column in keys
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{filename}: Missing key columns "
                f"{missing_columns}"
            )

        # Reject missing primary keys
        if df[keys].isnull().any().any():
            raise ValueError(
                f"{filename}: Missing primary key values"
            )

        # Reject duplicate primary keys
        duplicate_count = df.duplicated(
            subset=keys
        ).sum()

        if duplicate_count > 0:
            raise ValueError(
                f"{filename}: {duplicate_count} "
                "duplicate primary keys"
            )

        # Convert date columns
        for column in date_columns[filename]:
            df[column] = pd.to_datetime(df[column],errors="raise").dt.date
            
        cleaned[filename] = df

        print(
            f"{filename}: validation passed"
        )

    # ----------------------------------
    # REFERENTIAL INTEGRITY
    # ----------------------------------

    customers = cleaned["customers.csv"]

    valid_customers = set(
        customers["CustomerID"]
    )

    dependent_files = [
        "accounts.csv",
        "transactions.csv",
        "customer_products.csv",
        "product_adoption_history.csv"
    ]

    for filename in dependent_files:

        df = cleaned[filename]

        invalid = ~df["CustomerID"].isin(
            valid_customers
        )

        if invalid.any():

            raise ValueError(
                f"{filename}: "
                f"{invalid.sum()} invalid CustomerIDs"
            )

    # ----------------------------------
    # BUSINESS VALIDATION
    # ----------------------------------

    accounts = cleaned["accounts.csv"]

    if (accounts["AverageBalance"] < 0).any():
        raise ValueError(
            "Negative average balances detected."
        )

    transactions = cleaned["transactions.csv"]

    if (transactions["Amount"] <= 0).any():
        raise ValueError(
            "Invalid transaction amounts detected."
        )

    adoptions = cleaned[
        "product_adoption_history.csv"
    ]

    if adoptions.duplicated(
        subset=["CustomerID", "ProductName"]
    ).any():
        raise ValueError(
            "Duplicate product adoption events detected."
        )

    # Validate adoption ownership consistency
    products = cleaned["customer_products.csv"]

    adoption_keys = set(
        zip(
            adoptions["CustomerID"],
            adoptions["ProductName"],
            adoptions["AdoptionDate"]
        )
    )

    ownership_keys = set(
        zip(
            products["CustomerID"],
            products["ProductName"],
            products["ActivationDate"]
        )
    )

    if adoption_keys != ownership_keys:
        raise ValueError(
            "Customer product ownership does not match "
            "product adoption history."
        )

    print("\nAll data quality checks passed.")

    return cleaned


# ----------------------------------
# LOAD
# ----------------------------------

def load_data(datasets):

    print("\n[LOAD] Connecting to SQL Server...")

    engine = get_engine()

    # Fixed table names, never derived from user input
    load_order = [
        "customers.csv",
        "accounts.csv",
        "transactions.csv",
        "customer_products.csv",
        "product_adoption_history.csv"
    ]

    # One transaction:
    # either the entire refresh succeeds,
    # or SQL Server rolls it back.

    with engine.begin() as connection:

        # Clear staging tables before loading
        for filename in reversed(load_order):

            table = TABLE_CONFIG[filename]["table"]

            connection.execute(
                text(f"DELETE FROM stg.{table}")
            )

        # Load all datasets
        for filename in load_order:

            df = datasets[filename]

            table = TABLE_CONFIG[filename]["table"]

            df.to_sql(
                name=table,
                con=connection,
                schema="stg",
                if_exists="append",
                index=False,
                chunksize=1000
            )

            print(
                f"Loaded {len(df):,} rows "
                f"into stg.{table}"
            )

    engine.dispose()

    print("\nETL completed successfully.")


# ----------------------------------
# MAIN
# ----------------------------------

def main():

    print("=" * 55)
    print("BANKING PRODUCT RECOMMENDATION ETL")
    print("=" * 55)

    datasets = extract_data()

    cleaned = transform_data(datasets)

    load_data(cleaned)


if __name__ == "__main__":
    main()