import pandas as pd

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_PRODUCT = "Mobile Banking"

LOOKBACK_DAYS = 90
HORIZON_DAYS = 90

DATA_END_DATE = pd.Timestamp("2026-09-30")

PREDICTION_DATES = [
    "2025-03-31",
    "2025-06-30",
    "2025-09-30",
    "2025-12-31",
    "2026-03-31",
    "2026-06-30"
]


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    print("\nLoading banking datasets...")

    customers = pd.read_csv(
        RAW_DIR / "customers.csv",
        parse_dates=["AccountOpenDate"]
    )

    accounts = pd.read_csv(
        RAW_DIR / "accounts.csv"
    )

    transactions = pd.read_csv(
        RAW_DIR / "transactions.csv",
        parse_dates=["TransactionDate"]
    )

    products = pd.read_csv(
        RAW_DIR / "customer_products.csv",
        parse_dates=["ActivationDate"]
    )

    adoptions = pd.read_csv(
        RAW_DIR / "product_adoption_history.csv",
        parse_dates=["AdoptionDate"]
    )

    balances = pd.read_csv(
        RAW_DIR / "account_balance_history.csv",
        parse_dates=["BalanceDate"]
    )

    return (
        customers,
        accounts,
        transactions,
        products,
        adoptions,
        balances
    )


# ==========================================
# 3. GENERATE HISTORICAL SNAPSHOT
# ==========================================

def build_snapshot(
    prediction_date,
    customers,
    accounts,
    transactions,
    products,
    adoptions,
    balances
):

    prediction_date = pd.Timestamp(
        prediction_date
    )

    prediction_end = (
        prediction_date
        + pd.Timedelta(days=HORIZON_DAYS)
    )

    if prediction_end > DATA_END_DATE:
        raise ValueError(
            "Prediction window exceeds available data."
        )

    print(
        f"\nGenerating snapshot: "
        f"{prediction_date.date()}"
    )

    # --------------------------------------
    # A. ELIGIBLE CUSTOMERS
    # --------------------------------------

    eligible = customers[
        customers["AccountOpenDate"]
        <= prediction_date
    ].copy()

    existing_mobile = set(
        adoptions.loc[
            (adoptions["ProductName"] == TARGET_PRODUCT)
            &
            (adoptions["AdoptionDate"] <= prediction_date),
            "CustomerID"
        ]
    )

    eligible = eligible[
        ~eligible["CustomerID"].isin(
            existing_mobile
        )
    ].copy()

    # Calculate tenure at prediction time.

    eligible["AccountTenureMonths"] = (
        (
            prediction_date.year
            - eligible["AccountOpenDate"].dt.year
        ) * 12
        +
        (
            prediction_date.month
            - eligible["AccountOpenDate"].dt.month
        )
        -
        (
            prediction_date.day
            < eligible["AccountOpenDate"].dt.day
        ).astype(int)
    )

    # --------------------------------------
    # B. HISTORICAL TRANSACTION FEATURES
    # --------------------------------------

    window_start = (
        prediction_date
        - pd.Timedelta(days=LOOKBACK_DAYS - 1)
    )

    historical_txns = transactions[
        (transactions["TransactionDate"] >= window_start)
        &
        (transactions["TransactionDate"] <= prediction_date)
    ].copy()

    historical_txns["IsRemittance"] = (
        historical_txns["TransactionType"]
        == "Remittance"
    ).astype(int)

    txn_features = (
        historical_txns
        .groupby("CustomerID")
        .agg(
            TransactionCount90Days=(
                "TransactionID",
                "count"
            ),

            TransactionAmount90Days=(
                "Amount",
                "sum"
            ),

            AverageTransactionAmount90Days=(
                "Amount",
                "mean"
            ),

            RemittanceCount90Days=(
                "IsRemittance",
                "sum"
            )
        )
        .reset_index()
    )

    # --------------------------------------
    # C. HISTORICAL ACCOUNT BALANCE
    # --------------------------------------

    historical_balances = balances[
        balances["BalanceDate"] <= prediction_date
    ].copy()

    historical_balances = (
        historical_balances
        .sort_values(
            ["CustomerID", "BalanceDate"]
        )
        .drop_duplicates(
            subset=["CustomerID"],
            keep="last"
        )
    )

    balance_features = historical_balances[
        [
            "CustomerID",
            "AverageBalance"
        ]
    ].copy()

    # --------------------------------------
    # D. EXISTING PRODUCT OWNERSHIP
    # --------------------------------------

    historical_products = products[
        products["ActivationDate"] <= prediction_date
    ].copy()

    product_columns = [
        "DebitCardActive",
        "FixedDepositActive",
        "RemittanceServiceActive"
    ]

    if historical_products.empty:

        product_pivot = pd.DataFrame(
            columns=[
                "CustomerID",
                *product_columns
            ]
        )

    else:

        product_pivot = pd.crosstab(
            historical_products["CustomerID"],
            historical_products["ProductName"]
        )

        product_pivot = (
            product_pivot > 0
        ).astype(int)

        product_pivot = product_pivot.rename(
            columns={
                "Debit Card": "DebitCardActive",
                "Fixed Deposit": "FixedDepositActive",
                "Remittance Services":
                    "RemittanceServiceActive"
            }
        )

        product_pivot = product_pivot.reindex(
            columns=product_columns,
            fill_value=0
        ).reset_index()

    # --------------------------------------
    # E. FUTURE ADOPTION TARGET
    # --------------------------------------

    future_mobile = set(
        adoptions.loc[
            (adoptions["ProductName"] == TARGET_PRODUCT)
            &
            (adoptions["AdoptionDate"] > prediction_date)
            &
            (adoptions["AdoptionDate"] <= prediction_end),
            "CustomerID"
        ]
    )

    # --------------------------------------
    # F. COMBINE FEATURES
    # --------------------------------------

    dataset = eligible.merge(
        accounts[
            [
                "CustomerID",
                "AccountType"
            ]
        ],
        on="CustomerID",
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        balance_features,
        on="CustomerID",
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        txn_features,
        on="CustomerID",
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        product_pivot,
        on="CustomerID",
        how="left",
        validate="one_to_one"
    )

    # Missing transaction activity means
    # no recorded transactions in the window.

    activity_columns = [
        "TransactionCount90Days",
        "TransactionAmount90Days",
        "AverageTransactionAmount90Days",
        "RemittanceCount90Days",
        "DebitCardActive",
        "FixedDepositActive",
        "RemittanceServiceActive"
    ]

    dataset[activity_columns] = (
        dataset[activity_columns]
        .fillna(0)
    )

    # A missing balance is not assumed
    # to be zero.

    if dataset["AverageBalance"].isna().any():

        raise ValueError(
            "Missing historical account balances."
        )

    dataset["AdoptedMobileBanking90Days"] = (
        dataset["CustomerID"]
        .isin(future_mobile)
        .astype(int)
    )

    dataset["PredictionDate"] = prediction_date

    # --------------------------------------
    # G. SELECT FINAL ML FEATURES
    # --------------------------------------

    final_columns = [
        "CustomerID",
        "PredictionDate",
        "CustomerSegment",
        "AccountType",
        "AccountTenureMonths",
        "AverageBalance",
        "TransactionCount90Days",
        "TransactionAmount90Days",
        "AverageTransactionAmount90Days",
        "RemittanceCount90Days",
        "DebitCardActive",
        "FixedDepositActive",
        "RemittanceServiceActive",
        "AdoptedMobileBanking90Days"
    ]

    dataset = dataset[final_columns]

    # --------------------------------------
    # H. VALIDATION
    # --------------------------------------

    if dataset["CustomerID"].duplicated().any():

        raise ValueError(
            "Duplicate CustomerIDs within snapshot."
        )

    if dataset.isna().any().any():

        raise ValueError(
            "Missing values detected in ML dataset."
        )

    print(
        f"Records: {len(dataset):,}"
    )

    print(
        "Positive labels:",
        dataset["AdoptedMobileBanking90Days"].sum()
    )

    return dataset


# ==========================================
# 4. GENERATE ALL SNAPSHOTS
# ==========================================

def main():

    print("=" * 60)
    print("HISTORICAL FEATURE ENGINEERING V2")
    print("=" * 60)

    datasets = load_data()

    snapshots = []

    for date in PREDICTION_DATES:

        snapshot = build_snapshot(
            date,
            *datasets
        )

        snapshots.append(snapshot)

    combined = pd.concat(
        snapshots,
        ignore_index=True
    )

    # Same customer can appear at different
    # prediction dates.

    # But customer-date pairs must be unique.

    if combined.duplicated(
        subset=[
            "CustomerID",
            "PredictionDate"
        ]
    ).any():

        raise ValueError(
            "Duplicate customer-date snapshots."
        )

    output_path = (
        OUTPUT_DIR
        / "mobile_banking_training_historical.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    print("\nHISTORICAL ML DATASET CREATED")

    print(
        f"Total Records: {len(combined):,}"
    )

    print("\nTarget Distribution:")

    print(
        combined[
            "AdoptedMobileBanking90Days"
        ].value_counts()
    )

    print("\nSaved to:")
    print(output_path)


if __name__ == "__main__":
    main()