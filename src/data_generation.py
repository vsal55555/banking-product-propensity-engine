import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_SEED = 42
NUM_CUSTOMERS = 10000

rng = np.random.default_rng(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "data" / "raw"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

START_DATE = pd.Timestamp("2024-01-01")
END_DATE = pd.Timestamp("2026-09-30")

MONTH_ENDS = pd.date_range(
    START_DATE,
    END_DATE,
    freq="ME"
)

PRODUCTS = [
    "Mobile Banking",
    "Debit Card",
    "Credit Card",
    "Fixed Deposit",
    "Savings Products",
    "Remittance Services"
]

SEGMENTS = [
    "Retail",
    "Salaried",
    "Business"
]

PROFILES = [
    "Digitally Active",
    "Traditional Banking",
    "Remittance Focused",
    "High-Value Savings"
]

TRANSACTION_TYPES = [
    "Deposit",
    "Withdrawal",
    "Transfer",
    "Remittance",
    "Bill Payment"
]


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def sigmoid(x):

    x = np.clip(x, -30, 30)

    return 1 / (1 + np.exp(-x))


def save_csv(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    print(
        f"Saved {filename}: {len(df):,} rows"
    )


# ==========================================
# 3. GENERATE CUSTOMERS
# ==========================================

def generate_customers():

    print("\nGenerating customers...")

    customer_ids = [
        f"C{i:05d}"
        for i in range(1, NUM_CUSTOMERS + 1)
    ]

    segments = rng.choice(
        SEGMENTS,
        size=NUM_CUSTOMERS,
        p=[0.50, 0.35, 0.15]
    )

    profiles = rng.choice(
        PROFILES,
        size=NUM_CUSTOMERS,
        p=[0.30, 0.30, 0.20, 0.20]
    )

    opening_offsets = rng.integers(
        0,
        600,
        size=NUM_CUSTOMERS
    )

    opening_dates = (
        START_DATE
        + pd.to_timedelta(
            opening_offsets,
            unit="D"
        )
    )

    customers = pd.DataFrame({
        "CustomerID": customer_ids,
        "CustomerSegment": segments,
        "AccountOpenDate": opening_dates
    })

    # Hidden simulation variable.
    # This is NOT exported as an ML feature.

    customers["_BehaviorProfile"] = profiles

    return customers


# ==========================================
# 4. GENERATE ACCOUNTS
# ==========================================

def generate_accounts(customers):

    print("\nGenerating accounts...")

    account_types = []

    for segment in customers["CustomerSegment"]:

        if segment == "Business":

            account_type = rng.choice(
                ["Savings", "Current"],
                p=[0.30, 0.70]
            )

        else:

            account_type = rng.choice(
                ["Savings", "Current"],
                p=[0.90, 0.10]
            )

        account_types.append(account_type)

    profiles = customers["_BehaviorProfile"]

    balance_multiplier = np.select(
        [
            profiles == "Digitally Active",
            profiles == "Traditional Banking",
            profiles == "Remittance Focused",
            profiles == "High-Value Savings"
        ],
        [1.2, 0.8, 1.4, 3.0],
        default=1.0
    )

    initial_balances = (
        rng.lognormal(
            mean=10.2,
            sigma=0.8,
            size=NUM_CUSTOMERS
        )
        * balance_multiplier
    )

    accounts = pd.DataFrame({
        "AccountID": [
            f"A{i:05d}"
            for i in range(1, NUM_CUSTOMERS + 1)
        ],
        "CustomerID": customers["CustomerID"],
        "AccountType": account_types,
        "AverageBalance": np.round(
            initial_balances,
            2
        )
    })

    return accounts


# ==========================================
# 5. GENERATE HISTORICAL ACTIVITY
# ==========================================

def generate_historical_activity(
    customers,
    accounts
):

    print("\nGenerating historical banking activity...")

    transaction_records = []
    balance_records = []

    transaction_id = 1

    customer_ids = customers["CustomerID"].to_numpy()

    profiles = customers["_BehaviorProfile"].to_numpy()

    opening_dates = customers[
        "AccountOpenDate"
    ].to_numpy(dtype="datetime64[ns]")

    balances = accounts[
        "AverageBalance"
    ].to_numpy(dtype=float).copy()

    activity_multiplier = {
        "Digitally Active": 2.0,
        "Traditional Banking": 0.7,
        "Remittance Focused": 1.4,
        "High-Value Savings": 0.9
    }

    transaction_probabilities = {
        "Digitally Active": [
            0.10, 0.10, 0.40, 0.10, 0.30
        ],
        "Traditional Banking": [
            0.35, 0.35, 0.15, 0.10, 0.05
        ],
        "Remittance Focused": [
            0.15, 0.10, 0.20, 0.45, 0.10
        ],
        "High-Value Savings": [
            0.40, 0.15, 0.20, 0.15, 0.10
        ]
    }

    monthly_activity = []

    for month_end in MONTH_ENDS:

        print(
            f"Processing month: {month_end.date()}"
        )

        month_start = month_end.replace(day=1)

        for i, customer_id in enumerate(customer_ids):

            opening_date = pd.Timestamp(
                opening_dates[i]
            )

            if opening_date > month_end:
                continue

            profile = profiles[i]

            multiplier = activity_multiplier[profile]

            monthly_count = int(
                rng.poisson(
                    lam=8 * multiplier
                )
            )

            active_start = max(
                month_start,
                opening_date
            )

            available_days = (
                month_end - active_start
            ).days + 1

            month_amount = 0.0
            remittance_count = 0

            for _ in range(monthly_count):

                txn_date = (
                    active_start
                    + pd.Timedelta(
                        days=int(
                            rng.integers(
                                0,
                                available_days
                            )
                        )
                    )
                )

                txn_type = rng.choice(
                    TRANSACTION_TYPES,
                    p=transaction_probabilities[profile]
                )

                amount = round(
                    float(
                        rng.lognormal(
                            mean=8.8,
                            sigma=0.9
                        )
                    ),
                    2
                )

                transaction_records.append({
                    "TransactionID":
                        f"TXN{transaction_id:09d}",
                    "CustomerID": customer_id,
                    "TransactionDate":
                        txn_date.date(),
                    "TransactionType": txn_type,
                    "Amount": amount
                })

                transaction_id += 1

                month_amount += amount

                if txn_type == "Remittance":
                    remittance_count += 1

            # Simulated monthly balance movement.
            # Not a reconstructed accounting ledger.

            monthly_growth = rng.normal(
                loc=0.005,
                scale=0.07
            )

            balances[i] = max(
                100,
                balances[i] * (1 + monthly_growth)
            )

            balance_records.append({
                "CustomerID": customer_id,
                "BalanceDate": month_end.date(),
                "AverageBalance": round(
                    balances[i],
                    2
                )
            })

            monthly_activity.append({
                "CustomerID": customer_id,
                "MonthEnd": month_end,
                "TransactionCount": monthly_count,
                "TransactionAmount": month_amount,
                "RemittanceCount": remittance_count
            })

    transactions = pd.DataFrame(
        transaction_records
    )

    balance_history = pd.DataFrame(
        balance_records
    )

    activity = pd.DataFrame(
        monthly_activity
    )

    return transactions, balance_history, activity


# ==========================================
# 6. GENERATE BEHAVIOR-DRIVEN ADOPTION
# ==========================================

def generate_product_adoptions(
    customers,
    balance_history,
    activity
):

    print("\nGenerating behavior-driven product adoption...")

    customer_ids = customers["CustomerID"].to_numpy()

    segments = customers[
        "CustomerSegment"
    ].to_numpy()

    profiles = customers[
        "_BehaviorProfile"
    ].to_numpy()

    opening_dates = customers[
        "AccountOpenDate"
    ].to_numpy(dtype="datetime64[ns]")

    customer_index = {
        customer_id: i
        for i, customer_id in enumerate(customer_ids)
    }

    product_owned = {
        product: np.zeros(
            NUM_CUSTOMERS,
            dtype=bool
        )
        for product in PRODUCTS
    }

    adoption_records = []

    adoption_id = 1

    # Monthly activity is generated before
    # product adoption is simulated.

    activity = activity.sort_values(
        ["CustomerID", "MonthEnd"]
    ).copy()

    activity["TransactionCount90Days"] = (
        activity.groupby("CustomerID")[
            "TransactionCount"
        ]
        .transform(
            lambda s: s.rolling(
                3,
                min_periods=1
            ).sum()
        )
    )

    activity["RemittanceCount90Days"] = (
        activity.groupby("CustomerID")[
            "RemittanceCount"
        ]
        .transform(
            lambda s: s.rolling(
                3,
                min_periods=1
            ).sum()
        )
    )

    balances = balance_history.copy()

    balances["BalanceDate"] = pd.to_datetime(
        balances["BalanceDate"]
    )

    for month_end in MONTH_ENDS:

        # Adoption happens on the first day
        # of the following month.
        #
        # Therefore, behavior through month_end
        # is available before adoption.

        adoption_date = (
            month_end
            + pd.Timedelta(days=1)
        )

        if adoption_date > END_DATE:
            continue

        monthly = activity[
            activity["MonthEnd"] == month_end
        ].copy()

        monthly_balances = balances[
            balances["BalanceDate"] == month_end
        ][
            ["CustomerID", "AverageBalance"]
        ]

        monthly = monthly.merge(
            monthly_balances,
            on="CustomerID",
            how="left",
            validate="one_to_one"
        )

        monthly["CustomerIndex"] = (
            monthly["CustomerID"]
            .map(customer_index)
        )

        indexes = monthly[
            "CustomerIndex"
        ].to_numpy(dtype=int)

        txn_count = monthly[
            "TransactionCount90Days"
        ].to_numpy()

        remittance_count = monthly[
            "RemittanceCount90Days"
        ].to_numpy()

        balance = monthly[
            "AverageBalance"
        ].to_numpy()

        segment = segments[indexes]
        profile = profiles[indexes]

        active = (
            opening_dates[indexes]
            <= np.datetime64(month_end)
        )

        for product in PRODUCTS:

            not_owned = ~product_owned[
                product
            ][indexes]

            eligible = active & not_owned

            # Monthly adoption hazard.
            # These coefficients are synthetic
            # simulation assumptions.

            if product == "Mobile Banking":

                score = (
                    -5.0
                    + 0.025 * np.minimum(
                        txn_count, 100
                    )
                    + 0.055 * np.minimum(
                        remittance_count, 20
                    )
                    + 0.35 * (
                        segment == "Salaried"
                    )
                    + 0.30 * (
                        profile == "Digitally Active"
                    )
                )

                # Existing debit card ownership
                # contributes to adoption propensity.

                score += (
                    0.35
                    * product_owned[
                        "Debit Card"
                    ][indexes]
                )

            elif product == "Debit Card":

                score = (
                    -4.3
                    + 0.018 * np.minimum(
                        txn_count, 100
                    )
                    + 0.30 * (
                        segment == "Salaried"
                    )
                )

            elif product == "Credit Card":

                score = (
                    -6.0
                    + 0.30 * (
                        segment == "Salaried"
                    )
                    + 0.000002 * np.minimum(
                        balance, 500000
                    )
                )

            elif product == "Fixed Deposit":

                score = (
                    -5.8
                    + 0.000004 * np.minimum(
                        balance, 500000
                    )
                    + 0.40 * (
                        profile == "High-Value Savings"
                    )
                )

            elif product == "Savings Products":

                score = (
                    -4.0
                    + 0.000001 * np.minimum(
                        balance, 500000
                    )
                )

            else:

                score = (
                    -5.2
                    + 0.08 * np.minimum(
                        remittance_count, 20
                    )
                    + 0.40 * (
                        profile == "Remittance Focused"
                    )
                )

            # Add unobserved uncertainty.

            score += rng.normal(
                0,
                0.35,
                size=len(score)
            )

            probabilities = sigmoid(score)

            adopted = (
                rng.random(len(score))
                < probabilities
            ) & eligible

            adopted_indexes = indexes[adopted]

            product_owned[
                product
            ][adopted_indexes] = True

            for idx in adopted_indexes:

                adoption_records.append({
                    "AdoptionID": adoption_id,
                    "CustomerID": customer_ids[idx],
                    "ProductName": product,
                    "AdoptionDate": adoption_date.date()
                })

                adoption_id += 1

    adoptions = pd.DataFrame(
        adoption_records,
        columns=[
            "AdoptionID",
            "CustomerID",
            "ProductName",
            "AdoptionDate"
        ]
    )

    return adoptions


# ==========================================
# 7. GENERATE CUSTOMER PRODUCTS
# ==========================================

def generate_customer_products(adoptions):

    products = adoptions[
        [
            "CustomerID",
            "ProductName",
            "AdoptionDate"
        ]
    ].copy()

    products.rename(
        columns={
            "AdoptionDate": "ActivationDate"
        },
        inplace=True
    )

    return products


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

def main():

    print("=" * 60)
    print("BEHAVIOR-DRIVEN BANKING DATA GENERATOR")
    print("=" * 60)

    customers = generate_customers()

    accounts = generate_accounts(customers)

    (
        transactions,
        balance_history,
        activity
    ) = generate_historical_activity(
        customers,
        accounts
    )

    adoptions = generate_product_adoptions(
        customers,
        balance_history,
        activity
    )

    customer_products = generate_customer_products(
        adoptions
    )

    # Remove hidden simulation variable.
    # It must not become an ML input.

    customers_export = customers.drop(
        columns=["_BehaviorProfile"]
    ).copy()

    # Maintain compatibility with the
    # original customer schema.

    customers_export["AccountTenureMonths"] = (
        (
            END_DATE.year
            - customers_export["AccountOpenDate"].dt.year
        ) * 12
        +
        (
            END_DATE.month
            - customers_export["AccountOpenDate"].dt.month
        )
    )

    # Existing accounts.csv remains compatible
    # with the previous ETL staging schema.

    save_csv(
        customers_export,
        "customers.csv"
    )

    save_csv(
        accounts,
        "accounts.csv"
    )

    save_csv(
        transactions,
        "transactions.csv"
    )

    save_csv(
        balance_history,
        "account_balance_history.csv"
    )

    save_csv(
        customer_products,
        "customer_products.csv"
    )

    save_csv(
        adoptions,
        "product_adoption_history.csv"
    )

    print("\nDATA GENERATION COMPLETED")

    print(f"Customers: {len(customers_export):,}")

    print(f"Accounts: {len(accounts):,}")

    print(f"Transactions: {len(transactions):,}")

    print(f"Balance History: {len(balance_history):,}")

    print(f"Product Adoptions: {len(adoptions):,}")


if __name__ == "__main__":
    main()