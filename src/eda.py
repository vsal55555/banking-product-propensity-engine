import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"

REPORT_DIR = BASE_DIR / "reports" / "figures"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

customers = pd.read_csv(
    DATA_DIR / "customers.csv"
)

accounts = pd.read_csv(
    DATA_DIR / "accounts.csv"
)

transactions = pd.read_csv(
    DATA_DIR / "transactions.csv"
)

customer_products = pd.read_csv(
    DATA_DIR / "customer_products.csv"
)

adoptions = pd.read_csv(
    DATA_DIR / "product_adoption_history.csv"
)

print("Datasets loaded successfully.")

print("\nCUSTOMER SEGMENT DISTRIBUTION")

segment_counts = (
    customers["CustomerSegment"]
    .value_counts()
)

print(segment_counts)

plt.figure(figsize=(8, 5))

sns.countplot(
    data=customers,
    x="CustomerSegment",
    order=segment_counts.index
)

plt.title("Customer Distribution by Segment")

plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "customer_segments.png"
)

plt.close()

print("\nACCOUNT BALANCE STATISTICS")

print(
    accounts["AverageBalance"].describe()
)

plt.figure(figsize=(9, 5))

sns.histplot(
    data=accounts,
    x="AverageBalance",
    bins=50
)

plt.title("Distribution of Average Account Balances")

plt.xlabel("Average Balance (NPR)")
plt.ylabel("Number of Accounts")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "account_balance_distribution.png"
)

plt.close()

print("\nTRANSACTION TYPE DISTRIBUTION")

transaction_counts = (
    transactions["TransactionType"]
    .value_counts()
)

print(transaction_counts)

plt.figure(figsize=(10, 5))

sns.countplot(
    data=transactions,
    y="TransactionType",
    order=transaction_counts.index
)

plt.title("Banking Transaction Types")

plt.xlabel("Number of Transactions")
plt.ylabel("Transaction Type")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "transaction_types.png"
)

plt.close()

print("\nBANKING PRODUCT DISTRIBUTION")

product_counts = (
    customer_products["ProductName"]
    .value_counts()
)

print(product_counts)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=product_counts.values,
    y=product_counts.index
)

plt.title("Banking Product Ownership")

plt.xlabel("Number of Customers")
plt.ylabel("Banking Product")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "product_ownership.png"
)

plt.close()

mobile_banking_customers = set(
    customer_products.loc[
        customer_products["ProductName"] == "Mobile Banking",
        "CustomerID"
    ]
)

customers["HasMobileBanking"] = (
    customers["CustomerID"]
    .isin(mobile_banking_customers)
    .astype(int)
)

adoption_rate = (
    customers["HasMobileBanking"].mean() * 100
)

print("\nMOBILE BANKING OWNERSHIP RATE")

print(f"Ownership Rate: {adoption_rate:.2f}%")

segment_adoption = (
    customers.groupby("CustomerSegment")[
        "HasMobileBanking"
    ]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

print("\nMOBILE BANKING OWNERSHIP BY SEGMENT")

print(segment_adoption)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=segment_adoption.index,
    y=segment_adoption.values
)

plt.title("Mobile Banking Ownership by Customer Segment")

plt.xlabel("Customer Segment")
plt.ylabel("Ownership Rate (%)")

plt.ylim(0, 100)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "mobile_banking_by_segment.png"
)

plt.close()

customer_analysis = customers.merge(
    accounts[
        ["CustomerID", "AverageBalance"]
    ],
    on="CustomerID",
    how="left",
    validate="one_to_one"
)

balance_analysis = (
    customer_analysis.groupby("HasMobileBanking")[
        "AverageBalance"
    ]
    .median()
)

print("\nMEDIAN BALANCE BY MOBILE BANKING OWNERSHIP")

print(balance_analysis)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=customer_analysis,
    x="HasMobileBanking",
    y="AverageBalance",
    showfliers=False
)

plt.title("Account Balance vs Mobile Banking Ownership")

plt.xlabel("Has Mobile Banking")
plt.ylabel("Average Balance (NPR)")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "balance_vs_mobile_banking.png"
)

plt.close()

transaction_frequency = (
    transactions.groupby("CustomerID")
    .size()
    .reset_index(name="TotalTransactions")
)

customer_analysis = customer_analysis.merge(
    transaction_frequency,
    on="CustomerID",
    how="left",
    validate="one_to_one"
)

customer_analysis["TotalTransactions"] = (
    customer_analysis["TotalTransactions"]
    .fillna(0)
)

print("\nTRANSACTION FREQUENCY ANALYSIS")

print(
    customer_analysis.groupby("HasMobileBanking")[
        "TotalTransactions"
    ].mean()
)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=customer_analysis,
    x="HasMobileBanking",
    y="TotalTransactions",
    showfliers=False
)

plt.title("Transaction Frequency vs Mobile Banking Ownership")

plt.xlabel("Has Mobile Banking")
plt.ylabel("Total Transactions")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "transactions_vs_mobile_banking.png"
)

plt.close()

datasets = {
    "Customers": customers,
    "Accounts": accounts,
    "Transactions": transactions,
    "CustomerProducts": customer_products,
    "Adoptions": adoptions
}

print("\nDATA QUALITY REPORT")

for name, df in datasets.items():

    print(f"\nDataset: {name}")

    print("Rows:", len(df))

    print("Missing Values:")

    print(df.isnull().sum())

    print(
        "Exact Duplicate Rows:",
        df.duplicated().sum()
    )