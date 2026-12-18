import pytest
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def raw_data():

    raw_dir = BASE_DIR / "data" / "raw"

    return {
        "customers": pd.read_csv(
            raw_dir / "customers.csv"
        ),

        "accounts": pd.read_csv(
            raw_dir / "accounts.csv"
        ),

        "transactions": pd.read_csv(
            raw_dir / "transactions.csv"
        ),

        "adoptions": pd.read_csv(
            raw_dir / "product_adoption_history.csv"
        ),

        "balances": pd.read_csv(
            raw_dir / "account_balance_history.csv"
        )
    }


@pytest.fixture(scope="session")
def recommendations():

    return pd.read_csv(
        BASE_DIR
        / "reports"
        / "day16"
        / "all_governed_recommendations.csv"
    )