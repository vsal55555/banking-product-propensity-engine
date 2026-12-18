def test_unique_customer_ids(raw_data):

    customers = raw_data["customers"]

    assert customers["CustomerID"].is_unique


def test_unique_account_ids(raw_data):

    accounts = raw_data["accounts"]

    assert accounts["AccountID"].is_unique


def test_transactions_reference_valid_customers(raw_data):

    transactions = raw_data["transactions"]

    customers = raw_data["customers"]

    valid_customers = set(
        customers["CustomerID"]
    )

    assert transactions["CustomerID"].isin(
        valid_customers
    ).all()


def test_transaction_amounts_positive(raw_data):

    transactions = raw_data["transactions"]

    assert (
        transactions["Amount"] > 0
    ).all()


def test_balance_history_non_negative(raw_data):

    balances = raw_data["balances"]

    assert (
        balances["AverageBalance"] >= 0
    ).all()


def test_balance_history_unique(raw_data):

    balances = raw_data["balances"]

    assert not balances.duplicated(
        ["CustomerID", "BalanceDate"]
    ).any()