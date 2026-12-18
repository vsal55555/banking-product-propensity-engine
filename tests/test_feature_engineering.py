import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


def test_historical_snapshot_uniqueness():

    df = pd.read_csv(
        BASE_DIR
        / "data"
        / "processed"
        / "mobile_banking_training_historical.csv"
    )

    assert not df.duplicated(
        ["CustomerID", "PredictionDate"]
    ).any()


def test_target_is_binary():

    df = pd.read_csv(
        BASE_DIR
        / "data"
        / "processed"
        / "mobile_banking_training_historical.csv"
    )

    assert df[
        "AdoptedMobileBanking90Days"
    ].isin([0, 1]).all()


def test_prediction_dates():

    df = pd.read_csv(
        BASE_DIR
        / "data"
        / "processed"
        / "mobile_banking_training_historical.csv"
    )

    expected_dates = {
        "2025-03-31",
        "2025-06-30",
        "2025-09-30",
        "2025-12-31",
        "2026-03-31",
        "2026-06-30"
    }

    assert set(
        df["PredictionDate"]
    ) == expected_dates