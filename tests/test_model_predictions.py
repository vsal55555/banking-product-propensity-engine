import joblib
import numpy as np
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


def test_saved_model_predictions():

    model_path = (
        BASE_DIR
        / "models"
        / "mobile_banking_final_model.joblib"
    )

    data_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "mobile_banking_training_historical.csv"
    )

    model = joblib.load(
        model_path
    )

    df = pd.read_csv(
        data_path
    )

    test_df = df[
        df["PredictionDate"] == "2026-06-30"
    ].copy()

    features = [
        "AccountTenureMonths",
        "AverageBalance",
        "TransactionCount90Days",
        "TransactionAmount90Days",
        "AverageTransactionAmount90Days",
        "RemittanceCount90Days",
        "DebitCardActive",
        "FixedDepositActive",
        "RemittanceServiceActive",
        "CustomerSegment",
        "AccountType"
    ]

    probabilities = model.predict_proba(
        test_df[features]
    )[:, 1]

    assert len(probabilities) == len(test_df)

    assert np.isfinite(
        probabilities
    ).all()

    assert (
        (probabilities >= 0)
        &
        (probabilities <= 1)
    ).all()