import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "mobile_banking_training_historical.csv"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "mobile_banking_final_model.joblib"
)

REPORT_DIR = (
    BASE_DIR
    / "reports"
    / "day11"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET = "AdoptedMobileBanking90Days"

TEST_DATE = pd.Timestamp("2026-06-30")

TOP_N = 10


# ==========================================
# 2. MODEL FEATURES
# ==========================================

NUMERIC_FEATURES = [
    "AccountTenureMonths",
    "AverageBalance",
    "TransactionCount90Days",
    "TransactionAmount90Days",
    "AverageTransactionAmount90Days",
    "RemittanceCount90Days",
    "DebitCardActive",
    "FixedDepositActive",
    "RemittanceServiceActive"
]

CATEGORICAL_FEATURES = [
    "CustomerSegment",
    "AccountType"
]

FEATURE_COLUMNS = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)


# ==========================================
# 3. LOAD DATA AND MODEL
# ==========================================

def load_resources():

    print("\n[STEP 1] Loading dataset and final model...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["PredictionDate"]
    )

    required = ["CustomerID", "PredictionDate"] + FEATURE_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")
    test_df = df[
        df["PredictionDate"] == TEST_DATE
    ].copy()

    if test_df.empty:
        raise ValueError(
            "No test records found."
        )

    model = joblib.load(MODEL_PATH)

    if not isinstance(
        model,
        CalibratedClassifierCV
    ):
        raise TypeError(
            "Expected a calibrated classifier."
        )

    print(
        f"Test records loaded: {len(test_df):,}"
    )

    return test_df, model


# ==========================================
# 4. EXTRACT UNDERLYING LOGISTIC MODEL
# ==========================================

def extract_logistic_pipeline(calibrated_model):

    print("\n[STEP 2] Extracting Logistic Regression...")

    # The final calibrated model was trained
    # using FrozenEstimator during Day 9.

    if len(calibrated_model.calibrated_classifiers_) != 1:
        raise ValueError(
            "Expected exactly one calibrated classifier."
        )

    calibrated_classifier = (
        calibrated_model.calibrated_classifiers_[0]
    )

    estimator = calibrated_classifier.estimator

    # FrozenEstimator wraps the trained pipeline.
    # Access the underlying fitted estimator.

    for _ in range(3):
        if hasattr(estimator, "named_steps"):
            break
        if hasattr(estimator, "estimator"):
            estimator = estimator.estimator
        else:
            break

    if not hasattr(estimator, "named_steps"):
        raise TypeError(
            "Unable to access underlying ML pipeline."
        )

    preprocessor = estimator.named_steps[
        "preprocessor"
    ]

    classifier = estimator.named_steps[
        "classifier"
    ]

    if not isinstance(
        classifier,
        LogisticRegression
    ):
        raise TypeError(
            "Final model is not Logistic Regression."
        )

    print("Logistic Regression extracted successfully.")

    return preprocessor, classifier


# ==========================================
# 5. SELECT TOP CUSTOMERS
# ==========================================

def select_top_customers(test_df, model):

    print("\n[STEP 3] Selecting top recommended customers...")

    X = test_df[FEATURE_COLUMNS]

    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(
        X
    )[:, positive_index]

    ranked = test_df.copy()

    ranked["AdoptionProbability"] = probabilities

    ranked = ranked.sort_values(
        ["AdoptionProbability", "CustomerID"],
        ascending=[False, True]
    )

    top_customers = ranked.head(
        TOP_N
    ).copy()

    print(
        f"Selected top {len(top_customers)} customers."
    )

    return top_customers


# ==========================================
# 6. CALCULATE FEATURE CONTRIBUTIONS
# ==========================================

def calculate_contributions(
    customer,
    preprocessor,
    classifier
):

    X_customer = customer[FEATURE_COLUMNS]

    transformed = preprocessor.transform(
        X_customer
    )

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed
    )

    coefficients = classifier.coef_[0]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    contributions = (
        transformed[0] * coefficients
    )

    if len(contributions) != len(feature_names):
        raise ValueError(
            "Feature contribution dimensions mismatch."
        )

    explanation = pd.DataFrame({
        "Feature": feature_names,
        "Contribution": contributions
    })

    explanation["AbsoluteContribution"] = (
        explanation["Contribution"].abs()
    )

    explanation = explanation.sort_values(
        "AbsoluteContribution",
        ascending=False
    )

    # Verify exact decomposition of
    # the underlying Logistic Regression score.

    reconstructed_score = (
        classifier.intercept_[0]
        + contributions.sum()
    )

    actual_score = classifier.decision_function(
        transformed
    )[0]

    if not np.isclose(
        reconstructed_score,
        actual_score,
        atol=1e-6
    ):
        raise ValueError(
            "Logistic Regression explanation check failed."
        )

    return explanation


# ==========================================
# 7. GENERATE CUSTOMER EXPLANATIONS
# ==========================================

def generate_explanations(
    top_customers,
    model,
    preprocessor,
    classifier
):

    print("\n[STEP 4] Generating customer explanations...")

    explanation_records = []

    for rank, (_, customer_row) in enumerate(
        top_customers.iterrows(),
        start=1
    ):

        customer_id = customer_row["CustomerID"]

        customer = pd.DataFrame(
            [customer_row]
        )

        explanation = calculate_contributions(
            customer,
            preprocessor,
            classifier
        )

        top_factors = explanation.head(5)

        for _, factor in top_factors.iterrows():

            explanation_records.append({
                "CustomerID": customer_id,
                "RecommendationRank": rank,
                "RecommendedProduct": "Mobile Banking",
                "AdoptionProbability": float(
                    customer_row["AdoptionProbability"]
                ),
                "Feature": factor["Feature"],
                "Contribution": float(
                    factor["Contribution"]
                ),
                "Direction": (
                    "Increases underlying model score"
                    if factor["Contribution"] > 0
                    else "Decreases underlying model score"
                    if factor["Contribution"] < 0
                    else "No contribution"
                )
            })

        print(
            f"Customer {customer_id}: "
            f"{customer_row['AdoptionProbability']:.2%}"
        )

    results_df = pd.DataFrame(
        explanation_records
    )

    output_path = (
        REPORT_DIR
        / "customer_explanations.csv"
    )

    results_df.to_csv(output_path, index=False)
    print(f"Explanations saved to: {output_path}")
    return results_df


# ==========================================
# 8. VISUALIZE TOP CUSTOMER
# ==========================================

def plot_customer_explanation(top_customers, preprocessor, classifier):
    print("\n[STEP 5] Generating explanation chart...")
    customer = top_customers.iloc[[0]]
    explanation = calculate_contributions(customer, preprocessor, classifier)
    top_factors = explanation.head(10).sort_values("Contribution")
    colors = ["green" if value > 0 else "red" for value in top_factors["Contribution"]]

    plt.figure(figsize=(11, 7))
    plt.barh(top_factors["Feature"], top_factors["Contribution"], color=colors)
    plt.axvline(x=0, color="black", linewidth=1)
    plt.xlabel("Contribution to underlying Logistic Regression log-odds")
    plt.title(f"Mobile Banking explanation: {customer.iloc[0]['CustomerID']}")
    plt.tight_layout()
    output_path = REPORT_DIR / "customer_explanation_chart.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Chart saved to: {output_path}")


# ==========================================
# 9. MAIN
# ==========================================

def main():
    print("=" * 65)
    print("DAY 11: CUSTOMER-LEVEL MODEL EXPLAINABILITY")
    print("=" * 65)

    test_df, model = load_resources()
    preprocessor, classifier = extract_logistic_pipeline(model)
    top_customers = select_top_customers(test_df, model)
    generate_explanations(top_customers, model, preprocessor, classifier)
    plot_customer_explanation(top_customers, preprocessor, classifier)
    print("\nDAY 11 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
