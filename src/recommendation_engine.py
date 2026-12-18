import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "day14"

DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "day13"
)

REPORT_DIR = BASE_DIR / "reports" / "day15"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTION_DATE = pd.Timestamp("2026-03-31")

TOP_N = 3


# ==========================================
# 2. SELECTED PRODUCT MODELS
# ==========================================

PRODUCT_CONFIG = {
    "Mobile Banking": {
        "slug": "mobile_banking",
        "model": "mobile_banking_original_LogisticRegression.joblib",
        "feature_set": "Original",
        "status": "Candidate"
    },

    "Debit Card": {
        "slug": "debit_card",
        "model": "debit_card_original_LogisticRegression.joblib",
        "feature_set": "Original",
        "status": "Experimental"
    },

    "Credit Card": {
        "slug": "credit_card",
        "model": "credit_card_original_GradientBoosting.joblib",
        "feature_set": "Original",
        "status": "Experimental"
    },

    "Fixed Deposit": {
        "slug": "fixed_deposit",
        "model": "fixed_deposit_original_LogisticRegression.joblib",
        "feature_set": "Original",
        "status": "Experimental"
    },

    "Savings Products": {
        "slug": "savings_products",
        "model": "savings_products_enhanced_LogisticRegression.joblib",
        "feature_set": "Enhanced",
        "status": "Experimental"
    },

    "Remittance Services": {
        "slug": "remittance_services",
        "model": "remittance_services_original_LogisticRegression.joblib",
        "feature_set": "Original",
        "status": "Candidate"
    }
}


# ==========================================
# 3. COMMON FEATURES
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

COMMON_FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)

EXTRA_FEATURES = {
    "Savings Products": [
        "DepositCount90Days",
        "DepositAmount90Days",
        "BalanceGrowth90Days"
    ]
}


# ==========================================
# 4. LOAD PRODUCT MODEL
# ==========================================

def load_product_model(product, config):

    model_path = MODEL_DIR / config["model"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found for {product}: {model_path}"
        )

    model = joblib.load(model_path)

    return model


# ==========================================
# 5. LOAD PRODUCT FEATURES
# ==========================================

def load_product_features(product, config):

    filename = (
        f"{config['slug']}_historical_enhanced.csv"
    )

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(
        path,
        parse_dates=["PredictionDate"]
    )

    df = df[
        df["PredictionDate"] == PREDICTION_DATE
    ].copy()

    if df.empty:
        raise ValueError(
            f"No prediction records for {product}"
        )

    if df["CustomerID"].duplicated().any():
        raise ValueError(
            f"Duplicate customers for {product}"
        )

    return df


# ==========================================
# 6. GET MODEL FEATURES
# ==========================================

def get_feature_columns(product, config):

    features = COMMON_FEATURES.copy()

    if config["feature_set"] == "Enhanced":
        features += EXTRA_FEATURES.get(
            product,
            []
        )

    return features


# ==========================================
# 7. GENERATE PRODUCT PREDICTIONS
# ==========================================

def predict_product(product, config):

    print(f"\nProcessing: {product}")

    model = load_product_model(
        product,
        config
    )

    df = load_product_features(
        product,
        config
    )

    features = get_feature_columns(
        product,
        config
    )

    missing = [
        col for col in features
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{product}: Missing features {missing}"
        )

    X = df[features]

    probabilities = model.predict_proba(
        X
    )[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"{product}: Invalid probabilities"
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            f"{product}: Probabilities outside [0,1]"
        )

    results = df[
        ["CustomerID", "PredictionDate"]
    ].copy()

    results["RecommendedProduct"] = product

    results["AdoptionProbability"] = probabilities

    results["ModelStatus"] = config["status"]

    results["FeatureSet"] = config["feature_set"]

    print(
        f"Eligible customer predictions: "
        f"{len(results):,}"
    )

    return results


# ==========================================
# 8. COMBINE ALL PRODUCTS
# ==========================================

def generate_all_predictions():

    print("=" * 60)
    print("UNIFIED BANKING PRODUCT RECOMMENDATION ENGINE")
    print("=" * 60)

    all_predictions = []

    for product, config in PRODUCT_CONFIG.items():

        predictions = predict_product(
            product,
            config
        )

        all_predictions.append(
            predictions
        )

    combined = pd.concat(
        all_predictions,
        ignore_index=True
    )

    if combined.duplicated(
        ["CustomerID", "RecommendedProduct"]
    ).any():
        raise ValueError(
            "Duplicate customer-product predictions."
        )

    return combined


# ==========================================
# 9. RANK CUSTOMER RECOMMENDATIONS
# ==========================================

def rank_recommendations(predictions):

    print("\nRanking customer recommendations...")

    ranked = predictions.sort_values(
        [
            "CustomerID",
            "AdoptionProbability",
            "RecommendedProduct"
        ],
        ascending=[
            True,
            False,
            True
        ]
    ).copy()

    ranked["RecommendationRank"] = (
        ranked.groupby("CustomerID")
        .cumcount()
        + 1
    )

    return ranked


# ==========================================
# 10. EXPORT REPORTS
# ==========================================

def export_reports(ranked):

    all_path = (
        REPORT_DIR
        / "all_product_recommendations.csv"
    )

    ranked.to_csv(
        all_path,
        index=False
    )

    top_recommendations = ranked[
        ranked["RecommendationRank"] <= TOP_N
    ].copy()

    top_path = (
        REPORT_DIR
        / "top_3_customer_recommendations.csv"
    )

    top_recommendations.to_csv(
        top_path,
        index=False
    )

    summary = (
        top_recommendations[
            top_recommendations["RecommendationRank"] == 1
        ]
        .groupby("RecommendedProduct")
        .size()
        .reset_index(name="TopRecommendationCount")
    )

    summary_path = (
        REPORT_DIR
        / "recommendation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\nReports generated successfully.")

    print(f"All recommendations: {all_path}")
    print(f"Top 3 recommendations: {top_path}")
    print(f"Summary: {summary_path}")


# ==========================================
# 11. MAIN
# ==========================================

def main():

    predictions = generate_all_predictions()

    ranked = rank_recommendations(
        predictions
    )

    export_reports(
        ranked
    )

    print("\nTOTAL PREDICTIONS:", len(ranked))

    print(
        "UNIQUE CUSTOMERS:",
        ranked["CustomerID"].nunique()
    )

    print("\nDAY 15 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()