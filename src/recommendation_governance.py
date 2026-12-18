import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "reports"
    / "day15"
    / "all_product_recommendations.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "day16"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. MODEL GOVERNANCE METADATA
# ==========================================

MODEL_METADATA = {
    "Mobile Banking": {
        "ModelStatus": "Candidate",
        "ValidationROC_AUC": 0.6700,
        "ValidationLiftAt500": 2.1914
    },

    "Debit Card": {
        "ModelStatus": "Experimental",
        "ValidationROC_AUC": 0.5687,
        "ValidationLiftAt500": 1.4165
    },

    "Credit Card": {
        "ModelStatus": "Experimental",
        "ValidationROC_AUC": 0.5373,
        "ValidationLiftAt500": 2.0740
    },

    "Fixed Deposit": {
        "ModelStatus": "Experimental",
        "ValidationROC_AUC": 0.5448,
        "ValidationLiftAt500": 2.6366
    },

    "Savings Products": {
        "ModelStatus": "Experimental",
        "ValidationROC_AUC": 0.5228,
        "ValidationLiftAt500": 1.2598
    },

    "Remittance Services": {
        "ModelStatus": "Candidate",
        "ValidationROC_AUC": 0.6192,
        "ValidationLiftAt500": 2.3997
    }
}


# ==========================================
# 3. LOAD RECOMMENDATIONS
# ==========================================

def load_recommendations():

    print("\n[STEP 1] Loading recommendations...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Recommendation file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "CustomerID",
        "RecommendedProduct",
        "AdoptionProbability"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.duplicated(
        ["CustomerID", "RecommendedProduct"]
    ).any():
        raise ValueError(
            "Duplicate customer-product recommendations."
        )

    if not df["AdoptionProbability"].between(
        0, 1
    ).all():
        raise ValueError(
            "Invalid adoption probabilities."
        )

    print(
        f"Loaded {len(df):,} recommendations."
    )

    return df


# ==========================================
# 4. APPLY MODEL GOVERNANCE
# ==========================================

def apply_model_governance(df):

    print("\n[STEP 2] Applying model governance...")

    metadata = pd.DataFrame.from_dict(
        MODEL_METADATA,
        orient="index"
    ).reset_index()

    metadata = (
    pd.DataFrame.from_dict(
        MODEL_METADATA,
        orient="index"
    )
    .rename_axis("RecommendedProduct")
    .reset_index()
    )

    governed = df.drop(
        columns=[
            "ModelStatus"
        ],
        errors="ignore"
    ).merge(
        metadata,
        on="RecommendedProduct",
        how="left",
        validate="many_to_one"
    )

    if governed["ModelStatus"].isna().any():
        raise ValueError(
            "Missing model governance metadata."
        )

    return governed


# ==========================================
# 5. BUSINESS ELIGIBILITY
# ==========================================

def apply_business_rules(df):

    print("\n[STEP 3] Applying business rules...")

    governed = df.copy()

    # We do not currently have:
    # - Customer marketing consent
    # - Verified credit eligibility
    # - Product suitability assessment
    #
    # Therefore, do not mark customers
    # as approved for actual campaigns.

    governed["EligibilityStatus"] = (
        "Not Evaluated"
    )

    governed["MarketingConsentStatus"] = (
        "Unknown"
    )

    governed["CampaignApprovalStatus"] = (
        "Not Approved"
    )

    governed["BusinessRuleNote"] = np.where(
        governed["RecommendedProduct"]
        == "Credit Card",

        "Credit eligibility and suitability "
        "must be assessed separately.",

        "Product eligibility, suitability and "
        "marketing consent require verification."
    )

    return governed


# ==========================================
# 6. GENERATE RECOMMENDATION REASONS
# ==========================================

def add_recommendation_explanations(df):

    print("\n[STEP 4] Adding recommendation explanations...")

    governed = df.copy()

    # This is a descriptive explanation of
    # the recommendation process.
    #
    # It is NOT an individual SHAP or
    # Logistic Regression feature explanation.

    governed["RecommendationExplanation"] = (
        "Product ranked using calibrated "
        "90-day adoption propensity prediction."
    )

    governed["ExplanationType"] = (
        "Model Process Description"
    )

    return governed


# ==========================================
# 7. RE-RANK WITHIN MODEL STATUS
# ==========================================

def rank_by_status(df):

    print("\n[STEP 5] Ranking candidate and experimental models...")

    ranked = df.sort_values(
        [
            "CustomerID",
            "ModelStatus",
            "AdoptionProbability",
            "RecommendedProduct"
        ],
        ascending=[
            True,
            True,
            False,
            True
        ]
    ).copy()

    ranked["StatusRecommendationRank"] = (
        ranked.groupby(
            [
                "CustomerID",
                "ModelStatus"
            ]
        )
        .cumcount()
        + 1
    )

    return ranked


# ==========================================
# 8. EXPORT GOVERNANCE REPORTS
# ==========================================

def export_reports(df):

    print("\n[STEP 6] Exporting governance reports...")

    candidate = df[
        df["ModelStatus"] == "Candidate"
    ].copy()

    experimental = df[
        df["ModelStatus"] == "Experimental"
    ].copy()

    candidate.to_csv(
        OUTPUT_DIR / "candidate_recommendations.csv",
        index=False
    )

    experimental.to_csv(
        OUTPUT_DIR / "experimental_recommendations.csv",
        index=False
    )

    df.to_csv(
        OUTPUT_DIR / "all_governed_recommendations.csv",
        index=False
    )

    summary = (
        df.groupby(
            [
                "RecommendedProduct",
                "ModelStatus",
                "ValidationROC_AUC",
                "ValidationLiftAt500"
            ]
        )
        .agg(
            RecommendationCount=(
                "CustomerID",
                "count"
            ),

            AveragePredictedProbability=(
                "AdoptionProbability",
                "mean"
            )
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "recommendation_quality_summary.csv",
        index=False
    )

    print("\nCandidate recommendations:", len(candidate))
    print("Experimental recommendations:", len(experimental))

    print("\nReports saved to:")
    print(OUTPUT_DIR)


# ==========================================
# 9. MAIN
# ==========================================

def main():

    print("=" * 65)
    print("DAY 16: BANKING RECOMMENDATION GOVERNANCE")
    print("=" * 65)

    df = load_recommendations()

    df = apply_model_governance(df)

    df = apply_business_rules(df)

    df = add_recommendation_explanations(df)

    df = rank_by_status(df)

    export_reports(df)

    print("\nDAY 16 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()