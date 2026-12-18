import json
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "reports"
    / "day16"
    / "all_governed_recommendations.csv"
)

HISTORICAL_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "mobile_banking_training_historical.csv"
)

VALIDATION_PREDICTIONS_PATH = (
    BASE_DIR
    / "reports"
    / "day14"
    / "mobile_banking_original_LogisticRegression_validation.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "day18"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLDS = {
    "max_missing_ids": 0,
    "max_duplicates": 0,
    "max_invalid_probabilities": 0,
    "max_probability_shift": 0.03,
    "max_roc_auc_drop": 0.05,
    "max_precision_at_500_drop": 0.05
}


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    print("\n[STEP 1] Loading monitoring data...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing recommendations: {INPUT_PATH}"
        )

    recommendations = pd.read_csv(INPUT_PATH)

    print(
        f"Recommendations loaded: "
        f"{len(recommendations):,}"
    )

    return recommendations


# ==========================================
# 3. DATA QUALITY CHECKS
# ==========================================

def check_data_quality(df):

    print("\n[STEP 2] Running data quality checks...")

    checks = []

    missing_ids = int(
        df["CustomerID"].isna().sum()
    )

    duplicate_count = int(
        df.duplicated(
            ["CustomerID", "RecommendedProduct"]
        ).sum()
    )

    invalid_probabilities = int(
        (
            ~df["AdoptionProbability"]
            .between(0, 1)
        ).sum()
    )

    missing_status = int(
        df["ModelStatus"].isna().sum()
    )

    check_values = {
        "Missing Customer IDs": missing_ids,
        "Duplicate Customer-Product Records": duplicate_count,
        "Invalid Adoption Probabilities": invalid_probabilities,
        "Missing Model Status": missing_status
    }

    for check_name, value in check_values.items():

        status = (
            "PASS"
            if value == 0
            else "FAIL"
        )

        checks.append({
            "Check": check_name,
            "IssueCount": value,
            "Status": status
        })

        print(
            f"{check_name}: {value} ({status})"
        )

    report = pd.DataFrame(checks)

    report.to_csv(
        OUTPUT_DIR / "data_quality_report.csv",
        index=False
    )

    return report


# ==========================================
# 4. PREDICTION DISTRIBUTION
# ==========================================

def analyze_prediction_distribution(df):

    print("\n[STEP 3] Analyzing prediction distributions...")

    summary = (
        df.groupby("RecommendedProduct")
        .agg(
            RecommendationCount=(
                "CustomerID",
                "count"
            ),

            MeanProbability=(
                "AdoptionProbability",
                "mean"
            ),

            MedianProbability=(
                "AdoptionProbability",
                "median"
            ),

            MinProbability=(
                "AdoptionProbability",
                "min"
            ),

            MaxProbability=(
                "AdoptionProbability",
                "max"
            ),

            StdProbability=(
                "AdoptionProbability",
                "std"
            )
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "prediction_distribution.csv",
        index=False
    )

    print(summary)

    return summary


# ==========================================
# 5. MONITOR MODEL PERFORMANCE
# ==========================================

def monitor_model_performance():

    print("\n[STEP 4] Monitoring historical model performance...")

    if not HISTORICAL_PATH.exists():
        raise FileNotFoundError(
            f"Missing historical dataset: {HISTORICAL_PATH}"
        )

    if not VALIDATION_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Missing validation predictions: "
            f"{VALIDATION_PREDICTIONS_PATH}"
        )

    historical = pd.read_csv(
        HISTORICAL_PATH,
        parse_dates=["PredictionDate"]
    )

    validation = pd.read_csv(
        VALIDATION_PREDICTIONS_PATH
    )

    required = [
        "CustomerID",
        "AdoptedWithin90Days",
        "Probability"
    ]

    # Different scripts may use different
    # target column names.

    if "AdoptedWithin90Days" not in validation.columns:
        if "AdoptedMobileBanking90Days" in validation.columns:
            validation = validation.rename(
                columns={
                    "AdoptedMobileBanking90Days":
                        "AdoptedWithin90Days"
                }
            )

    if "Probability" not in validation.columns:
        if "AdoptionProbability" in validation.columns:
            validation = validation.rename(
                columns={
                    "AdoptionProbability": "Probability"
                }
            )

    missing = [
        col for col in required
        if col not in validation.columns
    ]

    if missing:
        raise ValueError(
            f"Validation predictions missing: {missing}"
        )

    y_true = validation["AdoptedWithin90Days"]
    probabilities = validation["Probability"]

    top_k = validation.sort_values(
        "Probability",
        ascending=False
    ).head(500)

    precision_at_500 = (
        top_k["AdoptedWithin90Days"].mean()
    )

    baseline_rate = y_true.mean()

    metrics = {
        "Product": "Mobile Banking",
        "Period": "2026-03-31",
        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),
        "AveragePrecision": average_precision_score(
            y_true,
            probabilities
        ),
        "BrierScore": brier_score_loss(
            y_true,
            probabilities
        ),
        "PrecisionAt500": precision_at_500,
        "LiftAt500": (
            precision_at_500 / baseline_rate
            if baseline_rate > 0
            else 0
        )
    }

    report = pd.DataFrame([metrics])

    report.to_csv(
        OUTPUT_DIR / "model_performance_monitoring.csv",
        index=False
    )

    print(report)

    return report


# ==========================================
# 6. GENERATE ALERTS
# ==========================================

def generate_alerts(quality_report):

    print("\n[STEP 5] Generating monitoring alerts...")

    alerts = []

    failed_checks = quality_report[
        quality_report["Status"] == "FAIL"
    ]

    for _, row in failed_checks.iterrows():

        alerts.append({
            "AlertType": "Data Quality",
            "Severity": "High",
            "Message": (
                f"{row['Check']}: "
                f"{row['IssueCount']} issues detected."
            )
        })

    if not alerts:

        alerts.append({
            "AlertType": "System",
            "Severity": "Info",
            "Message": "No data quality issues detected."
        })

    alerts_df = pd.DataFrame(alerts)

    alerts_df.to_csv(
        OUTPUT_DIR / "monitoring_alerts.csv",
        index=False
    )

    print(alerts_df)

    return alerts_df


# ==========================================
# 7. DETECT OUTLINER PROBABILITY
# ==========================================

def detect_probability_outliers(df):

    print("\n[STEP] Checking unusually high probabilities...")

    outliers = df[
        df["AdoptionProbability"] > 0.50
    ].copy()

    outliers = outliers.sort_values(
        "AdoptionProbability",
        ascending=False
    )

    output_path = (
        OUTPUT_DIR / "probability_outliers.csv"
    )

    outliers.to_csv(
        output_path,
        index=False
    )

    print(
        f"Predictions above 50%: {len(outliers):,}"
    )

    print(
        outliers[
            [
                "CustomerID",
                "RecommendedProduct",
                "AdoptionProbability"
            ]
        ].head(10)
    )

    return outliers

# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("=" * 65)
    print("DAY 18: BANKING MODEL MONITORING")
    print("=" * 65)

    recommendations = load_data()

    quality_report = check_data_quality(
        recommendations
    )

    analyze_prediction_distribution(
        recommendations
    )

    monitor_model_performance()

    generate_alerts(
        quality_report
    )
    analyze_prediction_distribution(recommendations)
    
    print("\nDAY 18 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()