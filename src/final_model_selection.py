import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report
)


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

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports" / "day10"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET = "AdoptedMobileBanking90Days"

VALIDATION_DATE = pd.Timestamp("2026-03-31")
TEST_DATE = pd.Timestamp("2026-06-30")

TOP_K = 500

MODEL_PATHS = {
    "LogisticRegression": (
        MODEL_DIR
        / "mobile_banking_LogisticRegression_calibrated.joblib"
    ),

    "GradientBoosting": (
        MODEL_DIR
        / "mobile_banking_GradientBoosting_calibrated.joblib"
    )
}


# ==========================================
# 2. DEFINE FEATURES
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
# 3. LOAD DATA
# ==========================================

def load_data():

    print("\n[STEP 1] Loading historical dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["PredictionDate"]
    )

    required_columns = [
        "CustomerID",
        "PredictionDate",
        TARGET
    ] + FEATURE_COLUMNS

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.duplicated(
        ["CustomerID", "PredictionDate"]
    ).any():
        raise ValueError(
            "Duplicate customer-date records detected."
        )

    if df[TARGET].isna().any():
        raise ValueError(
            "Missing target labels detected."
        )

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    print(f"Total Records: {len(df):,}")

    return df


# ==========================================
# 4. PREPARE VALIDATION AND TEST DATA
# ==========================================

def prepare_data(df):

    print("\n[STEP 2] Preparing validation and test data...")

    validation_df = df[
        df["PredictionDate"] == VALIDATION_DATE
    ].copy()

    test_df = df[
        df["PredictionDate"] == TEST_DATE
    ].copy()

    if validation_df.empty:
        raise ValueError(
            "Validation dataset is empty."
        )

    if test_df.empty:
        raise ValueError(
            "Test dataset is empty."
        )

    print(
        f"Validation Records: {len(validation_df):,}"
    )

    print(
        f"Test Records: {len(test_df):,}"
    )

    print(
        f"Validation Adoption Rate: "
        f"{validation_df[TARGET].mean():.2%}"
    )

    return validation_df, test_df


# ==========================================
# 5. LOAD CALIBRATED MODELS
# ==========================================

def load_models():

    print("\n[STEP 3] Loading calibrated models...")

    models = {}

    for name, path in MODEL_PATHS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Missing calibrated model: {path}"
            )

        models[name] = joblib.load(path)

        print(f"Loaded: {name}")

    return models


# ==========================================
# 6. TOP-K EVALUATION
# ==========================================

def calculate_top_k(
    y_true,
    probabilities,
    k=500
):

    results = pd.DataFrame({
        "Actual": np.asarray(y_true),
        "Probability": probabilities
    })

    results = results.sort_values(
        "Probability",
        ascending=False,
        kind="stable"
    )

    k = min(k, len(results))

    top_k = results.head(k)

    precision_at_k = float(
        top_k["Actual"].mean()
    )

    baseline_rate = float(
        results["Actual"].mean()
    )

    lift_at_k = (
        precision_at_k / baseline_rate
        if baseline_rate > 0
        else 0.0
    )

    return precision_at_k, lift_at_k


# ==========================================
# 7. EVALUATE MODEL
# ==========================================

def evaluate_model(
    model_name,
    model,
    dataset,
    dataset_name
):

    X = dataset[FEATURE_COLUMNS]
    y = dataset[TARGET]

    probabilities = model.predict_proba(
        X
    )[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"{model_name}: Invalid probabilities."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            f"{model_name}: Probabilities outside [0,1]."
        )

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    precision_at_k, lift_at_k = calculate_top_k(
        y,
        probabilities,
        TOP_K
    )

    metrics = {
        "Model": model_name,
        "Dataset": dataset_name,

        "Accuracy": float(
            accuracy_score(y, predictions)
        ),

        "Precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0
            )
        ),

        "F1": float(
            f1_score(
                y,
                predictions,
                zero_division=0
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y,
                probabilities
            )
        ),

        "AveragePrecision": float(
            average_precision_score(
                y,
                probabilities
            )
        ),

        "BrierScore": float(
            brier_score_loss(
                y,
                probabilities
            )
        ),

        "PrecisionAt500": float(
            precision_at_k
        ),

        "LiftAt500": float(
            lift_at_k
        )
    }

    return metrics, probabilities, predictions


# ==========================================
# 8. VALIDATION MODEL COMPARISON
# ==========================================

def compare_validation_models(
    models,
    validation_df
):

    print("\n[STEP 4] Comparing models on validation data...")

    results = []

    for name, model in models.items():

        metrics, _, _ = evaluate_model(
            name,
            model,
            validation_df,
            "Validation"
        )

        results.append(metrics)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by=[
            "AveragePrecision",
            "BrierScore"
        ],
        ascending=[
            False,
            True
        ]
    )

    comparison_path = (
        REPORT_DIR
        / "validation_model_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\nVALIDATION MODEL COMPARISON")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    selected_name = comparison.iloc[0]["Model"]

    print(
        f"\nSelected Model: {selected_name}"
    )

    return selected_name, comparison


# ==========================================
# 9. FINAL HOLDOUT TEST
# ==========================================

def evaluate_final_test(
    model_name,
    model,
    test_df
):

    print("\n[STEP 5] Evaluating final holdout test...")

    metrics, probabilities, predictions = (
        evaluate_model(
            model_name,
            model,
            test_df,
            "FinalTest"
        )
    )

    print("\nFINAL TEST METRICS")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")

        else:
            print(f"{key}: {value}")

    print("\nCONFUSION MATRIX")

    print(
        confusion_matrix(
            test_df[TARGET],
            predictions
        )
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            test_df[TARGET],
            predictions,
            zero_division=0
        )
    )

    metrics_path = (
        REPORT_DIR
        / "final_test_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics, probabilities


# ==========================================
# 10. GENERATE RECOMMENDATIONS
# ==========================================

def generate_recommendations(
    test_df,
    probabilities
):

    print("\n[STEP 6] Generating recommendations...")

    recommendations = test_df[
        [
            "CustomerID",
            "PredictionDate"
        ]
    ].copy()

    recommendations["RecommendedProduct"] = (
        "Mobile Banking"
    )

    recommendations["AdoptionProbability"] = (
        probabilities
    )

    recommendations = recommendations.sort_values(
        by=[
            "AdoptionProbability",
            "CustomerID"
        ],
        ascending=[
            False,
            True
        ]
    ).reset_index(drop=True)

    recommendations["RecommendationRank"] = (
        np.arange(
            1,
            len(recommendations) + 1
        )
    )

    # Illustrative business selection:
    # top 500 customers by model score.

    recommendations["CampaignSelection"] = (
        recommendations["RecommendationRank"]
        <= TOP_K
    )

    output_path = (
        REPORT_DIR
        / "mobile_banking_recommendations.csv"
    )

    recommendations.to_csv(
        output_path,
        index=False
    )

    print(
        f"Recommendations generated: "
        f"{len(recommendations):,}"
    )

    print(
        f"Selected for illustrative campaign: "
        f"{min(TOP_K, len(recommendations)):,}"
    )

    print(
        f"Saved to: {output_path}"
    )

    return recommendations


# ==========================================
# 11. SAVE FINAL MODEL
# ==========================================

def save_final_model(model_name):

    print("\n[STEP 7] Saving final model...")

    source_path = MODEL_PATHS[model_name]

    destination_path = (
        MODEL_DIR
        / "mobile_banking_final_model.joblib"
    )

    shutil.copy2(
        source_path,
        destination_path
    )

    print(
        f"Final model saved: {destination_path}"
    )


# ==========================================
# 12. MAIN
# ==========================================

def main():

    print("=" * 65)
    print("DAY 10: FINAL MODEL SELECTION & HOLDOUT TESTING")
    print("=" * 65)

    df = load_data()

    validation_df, test_df = prepare_data(df)

    models = load_models()

    selected_name, comparison = (
        compare_validation_models(
            models,
            validation_df
        )
    )

    selected_model = models[selected_name]

    metrics, probabilities = evaluate_final_test(
        selected_name,
        selected_model,
        test_df
    )

    generate_recommendations(
        test_df,
        probabilities
    )

    save_final_model(
        selected_name
    )

    print("\n" + "=" * 65)
    print("DAY 10 COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()