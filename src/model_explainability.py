import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    HistGradientBoostingClassifier
)
from sklearn.frozen import FrozenEstimator

from sklearn.calibration import (
    CalibratedClassifierCV,
    calibration_curve
)

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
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
REPORT_DIR = BASE_DIR / "reports" / "day9"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET = "AdoptedMobileBanking90Days"

RANDOM_STATE = 42

TRAIN_DATES = pd.to_datetime([
    "2025-03-31",
    "2025-06-30",
    "2025-09-30"
])

CALIBRATION_DATE = pd.Timestamp("2025-12-31")

VALIDATION_DATE = pd.Timestamp("2026-03-31")

TEST_DATE = pd.Timestamp("2026-06-30")


# ==========================================
# 2. FEATURES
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

    print("\n[STEP 1] Loading historical data...")

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["PredictionDate"]
    )

    required = (
        ["CustomerID", "PredictionDate", TARGET]
        + FEATURE_COLUMNS
    )

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.duplicated(
        ["CustomerID", "PredictionDate"]
    ).any():
        raise ValueError(
            "Duplicate customer-date snapshots."
        )

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    print(f"Total records: {len(df):,}")

    return df


# ==========================================
# 4. CHRONOLOGICAL DATA SPLIT
# ==========================================

def prepare_data(df):

    print("\n[STEP 2] Preparing chronological splits...")

    train_df = df[
        df["PredictionDate"].isin(TRAIN_DATES)
    ].copy()

    calibration_df = df[
        df["PredictionDate"] == CALIBRATION_DATE
    ].copy()

    validation_df = df[
        df["PredictionDate"] == VALIDATION_DATE
    ].copy()

    test_df = df[
        df["PredictionDate"] == TEST_DATE
    ].copy()

    for name, subset in [
        ("Training", train_df),
        ("Calibration", calibration_df),
        ("Validation", validation_df),
        ("Test", test_df)
    ]:
        if subset.empty:
            raise ValueError(
                f"{name} dataset is empty."
            )

        print(
            f"{name}: {len(subset):,} records"
        )

    # Prevent future label leakage.

    latest_training_label_end = (
        train_df["PredictionDate"].max()
        + pd.Timedelta(days=90)
    )

    if latest_training_label_end > CALIBRATION_DATE:
        raise ValueError(
            "Training labels overlap calibration date."
        )

    calibration_label_end = (
        CALIBRATION_DATE
        + pd.Timedelta(days=90)
    )

    if calibration_label_end > VALIDATION_DATE:
        raise ValueError(
            "Calibration labels overlap validation date."
        )

    return (
        train_df,
        calibration_df,
        validation_df
    )


# ==========================================
# 5. BUILD PREPROCESSING PIPELINE
# ==========================================

def build_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )


# ==========================================
# 6. BUILD MODELS
# ==========================================

def build_models():

    logistic = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    gradient_boosting = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    return {
        "LogisticRegression": logistic,
        "GradientBoosting": gradient_boosting
    }


# ==========================================
# 7. TRAIN AND CALIBRATE
# ==========================================

def train_and_calibrate(
    models,
    train_df,
    calibration_df
):

    print("\n[STEP 3] Training and calibrating models...")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET]

    X_cal = calibration_df[FEATURE_COLUMNS]
    y_cal = calibration_df[TARGET]

    calibrated_models = {}

    for name, pipeline in models.items():

        print(f"\nTraining: {name}")

        pipeline.fit(
            X_train,
            y_train
        )

        # Use the already-trained model.
        # Calibration data is separate from training.

        calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(pipeline),
        method="sigmoid")

        calibrated.fit(X_cal,y_cal)

        calibrated_models[name] = {
            "original": pipeline,
            "calibrated": calibrated
        }

        print(
            f"{name} calibrated successfully."
        )

    return calibrated_models


# ==========================================
# 8. EVALUATE CALIBRATION
# ==========================================

def evaluate_calibration(
    models,
    validation_df
):

    print("\n[STEP 4] Evaluating calibration...")

    X_val = validation_df[FEATURE_COLUMNS]
    y_val = validation_df[TARGET]

    results = []

    for name, versions in models.items():

        for version_name, model in versions.items():

            probabilities = model.predict_proba(
                X_val
            )[:, 1]

            metrics = {
                "Model": name,
                "Version": version_name,

                "ROC_AUC": roc_auc_score(
                    y_val,
                    probabilities
                ),

                "AveragePrecision":
                    average_precision_score(
                        y_val,
                        probabilities
                    ),

                "BrierScore": brier_score_loss(
                    y_val,
                    probabilities
                )
            }

            results.append(metrics)

            print(
                f"{name} ({version_name}) "
                f"Brier: {metrics['BrierScore']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "calibration_comparison.csv",
        index=False
    )

    return results_df


# ==========================================
# 9. PLOT CALIBRATION CURVES
# ==========================================

def plot_calibration(models, validation_df):

    print("\n[STEP 5] Generating calibration curves...")

    X_val = validation_df[FEATURE_COLUMNS]
    y_val = validation_df[TARGET]

    plt.figure(figsize=(9, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    for name, versions in models.items():

        for version_name, model in versions.items():

            probabilities = model.predict_proba(
                X_val
            )[:, 1]

            observed, predicted = calibration_curve(
                y_val,
                probabilities,
                n_bins=10,
                strategy="quantile"
            )

            plt.plot(
                predicted,
                observed,
                marker="o",
                label=f"{name} ({version_name})"
            )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Adoption Rate")

    plt.title(
        "Mobile Banking Adoption Probability Calibration"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "calibration_curves.png"
    )

    plt.close()


# ==========================================
# 10. FEATURE IMPORTANCE
# ==========================================

def calculate_feature_importance(
    models,
    validation_df
):

    print("\n[STEP 6] Calculating feature importance...")

    X_val = validation_df[FEATURE_COLUMNS]
    y_val = validation_df[TARGET]

    for name, versions in models.items():

        model = versions["calibrated"]

        importance = permutation_importance(
            model,
            X_val,
            y_val,
            scoring="average_precision",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        importance_df = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Importance": importance.importances_mean,
            "Std": importance.importances_std
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        )

        importance_df.to_csv(
            REPORT_DIR
            / f"{name}_feature_importance.csv",
            index=False
        )

        print(f"\n{name} Top Features:")

        print(
            importance_df.head(10).to_string(
                index=False
            )
        )

        plt.figure(figsize=(10, 6))

        top_features = importance_df.head(10)

        plt.barh(
            top_features["Feature"],
            top_features["Importance"]
        )

        plt.gca().invert_yaxis()

        plt.xlabel(
            "Decrease in Average Precision"
        )

        plt.title(
            f"{name} Feature Importance"
        )

        plt.tight_layout()

        plt.savefig(
            REPORT_DIR
            / f"{name}_feature_importance.png"
        )

        plt.close()


# ==========================================
# 11. SAVE CALIBRATED MODELS
# ==========================================

def save_models(models):

    print("\n[STEP 7] Saving calibrated models...")

    for name, versions in models.items():

        model_path = (
            MODEL_DIR
            / f"mobile_banking_{name}_calibrated.joblib"
        )

        joblib.dump(
            versions["calibrated"],
            model_path
        )

        print(
            f"Saved: {model_path}"
        )


# ==========================================
# 12. MAIN
# ==========================================

def main():

    print("=" * 60)
    print("DAY 9: MODEL EXPLAINABILITY & CALIBRATION")
    print("=" * 60)

    df = load_data()

    (
        train_df,
        calibration_df,
        validation_df
    ) = prepare_data(df)

    models = build_models()

    calibrated_models = train_and_calibrate(
        models,
        train_df,
        calibration_df
    )

    results = evaluate_calibration(
        calibrated_models,
        validation_df
    )

    print("\nCALIBRATION COMPARISON")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    plot_calibration(
        calibrated_models,
        validation_df
    )

    calculate_feature_importance(
        calibrated_models,
        validation_df
    )

    save_models(
        calibrated_models
    )

    print("\nDAY 9 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()