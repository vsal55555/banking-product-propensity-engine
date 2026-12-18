import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    brier_score_loss
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "mobile_banking_training_historical.csv"
)


MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    MODEL_DIR
    / "mobile_banking_logistic_regression.joblib"
)

METRICS_PATH = (
    REPORT_DIR
    / "logistic_regression_metrics.json"
)

PREDICTIONS_PATH = (
    REPORT_DIR
    / "logistic_regression_predictions.csv"
)

TARGET = "AdoptedMobileBanking90Days"

RANDOM_STATE = 42


# ==========================================
# 2. DEFINE MODEL FEATURES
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
# 3. LOAD TRAINING DATA
# ==========================================

def load_data():

    print("\n[STEP 1] Loading ML dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Total Records: {len(df):,}")

    required_columns = FEATURE_COLUMNS + [TARGET]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError(
            "Training dataset is empty."
        )

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    if df[TARGET].nunique() != 2:
        raise ValueError(
            "Training requires both target classes."
        )

    if df[TARGET].value_counts().min() < 2:
        raise ValueError(
            "Each target class needs at least two records."
        )

    # ==========================================
    # VALIDATE HISTORICAL CUSTOMER SNAPSHOTS
    # ==========================================

    required_keys = [
    "CustomerID",
    "PredictionDate"]

    # Check required columns
    missing_keys = [
    col for col in required_keys
    if col not in df.columns]

    if missing_keys:
        raise ValueError(
        f"Missing snapshot key columns: {missing_keys}")

    # Convert prediction date
    df["PredictionDate"] = pd.to_datetime(
    df["PredictionDate"],
    errors="raise"
    )

    # Check missing identifiers
    if df[required_keys].isnull().any().any():
        raise ValueError(
        "Missing CustomerID or PredictionDate.")

    # Check duplicate customer-date combinations
    duplicate_count = df.duplicated(
        subset=[
        "CustomerID",
        "PredictionDate"]).sum()

    if duplicate_count > 0:
        raise ValueError(
        f"{duplicate_count} duplicate customer-date "
        "combinations detected.")

    print("Historical snapshot validation passed.")

    print("\nTarget Distribution:")
    print(df[TARGET].value_counts())

    print("\nTarget Percentage:")
    print(
        df[TARGET]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    return df


# ==========================================
# 4. PREPARE TRAIN / TEST DATA
# ==========================================

def prepare_data(df):

    print("\n[STEP 2] Preparing chronological datasets...")

    df = df.copy()

    df["PredictionDate"] = pd.to_datetime(
        df["PredictionDate"]
    )

    # --------------------------------------
    # TRAINING PERIOD
    # --------------------------------------

    train_df = df[
        df["PredictionDate"].isin(
            pd.to_datetime([
                "2025-03-31",
                "2025-06-30",
                "2025-09-30",
                "2025-12-31"
            ])
        )
    ].copy()

    # --------------------------------------
    # VALIDATION PERIOD
    # --------------------------------------

    validation_df = df[
        df["PredictionDate"] == "2026-03-31"
    ].copy()

    # --------------------------------------
    # TEST PERIOD
    # --------------------------------------

    test_df = df[
        df["PredictionDate"] == "2026-06-30"
    ].copy()

    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")
    print(f"Testing records: {len(test_df):,}")

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if validation_df.empty:
        raise ValueError("Validation dataset is empty.")

    if test_df.empty:
        raise ValueError("Testing dataset is empty.")

    # Ensure the latest training labels are
    # fully observed before validation begins.

    train_end = (
        train_df["PredictionDate"].max()
        + pd.Timedelta(days=90)
    )

    validation_start = (
        validation_df["PredictionDate"].min()
    )

    if train_end > validation_start:
        raise ValueError(
            "Training labels overlap the validation period."
        )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET]

    X_validation = validation_df[FEATURE_COLUMNS]
    y_validation = validation_df[TARGET]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET]

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )

# ==========================================
# 5. BUILD PREPROCESSING PIPELINE
# ==========================================

def build_pipeline():

    print("\n[STEP 3] Building ML pipeline...")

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
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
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

    model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                model
            )
        ]
    )

    return pipeline


# ==========================================
# 6. TRAIN MODEL
# ==========================================

def train_model(pipeline, X_train, y_train):

    print("\n[STEP 4] Training Logistic Regression...")

    pipeline.fit(X_train, y_train)

    print("Model training completed successfully.")

    return pipeline


# ==========================================
# 7. Evaluate model
# ==========================================

def evaluate_model(pipeline, X_test, y_test):

    print("\n[STEP 5] Evaluating model...")

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    if not np.isfinite(y_proba).all():
        raise ValueError(
        "Model generated invalid probabilities.")

    if ((y_proba < 0) | (y_proba > 1)).any():
        raise ValueError(
        "Predicted probabilities must be between 0 and 1.")

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),

        "precision": float(
            precision_score(
                y_test,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                y_pred,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                y_pred,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_test, y_proba)
        ),

        "pr_auc": float(
            average_precision_score(y_test, y_proba)
        ),

        "brier_score": float(
            brier_score_loss(y_test, y_proba)
        ),

        "confusion_matrix": (
            confusion_matrix(
                y_test,
                y_pred,
                labels=[0, 1]
            ).tolist()
        ),

        "classification_report": (
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                zero_division=0,
                output_dict=True
            )
        )
    }

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(y_test, y_pred)
    )

    print("\nPerformance Metrics:")

    for key, value in metrics.items():

        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")

    return metrics, y_pred, y_proba

# ==========================================
# 8. Save model
# ==========================================
def save_model(pipeline):

    print("\n[STEP 6] Saving trained model...")

    joblib.dump(
        pipeline,
        MODEL_PATH
    )

    print(f"Model saved: {MODEL_PATH}")

# ==========================================
# 9. Save evaluation metrics
# ==========================================
def save_metrics(metrics):

    print("\n[STEP 7] Saving evaluation metrics...")

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print(f"Metrics saved: {METRICS_PATH}")

# ==========================================
# 10. Save predictions
# ==========================================
def save_predictions(
    X_validation,
    y_validation,
    y_pred,
    y_proba,
    validation_metadata
):

    print("\nSaving validation predictions...")

    predictions = X_validation.copy()

    predictions.insert(
        0,
        "CustomerID",
        validation_metadata["CustomerID"].values
    )

    predictions.insert(
        1,
        "PredictionDate",
        validation_metadata["PredictionDate"].values
    )

    predictions["Actual"] = y_validation.values

    predictions["Predicted"] = y_pred

    predictions["AdoptionProbability"] = y_proba

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("Validation predictions saved.")

# ==========================================
# 10. evaluate_thresholds
# ==========================================

def evaluate_thresholds(pipeline, X_validation, y_validation):

    print("\n" + "=" * 55)
    print("CLASSIFICATION THRESHOLD ANALYSIS")
    print("=" * 55)

    probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    thresholds = [
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50
    ]

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        selected_customers = int(
            predictions.sum()
        )

        results.append({
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "SelectedCustomers": selected_customers
        })

    results_df = pd.DataFrame(results)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    output_path = (
        REPORT_DIR / "threshold_analysis.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved to: {output_path}")

    return results_df

def evaluate_top_k(pipeline, X_validation, y_validation):

    print("\n" + "=" * 55)
    print("TOP-K PROPENSITY EVALUATION")
    print("=" * 55)

    probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    results = pd.DataFrame({
        "Actual": y_validation.to_numpy(),
        "Probability": probabilities
    })

    results = results.sort_values(
        "Probability",
        ascending=False
    )

    baseline_rate = results["Actual"].mean()

    for k in [100, 250, 500, 1000]:

        if k > len(results):
            continue

        top_k = results.head(k)

        precision_at_k = top_k["Actual"].mean()

        lift_at_k = (
            precision_at_k / baseline_rate
            if baseline_rate > 0
            else 0
        )

        print(f"\nTop {k} Customers")

        print(
            f"Precision@{k}: "
            f"{precision_at_k:.2%}"
        )

        print(
            f"Lift@{k}: "
            f"{lift_at_k:.2f}x"
        )
# ==========================================
# 11. Main execution
# ==========================================

def main():

    print("\n======================================")
    print(" MOBILE BANKING ADOPTION PREDICTION")
    print(" LOGISTIC REGRESSION TRAINING")
    print("======================================")

    # Load dataset
    df = load_data()

    # Prepare train/test data
    (
    X_train,
    X_validation,
    X_test,
    y_train,
    y_validation,
    y_test) = prepare_data(df)

    # Build pipeline
    pipeline = build_pipeline()

    # Train model
    pipeline = train_model(
        pipeline,
        X_train,
        y_train
    )

    # Evaluate model
    metrics, y_pred, y_proba = evaluate_model(
    pipeline,
    X_validation,
    y_validation
)

    evaluate_top_k(
    pipeline,
    X_validation,
    y_validation
)
    
    # Save trained model
    save_model(pipeline)

    # Save metrics
    save_metrics(metrics)

    validation_metadata = df.loc[
    X_validation.index,
    ["CustomerID", "PredictionDate"]
]

    evaluate_thresholds(
    pipeline,
    X_validation,
    y_validation
)
    
    # Save predictions
    save_predictions(
    X_validation,
    y_validation,
    y_pred,
    y_proba,
    validation_metadata)

    print("\n======================================")
    print(" TRAINING PIPELINE COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()